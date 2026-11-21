//! A matrix product with every operand in HBM, `out = a @ b`, as one
//! `emit_pipeline` over the blocks `(i, j, k)` of the product (Kiln's
//! accumulating pipeline, torch_tpu's `matmul.cc`): step `s` reads block
//! `(i, k)` of `a` and `(k, j)` of `b`, and works on output block `(i, j)`
//! (`PipelineOperand::block_index`), so the `k` steps of a block accumulate
//! in one VMEM slot, zeroed on the first of them and copied out after the
//! last.
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_matmul_acc -- --emit
//! ```

mod common;

use std::process::ExitCode;

use tpu_kernel::{
    BlockRegion, DType, Kernel, KernelBuilder, KernelError, OperandSpec, PipelineOperand, Scalar,
    ScalarArg,
};
use tpu_types::{HostArray, TensorSpec};

const M: i64 = 256;
const N: i64 = 384;
const K: i64 = 512;
const BM: i32 = 128;
const BN: i32 = 128;
const BK: i32 = 128;
/// Blocks along `n` and along `k`.
const N_BLOCKS: i32 = (N / BN as i64) as i32;
const K_BLOCKS: i32 = (K / BK as i64) as i32;
const STEPS: i32 = (M / BM as i64) as i32 * N_BLOCKS * K_BLOCKS;

/// The block `(row, column)` of `rows x columns` elements, its offsets
/// promised to be multiples of the block.
fn block_at(
    k: &mut KernelBuilder<'_>,
    row: Scalar,
    column: Scalar,
    rows: i32,
    columns: i32,
) -> BlockRegion {
    let first_row = k.imul(row, rows);
    let first_row = k.multiple_of(first_row, rows);
    let first_column = k.imul(column, columns);
    let first_column = k.multiple_of(first_column, columns);
    BlockRegion::new(
        vec![first_row.into(), first_column.into()],
        vec![ScalarArg::Const(rows), ScalarArg::Const(columns)],
    )
}

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("pipelined_matmul_acc")
        // Every copy, wait and access of the 24 steps is followed at build time.
        .checked_initialization()
        .input(OperandSpec::hbm(TensorSpec::new(DType::BF16, [M, K])))
        .input(OperandSpec::hbm(TensorSpec::new(DType::BF16, [K, N])))
        .output(OperandSpec::hbm(TensorSpec::new(DType::F32, [M, N])))
        .build(|k, args| {
            let (a, b, out) = (args.hbm_input(0)?, args.hbm_input(1)?, args.hbm_output(0)?);
            // Step s = (i * N_BLOCKS + j) * K_BLOCKS + kk.
            let lhs = PipelineOperand::new(a, [i64::from(BM), i64::from(BK)], |k, step| {
                let (block, kk) = (k.idiv(step, K_BLOCKS), k.irem(step, K_BLOCKS));
                let i = k.idiv(block, N_BLOCKS);
                Ok(block_at(k, i, kk, BM, BK))
            });
            let rhs = PipelineOperand::new(b, [i64::from(BK), i64::from(BN)], |k, step| {
                let (block, kk) = (k.idiv(step, K_BLOCKS), k.irem(step, K_BLOCKS));
                let j = k.irem(block, N_BLOCKS);
                Ok(block_at(k, kk, j, BK, BN))
            });
            // The output's region is given the block, i * N_BLOCKS + j.
            let product = PipelineOperand::new(out, [i64::from(BM), i64::from(BN)], |k, block| {
                let (i, j) = (k.idiv(block, N_BLOCKS), k.irem(block, N_BLOCKS));
                Ok(block_at(k, i, j, BM, BN))
            })
            .block_index(|k, step| Ok(k.idiv(step, K_BLOCKS)));
            k.emit_pipeline(0, STEPS, &[lhs, rhs], &[product], |k, step| {
                let acc = &step.outputs[0];
                let first = acc.is_first_step.ok_or_else(|| {
                    KernelError::Operand("an output with a block index has flags".to_owned())
                })?;
                k.when(first, |k| {
                    let zeros = k.zeros_like(acc)?;
                    k.store(acc, zeros)
                })?;
                let (x, y) = (k.load(&step.inputs[0])?, k.load(&step.inputs[1])?);
                let partial = k.dot(x, y)?;
                let sum = k.load(acc)?;
                let sum = k.add(sum, partial)?;
                k.store(acc, sum)
            })
        })
}

fn main() -> ExitCode {
    let kernel = match build_kernel() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    // Small integers: exact in bf16, and their products summed exactly in f32.
    let a: Vec<f32> = (0..M * K).map(|i| ((i / K * 7 + i % K * 3) % 9 - 4) as f32).collect();
    let b: Vec<f32> = (0..K * N).map(|i| ((i / N * 5 + i % N) % 7 - 3) as f32).collect();
    let mut expected = vec![0.0f32; (M * N) as usize];
    for i in 0..M as usize {
        for kk in 0..K as usize {
            let x = a[i * K as usize + kk];
            for j in 0..N as usize {
                expected[i * N as usize + j] += x * b[kk * N as usize + j];
            }
        }
    }
    let (Ok(a), Ok(b)) = (HostArray::bf16([M, K], &a), HostArray::bf16([K, N], &b)) else {
        return ExitCode::FAILURE;
    };
    common::drive(&kernel, &[a, b], &[(&expected, 0.0)])
}
