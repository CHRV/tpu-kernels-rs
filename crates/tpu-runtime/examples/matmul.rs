//! Blocked `f32[256, 256] x f32[256, 256]` matmul: grid `(2, 2, 2)`, 128x128
//! blocks pipelined by Mosaic, a VMEM accumulator and the MXU.
//!
//! Inputs are small integers, so every product and partial sum is exact
//! whatever MXU precision is used, and the result must match exactly.

mod common;

use std::process::ExitCode;

use tpu_kernel::DimensionSemantics::{Arbitrary, Parallel};
use tpu_kernel::{Grid, IndexMap, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const N: i64 = 256;
const BLOCK: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let steps = N / BLOCK;
    let array = spec::f32([N, N]);
    let block = [BLOCK, BLOCK];
    Kernel::builder("matmul")
        .grid(Grid::new([steps, steps, steps]).semantics([Parallel, Parallel, Arbitrary]))
        .input(OperandSpec::blocked(array.clone(), block, IndexMap::axes([0, 2])))
        .input(OperandSpec::blocked(array.clone(), block, IndexMap::axes([2, 1])))
        .output(OperandSpec::blocked(array, block, IndexMap::axes([0, 1])))
        .scratch(ScratchSpec::Vmem(spec::f32(block)))
        .build(|k, args| {
            let (a, b, out) = (args.input(0)?, args.input(1)?, args.output(0)?);
            let acc = args.take_vmem(0)?;
            let step = k.program_id(2)?;
            let first = k.eq(step, 0);
            k.when(first, |k| {
                let zeros = k.zeros_like(&acc)?;
                k.store(&acc, zeros)
            })?;
            let (x, y, sum) = (k.load(&a)?, k.load(&b)?, k.load(&acc)?);
            let product = k.dot(x, y)?;
            let sum = k.add(sum, product)?;
            k.store(&acc, sum)?;
            let last_step = i32::try_from(k.num_programs(2)? - 1).unwrap_or(i32::MAX);
            let last = k.eq(step, last_step);
            k.when(last, |k| {
                let result = k.load(&acc)?;
                k.store(&out, result)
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
    let n = N as usize;
    let a: Vec<f32> = (0..n * n).map(|i| ((i * 7 + 3) % 5) as f32 - 2.0).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i * 3 + 1) % 5) as f32 - 2.0).collect();
    let mut expected = vec![0.0f32; n * n];
    for row in 0..n {
        for inner in 0..n {
            let lhs = a[row * n + inner];
            for col in 0..n {
                expected[row * n + col] += lhs * b[inner * n + col];
            }
        }
    }
    match (HostArray::f32([N, N], &a), HostArray::f32([N, N], &b)) {
        (Ok(a), Ok(b)) => common::drive(&kernel, &[a, b], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
