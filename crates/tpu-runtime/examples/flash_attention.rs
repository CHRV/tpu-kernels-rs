//! Causal flash attention, one head of `f32[512, 128]`, as in
//! `reference/mosaic/flash_attention.*`.
//!
//! The grid walks (query block `qi`, key block `ki`). For each query block,
//! scratch buffers hold the running row maximum `m`, the running softmax
//! denominator `l` and the unnormalized output `acc`; each key block
//! rescales them (online softmax), and the last one normalizes. Key blocks
//! after the query block are fully masked and skipped. `m` and `l` are
//! replicated across the 128 lanes, which keeps every tile `128x128`.

mod common;

use std::process::ExitCode;

use tpu_kernel::DimensionSemantics::{Arbitrary, Parallel};
use tpu_kernel::{
    CmpIPredicate, Comparison, DType, DotOptions, Grid, IndexMap, Kernel, KernelBuilder,
    KernelError, OperandSpec, Scalar, ScratchSpec, Tile,
};
use tpu_types::{HostArray, spec};

const SEQ: i64 = 512;
const DIM: i64 = 128;
const BLOCK: i64 = 128;

/// Global row (`axis` 0) or column (`axis` 1) numbers of block `block_id`.
fn positions(
    k: &mut KernelBuilder<'_>,
    block_id: Scalar,
    axis: usize,
) -> Result<Tile, KernelError> {
    let local = k.iota(&[BLOCK, BLOCK], axis)?;
    let first = k.imul(block_id, BLOCK as i32);
    let first = k.broadcast(first, local)?;
    k.add(first, local)
}

fn build_kernel() -> Result<Kernel, KernelError> {
    let along = |axis: usize| IndexMap::new(move |ib, grid| Ok(vec![grid[axis], ib.constant(0)]));
    let array = spec::f32([SEQ, DIM]);
    let block = [BLOCK, DIM];
    let blocks = SEQ / BLOCK;
    let tile = [BLOCK, BLOCK];
    Kernel::builder("flash_attention")
        .grid(Grid::new([blocks, blocks]).semantics([Parallel, Arbitrary]))
        .input(OperandSpec::blocked(array.clone(), block, along(0)))
        .input(OperandSpec::blocked(array.clone(), block, along(1)))
        .input(OperandSpec::blocked(array.clone(), block, along(1)))
        .output(OperandSpec::blocked(array, block, along(0)))
        .scratch(ScratchSpec::Vmem(spec::f32(tile)))
        .scratch(ScratchSpec::Vmem(spec::f32(tile)))
        .scratch(ScratchSpec::Vmem(spec::f32(tile)))
        .build(|k, args| {
            let (q, keys, values, out) =
                (args.input(0)?, args.input(1)?, args.input(2)?, args.output(0)?);
            let (m, l, acc) = (args.take_vmem(0)?, args.take_vmem(1)?, args.take_vmem(2)?);
            let (qi, ki) = (k.program_id(0)?, k.program_id(1)?);

            let first = k.eq(ki, 0);
            k.when(first, |k| {
                let neg_inf = k.full(&tile, DType::F32, f64::NEG_INFINITY)?;
                k.store(&m, neg_inf)?;
                let zeros = k.zeros_like(&l)?;
                k.store(&l, zeros)?;
                let zeros = k.zeros_like(&acc)?;
                k.store(&acc, zeros)
            })?;

            let visible = k.compare(ki, CmpIPredicate::Sle, qi);
            k.when(visible, |k| {
                let (qv, kv) = (k.load(&q)?, k.load(&keys)?);
                let transposed = DotOptions { transpose_rhs: true, ..DotOptions::default() };
                let s = k.dot_with(qv, kv, transposed)?;
                let scale = k.splat(1.0 / (DIM as f64).sqrt(), s)?;
                let s = k.mul(s, scale)?;
                let (row, col) = (positions(k, qi, 0)?, positions(k, ki, 1)?);
                let causal = k.compare_tiles(col, Comparison::Le, row)?;
                let neg_inf = k.splat(f64::NEG_INFINITY, s)?;
                let s = k.select_tiles(causal, s, neg_inf)?;

                let m_prev = k.load(&m)?;
                let row_max = k.reduce_max(s, 1)?;
                let row_max = k.broadcast_to(row_max, &tile)?;
                let m_new = k.max(m_prev, row_max)?;
                let shifted = k.sub(s, m_new)?;
                let p = k.exp(shifted)?;
                let drop = k.sub(m_prev, m_new)?;
                let alpha = k.exp(drop)?;

                let l_prev = k.load(&l)?;
                let l_scaled = k.mul(alpha, l_prev)?;
                let row_sum = k.reduce_sum(p, 1)?;
                let row_sum = k.broadcast_to(row_sum, &tile)?;
                let l_new = k.add(l_scaled, row_sum)?;
                k.store(&l, l_new)?;

                let acc_prev = k.load(&acc)?;
                let acc_scaled = k.mul(acc_prev, alpha)?;
                let vv = k.load(&values)?;
                let pv = k.dot(p, vv)?;
                let acc_new = k.add(acc_scaled, pv)?;
                k.store(&acc, acc_new)?;
                k.store(&m, m_new)
            })?;

            let last = k.eq(ki, k.num_programs(1)? as i32 - 1);
            k.when(last, |k| {
                let (sum, norm) = (k.load(&acc)?, k.load(&l)?);
                let result = k.div(sum, norm)?;
                k.store(&out, result)
            })
        })
}

/// Deterministic values in `[-1, 1)`.
fn pseudo_random(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Causal softmax attention, in `f64`.
fn attention(q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let (seq, dim) = (SEQ as usize, DIM as usize);
    let scale = 1.0 / (dim as f64).sqrt();
    let mut out = vec![0.0f32; seq * dim];
    for i in 0..seq {
        let scores: Vec<f64> = (0..=i)
            .map(|j| {
                let dot: f64 =
                    (0..dim).map(|d| f64::from(q[i * dim + d]) * f64::from(k[j * dim + d])).sum();
                dot * scale
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        for d in 0..dim {
            let value: f64 =
                weights.iter().enumerate().map(|(j, w)| w * f64::from(v[j * dim + d])).sum();
            out[i * dim + d] = (value / total) as f32;
        }
    }
    out
}

fn main() -> ExitCode {
    let kernel = match build_kernel() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let n = (SEQ * DIM) as usize;
    let (q, k, v) = (pseudo_random(n, 1), pseudo_random(n, 2), pseudo_random(n, 3));
    let expected = attention(&q, &k, &v);
    let inputs = [&q, &k, &v].map(|x| HostArray::f32([SEQ, DIM], x));
    match inputs {
        // Both products run at the default precision (bf16 operands); Pallas
        // is off by the same 1.9e-3 on a v5e.
        [Ok(q), Ok(k), Ok(v)] => common::drive(&kernel, &[q, k, v], &[(&expected, 1e-2)]),
        _ => ExitCode::FAILURE,
    }
}
