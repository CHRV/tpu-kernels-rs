//! The matrix product of batches of matrices, `f32` or `bf16` operands.

use tpu_hlo::{Graph, Value};
use tpu_kernel::DimensionSemantics::{Arbitrary, Parallel};
use tpu_kernel::{ContractPrecision, DotOptions, Grid, IndexMap};
use tpu_kiln::{Float, FloatDType, Signature, Spec};
use tpu_types::{DType, TensorSpec};

use super::{LANES, cached, kernel_name, round_up, sublanes};
use crate::Error;

/// Block sizes: rows of the left operand, its columns, columns of the right.
const MAX_M: i64 = 256;
const MAX_K: i64 = 512;
const MAX_N: i64 = 256;

/// `lhs @ rhs` for each of `batch` pairs: `lhs` is `[batch, m, k]`, `rhs`
/// `[batch, k, n]`, both `f32` or both `bf16`, the result `f32[batch, m, n]`.
/// `f32` products are in full `f32` precision (`ContractPrecision::Fp32`), as
/// Burn's `f32` backends compute them; `bf16` products are one `bf16` pass on
/// the MXU, exact (two 8-bit mantissas), accumulated in `f32`.
///
/// The program pads `m` to whole row blocks, `k` and `n` to whole column
/// blocks (zeros add nothing to the sums) and slices the result; the kernel
/// accumulates the products of the blocks of `k` in its output block.
pub(crate) fn matmul(g: &mut Graph, lhs: Value, rhs: Value) -> Result<Value, Error> {
    let (l, r) = (g.spec(lhs)?.clone(), g.spec(rhs)?.clone());
    let fits = (l.dtype == DType::F32 || l.dtype == DType::BF16)
        && r.dtype == l.dtype
        && l.dims.len() == 3
        && r.dims.len() == 3
        && l.dims[0] == r.dims[0]
        && l.dims[2] == r.dims[1];
    if !fits {
        return Err(Error::Lowering(format!("no matrix product of {l:?} and {r:?}")));
    }
    let bf16 = l.dtype == DType::BF16;
    let storage = if bf16 { FloatDType::BF16 } else { FloatDType::F32 };
    let (batch, m, k, n) = (l.dims[0], l.dims[1], l.dims[2], r.dims[2]);
    if batch * m * n == 0 {
        return Ok(g.constant(TensorSpec::new(DType::F32, [batch, m, n]), 0.0)?);
    }
    let bm = round_up(m, sublanes(l.dtype)).min(MAX_M);
    let bk = round_up(k.max(1), LANES).min(MAX_K);
    let bn = round_up(n, LANES).min(MAX_N);
    let (mp, kp, np) = (round_up(m, bm), round_up(k.max(1), bk), round_up(n, bn));
    let lhs = g.pad(lhs, &[0, 0, 0], &[0, mp - m, kp - k], 0.0)?;
    let rhs = g.pad(rhs, &[0, 0, 0], &[0, kp - k, np - n], 0.0)?;
    let key = format!("matmul_{}_{batch}x{mp}x{kp}x{np}", l.dtype.stablehlo_name());
    let call = cached(&key, || {
        let mut kernel = Signature::new(kernel_name(&key));
        kernel.grid(
            Grid::new([batch, mp / bm, np / bn, kp / bk])
                .semantics([Parallel, Parallel, Parallel, Arbitrary]),
        );
        let x = kernel.input_blocked(
            Spec::new(storage, [batch, mp, kp]),
            [1, bm, bk],
            IndexMap::new(|_, grid| Ok(vec![grid[0], grid[1], grid[3]])),
        );
        let w = kernel.input_blocked(
            Spec::new(storage, [batch, kp, np]),
            [1, bk, bn],
            IndexMap::new(|_, grid| Ok(vec![grid[0], grid[3], grid[2]])),
        );
        let out = kernel.output_blocked(
            Spec::new(FloatDType::F32, [batch, mp, np]),
            [1, bm, bn],
            IndexMap::new(|_, grid| Ok(vec![grid[0], grid[1], grid[2]])),
        );
        kernel.build(move |kx, args| {
            let out = kx.open_out::<3, Float>(args, out)?;
            let first = kx.program_id(3).eq_scalar(kx.int(0));
            kx.when(first, || out.store(kx.full([1, bm, bn], FloatDType::F32, 0.0)));
            let x = kx.open_in(args, x)?.load().reshape([bm, bk]);
            let w = kx.open_in(args, w)?.load().reshape([bk, bn]);
            let product = if bf16 {
                x.dot(w)
            } else {
                let exact = DotOptions {
                    precision: Some(ContractPrecision::Fp32),
                    ..DotOptions::default()
                };
                x.dot_with(w, exact)
            };
            let product = product.reshape([1, bm, bn]);
            out.store(out.load() + product);
            Ok(())
        })
    })?;
    let padded = g.call(&call, &[lhs, rhs])?[0];
    Ok(g.slice(padded, &[0, 0, 0], &[batch, m, n], &[1, 1, 1])?)
}
