//! RMS normalization.

use tpu_kernel::{DType, Kernel, KernelBuilder, KernelError, OperandSpec, Tile};
use tpu_types::spec;

use super::Numerics;

/// `x / sqrt(mean(x^2) + eps) * scale` over the last axis of `[rows,
/// width]`, of the `numerics` type.
///
/// Inputs: `x` and `scale` (`f32[1, width]`; for Qwen3.5 the checkpoint
/// weight plus one, which the loader adds). Output: `[rows, width]`.
pub fn rmsnorm(rows: i64, width: i64, eps: f32, numerics: Numerics) -> Result<Kernel, KernelError> {
    Kernel::builder("rmsnorm")
        .input(OperandSpec::vmem(numerics.spec([rows, width])))
        .input(OperandSpec::vmem(spec::f32([1, width])))
        .output(OperandSpec::vmem(numerics.spec([rows, width])))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let x = b.cast(x, DType::F32)?;
            let scale = b.load(&args.input(1)?)?;
            let y = normalize(b, x, scale, eps)?;
            let y = b.cast(y, numerics.dtype())?;
            b.store(&args.output(0)?, y)
        })
}

/// `x / sqrt(mean(x^2) + eps) * scale` on an `f32` tile, `scale` being
/// `f32[1, width]`.
pub(super) fn normalize(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    scale: Tile,
    eps: f32,
) -> Result<Tile, KernelError> {
    let dims = b.dims(x);
    let squares = b.mul(x, x)?;
    let sum = b.reduce_sum(squares, 1)?;
    let width = b.splat(dims[1] as f64, sum)?;
    let mean = b.div(sum, width)?;
    let eps = b.splat(f64::from(eps), mean)?;
    let variance = b.add(mean, eps)?;
    let inv_rms = b.rsqrt(variance)?;
    let inv_rms = b.broadcast_to(inv_rms, &dims)?;
    let scale = b.broadcast_to(scale, &dims)?;
    let normalized = b.mul(x, inv_rms)?;
    b.mul(normalized, scale)
}
