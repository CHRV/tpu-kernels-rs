//! RMS normalization.

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::spec;

use super::ROWS;

/// `x / sqrt(mean(x^2) + eps) * scale` over the last axis of `f32[ROWS,
/// width]`.
///
/// Inputs: `x` and `scale` (`f32[1, width]`; for Qwen3.5 the checkpoint
/// weight plus one, which the loader adds). Output: `f32[ROWS, width]`.
pub fn rmsnorm(width: i64, eps: f32) -> Result<Kernel, KernelError> {
    Kernel::builder("rmsnorm")
        .input(OperandSpec::vmem(spec::f32([ROWS, width])))
        .input(OperandSpec::vmem(spec::f32([1, width])))
        .output(OperandSpec::vmem(spec::f32([ROWS, width])))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let scale = b.load(&args.input(1)?)?;
            let dims = b.dims(x);
            let squares = b.mul(x, x)?;
            let sum = b.reduce_sum(squares, 1)?;
            let width = b.splat(width as f64, sum)?;
            let mean = b.div(sum, width)?;
            let eps = b.splat(f64::from(eps), mean)?;
            let variance = b.add(mean, eps)?;
            let inv_rms = b.rsqrt(variance)?;
            let inv_rms = b.broadcast_to(inv_rms, &dims)?;
            let scale = b.broadcast_to(scale, &dims)?;
            let normalized = b.mul(x, inv_rms)?;
            let y = b.mul(normalized, scale)?;
            b.store(&args.output(0)?, y)
        })
}
