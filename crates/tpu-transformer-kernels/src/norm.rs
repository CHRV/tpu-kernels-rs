//! RMS normalization.

use tpu_kernel::{Kernel, KernelError};
use tpu_kiln::{Float, FloatDType, Tile as Typed, Vmem};

use super::Numerics;

/// `x / sqrt(mean(x^2) + eps) * scale` over the last axis of `[rows,
/// width]`, of the `numerics` type.
///
/// Inputs: `x` and `scale` (`f32[1, width]`; for Qwen3.5 the checkpoint
/// weight plus one, which the loader adds). Output: `[rows, width]`.
pub fn rmsnorm(rows: i64, width: i64, eps: f32, numerics: Numerics) -> Result<Kernel, KernelError> {
    Ok(normalize(rows, width, eps, numerics.float_dtype())?)
}

/// [`rmsnorm`] in `dtype`.
#[tpu_kiln::kernel(name = "rmsnorm")]
fn normalize(
    #[vmem(dtype, [rows, width])] x: &Vmem<2, Float>,
    #[vmem(FloatDType::F32, [1, width])] scale: &Vmem<2, Float>,
    #[vmem(dtype, [rows, width])] out: &mut Vmem<2, Float>,
    rows: i64,
    width: i64,
    eps: f32,
    dtype: FloatDType,
) {
    out.store(normalize_tiles(x.load().cast(FloatDType::F32), scale.load(), eps).cast(dtype));
}

/// `x / sqrt(mean(x^2) + eps) * scale` on an `f32` tile, `scale` being `f32[1, width]`.
pub(super) fn normalize_tiles<'c>(
    x: Typed<'c, 2, Float>,
    scale: Typed<'c, 2, Float>,
    eps: f32,
) -> Typed<'c, 2, Float> {
    let dims = x.dims();
    let mean = (x * x).sum(1) / dims[1] as f32;
    let inv_rms = (mean + eps).rsqrt().broadcast_to(dims);
    let scale = scale.broadcast_to(dims);
    x * inv_rms * scale
}
