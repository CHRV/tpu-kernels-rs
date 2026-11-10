//! RMS normalization.

use tpu_kernel::{Kernel, KernelBuilder, KernelError, Tile};
use tpu_kiln::{Float, FloatDType, Signature, Spec, Tile as Typed, with_builder};

use super::Numerics;

/// `x / sqrt(mean(x^2) + eps) * scale` over the last axis of `[rows,
/// width]`, of the `numerics` type.
///
/// Inputs: `x` and `scale` (`f32[1, width]`; for Qwen3.5 the checkpoint
/// weight plus one, which the loader adds). Output: `[rows, width]`.
pub fn rmsnorm(rows: i64, width: i64, eps: f32, numerics: Numerics) -> Result<Kernel, KernelError> {
    let dtype = numerics.float_dtype();
    let mut kernel = Signature::new("rmsnorm");
    let x = kernel.input(Spec::new(dtype, [rows, width]));
    let scale = kernel.input(Spec::new(FloatDType::F32, [1, width]));
    let out = kernel.output(Spec::new(dtype, [rows, width]));
    Ok(kernel.build(move |k, args| {
        let x = k.open_in(args, x)?.load().cast(FloatDType::F32);
        let scale = k.open_in(args, scale)?.load();
        k.open_out(args, out)?.store(normalize_tiles(x, scale, eps).cast(dtype));
        Ok(())
    })?)
}

/// `x / sqrt(mean(x^2) + eps) * scale` on an `f32` tile, `scale` being `f32[1, width]`.
fn normalize_tiles<'c>(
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

/// [`normalize_tiles`] for code that holds `tpu-kernel` tiles.
pub(super) fn normalize(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    scale: Tile,
    eps: f32,
) -> Result<Tile, KernelError> {
    let y = with_builder(b, |k| {
        normalize_tiles(k.wrap::<2, Float>(x), k.wrap::<2, Float>(scale), eps).into_raw()
    })?;
    y.ok_or_else(|| KernelError::Shape("normalize: a tile was refused".to_owned()))
}
