//! Random tensors (`RandomOpIr`): each element is a hash of its flat index
//! and the run's key ([`Lowering::take_operand`]), computed in the kernel.
//!
//! The values are not the ones of `rand` (Burn's generator is not
//! reproduced); their distributions are Burn's. The program is the same for
//! every key, only the key changes the values. The hash is the `lowbias32`
//! finalizer of Chris Wellons applied to `index * GOLDEN + key`; the second
//! uniform of a normal draw is the same finalizer on the first hash xored
//! with [`SALT`], a second stream. A uniform keeps the top 24 bits of a hash,
//! which are exact in `f32`: it is in `[0, 1)`, or in `(0, 1]` for the
//! logarithm of Box-Muller, so that the logarithm is finite.

use burn_ir::{RandomOpIr, TensorIr};
use burn_std::Distribution;
use tpu_hlo::Value;
use tpu_kiln::{Float, FloatDType, Int, IntDType, Tile, UInt, UIntDType};
use tpu_types::{DType, TensorSpec};

use super::{Class, Lowering, class, dims, key};
use crate::kernels;
use crate::{Error, dtype};

/// The multiplier of the flat index: the golden ratio in 32 bits.
const GOLDEN: u32 = 0x9e37_79b9;
/// Xored into the first hash for the second stream of a draw.
const SALT: u32 = 0x85eb_ca6b;
/// `2^-24`, the unit of the 24 bits a uniform keeps: exact in `f32`.
const UNIT: f32 = 1.0 / 16_777_216.0;

/// A float random operation: `out` drawn from `op.distribution`, stored in
/// the dtype of `out`.
pub(crate) fn float(cx: &mut Lowering, op: &RandomOpIr) -> Result<(), Error> {
    let (index, key) = draw(cx, &op.out)?;
    let out = dtype::element(op.out.dtype)?;
    let distribution = op.distribution;
    let name = float_name(distribution);
    let result = kernels::map_with::<Int, Float>(
        &mut cx.g,
        &name,
        &[index],
        &[key],
        out,
        move |_, t, s| float_draw(distribution, t[0], s[0]),
    )?;
    cx.output(&op.out, result)
}

/// An integer random operation: `out` drawn from `op.distribution`, stored in
/// the integer dtype of `out`. Normal draws and 64-bit integers are refused.
pub(crate) fn int(cx: &mut Lowering, op: &RandomOpIr) -> Result<(), Error> {
    let out = dtype::element(op.out.dtype)?;
    let signed = match class(op.out.dtype) {
        Class::Int => true,
        Class::UInt => false,
        Class::Float | Class::Bool => {
            return Err(Error::Unsupported(format!("random integers of {:?}", op.out.dtype)));
        }
    };
    if matches!(out, DType::S64 | DType::U64) {
        return Err(Error::Unsupported(format!("random {:?} tensors", op.out.dtype)));
    }
    let distribution = op.distribution;
    match distribution {
        Distribution::Normal(..) => {
            return Err(Error::Unsupported("random normal integers".to_owned()));
        }
        Distribution::Uniform(low, high) => {
            // Burn's `Uniform::new` on the `i32` of each bound panics on an
            // empty range: refuse it here instead.
            let (low, high) = (low as i32, high as i32);
            if high <= low {
                return Err(Error::Unsupported(format!("random integers in [{low}, {high})")));
            }
        }
        Distribution::Default | Distribution::Bernoulli(_) => {}
    }
    let (index, key) = draw(cx, &op.out)?;
    let name = int_name(distribution);
    let result = if signed {
        kernels::map_with::<Int, Int>(&mut cx.g, &name, &[index], &[key], out, move |_, t, s| {
            int_draw(distribution, t[0], s[0]).cast(IntDType::S32)
        })?
    } else {
        kernels::map_with::<Int, UInt>(&mut cx.g, &name, &[index], &[key], out, move |_, t, s| {
            int_draw(distribution, t[0], s[0])
        })?
    };
    cx.output(&op.out, result)
}

/// The flat index of the elements of `out` (`s32`, shaped as `out`) and the
/// run's key. The key is taken here, once, as the tracer requires.
fn draw(cx: &mut Lowering, out: &TensorIr) -> Result<(Value, Value), Error> {
    let key = cx
        .take_operand()?
        .ok_or_else(|| Error::Lowering("random operation without its key operand".to_owned()))?;
    let dims = dims(out);
    let count: i64 = dims.iter().product();
    let flat = cx.g.iota(TensorSpec::new(DType::S32, vec![count]), 0)?;
    let index = cx.g.reshape(flat, &dims)?;
    Ok((index, key))
}

/// The kernel key of a float draw: its distribution's constants, not the key
/// of the run (an operand).
fn float_name(distribution: Distribution) -> String {
    match distribution {
        Distribution::Default => key("random_uniform", &[]),
        Distribution::Uniform(low, high) => key("random_float_uniform", &[low, high]),
        Distribution::Bernoulli(p) => key("random_float_bernoulli", &[p]),
        Distribution::Normal(mean, std) => key("random_float_normal", &[mean, std]),
    }
}

/// The kernel key of an integer draw, as [`float_name`].
fn int_name(distribution: Distribution) -> String {
    match distribution {
        Distribution::Default => key("random_int_bits", &[]),
        Distribution::Uniform(low, high) => key("random_int_uniform", &[low, high]),
        Distribution::Bernoulli(p) => key("random_int_bernoulli", &[p]),
        Distribution::Normal(mean, std) => key("random_int_normal", &[mean, std]),
    }
}

/// A float draw of `distribution` at `index`, with the run's `key`.
fn float_draw<'c>(
    distribution: Distribution,
    index: Tile<'c, 2, Int>,
    key: Tile<'c, 2, Float>,
) -> Tile<'c, 2, Float> {
    match distribution {
        Distribution::Default => uniform(index, key, 0),
        Distribution::Uniform(low, high) => {
            let (low, width) = (low as f32, (high - low) as f32);
            low + width * uniform(index, key, 0)
        }
        Distribution::Bernoulli(p) => {
            let u = uniform(index, key, 0);
            u.lt(u.splat(p)).to_int().cast(FloatDType::F32)
        }
        Distribution::Normal(mean, std) => {
            let (mean, std) = (mean as f32, std as f32);
            mean + std * normal_unit(index, key)
        }
    }
}

/// An integer draw of `distribution` at `index` as 32 bits of `UInt` (the
/// integer dtype keeps the low bits of them).
fn int_draw<'c>(
    distribution: Distribution,
    index: Tile<'c, 2, Int>,
    key: Tile<'c, 2, Float>,
) -> Tile<'c, 2, UInt> {
    match distribution {
        // `int` refuses normal integers before building a kernel.
        Distribution::Default | Distribution::Normal(..) => bits(index, key, 0),
        Distribution::Uniform(low, high) => {
            // `low + bits mod (high - low)`, in wrapping 32-bit arithmetic:
            // the modulo biases the draws by less than `width / 2^32`.
            let low = i64::from(low as i32);
            let width = (i64::from(high as i32) - low) as u32;
            let low = low as i32 as u32;
            (bits(index, key, 0) % width) + low
        }
        Distribution::Bernoulli(p) => {
            let u = uniform(index, key, 0);
            u.lt(u.splat(p)).to_uint()
        }
    }
}

/// The 32-bit hash of `index` and `key`: the stream of `salt` (0 for the
/// first, [`SALT`] for the second).
fn bits<'c>(index: Tile<'c, 2, Int>, key: Tile<'c, 2, Float>, salt: u32) -> Tile<'c, 2, UInt> {
    let x = index.cast(UIntDType::U32) * GOLDEN + key.cast(UIntDType::U32);
    let x = x ^ salt;
    // lowbias32.
    let x = x ^ (x >> 16u32);
    let x = x * 0x7feb_352d_u32;
    let x = x ^ (x >> 15u32);
    let x = x * 0x846c_a68b_u32;
    x ^ (x >> 16u32)
}

/// A uniform in `[0, 1)` of stream `salt`.
fn uniform<'c>(index: Tile<'c, 2, Int>, key: Tile<'c, 2, Float>, salt: u32) -> Tile<'c, 2, Float> {
    (bits(index, key, salt) >> 8u32).cast(FloatDType::F32) * UNIT
}

/// A standard normal draw by Box-Muller from two independent uniforms, the
/// first in `(0, 1]`.
fn normal_unit<'c>(index: Tile<'c, 2, Int>, key: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let u1 = ((bits(index, key, 0) >> 8u32) + 1u32).cast(FloatDType::F32) * UNIT;
    let u2 = uniform(index, key, SALT);
    let radius = (-2.0_f32 * u1.ln()).sqrt();
    radius * (std::f32::consts::TAU * u2).cos()
}
