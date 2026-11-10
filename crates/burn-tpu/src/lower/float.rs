//! Operations of float tensors only (`FloatOperationIr`): mathematical
//! functions, classification, matrix products.

use burn_backend::DType;
use burn_ir::FloatOperationIr as Op;
use tpu_kiln::{Float, FloatDType, Int, IntDType, Tile, UInt, UIntDType};

use super::{Class, Lowering, class, scalar, unsupported};
use crate::Error;

pub(crate) fn lower(cx: &mut Lowering, _dtype: DType, op: &Op) -> Result<(), Error> {
    match op {
        Op::Exp(op) => {
            cx.elementwise::<Float, Float>("exp", &[&op.input], &op.out, |_, t| t[0].exp())
        }
        Op::Log(op) => {
            cx.elementwise::<Float, Float>("log", &[&op.input], &op.out, |_, t| t[0].ln())
        }
        Op::Log1p(op) => {
            cx.elementwise::<Float, Float>("log1p", &[&op.input], &op.out, |_, t| log1p(t[0]))
        }
        Op::Sqrt(op) => {
            cx.elementwise::<Float, Float>("sqrt", &[&op.input], &op.out, |_, t| t[0].sqrt())
        }
        Op::Tanh(op) => {
            cx.elementwise::<Float, Float>("tanh", &[&op.input], &op.out, |_, t| t[0].tanh())
        }
        Op::Recip(op) => {
            cx.elementwise::<Float, Float>("recip", &[&op.input], &op.out, |_, t| 1.0 / t[0])
        }
        Op::Erf(op) => {
            cx.elementwise::<Float, Float>("erf", &[&op.input], &op.out, |_, t| erf(t[0]))
        }
        // `!=` is true for NaN alone (unordered on the TPU, as in JAX).
        Op::IsNan(op) => cx.elementwise::<Float, Int>("is_nan", &[&op.input], &op.out, |_, t| {
            t[0].ne_tile(t[0]).to_int()
        }),
        Op::IsInf(op) => cx.elementwise::<Float, Int>("is_inf", &[&op.input], &op.out, |_, t| {
            (t[0].eq_tile(t[0].splat(f64::INFINITY)) | t[0].eq_tile(t[0].splat(f64::NEG_INFINITY)))
                .to_int()
        }),
        // Truncation towards zero, as `as` in Rust. Out-of-range and NaN
        // inputs are not burn-flex's saturating conversion.
        Op::IntoInt(op) => match class(op.out.dtype) {
            Class::UInt => {
                cx.elementwise::<Float, UInt>("into_uint", &[&op.input], &op.out, |_, t| {
                    t[0].cast(UIntDType::U32)
                })
            }
            _ => cx.elementwise::<Float, Int>("into_int", &[&op.input], &op.out, |_, t| {
                t[0].cast(IntDType::S32)
            }),
        },
        // Not overflow-safe: the squares overflow above about 1.3e19.
        Op::Hypot(op) => {
            cx.elementwise::<Float, Float>("hypot", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                ((t[0] * t[0]) + (t[1] * t[1])).sqrt()
            })
        }
        Op::PowfScalar(op) => {
            let exponent = scalar(op.rhs);
            let key = format!("powf_scalar_{:x}", exponent.to_bits());
            cx.elementwise::<Float, Float>(&key, &[&op.lhs], &op.out, |_, t| {
                powf_scalar(t[0], exponent)
            })
        }
        Op::Powf(op) => {
            cx.elementwise::<Float, Float>("powf", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                powf(t[0], t[1])
            })
        }
        Op::Matmul(op) => cx.matmul(&op.lhs, &op.rhs, &op.out),
        _ => Err(unsupported(op)),
    }
}

/// `ln(1 + x)` as `ln(u) x / (u - 1)` with `u = 1 + x` (Goldberg's
/// correction): the rounding of `1 + x` is divided out, so tiny `x` keep
/// their digits. Where `u` is 1 the answer is `x`; `x` infinite gives `x`
/// (the quotient would be `inf / inf`).
fn log1p(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    let one = x.splat(1.0);
    let u = one + x;
    let corrected = u.ln() * x / (u - one);
    let keep = u.eq_tile(one) | x.eq_tile(x.splat(f64::INFINITY));
    keep.select(x, corrected)
}

/// `erf(x)` by Abramowitz and Stegun 7.1.26, as `gelu` in
/// `tpu-transformer-kernels` (absolute error below 1.5e-7).
fn erf(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    let z = x.abs();
    let one = z.splat(1.0);
    let t = one / (z.splat(0.327_591_1) * z + one);
    let mut poly = t.splat(1.061_405_429);
    for coefficient in [-1.453_152_027, 1.421_413_741, -0.284_496_736, 0.254_829_592] {
        let c = t.splat(coefficient);
        poly = poly * t + c;
    }
    let tail = poly * t * (-(z * z)).exp();
    let magnitude = one - tail;
    let negative = x.lt(x.splat(0.0));
    negative.select(-magnitude, magnitude)
}

/// `x^p` for a constant `p`, as `f32::powf` in burn-flex, which takes the
/// integers through `powi`: for `|p| <= 8`, products of `x` and a
/// reciprocal for negative `p`, whatever the sign of `x`.
///
/// Other exponents go through `exp(p ln|x|)`, which is exact up to the
/// sign: `x^p` of a negative `x` is negative for an odd integer `p`, and
/// NaN for any other `p` (`powf` gives NaN, and so does `ln` of a negative
/// number: the sign is selected here instead of relying on `ln`).
pub(crate) fn powf_scalar(x: Tile<'_, 2, Float>, p: f64) -> Tile<'_, 2, Float> {
    if p.fract() == 0.0 && p.abs() <= 8.0 {
        let mut product = x.splat(1.0);
        for _ in 0..p.abs() as u32 {
            product *= x;
        }
        return if p < 0.0 { 1.0 / product } else { product };
    }
    let magnitude = (x.splat(p) * x.abs().ln()).exp();
    let negative = x.lt(x.splat(0.0));
    if p.fract() != 0.0 {
        let nan = x.splat(f64::NAN);
        return negative.select(nan, magnitude);
    }
    // `p / 2` has a fraction exactly when `p` is odd (for |p| < 2^53).
    if (p / 2.0).fract() != 0.0 { negative.select(-magnitude, magnitude) } else { magnitude }
}

/// `x^p` for tiles, as `f32::powf`: `x^0` is 1 whatever `x`, and a negative
/// `x` gives the sign of an odd integer `p` and NaN for any other `p`.
///
/// The integrality of `p` is found by converting it to `s32` and back, so
/// an exponent beyond the `s32` range counts as not integral (NaN for a
/// negative `x`). Not matched: `powf(1, NaN)` and `powf(1, inf)`, which are
/// 1 in C and NaN here.
fn powf<'c>(x: Tile<'c, 2, Float>, p: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let zero = x.splat(0.0);
    let magnitude = (p * x.abs().ln()).exp();
    let p_int = p.cast(IntDType::S32);
    let integral = p_int.cast(FloatDType::F32).eq_tile(p);
    let odd = (p_int & 1).eq_tile(p_int.splat(1.0));
    let signed = odd.select(-magnitude, magnitude);
    let nan = x.splat(f64::NAN);
    let negative = x.lt(zero);
    let for_negative = integral.select(signed, nan);
    let value = negative.select(for_negative, magnitude);
    let p_zero = p.eq_tile(p.splat(0.0));
    p_zero.select(x.splat(1.0), value)
}
