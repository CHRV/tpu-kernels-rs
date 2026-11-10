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
        // The TPU numerics of these (and of the compositions below) are
        // checked by `burn_check`.
        Op::Log1p(op) => {
            cx.elementwise::<Float, Float>("log1p", &[&op.input], &op.out, |_, t| t[0].ln_1p())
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
            cx.elementwise::<Float, Float>("erf", &[&op.input], &op.out, |_, t| t[0].erf())
        }
        Op::Sin(op) => {
            cx.elementwise::<Float, Float>("sin", &[&op.input], &op.out, |_, t| t[0].sin())
        }
        Op::Cos(op) => {
            cx.elementwise::<Float, Float>("cos", &[&op.input], &op.out, |_, t| t[0].cos())
        }
        Op::Tan(op) => {
            cx.elementwise::<Float, Float>("tan", &[&op.input], &op.out, |_, t| t[0].tan())
        }
        Op::Floor(op) => {
            cx.elementwise::<Float, Float>("floor", &[&op.input], &op.out, |_, t| t[0].floor())
        }
        Op::Ceil(op) => {
            cx.elementwise::<Float, Float>("ceil", &[&op.input], &op.out, |_, t| t[0].ceil())
        }
        // Burn's `round` takes halves to even, as `round_even`.
        Op::Round(op) => {
            cx.elementwise::<Float, Float>("round", &[&op.input], &op.out, |_, t| t[0].round_even())
        }
        Op::Trunc(op) => {
            cx.elementwise::<Float, Float>("trunc", &[&op.input], &op.out, |_, t| trunc(t[0]))
        }
        Op::Sinh(op) => {
            cx.elementwise::<Float, Float>("sinh", &[&op.input], &op.out, |_, t| sinh(t[0]))
        }
        Op::Cosh(op) => {
            cx.elementwise::<Float, Float>("cosh", &[&op.input], &op.out, |_, t| cosh(t[0]))
        }
        Op::ArcTan(op) => cx.elementwise::<Float, Float>("atan", &[&op.input], &op.out, |_, t| {
            t[0].atan2(t[0].splat(1.0))
        }),
        Op::ArcTan2(op) => {
            cx.elementwise::<Float, Float>("atan2", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                t[0].atan2(t[1])
            })
        }
        Op::ArcSin(op) => {
            cx.elementwise::<Float, Float>("asin", &[&op.input], &op.out, |_, t| arc_sin(t[0]))
        }
        Op::ArcCos(op) => {
            cx.elementwise::<Float, Float>("acos", &[&op.input], &op.out, |_, t| arc_cos(t[0]))
        }
        Op::ArcSinh(op) => {
            cx.elementwise::<Float, Float>("asinh", &[&op.input], &op.out, |_, t| arc_sinh(t[0]))
        }
        Op::ArcCosh(op) => {
            cx.elementwise::<Float, Float>("acosh", &[&op.input], &op.out, |_, t| arc_cosh(t[0]))
        }
        Op::ArcTanh(op) => {
            cx.elementwise::<Float, Float>("atanh", &[&op.input], &op.out, |_, t| arc_tanh(t[0]))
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

/// Towards zero: the floor of a non-negative tile, the ceiling of a negative
/// one (NaN goes through the ceiling, still NaN).
fn trunc(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    x.ge(x.splat(0.0)).select(x.floor(), x.ceil())
}

/// `sinh x = (e^x - e^-x) / 2`, which cancels near 0 in `f32`: there the
/// series `x + x^3/6 + x^5/120 + x^7/5040` (relative error below 1e-11 for
/// `|x| < 0.1`).
fn sinh(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    let sq = x * x;
    let s = sq * x.splat(1.0 / 5040.0) + x.splat(1.0 / 120.0);
    let s = sq * s + x.splat(1.0 / 6.0);
    let series = x * (sq * s + x.splat(1.0));
    let exact = (x.exp() - (-x).exp()) * x.splat(0.5);
    x.abs().lt(x.splat(0.1)).select(series, exact)
}

/// `cosh x = (e^x + e^-x) / 2`: no cancellation, both terms are positive.
fn cosh(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    (x.exp() + (-x).exp()) * x.splat(0.5)
}

/// `asin x = atan2(x, sqrt(1 - x^2))`: NaN beyond `[-1, 1]`, as `sqrt` of a
/// negative.
fn arc_sin(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    x.atan2((x.splat(1.0) - x * x).sqrt())
}

/// `acos x = atan2(sqrt(1 - x^2), x)`: NaN beyond `[-1, 1]`.
fn arc_cos(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    (x.splat(1.0) - x * x).sqrt().atan2(x)
}

/// `asinh x = sign(x) ln(|x| + sqrt(x^2 + 1))`, written as
/// `ln_1p(|x| + x^2 / (1 + sqrt(x^2 + 1)))` (the same, since
/// `sqrt(x^2 + 1) - 1 = x^2 / (1 + sqrt(x^2 + 1))`), which keeps the digits
/// near 0. Overflows above about 1.3e19, as `x^2` does.
fn arc_sinh(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    let a = x.abs();
    let sq = a * a;
    let one = a.splat(1.0);
    let magnitude = (a + sq / (one + (sq + one).sqrt())).ln_1p();
    let infinite = a.eq_tile(a.splat(f64::INFINITY));
    let magnitude = infinite.select(a, magnitude);
    x.lt(x.splat(0.0)).select(-magnitude, magnitude)
}

/// `acosh x = ln(x + sqrt(x^2 - 1))`, NaN below 1 (the log of a negative is
/// not relied on: the branch is selected away).
fn arc_cosh(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    let one = x.splat(1.0);
    let value = (x + (x * x - one).sqrt()).ln();
    x.lt(one).select(x.splat(f64::NAN), value)
}

/// `atanh x = (ln_1p(x) - ln_1p(-x)) / 2`: NaN beyond `[-1, 1]` (`ln_1p` of
/// less than -1), infinite at +-1.
fn arc_tanh(x: Tile<'_, 2, Float>) -> Tile<'_, 2, Float> {
    (x.ln_1p() - (-x).ln_1p()) * x.splat(0.5)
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
