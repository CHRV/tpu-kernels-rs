//! Activation functions (`ActivationOperationIr`).

use burn_ir::ActivationOperationIr as Op;
use tpu_hlo::Value;
use tpu_kiln::{Float, Tile};

use super::{Lowering, dims, scalar};
use crate::Error;
use crate::kernels::Combine;

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::Relu(op) => cx.elementwise::<Float, Float>("relu", &[&op.input], &op.out, |_, t| {
            t[0].max(t[0].splat(0.0))
        }),
        Op::Softmax(op) => {
            let x = cx.input(&op.input)?;
            let y = softmax(cx, x, &dims(&op.input), op.axis, false)?;
            cx.output(&op.out, y)
        }
        Op::Softmin(op) => {
            let dims = dims(&op.input);
            let x = cx.input(&op.input)?;
            let negated = cx.map::<Float, Float>("neg", &[x], &dims, |_, t| -t[0])?;
            let y = softmax(cx, negated, &dims, op.axis, false)?;
            cx.output(&op.out, y)
        }
        Op::LogSoftmax(op) => {
            // x - max - ln(sum(exp(x - max))), the shift keeping exp bounded.
            let dims = dims(&op.input);
            let x = cx.input(&op.input)?;
            let max = cx.reduce_value::<Float>(x, &[op.axis], Combine::Max)?;
            let shifted = cx.map::<Float, Float>("sub", &[x, max], &dims, |_, t| t[0] - t[1])?;
            let exp = cx.map::<Float, Float>("exp", &[shifted], &dims, |_, t| t[0].exp())?;
            let sum = cx.reduce_value::<Float>(exp, &[op.axis], Combine::Sum)?;
            let y = cx.map::<Float, Float>("log_softmax", &[shifted, sum], &dims, |_, t| {
                t[0] - t[1].ln()
            })?;
            cx.output(&op.out, y)
        }
        Op::Sigmoid(op) => {
            cx.elementwise::<Float, Float>("sigmoid", &[&op.input], &op.out, |_, t| sigmoid(t[0]))
        }
        Op::LeakyRelu(op) => {
            let slope = scalar(op.rhs);
            let key = format!("leaky_relu_{:x}", slope.to_bits());
            cx.elementwise::<Float, Float>(&key, &[&op.lhs], &op.out, |_, t| {
                t[0].ge(t[0].splat(0.0)).select(t[0], t[0] * t[0].splat(slope))
            })
        }
        Op::HardSigmoid(op) => {
            let (alpha, beta) = (scalar(op.alpha), scalar(op.beta));
            let key = format!("hard_sigmoid_{:x}_{:x}", alpha.to_bits(), beta.to_bits());
            cx.elementwise::<Float, Float>(&key, &[&op.tensor], &op.out, |_, t| {
                let linear = t[0] * t[0].splat(alpha) + t[0].splat(beta);
                linear.max(t[0].splat(0.0)).min(t[0].splat(1.0))
            })
        }
        Op::LogSigmoid(op) => {
            cx.elementwise::<Float, Float>("log_sigmoid", &[&op.input], &op.out, |_, t| {
                log_sigmoid(t[0])
            })
        }
        Op::Gelu(op) => {
            cx.elementwise::<Float, Float>("gelu", &[&op.input], &op.out, |_, t| gelu(t[0]))
        }
        Op::PRelu(op) => {
            cx.elementwise::<Float, Float>("prelu", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                t[0].ge(t[0].splat(0.0)).select(t[0], t[0] * t[1])
            })
        }
        Op::ReluBackward(op) => {
            // The gradient passes wherever `output <= 0` is false, which keeps
            // a NaN output's gradient as burn-flex does.
            cx.elementwise::<Float, Float>("relu_backward", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                let zero = t[0].splat(0.0);
                (!t[0].le(zero)).select(t[1], zero)
            })
        }
        Op::SigmoidBackward(op) => cx.elementwise::<Float, Float>(
            "sigmoid_backward",
            &[&op.lhs, &op.rhs],
            &op.out,
            |_, t| t[1] * t[0] * (t[0].splat(1.0) - t[0]),
        ),
        Op::GeluBackward(op) => {
            cx.elementwise::<Float, Float>("gelu_backward", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                gelu_derivative(t[0]) * t[1]
            })
        }
        Op::LogSigmoidBackward(op) => cx.elementwise::<Float, Float>(
            "log_sigmoid_backward",
            &[&op.lhs, &op.rhs],
            &op.out,
            |_, t| t[1] * sigmoid(-t[0]),
        ),
    }
}

/// Softmax of `x` along `axis`, in `dims`, as several kernels: the row
/// maxima shift each row, the exponentials are summed and divided.
///
/// With `safe`, a row of `-inf` (every position masked, as in attention)
/// gives zeros rather than `NaN`: the maximum and the sum are clamped to
/// the smallest finite and the smallest normal `f32`, as Burn's attention
/// does. Without it, the shift of such a row is `-inf - -inf`.
pub(crate) fn softmax(
    cx: &mut Lowering,
    x: Value,
    dims: &[i64],
    axis: usize,
    safe: bool,
) -> Result<Value, Error> {
    let max = cx.reduce_value::<Float>(x, &[axis], Combine::Max)?;
    let max = if safe {
        cx.map::<Float, Float>("max_floor", &[max], dims, |_, t| {
            t[0].max(t[0].splat(f32::MIN as f64))
        })?
    } else {
        max
    };
    let shifted =
        cx.map::<Float, Float>("exp_minus", &[x, max], dims, |_, t| (t[0] - t[1]).exp())?;
    let sum = cx.reduce_value::<Float>(shifted, &[axis], Combine::Sum)?;
    let sum = if safe {
        cx.map::<Float, Float>("sum_floor", &[sum], dims, |_, t| {
            t[0].max(t[0].splat(f32::MIN_POSITIVE as f64))
        })?
    } else {
        sum
    };
    cx.map::<Float, Float>("div", &[shifted, sum], dims, |_, t| t[0] / t[1])
}

/// `1 / (1 + e^-x)`, computed from `e^-|x|`, which cannot overflow: for
/// `x < 0` the value is `e^x / (1 + e^x)`, the form burn-flex uses.
fn sigmoid<'c, const D: usize>(x: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
    let one = x.splat(1.0);
    let e = (-x.abs()).exp();
    let positive = one / (one + e);
    let negative = e * positive;
    x.ge(x.splat(0.0)).select(positive, negative)
}

/// `log(sigmoid(x)) = min(x, 0) - log(1 + e^-|x|)`, a form that cannot
/// overflow. `ln(1 + e)` for a tiny `e` drops digits below the `f32`
/// epsilon, an absolute error under `1e-7`.
fn log_sigmoid<'c, const D: usize>(x: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
    let one = x.splat(1.0);
    let e = (-x.abs()).exp();
    x.min(x.splat(0.0)) - (one + e).ln()
}

/// The error function, Abramowitz and Stegun's formula 7.1.26 (absolute error
/// under `1.5e-7`), as `tpu-transformer-kernels` computes it.
fn erf<'c, const D: usize>(x: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
    let z = x.abs();
    let one = z.splat(1.0);
    let p = z.splat(0.327_591_1);
    let t = one / (one + p * z);
    let mut poly = t.splat(1.061_405_429);
    for coefficient in [-1.453_152_027, 1.421_413_741, -0.284_496_736, 0.254_829_592] {
        let product = poly * t;
        poly = product + t.splat(coefficient);
    }
    poly *= t;
    let tail = poly * (-(z * z)).exp();
    let erf_abs = one - tail;
    x.lt(x.splat(0.0)).select(-erf_abs, erf_abs)
}

/// `x (1 + erf(x / sqrt 2)) / 2`, the exact Gelu of Burn.
fn gelu<'c, const D: usize>(x: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
    let cdf = half_erf_plus_half(x);
    x * cdf
}

/// Burn's derivative of [`gelu`], `Phi(x) + x phi(x)`, with `Phi` the normal
/// distribution function and `phi` its density.
fn gelu_derivative<'c, const D: usize>(x: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
    let cdf = half_erf_plus_half(x);
    let density = (-(x * x) * x.splat(0.5)).exp() * x.splat(INV_SQRT_2PI);
    cdf + x * density
}

/// `(1 + erf(x / sqrt 2)) / 2`, the normal distribution function.
fn half_erf_plus_half<'c, const D: usize>(x: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
    let one = x.splat(1.0);
    (one + erf(x * x.splat(std::f64::consts::FRAC_1_SQRT_2))) * x.splat(0.5)
}

/// `1 / sqrt(2 pi)`.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
