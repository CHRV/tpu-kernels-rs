//! Arithmetic, comparisons and reductions of float and integer tensors
//! (`NumericOperationIr`).

use burn_backend::DType;
use burn_ir::{NumericOperationIr as Op, PadModeIr, TensorIr};
use tpu_hlo::Value;
use tpu_kiln::{Arith, Float, Int, Signed, Tile, UInt};

use super::{
    Class, Lowering, all_axes, arith, class, compare, dims, key, random, scalar, unsupported,
};
use crate::Error;
use crate::kernels::{Combine, Reducible};

pub(crate) fn lower(cx: &mut Lowering, dtype: DType, op: &Op) -> Result<(), Error> {
    match op {
        Op::Add(op) => arith!(cx, dtype, "add", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] + t[1]),
        Op::AddScalar(op) if class(dtype) == Class::Float => {
            cx.scalar_elementwise("add_scalar", &op.lhs, scalar(op.rhs), &op.out, |x, s| x + s)
        }
        Op::AddScalar(op) => {
            let value = scalar(op.rhs);
            let key = key("add_scalar", &[value]);
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] + t[0].splat(value))
        }
        Op::Sub(op) => arith!(cx, dtype, "sub", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] - t[1]),
        Op::SubScalar(op) if class(dtype) == Class::Float => {
            cx.scalar_elementwise("sub_scalar", &op.lhs, scalar(op.rhs), &op.out, |x, s| x - s)
        }
        Op::SubScalar(op) => {
            let value = scalar(op.rhs);
            let key = key("sub_scalar", &[value]);
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] - t[0].splat(value))
        }
        Op::Mul(op) => arith!(cx, dtype, "mul", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] * t[1]),
        Op::MulScalar(op) if class(dtype) == Class::Float => {
            cx.scalar_elementwise("mul_scalar", &op.lhs, scalar(op.rhs), &op.out, |x, s| x * s)
        }
        Op::MulScalar(op) => {
            let value = scalar(op.rhs);
            let key = key("mul_scalar", &[value]);
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] * t[0].splat(value))
        }
        // Integer division truncates toward zero, as Burn's (Rust's) does.
        Op::Div(op) => arith!(cx, dtype, "div", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] / t[1]),
        Op::DivScalar(op) if class(dtype) == Class::Float => {
            cx.scalar_elementwise("div_scalar", &op.lhs, scalar(op.rhs), &op.out, |x, s| x / s)
        }
        Op::DivScalar(op) => {
            let value = scalar(op.rhs);
            let key = key("div_scalar", &[value]);
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] / t[0].splat(value))
        }
        Op::Rem(op) => arith!(cx, dtype, "rem", &[&op.lhs, &op.rhs], &op.out, |_, t| {
            Numeric::remainder(t[0], t[1])
        }),
        Op::RemScalar(op) => {
            let value = scalar(op.rhs);
            let key = key("rem_scalar", &[value]);
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| {
                Numeric::remainder(t[0], t[0].splat(value))
            })
        }
        Op::Abs(op) => arith!(cx, dtype, "abs", &[&op.input], &op.out, |_, t| Numeric::abs(t[0])),
        Op::Neg(op) => arith!(cx, dtype, "neg", &[&op.input], &op.out, |_, t| Numeric::neg(t[0])),
        Op::Sign(op) => {
            arith!(cx, dtype, "sign", &[&op.input], &op.out, |_, t| Numeric::sign(t[0]))
        }
        Op::Lower(op) => {
            compare!(cx, dtype, "lower", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0].lt(t[1]))
        }
        Op::Greater(op) => {
            compare!(cx, dtype, "greater", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0].gt(t[1]))
        }
        Op::GreaterElem(op) => {
            let value = scalar(op.rhs);
            let key = key("greater_elem", &[value]);
            compare!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].gt(t[0].splat(value)))
        }
        Op::GreaterEqual(op) => {
            compare!(cx, dtype, "greater_equal", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                t[0].ge(t[1])
            })
        }
        Op::GreaterEqualElem(op) => {
            let value = scalar(op.rhs);
            let key = key("greater_equal_elem", &[value]);
            compare!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].ge(t[0].splat(value)))
        }
        Op::LowerElem(op) => {
            let value = scalar(op.rhs);
            let key = key("lower_elem", &[value]);
            compare!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].lt(t[0].splat(value)))
        }
        Op::LowerEqual(op) => {
            compare!(cx, dtype, "lower_equal", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                t[0].le(t[1])
            })
        }
        Op::LowerEqualElem(op) => {
            let value = scalar(op.rhs);
            let key = key("lower_equal_elem", &[value]);
            compare!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].le(t[0].splat(value)))
        }
        Op::ClampMin(op) => {
            let value = scalar(op.rhs);
            let key = key("clamp_min", &[value]);
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].max(t[0].splat(value)))
        }
        Op::ClampMax(op) => {
            let value = scalar(op.rhs);
            let key = key("clamp_max", &[value]);
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].min(t[0].splat(value)))
        }
        Op::Clamp(op) => {
            let (low, high) = (scalar(op.min), scalar(op.max));
            let key = key("clamp", &[low, high]);
            arith!(cx, dtype, &key, &[&op.tensor], &op.out, |_, t| {
                t[0].max(t[0].splat(low)).min(t[0].splat(high))
            })
        }
        Op::Full(op) => {
            let spec = crate::dtype::spec(&op.out.shape, op.out.dtype)?;
            let value = cx.g.constant(spec, scalar(op.value))?;
            cx.output(&op.out, value)
        }
        Op::Sum(op) => reduce(cx, dtype, &op.input, &op.out, &all_axes(&op.input), Combine::Sum),
        Op::SumDim(op) => reduce(cx, dtype, &op.input, &op.out, &[op.axis], Combine::Sum),
        Op::SumDims(op) => reduce(cx, dtype, &op.input, &op.out, &op.axes, Combine::Sum),
        Op::Mean(op) => mean(cx, dtype, &op.input, &op.out, &all_axes(&op.input)),
        Op::MeanDim(op) => mean(cx, dtype, &op.input, &op.out, &[op.axis]),
        Op::Max(op) => reduce(cx, dtype, &op.input, &op.out, &all_axes(&op.input), Combine::Max),
        Op::Min(op) => reduce(cx, dtype, &op.input, &op.out, &all_axes(&op.input), Combine::Min),
        Op::MaxDim(op) => reduce(cx, dtype, &op.input, &op.out, &[op.axis], Combine::Max),
        Op::MinDim(op) => reduce(cx, dtype, &op.input, &op.out, &[op.axis], Combine::Min),
        Op::MaxAbs(op) => max_abs(cx, dtype, &op.input, &op.out, &all_axes(&op.input)),
        Op::MaxAbsDim(op) => max_abs(cx, dtype, &op.input, &op.out, &[op.axis]),
        Op::ArgMax(op) => {
            let (_, index) = extremes(cx, dtype, &op.input, op.axis, Combine::Max)?;
            cx.output(&op.out, index)
        }
        Op::ArgMin(op) => {
            let (_, index) = extremes(cx, dtype, &op.input, op.axis, Combine::Min)?;
            cx.output(&op.out, index)
        }
        Op::MaxDimWithIndices(op) => {
            let (best, index) = extremes(cx, dtype, &op.tensor, op.dim, Combine::Max)?;
            cx.output(&op.out, best)?;
            cx.output(&op.out_indices, index)
        }
        Op::MinDimWithIndices(op) => {
            let (best, index) = extremes(cx, dtype, &op.tensor, op.dim, Combine::Min)?;
            cx.output(&op.out, best)?;
            cx.output(&op.out_indices, index)
        }
        Op::Pad(op) => match op.mode {
            PadModeIr::Constant(fill) => {
                let input = cx.input(&op.input)?;
                let low: Vec<i64> = op.padding.iter().map(|&(before, _)| before as i64).collect();
                let high: Vec<i64> = op.padding.iter().map(|&(_, after)| after as i64).collect();
                let padded = cx.g.pad(input, &low, &high, scalar(fill))?;
                cx.output(&op.out, padded)
            }
            mode => Err(Error::Unsupported(format!("pad with {mode:?}"))),
        },
        Op::PowiScalar(op) => {
            // Burn sends integer exponents of floats here (`float_powf_scalar`
            // with a whole exponent): products for small ones, as `powf`.
            let p = scalar(op.rhs);
            let key = key("powi_scalar", &[p]);
            match class(dtype) {
                Class::Float => {
                    cx.elementwise::<Float, Float>(&key, &[&op.lhs], &op.out, |_, t| {
                        super::float::powf_scalar(t[0], p)
                    })
                }
                Class::Int | Class::UInt if (0.0..=8.0).contains(&p) => {
                    arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| {
                        let mut product = t[0].splat(1.0);
                        for _ in 0..p as u32 {
                            product *= t[0];
                        }
                        product
                    })
                }
                _ => Err(Error::Unsupported(format!("integer power {p} of {dtype:?} tensors"))),
            }
        }
        Op::IntRandom(op) => random::int(cx, op),
        _ => Err(unsupported(op)),
    }
}

/// `function::<K>(args)` with `K` the kind of `dtype`, for the operations of
/// floats and signed integers; other dtypes are refused, `what` naming the
/// operation.
macro_rules! signed {
    ($dtype:expr, $what:expr, $($function:ident)::+($($arg:expr),* $(,)?)) => {
        match class($dtype) {
            Class::Float => $($function)::+::<Float>($($arg),*),
            Class::Int => $($function)::+::<Int>($($arg),*),
            Class::UInt | Class::Bool => {
                Err(Error::Unsupported(format!("{} of {:?} tensors", $what, $dtype)))
            }
        }
    };
}

/// [`Lowering::reduce`] in the kind of `dtype`: floats and signed integers.
fn reduce(
    cx: &mut Lowering,
    dtype: DType,
    input: &TensorIr,
    out: &TensorIr,
    axes: &[usize],
    combine: Combine,
) -> Result<(), Error> {
    signed!(dtype, format!("{combine:?}"), Lowering::reduce(cx, input, out, axes, combine))
}

/// The mean of `input` over `axes`, kept with size 1: its sum divided by the
/// number of elements, as Burn does (an integer mean truncates).
fn mean(
    cx: &mut Lowering,
    dtype: DType,
    input: &TensorIr,
    out: &TensorIr,
    axes: &[usize],
) -> Result<(), Error> {
    signed!(dtype, "Mean", mean_of(cx, input, out, axes))
}

fn mean_of<K: Reducible + Arith>(
    cx: &mut Lowering,
    input: &TensorIr,
    out: &TensorIr,
    axes: &[usize],
) -> Result<(), Error> {
    let x = cx.input(input)?;
    let mean = mean_value::<K>(cx, x, axes)?;
    cx.output(out, mean)
}

/// The mean of `x` over `axes`, kept with size 1, computed as `K`: a sum
/// stored in `x`'s dtype, divided by the number of elements.
pub(crate) fn mean_value<K: Reducible + Arith>(
    cx: &mut Lowering,
    x: Value,
    axes: &[usize],
) -> Result<Value, Error> {
    let dims = cx.g.spec(x)?.dims.clone();
    let count: f64 = axes.iter().map(|&axis| dims[axis] as f64).product();
    let sum = cx.reduce_value::<K>(x, axes, Combine::Sum)?;
    let shape = cx.g.spec(sum)?.dims.clone();
    let key = key("mean_of", &[count]);
    cx.map::<K, K>(&key, &[sum], &shape, |_, t| t[0] / t[0].splat(count))
}

/// The largest absolute value of `input` over `axes`, kept with size 1.
fn max_abs(
    cx: &mut Lowering,
    dtype: DType,
    input: &TensorIr,
    out: &TensorIr,
    axes: &[usize],
) -> Result<(), Error> {
    signed!(dtype, "MaxAbs", max_abs_of(cx, input, out, axes))
}

fn max_abs_of<K: Reducible + Numeric>(
    cx: &mut Lowering,
    input: &TensorIr,
    out: &TensorIr,
    axes: &[usize],
) -> Result<(), Error> {
    let shape = dims(input);
    let x = cx.input(input)?;
    let magnitudes = cx.map::<K, K>("abs", &[x], &shape, |_, t| Numeric::abs(t[0]))?;
    let largest = cx.reduce_value::<K>(magnitudes, axes, Combine::Max)?;
    cx.output(out, largest)
}

/// The extreme of `input` along `axis` by `combine` (`Max` or `Min`), kept
/// with size 1, and the index of the first element holding it, in the kind of
/// `dtype`. Floats are computed in `f32`: indices are exact up to 2^24.
fn extremes(
    cx: &mut Lowering,
    dtype: DType,
    input: &TensorIr,
    axis: usize,
    combine: Combine,
) -> Result<(Value, Value), Error> {
    signed!(dtype, format!("{combine:?} with indices"), extremes_of(cx, input, axis, combine))
}

/// [`extremes`] in the kind `K`.
///
/// Burn (`burn-flex`) takes the first NaN along the axis if there is one,
/// otherwise the first element equal to the extreme. Kiln's `max` and `min`
/// propagate NaN, so the extreme is NaN when the row has one. The candidates
/// are then the NaNs, or else the elements equal to the extreme, and the
/// smallest index among them is Burn's answer in both cases. Ties thus give
/// the first index.
fn extremes_of<K: Reducible + Arith>(
    cx: &mut Lowering,
    input: &TensorIr,
    axis: usize,
    combine: Combine,
) -> Result<(Value, Value), Error> {
    let shape = dims(input);
    let x = cx.input(input)?;
    let best = cx.reduce_value::<K>(x, &[axis], combine)?;
    let spec = tpu_types::TensorSpec::new(tpu_types::DType::S32, shape.clone());
    let index = cx.g.iota(spec, axis)?;
    let candidates = cx.map::<K, K>("index_of_extreme", &[x, best, index], &shape, |_, t| {
        let hit = t[0].eq_tile(t[1]) | t[0].ne_tile(t[0]);
        hit.select(t[2], t[2].splat(f64::from(i32::MAX)))
    })?;
    let first = cx.reduce_value::<K>(candidates, &[axis], Combine::Min)?;
    Ok((best, first))
}

/// Burn's numeric operations that compute differently by kind: `abs`, `-x`,
/// the sign, and the remainder with the sign of the divisor (Burn's, as
/// Python's `%`). Kiln's own `%` keeps the sign of the dividend.
trait Numeric: Arith {
    fn abs<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
    fn neg<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
    /// 1, -1 or 0; NaN gives 0, as in `burn-flex`.
    fn sign<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
    /// `a` remainder `b`, zero or with the sign of `b`.
    fn remainder<'c>(a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
}

/// The sign of a signed tile (see [`Numeric::sign`]).
fn sign_of<'c, K: Signed + Arith>(x: Tile<'c, 2, K>) -> Tile<'c, 2, K> {
    let zero = x.splat(0.0);
    x.gt(zero).select(x.splat(1.0), x.lt(zero).select(x.splat(-1.0), zero))
}

impl Numeric for Float {
    fn abs<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        x.abs()
    }

    fn neg<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        -x
    }

    fn sign<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        sign_of(x)
    }

    /// `a - b floor(a / b)`, Python's `%` as burn-flex gives it. The quotient
    /// can round to a whole number where the exact one is just below it (or
    /// the reverse), which leaves the remainder just outside `[0, b)`: one
    /// step moves it back in, below.
    fn remainder<'c>(a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        let r = a - b * (a / b).floor();
        let zero = r.splat(0.0);
        let wrong_sign = (r.lt(zero) & b.gt(zero)) | (r.gt(zero) & b.lt(zero));
        let r = wrong_sign.select(r + b, r);
        r.abs().ge(b.abs()).select(r - b, r)
    }
}

impl Numeric for Int {
    fn abs<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        // Kiln has no `abs` on `s32`. Negating a negative value wraps at
        // `i32::MIN`, as Burn's does.
        let zero = x.splat(0.0);
        x.lt(zero).select(zero - x, x)
    }

    fn neg<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        -x
    }

    fn sign<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        sign_of(x)
    }

    fn remainder<'c>(a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        // Kiln's `%` has the sign of `a`; a nonzero remainder of the other
        // sign than `b` moves by `b`.
        let r = a % b;
        let zero = r.splat(0.0);
        let wrong_sign = (r.lt(zero) & b.gt(zero)) | (r.gt(zero) & b.lt(zero));
        wrong_sign.select(r + b, r)
    }
}

impl Numeric for UInt {
    fn abs<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        x
    }

    fn neg<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        // Wrapping, as Burn's `-1 * x` is.
        x.splat(0.0) - x
    }

    fn sign<'c>(x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        let zero = x.splat(0.0);
        x.gt(zero).select(x.splat(1.0), zero)
    }

    fn remainder<'c>(a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        a % b
    }
}
