//! Operations of every tensor kind (`BaseOperationIr`): shapes, slices,
//! casts, creation, equality, masks.

use burn_backend::Slice;
use burn_ir::{BaseOperationIr as Op, TensorIr};
use tpu_hlo::Value;
use tpu_kiln::{Float, Int, IntDType, UInt};
use tpu_types::{DType, TensorSpec};

use super::{Class, Lowering, class, compare, dims, scalar, unsupported};
use crate::kernels::Combine;
use crate::{Error, dtype};

/// [`Lowering::map`] in the kind of `dtype` (Burn's): the body is written
/// once and compiled for `Float`, `Int` and `UInt`; booleans compute as `Int`
/// (0 or 1).
macro_rules! map_kind {
    ($cx:expr, $dtype:expr, $key:expr, $values:expr, $dims:expr, |$kx:pat_param, $t:ident| $body:expr) => {
        match class($dtype) {
            Class::Float => $cx.map::<Float, Float>($key, $values, $dims, |$kx, $t| $body),
            Class::Int | Class::Bool => $cx.map::<Int, Int>($key, $values, $dims, |$kx, $t| $body),
            Class::UInt => $cx.map::<UInt, UInt>($key, $values, $dims, |$kx, $t| $body),
        }
    };
}

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::Reshape(op) => cx.same(&op.input, &op.out),
        Op::Cast(op) => cx.same(&op.input, &op.out),
        Op::SwapDims(op) => {
            let input = cx.input(&op.input)?;
            let mut order: Vec<usize> = (0..op.input.shape.rank()).collect();
            order.swap(op.dim1, op.dim2);
            let swapped = cx.g.transpose(input, &order)?;
            cx.output(&op.out, swapped)
        }
        Op::Permute(op) => {
            let input = cx.input(&op.input)?;
            let permuted = cx.g.transpose(input, &op.axes)?;
            cx.output(&op.out, permuted)
        }
        Op::Flip(op) => {
            let input = cx.input(&op.input)?;
            let flipped = if op.axes.is_empty() { input } else { cx.g.reverse(input, &op.axes)? };
            cx.output(&op.out, flipped)
        }
        Op::Expand(op) => {
            let input = cx.input(&op.input)?;
            let expanded = cx.broadcast(input, &dims(&op.out))?;
            cx.output(&op.out, expanded)
        }
        Op::Slice(op) => {
            let mut value = cx.input(&op.tensor)?;
            let rank = op.tensor.shape.rank();
            let (mut start, mut limit, mut strides) = (Vec::new(), Vec::new(), Vec::new());
            let mut reversed = Vec::new();
            for dim in 0..rank {
                let size = op.tensor.shape[dim] as i64;
                let (lo, hi, step) = match op.ranges.get(dim) {
                    Some(range) => selected(range, size)?,
                    None => (0, size, 1),
                };
                if step > 0 {
                    start.push(lo);
                    limit.push(hi);
                    strides.push(step);
                } else {
                    // A negative step takes `hi - 1, hi - 1 - |step|, ...`:
                    // in the reversed dimension these are the elements
                    // `size - hi, size - hi + |step|, ...`, counting up.
                    reversed.push(dim);
                    start.push(size - hi);
                    limit.push(size - lo);
                    strides.push(-step);
                }
            }
            if !reversed.is_empty() {
                value = cx.g.reverse(value, &reversed)?;
            }
            let sliced = cx.g.slice(value, &start, &limit, &strides)?;
            cx.output(&op.out, sliced)
        }
        Op::SliceAssign(op) => {
            let rank = op.tensor.shape.rank();
            let (mut low, mut high, mut region) = (Vec::new(), Vec::new(), Vec::new());
            for dim in 0..rank {
                let size = op.tensor.shape[dim] as i64;
                let (lo, hi, step) = match op.ranges.get(dim) {
                    Some(range) => selected(range, size)?,
                    None => (0, size, 1),
                };
                if step != 1 {
                    return Err(Error::Unsupported("slice assignment with a step".to_owned()));
                }
                low.push(lo);
                high.push(size - hi);
                region.push(hi - lo);
            }
            let tensor = cx.input(&op.tensor)?;
            let value = cx.input(&op.value)?;
            let value = cx.broadcast(value, &region)?;
            // The value at its place in the tensor, and a mask of ones over
            // the region (`s32`, a constant padded with zeros), selecting it.
            let placed = cx.g.pad(value, &low, &high, 0.0)?;
            let ones = cx.g.constant(TensorSpec::new(DType::S32, region), 1.0)?;
            let inside = cx.g.pad(ones, &low, &high, 0.0)?;
            let result = map_kind!(
                cx,
                op.tensor.dtype,
                "slice_assign",
                &[inside, placed, tensor],
                &dims(&op.out),
                |_, t| t[0].ne_tile(t[0].splat(0.0)).select(t[1], t[2])
            )?;
            cx.output(&op.out, result)
        }
        Op::RepeatDim(op) => {
            let input = cx.input(&op.tensor)?;
            let repeated = match op.times {
                0 => {
                    let mut limit = dims(&op.tensor);
                    limit[op.dim] = 0;
                    let zeros = vec![0; limit.len()];
                    let ones = vec![1; limit.len()];
                    cx.g.slice(input, &zeros, &limit, &ones)?
                }
                1 => input,
                times => {
                    let copies: Vec<Value> = vec![input; times];
                    cx.g.concatenate(&copies, op.dim)?
                }
            };
            cx.output(&op.out, repeated)
        }
        Op::Cat(op) => {
            let values = op.tensors.iter().map(|t| cx.input(t)).collect::<Result<Vec<_>, _>>()?;
            let joined = cx.g.concatenate(&values, op.dim)?;
            cx.output(&op.out, joined)
        }
        Op::Equal(op) => {
            let dtype = op.lhs.dtype;
            compare!(cx, dtype, "equal", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0].eq_tile(t[1]))
        }
        Op::NotEqual(op) => {
            let dtype = op.lhs.dtype;
            compare!(cx, dtype, "not_equal", &[&op.lhs, &op.rhs], &op.out, |_, t| {
                t[0].ne_tile(t[1])
            })
        }
        Op::EqualElem(op) => {
            // The constant is part of the body, so it is part of the key.
            let value = scalar(op.rhs);
            let key = format!("equal_elem_{:x}", value.to_bits());
            let dtype = op.lhs.dtype;
            compare!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].eq_tile(t[0].splat(value)))
        }
        Op::NotEqualElem(op) => {
            let value = scalar(op.rhs);
            let key = format!("not_equal_elem_{:x}", value.to_bits());
            let dtype = op.lhs.dtype;
            compare!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0].ne_tile(t[0].splat(value)))
        }
        Op::MaskWhere(op) => {
            // `value` where the mask is true, else `tensor`.
            let mask = cx.input(&op.mask)?;
            let value = cx.input(&op.value)?;
            let tensor = cx.input(&op.tensor)?;
            let picked = map_kind!(
                cx,
                op.tensor.dtype,
                "mask_where",
                &[mask, value, tensor],
                &dims(&op.out),
                |_, t| t[0].ne_tile(t[0].splat(0.0)).select(t[1], t[2])
            )?;
            cx.output(&op.out, picked)
        }
        Op::MaskFill(op) => {
            // `value` where the mask is true, else `tensor`.
            let value = scalar(op.value);
            let key = format!("mask_fill_{:x}", value.to_bits());
            let mask = cx.input(&op.mask)?;
            let tensor = cx.input(&op.tensor)?;
            let filled =
                map_kind!(cx, op.tensor.dtype, &key, &[mask, tensor], &dims(&op.out), |_, t| t[0]
                    .ne_tile(t[0].splat(0.0))
                    .select(t[1].splat(value), t[1]))?;
            cx.output(&op.out, filled)
        }
        Op::All(op) => {
            let axes: Vec<usize> = (0..op.input.shape.rank()).collect();
            all_any(cx, &op.input, &op.out, &axes, Combine::Min)
        }
        Op::Any(op) => {
            let axes: Vec<usize> = (0..op.input.shape.rank()).collect();
            all_any(cx, &op.input, &op.out, &axes, Combine::Max)
        }
        Op::AllDim(op) => all_any(cx, &op.input, &op.out, &[op.axis], Combine::Min),
        Op::AnyDim(op) => all_any(cx, &op.input, &op.out, &[op.axis], Combine::Max),
        Op::Ones(op) => {
            let ones = cx.g.constant(dtype::spec(&op.out.shape, op.out.dtype)?, 1.0)?;
            cx.output(&op.out, ones)
        }
        Op::Zeros(op) | Op::Empty(op) => {
            let zeros = cx.g.constant(dtype::spec(&op.out.shape, op.out.dtype)?, 0.0)?;
            cx.output(&op.out, zeros)
        }
        _ => Err(unsupported(op)),
    }
}

/// The elements of a dimension of `size` that `range` selects, as Burn
/// selects them: `start..end` (clamped, a negative index counting from the
/// end) by `step`. The step is negative for a reversed range.
fn selected(range: &Slice, size: i64) -> Result<(i64, i64, i64), Error> {
    if range.step == 0 {
        return Err(Error::Lowering("a slice with a step of zero".to_owned()));
    }
    let start = range.start as i64;
    let start = if start < 0 { (size + start).max(0) } else { start.min(size) };
    let end = match range.end.map(|e| e as i64) {
        Some(end) if end < 0 => (size + end).max(0),
        Some(end) => end.min(size),
        None => size,
    };
    Ok((start, end.max(start), range.step as i64))
}

/// `out` = whether every (`Min`) or some (`Max`) element of `input` along
/// `axes` is not zero: the elements are tested first, as Burn's `all` and
/// `any` test numbers, not whether they are true.
fn all_any(
    cx: &mut Lowering,
    input: &TensorIr,
    out: &TensorIr,
    axes: &[usize],
    combine: Combine,
) -> Result<(), Error> {
    let flags = nonzero(cx, input)?;
    let combined = cx.reduce_value::<Int>(flags, axes, combine)?;
    cx.output(out, combined)
}

/// `input` as 0 and 1 in `s32`: 1 where it is not zero.
fn nonzero(cx: &mut Lowering, input: &TensorIr) -> Result<Value, Error> {
    let values = [cx.input(input)?];
    let dims = dims(input);
    match class(input.dtype) {
        Class::Float => cx.map::<Float, Int>("nonzero", &values, &dims, |_, t| {
            t[0].ne_tile(t[0].splat(0.0)).cast(IntDType::S32)
        }),
        Class::Int | Class::Bool => cx.map::<Int, Int>("nonzero", &values, &dims, |_, t| {
            t[0].ne_tile(t[0].splat(0.0)).cast(IntDType::S32)
        }),
        Class::UInt => cx.map::<UInt, Int>("nonzero", &values, &dims, |_, t| {
            t[0].ne_tile(t[0].splat(0.0)).cast(IntDType::S32)
        }),
    }
}
