//! Arithmetic, comparisons and reductions of float and integer tensors
//! (`NumericOperationIr`).

use burn_backend::DType;
use burn_ir::NumericOperationIr as Op;

use super::{Class, Lowering, arith, class, compare, scalar, unsupported};
use crate::Error;
use crate::kernels::Combine;

pub(crate) fn lower(cx: &mut Lowering, dtype: DType, op: &Op) -> Result<(), Error> {
    match op {
        Op::Add(op) => arith!(cx, dtype, "add", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] + t[1]),
        Op::AddScalar(op) => {
            let value = scalar(op.rhs);
            let key = format!("add_scalar_{:x}", value.to_bits());
            arith!(cx, dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] + t[0].splat(value))
        }
        Op::Lower(op) => {
            compare!(cx, dtype, "lower", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0].lt(t[1]))
        }
        Op::Sum(op) => {
            let axes: Vec<usize> = (0..op.input.shape.rank()).collect();
            reduce(cx, dtype, &op.input, &op.out, &axes, Combine::Sum)
        }
        Op::SumDim(op) => reduce(cx, dtype, &op.input, &op.out, &[op.axis], Combine::Sum),
        Op::MaxDim(op) => reduce(cx, dtype, &op.input, &op.out, &[op.axis], Combine::Max),
        Op::MinDim(op) => reduce(cx, dtype, &op.input, &op.out, &[op.axis], Combine::Min),
        _ => Err(unsupported(op)),
    }
}

/// [`Lowering::reduce`] in the kind of `dtype`: floats and signed integers.
fn reduce(
    cx: &mut Lowering,
    dtype: DType,
    input: &burn_ir::TensorIr,
    out: &burn_ir::TensorIr,
    axes: &[usize],
    combine: Combine,
) -> Result<(), Error> {
    match class(dtype) {
        Class::Float => cx.reduce::<tpu_kiln::Float>(input, out, axes, combine),
        Class::Int => cx.reduce::<tpu_kiln::Int>(input, out, axes, combine),
        Class::UInt | Class::Bool => {
            Err(Error::Unsupported(format!("{combine:?} of {dtype:?} tensors")))
        }
    }
}
