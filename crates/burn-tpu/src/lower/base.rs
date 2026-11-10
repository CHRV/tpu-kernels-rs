//! Operations of every tensor kind (`BaseOperationIr`): shapes, slices,
//! casts, creation, equality.

use burn_ir::BaseOperationIr as Op;

use super::{Lowering, compare, dims, unsupported};
use crate::{Error, dtype};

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
        Op::Zeros(op) | Op::Empty(op) => {
            let zeros = cx.g.constant(dtype::spec(&op.out.shape, op.out.dtype)?, 0.0)?;
            cx.output(&op.out, zeros)
        }
        Op::Ones(op) => {
            let ones = cx.g.constant(dtype::spec(&op.out.shape, op.out.dtype)?, 1.0)?;
            cx.output(&op.out, ones)
        }
        Op::Equal(op) => {
            let dtype = op.lhs.dtype;
            compare!(cx, dtype, "equal", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0].eq_tile(t[1]))
        }
        _ => {
            let _ = dims;
            Err(unsupported(op))
        }
    }
}
