//! Operations of float tensors only (`FloatOperationIr`): mathematical
//! functions, matrix products.

use burn_backend::DType;
use burn_ir::FloatOperationIr as Op;

use super::{Lowering, unsupported};
use crate::Error;
use tpu_kiln::Float;

pub(crate) fn lower(cx: &mut Lowering, _dtype: DType, op: &Op) -> Result<(), Error> {
    match op {
        Op::Exp(op) => {
            cx.elementwise::<Float, Float>("exp", &[&op.input], &op.out, |_, t| t[0].exp())
        }
        Op::Matmul(op) => cx.matmul(&op.lhs, &op.rhs, &op.out),
        _ => Err(unsupported(op)),
    }
}
