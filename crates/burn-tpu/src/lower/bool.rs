//! Operations of boolean tensors only (`BoolOperationIr`).

use burn_ir::BoolOperationIr as Op;

use super::{Lowering, unsupported};
use crate::Error;

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::IntoFloat(op) | Op::IntoInt(op) => cx.same(&op.input, &op.out),
        _ => Err(unsupported(op)),
    }
}
