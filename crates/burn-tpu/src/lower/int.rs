//! Operations of integer tensors only (`IntOperationIr`): bitwise
//! operations, conversion to floats, integer matrix products.

use burn_ir::IntOperationIr as Op;

use super::{Lowering, unsupported};
use crate::Error;

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::IntoFloat(op) => cx.same(&op.input, &op.out),
        _ => Err(unsupported(op)),
    }
}
