//! Operations of boolean tensors only (`BoolOperationIr`). The kernels see
//! booleans as `s32` 0 or 1, so the logic is bitwise on those, and the
//! result is stored back as booleans.

use burn_ir::BoolOperationIr as Op;
use tpu_kiln::Int;

use super::Lowering;
use crate::Error;

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::IntoFloat(op) | Op::IntoInt(op) => cx.same(&op.input, &op.out),
        Op::Not(op) => {
            cx.elementwise::<Int, Int>("bool_not", &[&op.input], &op.out, |_, t| t[0] ^ 1)
        }
        Op::And(op) => {
            cx.elementwise::<Int, Int>("bool_and", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] & t[1])
        }
        Op::Or(op) => {
            cx.elementwise::<Int, Int>("bool_or", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] | t[1])
        }
        Op::Xor(op) => {
            cx.elementwise::<Int, Int>("bool_xor", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] ^ t[1])
        }
    }
}
