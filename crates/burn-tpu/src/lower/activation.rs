//! Activation functions (`ActivationOperationIr`).

use burn_ir::ActivationOperationIr as Op;

use super::{Lowering, unsupported};
use crate::Error;
use tpu_kiln::Float;

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::Relu(op) => cx.elementwise::<Float, Float>("relu", &[&op.input], &op.out, |_, t| {
            t[0].max(t[0].splat(0.0))
        }),
        _ => Err(unsupported(op)),
    }
}
