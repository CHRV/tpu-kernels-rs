//! Activation functions (`ActivationOperationIr`).

use burn_ir::ActivationOperationIr as Op;
use tpu_kiln::Float;

use super::{Lowering, dims, unsupported};
use crate::Error;
use crate::kernels::Combine;

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::Relu(op) => cx.elementwise::<Float, Float>("relu", &[&op.input], &op.out, |_, t| {
            t[0].max(t[0].splat(0.0))
        }),
        Op::Softmax(op) => {
            // Several kernels for one operation: values of the program
            // between them, the per-row values broadcast back to `dims`.
            let dims = dims(&op.input);
            let x = cx.input(&op.input)?;
            let max = cx.reduce_value::<Float>(x, &[op.axis], Combine::Max)?;
            let shifted =
                cx.map::<Float, Float>("exp_minus", &[x, max], &dims, |_, t| (t[0] - t[1]).exp())?;
            let sum = cx.reduce_value::<Float>(shifted, &[op.axis], Combine::Sum)?;
            let y = cx.map::<Float, Float>("div", &[shifted, sum], &dims, |_, t| t[0] / t[1])?;
            cx.output(&op.out, y)
        }
        _ => Err(unsupported(op)),
    }
}
