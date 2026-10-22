//! `math` dialect: transcendental and other unary float functions.

use pliron::builtin::op_interfaces::{NOpdsInterface, OneResultInterface};
use pliron::context::Context;
use pliron::derive::pliron_op;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::Typed;
use pliron::value::Value;

use crate::attr_names;
use crate::attributes::{FastMath, FastMathAttr};
use crate::dialects::set_attr;

/// Defines a unary float op carrying `fastmath = #arith.fastmath<none>`,
/// whose result has the type of its operand.
macro_rules! unary_float_op {
    ($(#[$doc:meta])* $op:ident, $name:literal) => {
        $(#[$doc])*
        #[pliron_op(
            name = $name,
            format,
            interfaces = [NOpdsInterface<1>, OneResultInterface],
            verifier = "succ"
        )]
        pub struct $op;

        impl $op {
            /// Applies the function to `operand`, elementwise for vectors.
            pub fn new(ctx: &mut Context, operand: Value) -> Self {
                let ty = operand.get_type(ctx);
                let op = Operation::new(
                    ctx,
                    Self::get_concrete_op_info(),
                    vec![ty],
                    vec![operand],
                    vec![],
                    0,
                );
                set_attr(op, ctx, &attr_names::FASTMATH, FastMathAttr(FastMath::None));
                Self { op }
            }

            /// The result.
            pub fn result(&self, ctx: &Context) -> Value {
                self.op.deref(ctx).get_result(0)
            }
        }
    };
}

unary_float_op!(
    /// `math.exp`: `e^x`.
    ExpOp, "math.exp"
);
unary_float_op!(
    /// `math.exp2`: `2^x`.
    Exp2Op, "math.exp2"
);
unary_float_op!(
    /// `math.log`: natural logarithm.
    LogOp, "math.log"
);
unary_float_op!(
    /// `math.sqrt`: square root.
    SqrtOp, "math.sqrt"
);
unary_float_op!(
    /// `math.rsqrt`: `1 / sqrt(x)`.
    RsqrtOp, "math.rsqrt"
);
unary_float_op!(
    /// `math.tanh`: hyperbolic tangent.
    TanhOp, "math.tanh"
);
unary_float_op!(
    /// `math.absf`: absolute value.
    AbsFOp, "math.absf"
);
