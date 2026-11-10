//! `math` dialect: transcendental, rounding and other float functions.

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
unary_float_op!(
    /// `math.sin`: sine.
    SinOp, "math.sin"
);
unary_float_op!(
    /// `math.cos`: cosine.
    CosOp, "math.cos"
);
unary_float_op!(
    /// `math.tan`: tangent.
    TanOp, "math.tan"
);
unary_float_op!(
    /// `math.floor`: the largest integer not above `x`.
    FloorOp, "math.floor"
);
unary_float_op!(
    /// `math.ceil`: the smallest integer not below `x`.
    CeilOp, "math.ceil"
);
unary_float_op!(
    /// `math.roundeven`: the nearest integer, halves to even (`jnp.round`).
    RoundEvenOp, "math.roundeven"
);
unary_float_op!(
    /// `math.erf`: the error function.
    ErfOp, "math.erf"
);
unary_float_op!(
    /// `math.log1p`: `ln(1 + x)`, exact near 0.
    Log1pOp, "math.log1p"
);

/// Defines a binary float op carrying `fastmath = #arith.fastmath<none>`,
/// whose result has the type of its operands.
macro_rules! binary_float_op {
    ($(#[$doc:meta])* $op:ident, $name:literal) => {
        $(#[$doc])*
        #[pliron_op(
            name = $name,
            format,
            interfaces = [NOpdsInterface<2>, OneResultInterface],
            verifier = "succ"
        )]
        pub struct $op;

        impl $op {
            /// Applies the function to `lhs` and `rhs`, elementwise for vectors.
            pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
                let ty = lhs.get_type(ctx);
                let op = Operation::new(
                    ctx,
                    Self::get_concrete_op_info(),
                    vec![ty],
                    vec![lhs, rhs],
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

binary_float_op!(
    /// `math.powf`: `lhs` to the power `rhs`.
    PowFOp, "math.powf"
);
binary_float_op!(
    /// `math.atan2`: the angle of the point `(rhs, lhs)`, `atan(lhs / rhs)`
    /// in the right quadrant.
    Atan2Op, "math.atan2"
);
