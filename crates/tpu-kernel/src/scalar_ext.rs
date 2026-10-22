//! Scalars other than `i32`: `f32` arithmetic and math functions, `u32`
//! arithmetic, and the bit operations of `i32` scalars.

use mosaic_ir::dialects::arith::{
    AddFOp, AddIOp, AndIOp, CmpFOp, CmpIOp, ConstantOp, DivFOp, DivUIOp, FPToSIOp, MaxUIOp,
    MaximumFOp, MinUIOp, MinimumFOp, MulFOp, MulIOp, OrIOp, RemUIOp, SelectOp, ShLIOp, ShRSIOp,
    ShRUIOp, SubFOp, SubIOp, UIToFPOp, XOrIOp,
};
use mosaic_ir::dialects::math::{AbsFOp, ExpOp, LogOp, RsqrtOp, SqrtOp};
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::scalar_type;
use tpu_types::DType;

use crate::builder::KernelBuilder;
use crate::tile_ops::Comparison;
use crate::values::{FloatScalar, Pred, Scalar, ScalarArg, UScalar};

/// Defines a binary scalar method over `$ty` values.
macro_rules! binary {
    ($(#[$doc:meta])* $method:ident, $ty:ident, $op:ident) => {
        $(#[$doc])*
        pub fn $method(&mut self, lhs: $ty, rhs: $ty) -> $ty {
            let op = $op::new(self.ctx, lhs.value, rhs.value);
            $ty { value: self.push(op).result(self.ctx) }
        }
    };
}

/// Defines a unary `f32` scalar method.
macro_rules! unary {
    ($(#[$doc:meta])* $method:ident, $op:ident) => {
        $(#[$doc])*
        pub fn $method(&mut self, value: FloatScalar) -> FloatScalar {
            let op = $op::new(self.ctx, value.value);
            FloatScalar { value: self.push(op).result(self.ctx) }
        }
    };
}

impl KernelBuilder<'_> {
    // `f32` scalars.

    /// An `f32` constant.
    pub fn float_constant(&mut self, value: f32) -> FloatScalar {
        let ty = scalar_type(self.ctx, DType::F32);
        let op = ConstantOp::float(self.ctx, f64::from(value), ty);
        FloatScalar { value: self.push(op).result(self.ctx) }
    }

    binary!(
        /// `lhs + rhs`.
        fadd, FloatScalar, AddFOp
    );
    binary!(
        /// `lhs - rhs`.
        fsub, FloatScalar, SubFOp
    );
    binary!(
        /// `lhs * rhs`.
        fmul, FloatScalar, MulFOp
    );
    binary!(
        /// `lhs / rhs`.
        fdiv, FloatScalar, DivFOp
    );
    binary!(
        /// Maximum (NaN-propagating).
        fmax, FloatScalar, MaximumFOp
    );
    binary!(
        /// Minimum (NaN-propagating).
        fmin, FloatScalar, MinimumFOp
    );
    unary!(
        /// `e^x`.
        fexp, ExpOp
    );
    unary!(
        /// Natural logarithm.
        flog, LogOp
    );
    unary!(
        /// Square root.
        fsqrt, SqrtOp
    );
    unary!(
        /// `1 / sqrt(x)`.
        frsqrt, RsqrtOp
    );
    unary!(
        /// Absolute value.
        fabs, AbsFOp
    );

    /// `-value`, as `0 - value` like JAX.
    pub fn fneg(&mut self, value: FloatScalar) -> FloatScalar {
        let zero = self.float_constant(0.0);
        self.fsub(zero, value)
    }

    /// Compares two `f32` scalars; false when an operand is NaN, except for
    /// [`Comparison::Ne`].
    pub fn fcompare(&mut self, lhs: FloatScalar, comparison: Comparison, rhs: FloatScalar) -> Pred {
        let op = CmpFOp::new(self.ctx, comparison.float(), lhs.value, rhs.value);
        Pred { value: self.push(op).result(self.ctx) }
    }

    /// `condition ? on_true : on_false`.
    pub fn fselect(
        &mut self,
        condition: Pred,
        on_true: FloatScalar,
        on_false: FloatScalar,
    ) -> FloatScalar {
        let op = SelectOp::new(self.ctx, condition.value, on_true.value, on_false.value);
        FloatScalar { value: self.push(op).result(self.ctx) }
    }

    /// `value` truncated toward zero, as an `i32`.
    pub fn to_int(&mut self, value: FloatScalar) -> Scalar {
        let ty = scalar_type(self.ctx, DType::S32);
        let op = FPToSIOp::new(self.ctx, value.value, ty);
        Scalar { value: self.push(op).result(self.ctx) }
    }

    // `u32` scalars.

    /// A `u32` constant.
    pub fn unsigned_constant(&mut self, value: u32) -> UScalar {
        // The same 32 bits as an `i32`.
        let scalar = self.constant(value as i32);
        UScalar { value: scalar.value }
    }

    /// `value` read as unsigned (no instruction).
    pub fn to_unsigned(&mut self, value: impl Into<ScalarArg>) -> UScalar {
        UScalar { value: self.scalar(value).value }
    }

    /// `value` read as signed (no instruction).
    pub fn to_signed(&mut self, value: UScalar) -> Scalar {
        Scalar { value: value.value }
    }

    /// `value` as an `f32` (`uitofp`).
    pub fn unsigned_to_float(&mut self, value: UScalar) -> FloatScalar {
        let ty = scalar_type(self.ctx, DType::F32);
        let op = UIToFPOp::new(self.ctx, value.value, ty);
        FloatScalar { value: self.push(op).result(self.ctx) }
    }

    binary!(
        /// `lhs + rhs`, wrapping.
        uadd, UScalar, AddIOp
    );
    binary!(
        /// `lhs - rhs`, wrapping.
        usub, UScalar, SubIOp
    );
    binary!(
        /// `lhs * rhs`, wrapping.
        umul, UScalar, MulIOp
    );
    binary!(
        /// `lhs / rhs`, unsigned.
        udiv, UScalar, DivUIOp
    );
    binary!(
        /// `lhs % rhs`, unsigned.
        urem, UScalar, RemUIOp
    );
    binary!(
        /// `lhs << rhs`.
        ushl, UScalar, ShLIOp
    );
    binary!(
        /// `lhs >> rhs`, logical.
        ushr, UScalar, ShRUIOp
    );
    binary!(
        /// Bitwise and.
        uand, UScalar, AndIOp
    );
    binary!(
        /// Bitwise or.
        uor, UScalar, OrIOp
    );
    binary!(
        /// Bitwise exclusive or.
        uxor, UScalar, XOrIOp
    );
    binary!(
        /// Unsigned maximum.
        umax, UScalar, MaxUIOp
    );
    binary!(
        /// Unsigned minimum.
        umin, UScalar, MinUIOp
    );

    /// Compares two `u32` scalars as unsigned numbers.
    pub fn ucompare(&mut self, lhs: UScalar, comparison: Comparison, rhs: UScalar) -> Pred {
        let op = CmpIOp::new(self.ctx, comparison.integer(false), lhs.value, rhs.value);
        Pred { value: self.push(op).result(self.ctx) }
    }

    /// `condition ? on_true : on_false`.
    pub fn uselect(&mut self, condition: Pred, on_true: UScalar, on_false: UScalar) -> UScalar {
        let op = SelectOp::new(self.ctx, condition.value, on_true.value, on_false.value);
        UScalar { value: self.push(op).result(self.ctx) }
    }

    // Bit operations of `i32` scalars.

    fn bit_op<T: mosaic_ir::pliron::op::Op>(
        &mut self,
        lhs: impl Into<ScalarArg>,
        rhs: impl Into<ScalarArg>,
        make: fn(&mut mosaic_ir::pliron::context::Context, Value, Value) -> T,
    ) -> Scalar {
        let (lhs, rhs) = (self.scalar(lhs), self.scalar(rhs));
        let op = make(self.ctx, lhs.value, rhs.value);
        let op = self.push(op);
        Scalar { value: op.get_operation().deref(self.ctx).get_result(0) }
    }

    /// Bitwise and.
    pub fn iand(&mut self, lhs: impl Into<ScalarArg>, rhs: impl Into<ScalarArg>) -> Scalar {
        self.bit_op(lhs, rhs, AndIOp::new)
    }

    /// Bitwise or.
    pub fn ior(&mut self, lhs: impl Into<ScalarArg>, rhs: impl Into<ScalarArg>) -> Scalar {
        self.bit_op(lhs, rhs, OrIOp::new)
    }

    /// Bitwise exclusive or.
    pub fn ixor(&mut self, lhs: impl Into<ScalarArg>, rhs: impl Into<ScalarArg>) -> Scalar {
        self.bit_op(lhs, rhs, XOrIOp::new)
    }

    /// `lhs << rhs`.
    pub fn ishl(&mut self, lhs: impl Into<ScalarArg>, rhs: impl Into<ScalarArg>) -> Scalar {
        self.bit_op(lhs, rhs, ShLIOp::new)
    }

    /// `lhs >> rhs`, arithmetic (sign-extending).
    pub fn ishr(&mut self, lhs: impl Into<ScalarArg>, rhs: impl Into<ScalarArg>) -> Scalar {
        self.bit_op(lhs, rhs, ShRSIOp::new)
    }
}
