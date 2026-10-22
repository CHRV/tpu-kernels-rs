//! `arith` dialect: constants and elementwise arithmetic.

use pliron::attribute::AttrObj;
use pliron::builtin::op_interfaces::{NOpdsInterface, OneResultInterface};
use pliron::builtin::types::{IntegerType, Signedness};
use pliron::context::Context;
use pliron::derive::pliron_op;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;

use crate::attr_names;
use crate::attributes::{
    DenseSplatAttr, FastMath, FastMathAttr, OverflowFlags, OverflowFlagsAttr, TypedFloatAttr,
    TypedIntAttr,
};
use crate::dialects::set_attr;
use crate::types::{IndexType, same_shape};

/// `arith.constant`: a scalar or splat constant.
#[pliron_op(
    name = "arith.constant",
    format,
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ"
)]
pub struct ConstantOp;

impl ConstantOp {
    /// Constant with an arbitrary `value` attribute and result type.
    pub fn new(ctx: &mut Context, value: AttrObj, result_ty: TypeHandle) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], vec![], vec![], 0);
        op.deref_mut(ctx).attributes.0.insert(attr_names::VALUE.clone(), value);
        Self { op }
    }

    /// `i1` constant (`true` or `false`).
    pub fn bool(ctx: &mut Context, value: bool, ty: TypeHandle) -> Self {
        Self::new(ctx, Box::new(pliron::builtin::attributes::BoolAttr::new(value)), ty)
    }

    /// `index` constant.
    pub fn index(ctx: &mut Context, value: i64) -> Self {
        let ty: TypeHandle = IndexType::get(ctx).into();
        Self::new(ctx, Box::new(TypedIntAttr::new(value, ty)), ty)
    }

    /// Integer constant of integer type `ty`.
    pub fn int(ctx: &mut Context, value: i64, ty: TypeHandle) -> Self {
        Self::new(ctx, Box::new(TypedIntAttr::new(value, ty)), ty)
    }

    /// Float constant of float type `ty`.
    pub fn float(ctx: &mut Context, value: f64, ty: TypeHandle) -> Self {
        Self::new(ctx, Box::new(TypedFloatAttr::new(value, ty)), ty)
    }

    /// Vector constant with every element equal to the float `value`.
    pub fn float_splat(ctx: &mut Context, value: f64, vector_ty: TypeHandle) -> Self {
        Self::new(ctx, Box::new(DenseSplatAttr::float(value, vector_ty)), vector_ty)
    }

    /// Vector constant with every element equal to the integer `value`.
    pub fn int_splat(ctx: &mut Context, value: i64, vector_ty: TypeHandle) -> Self {
        Self::new(ctx, Box::new(DenseSplatAttr::int(value, vector_ty)), vector_ty)
    }

    /// The constant value.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// Attribute a binary op carries, as Pallas emits it.
#[derive(Clone, Copy)]
enum BinaryAttr {
    /// `fastmath = #arith.fastmath<none>` (float arithmetic).
    FastMath,
    /// `overflowFlags = #arith.overflow<none>` (addi, subi, muli).
    Overflow,
    /// No attribute (divisions, remainders, bitwise ops, min/max).
    None,
}

fn binary_op<T: Op>(
    ctx: &mut Context,
    attr: BinaryAttr,
    lhs: Value,
    rhs: Value,
) -> pliron::context::Ptr<Operation> {
    let ty = lhs.get_type(ctx);
    let op = Operation::new(ctx, T::get_concrete_op_info(), vec![ty], vec![lhs, rhs], vec![], 0);
    match attr {
        BinaryAttr::FastMath => {
            set_attr(op, ctx, &attr_names::FASTMATH, FastMathAttr(FastMath::None));
        }
        BinaryAttr::Overflow => {
            set_attr(op, ctx, &attr_names::OVERFLOW_FLAGS, OverflowFlagsAttr(OverflowFlags::None));
        }
        BinaryAttr::None => {}
    }
    op
}

/// Defines a binary op whose result has the type of its operands.
macro_rules! binary_op {
    ($(#[$doc:meta])* $op:ident, $name:literal, $attr:ident) => {
        $(#[$doc])*
        #[pliron_op(
            name = $name,
            format,
            interfaces = [NOpdsInterface<2>, OneResultInterface],
            verifier = "succ"
        )]
        pub struct $op;

        impl $op {
            /// Creates the op; the result type is the type of `lhs`.
            pub fn new(ctx: &mut Context, lhs: Value, rhs: Value) -> Self {
                Self { op: binary_op::<Self>(ctx, BinaryAttr::$attr, lhs, rhs) }
            }

            /// The result.
            pub fn result(&self, ctx: &Context) -> Value {
                self.op.deref(ctx).get_result(0)
            }
        }
    };
}

binary_op!(
    /// `arith.addf`: float addition.
    AddFOp, "arith.addf", FastMath
);
binary_op!(
    /// `arith.subf`: float subtraction.
    SubFOp, "arith.subf", FastMath
);
binary_op!(
    /// `arith.mulf`: float multiplication.
    MulFOp, "arith.mulf", FastMath
);
binary_op!(
    /// `arith.divf`: float division.
    DivFOp, "arith.divf", FastMath
);
binary_op!(
    /// `arith.maximumf`: float maximum, propagating NaNs.
    MaximumFOp, "arith.maximumf", FastMath
);
binary_op!(
    /// `arith.minimumf`: float minimum, propagating NaNs.
    MinimumFOp, "arith.minimumf", FastMath
);
binary_op!(
    /// `arith.addi`: wrapping integer addition.
    AddIOp, "arith.addi", Overflow
);
binary_op!(
    /// `arith.subi`: wrapping integer subtraction.
    SubIOp, "arith.subi", Overflow
);
binary_op!(
    /// `arith.muli`: wrapping integer multiplication.
    MulIOp, "arith.muli", Overflow
);
binary_op!(
    /// `arith.divsi`: signed division, rounding toward zero.
    DivSIOp, "arith.divsi", None
);
binary_op!(
    /// `arith.remsi`: signed remainder, with the sign of the dividend.
    RemSIOp, "arith.remsi", None
);
binary_op!(
    /// `arith.divui`: unsigned division.
    DivUIOp, "arith.divui", None
);
binary_op!(
    /// `arith.remui`: unsigned remainder.
    RemUIOp, "arith.remui", None
);
binary_op!(
    /// `arith.maxui`: unsigned maximum.
    MaxUIOp, "arith.maxui", None
);
binary_op!(
    /// `arith.minui`: unsigned minimum.
    MinUIOp, "arith.minui", None
);
binary_op!(
    /// `arith.shli`: left shift, discarding the overflowing bits.
    ShLIOp, "arith.shli", Overflow
);
binary_op!(
    /// `arith.shrsi`: arithmetic right shift (sign-extending).
    ShRSIOp, "arith.shrsi", None
);
binary_op!(
    /// `arith.shrui`: logical right shift (zero-extending).
    ShRUIOp, "arith.shrui", None
);
binary_op!(
    /// `arith.maxsi`: signed maximum.
    MaxSIOp, "arith.maxsi", None
);
binary_op!(
    /// `arith.minsi`: signed minimum.
    MinSIOp, "arith.minsi", None
);
binary_op!(
    /// `arith.andi`: bitwise and (logical and on `i1`).
    AndIOp, "arith.andi", None
);
binary_op!(
    /// `arith.ori`: bitwise or.
    OrIOp, "arith.ori", None
);
binary_op!(
    /// `arith.xori`: bitwise exclusive or.
    XOrIOp, "arith.xori", None
);

/// `arith.select`: `condition ? on_true : on_false`.
#[pliron_op(
    name = "arith.select",
    format,
    interfaces = [NOpdsInterface<3>, OneResultInterface],
    verifier = "succ"
)]
pub struct SelectOp;

impl SelectOp {
    /// Selects between two values of the same type.
    pub fn new(ctx: &mut Context, condition: Value, on_true: Value, on_false: Value) -> Self {
        let ty = on_true.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![ty],
            vec![condition, on_true, on_false],
            vec![],
            0,
        );
        Self { op }
    }

    /// The selected value.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// A comparison: `i1` result shaped like `lhs`.
fn comparison<T: Op>(ctx: &mut Context, lhs: Value, rhs: Value) -> pliron::context::Ptr<Operation> {
    let i1: TypeHandle = IntegerType::get(ctx, 1, Signedness::Signless).into();
    let result_ty = same_shape(ctx, lhs.get_type(ctx), i1);
    Operation::new(ctx, T::get_concrete_op_info(), vec![result_ty], vec![lhs, rhs], vec![], 0)
}

/// Predicate of `arith.cmpi`, with MLIR's integer encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpIPredicate {
    /// `==`.
    Eq = 0,
    /// `!=`.
    Ne = 1,
    /// Signed `<`.
    Slt = 2,
    /// Signed `<=`.
    Sle = 3,
    /// Signed `>`.
    Sgt = 4,
    /// Signed `>=`.
    Sge = 5,
    /// Unsigned `<`.
    Ult = 6,
    /// Unsigned `<=`.
    Ule = 7,
    /// Unsigned `>`.
    Ugt = 8,
    /// Unsigned `>=`.
    Uge = 9,
}

/// `arith.cmpi`: integer comparison producing an `i1`.
#[pliron_op(
    name = "arith.cmpi",
    format,
    interfaces = [NOpdsInterface<2>, OneResultInterface],
    verifier = "succ"
)]
pub struct CmpIOp;

impl CmpIOp {
    /// Compares `lhs` and `rhs`, which must have the same integer or
    /// vector-of-integer type.
    pub fn new(ctx: &mut Context, predicate: CmpIPredicate, lhs: Value, rhs: Value) -> Self {
        let op = comparison::<Self>(ctx, lhs, rhs);
        // Generic form stores the predicate as a plain `i64`.
        let i64_ty: TypeHandle = IntegerType::get(ctx, 64, Signedness::Signless).into();
        set_attr(op, ctx, &attr_names::PREDICATE, TypedIntAttr::new(predicate as i64, i64_ty));
        Self { op }
    }

    /// The `i1` result (a vector of `i1` for vector operands).
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// Predicate of `arith.cmpf`, with MLIR's integer encoding. Ordered
/// predicates are false when an operand is NaN, unordered ones true.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmpFPredicate {
    /// Always false.
    False = 0,
    /// Ordered `==`.
    Oeq = 1,
    /// Ordered `>`.
    Ogt = 2,
    /// Ordered `>=`.
    Oge = 3,
    /// Ordered `<`.
    Olt = 4,
    /// Ordered `<=`.
    Ole = 5,
    /// Ordered `!=`.
    One = 6,
    /// Neither operand is NaN.
    Ord = 7,
    /// Unordered or `==`.
    Ueq = 8,
    /// Unordered or `>`.
    Ugt = 9,
    /// Unordered or `>=`.
    Uge = 10,
    /// Unordered or `<`.
    Ult = 11,
    /// Unordered or `<=`.
    Ule = 12,
    /// Unordered or `!=`.
    Une = 13,
    /// Either operand is NaN.
    Uno = 14,
    /// Always true.
    True = 15,
}

/// `arith.cmpf`: float comparison producing an `i1`.
#[pliron_op(
    name = "arith.cmpf",
    format,
    interfaces = [NOpdsInterface<2>, OneResultInterface],
    verifier = "succ"
)]
pub struct CmpFOp;

impl CmpFOp {
    /// Compares `lhs` and `rhs`, which must have the same float or
    /// vector-of-float type.
    pub fn new(ctx: &mut Context, predicate: CmpFPredicate, lhs: Value, rhs: Value) -> Self {
        let op = comparison::<Self>(ctx, lhs, rhs);
        let i64_ty: TypeHandle = IntegerType::get(ctx, 64, Signedness::Signless).into();
        set_attr(op, ctx, &attr_names::FASTMATH, FastMathAttr(FastMath::None));
        set_attr(op, ctx, &attr_names::PREDICATE, TypedIntAttr::new(predicate as i64, i64_ty));
        Self { op }
    }

    /// The `i1` result (a vector of `i1` for vector operands).
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// Defines a conversion op with one operand and an explicit result type.
macro_rules! conversion_op {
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
            /// Converts `value` to `result_ty`.
            pub fn new(ctx: &mut Context, value: Value, result_ty: TypeHandle) -> Self {
                let op = Operation::new(
                    ctx,
                    Self::get_concrete_op_info(),
                    vec![result_ty],
                    vec![value],
                    vec![],
                    0,
                );
                Self { op }
            }

            /// The converted value.
            pub fn result(&self, ctx: &Context) -> Value {
                self.op.deref(ctx).get_result(0)
            }
        }
    };
}

conversion_op!(
    /// `arith.sitofp`: signed integer to float.
    SIToFPOp, "arith.sitofp"
);
conversion_op!(
    /// `arith.fptosi`: float to signed integer, rounding toward zero.
    FPToSIOp, "arith.fptosi"
);
conversion_op!(
    /// `arith.extf`: float to a wider float type (`bf16` to `f32`).
    ExtFOp, "arith.extf"
);
conversion_op!(
    /// `arith.truncf`: float to a narrower float type, rounding to nearest
    /// even.
    TruncFOp, "arith.truncf"
);
conversion_op!(
    /// `arith.extui`: zero-extends an integer to a wider integer type.
    ExtUIOp, "arith.extui"
);
conversion_op!(
    /// `arith.extsi`: sign-extends an integer to a wider integer type.
    ExtSIOp, "arith.extsi"
);
/// `arith.trunci`: drops the high bits of an integer, narrowing it.
///
/// Pallas sets `overflowFlags = #arith.overflow<none>` on it.
#[pliron_op(
    name = "arith.trunci",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct TruncIOp;

impl TruncIOp {
    /// Narrows `value` to the integer type `result_ty`.
    pub fn new(ctx: &mut Context, value: Value, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![value],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::OVERFLOW_FLAGS, OverflowFlagsAttr(OverflowFlags::None));
        Self { op }
    }

    /// The narrowed value.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}
conversion_op!(
    /// `arith.uitofp`: unsigned integer to float.
    UIToFPOp, "arith.uitofp"
);
conversion_op!(
    /// `arith.fptoui`: float to unsigned integer, rounding toward zero.
    FPToUIOp, "arith.fptoui"
);
conversion_op!(
    /// `arith.index_cast`: between `index` and a fixed-width integer.
    IndexCastOp, "arith.index_cast"
);
