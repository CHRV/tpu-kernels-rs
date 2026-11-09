//! Scalars of a kernel: known while it is built, or computed on the TPU.
use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Mul, MulAssign, Neg, Not, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};

use tpu_kernel::Comparison;

use super::ir::{Binary, Expression, Unary};
use super::{Result, Scope};

mod sealed {
    pub enum Literal {
        Int(i32),
        Float(f32),
        Bool(bool),
    }
    pub trait Sealed: Copy + 'static {
        fn literal(self) -> Literal;
    }
    impl Sealed for i32 {
        fn literal(self) -> Literal {
            Literal::Int(self)
        }
    }
    impl Sealed for f32 {
        fn literal(self) -> Literal {
            Literal::Float(self)
        }
    }
    impl Sealed for bool {
        fn literal(self) -> Literal {
            Literal::Bool(self)
        }
    }
}
use sealed::Literal;

/// The type of a [`Scalar`]: `i32`, `f32` or `bool`.
pub trait ScalarType: sealed::Sealed {}
impl ScalarType for i32 {}
impl ScalarType for f32 {}
impl ScalarType for bool {}

/// A scalar of a kernel: an `i32`, `f32` or `bool` known while the kernel is
/// built ([`Scalar::from`] a Rust value), or computed on the TPU, such as the
/// index of a device `for` loop.
///
/// Arithmetic on known scalars is done in Rust right away, with the TPU's
/// rules (`i32` operations wrap), so no device operation is recorded; any
/// other operation records one. Division of known `i32`s by zero panics, as
/// in Rust. Comparisons are written with `<`, `==`... inside a
/// `#[kiln::kernel]`, which gives a `Scalar<bool>` for a device `if` or
/// `while`.
#[derive(Clone, Copy)]
pub struct Scalar<'k, T: ScalarType> {
    repr: Repr<'k, T>,
}
#[derive(Clone, Copy)]
enum Repr<'k, T> {
    Known(T),
    Device(&'k Scope<'k>, usize),
}

impl<'k, T: ScalarType> From<T> for Scalar<'k, T> {
    fn from(value: T) -> Self {
        Self { repr: Repr::Known(value) }
    }
}

/// Records `expression` in `scope` and returns its value. An error poisons
/// the build, which then fails, since operators cannot return one.
fn record<'k, U: ScalarType>(
    scope: &'k Scope<'k>,
    expression: impl FnOnce() -> Result<Expression>,
) -> Scalar<'k, U> {
    let expression = expression();
    let mut graph = scope.graph.borrow_mut();
    let id = match expression {
        Ok(expression) => graph.value(expression),
        Err(error) => {
            graph.poison(error);
            graph.fresh()
        }
    };
    Scalar::device(scope, id)
}

impl<'k, T: ScalarType> Scalar<'k, T> {
    pub(super) fn device(scope: &'k Scope<'k>, value: usize) -> Self {
        Self { repr: Repr::Device(scope, value) }
    }

    /// The value, when it is known while the kernel is built.
    pub fn known(self) -> Option<T> {
        match self.repr {
            Repr::Known(value) => Some(value),
            Repr::Device(..) => None,
        }
    }

    /// The value as a tile element, when it is known.
    pub(super) fn constant(self) -> Option<f64> {
        self.known().map(|value| match value.literal() {
            Literal::Int(v) => f64::from(v),
            Literal::Float(v) => f64::from(v),
            Literal::Bool(v) => f64::from(u8::from(v)),
        })
    }

    /// The scope of a value computed on the device.
    pub(super) fn device_scope(self) -> Option<&'k Scope<'k>> {
        match self.repr {
            Repr::Known(_) => None,
            Repr::Device(scope, _) => Some(scope),
        }
    }

    /// The id of this value in `scope`, recording a constant when it is known.
    pub(super) fn id(self, scope: &'k Scope<'k>) -> Result<usize> {
        match self.repr {
            Repr::Known(value) => {
                let constant = match value.literal() {
                    Literal::Int(v) => Expression::Int(v),
                    Literal::Float(v) => Expression::Float(v),
                    Literal::Bool(v) => Expression::Bool(v),
                };
                Ok(scope.graph.borrow_mut().value(constant))
            }
            Repr::Device(owner, id) => {
                scope.same(owner)?;
                Ok(id)
            }
        }
    }

    fn binary<U: ScalarType>(
        self,
        rhs: Self,
        expression: impl FnOnce(usize, usize) -> Expression,
        fold: impl FnOnce(T, T) -> U,
    ) -> Scalar<'k, U> {
        match (self.repr, rhs.repr) {
            (Repr::Known(a), Repr::Known(b)) => Scalar::from(fold(a, b)),
            (Repr::Device(scope, _), _) | (_, Repr::Device(scope, _)) => {
                record(scope, || Ok(expression(self.id(scope)?, rhs.id(scope)?)))
            }
        }
    }

    fn operation(self, rhs: Self, op: Binary, fold: fn(T, T) -> T) -> Self {
        self.binary(rhs, |lhs, rhs| Expression::Binary { op, lhs, rhs }, fold)
    }

    fn map<U: ScalarType>(
        self,
        expression: impl FnOnce(usize) -> Expression,
        fold: impl FnOnce(T) -> U,
    ) -> Scalar<'k, U> {
        match self.repr {
            Repr::Known(value) => Scalar::from(fold(value)),
            Repr::Device(scope, id) => record(scope, || Ok(expression(id))),
        }
    }

    fn unary(self, op: Unary, fold: fn(T) -> T) -> Self {
        self.map(|value| Expression::Unary { op, value }, fold)
    }

    /// `self <comparison> rhs`, `fold` computing it when both are known.
    pub(super) fn compare(
        self,
        rhs: Self,
        comparison: Comparison,
        fold: impl FnOnce(T, T) -> bool,
    ) -> Scalar<'k, bool> {
        self.binary(rhs, |lhs, rhs| Expression::Compare { comparison, lhs, rhs }, fold)
    }
}

impl<'k> Scalar<'k, i32> {
    /// The smaller of `self` and `other`.
    pub fn min(self, other: impl Into<Self>) -> Self {
        self.operation(other.into(), Binary::Min, Ord::min)
    }

    /// The larger of `self` and `other`.
    pub fn max(self, other: impl Into<Self>) -> Self {
        self.operation(other.into(), Binary::Max, Ord::max)
    }

    /// The value as an `f32` (`as f32`).
    pub fn to_f32(self) -> Scalar<'k, f32> {
        self.map(Expression::ToFloat, |value| value as f32)
    }
}

/// The NaN-propagating minimum or maximum, as `arith.minimumf` and
/// `arith.maximumf` compute it.
fn extremum(a: f32, b: f32, max: bool) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if max {
        a.max(b)
    } else {
        a.min(b)
    }
}

impl<'k> Scalar<'k, f32> {
    /// The smaller of `self` and `other`, NaN if either is.
    pub fn min(self, other: impl Into<Self>) -> Self {
        self.operation(other.into(), Binary::Min, |a, b| extremum(a, b, false))
    }

    /// The larger of `self` and `other`, NaN if either is.
    pub fn max(self, other: impl Into<Self>) -> Self {
        self.operation(other.into(), Binary::Max, |a, b| extremum(a, b, true))
    }

    /// `e^self`.
    pub fn exp(self) -> Self {
        self.unary(Unary::Exp, f32::exp)
    }

    /// The square root.
    pub fn sqrt(self) -> Self {
        self.unary(Unary::Sqrt, f32::sqrt)
    }

    /// The value rounded toward zero, as an `i32` (`as i32`).
    pub fn to_i32(self) -> Scalar<'k, i32> {
        self.map(Expression::ToInt, |value| value as i32)
    }
}

macro_rules! operator {
    ($t:ty, $trait:ident, $method:ident, $assign:ident, $assign_method:ident, $op:ident, $fold:expr) => {
        impl<'k> $trait for Scalar<'k, $t> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                self.operation(rhs, Binary::$op, $fold)
            }
        }
        impl<'k> $trait<$t> for Scalar<'k, $t> {
            type Output = Self;
            fn $method(self, rhs: $t) -> Self {
                self.operation(Scalar::from(rhs), Binary::$op, $fold)
            }
        }
        impl<'k> $trait<Scalar<'k, $t>> for $t {
            type Output = Scalar<'k, $t>;
            fn $method(self, rhs: Scalar<'k, $t>) -> Scalar<'k, $t> {
                Scalar::from(self).operation(rhs, Binary::$op, $fold)
            }
        }
        impl<'k> $assign for Scalar<'k, $t> {
            fn $assign_method(&mut self, rhs: Self) {
                *self = self.operation(rhs, Binary::$op, $fold);
            }
        }
        impl<'k> $assign<$t> for Scalar<'k, $t> {
            fn $assign_method(&mut self, rhs: $t) {
                *self = self.operation(Scalar::from(rhs), Binary::$op, $fold);
            }
        }
    };
}
operator!(i32, Add, add, AddAssign, add_assign, Add, i32::wrapping_add);
operator!(i32, Sub, sub, SubAssign, sub_assign, Sub, i32::wrapping_sub);
operator!(i32, Mul, mul, MulAssign, mul_assign, Mul, i32::wrapping_mul);
operator!(i32, Div, div, DivAssign, div_assign, Div, |a, b| a / b);
operator!(i32, Rem, rem, RemAssign, rem_assign, Rem, |a, b| a % b);
operator!(i32, BitAnd, bitand, BitAndAssign, bitand_assign, And, |a, b| a & b);
operator!(i32, BitOr, bitor, BitOrAssign, bitor_assign, Or, |a, b| a | b);
operator!(i32, BitXor, bitxor, BitXorAssign, bitxor_assign, Xor, |a, b| a ^ b);
operator!(i32, Shl, shl, ShlAssign, shl_assign, Shl, |a, b| a.wrapping_shl(b.cast_unsigned()));
operator!(i32, Shr, shr, ShrAssign, shr_assign, Shr, |a, b| a.wrapping_shr(b.cast_unsigned()));
operator!(f32, Add, add, AddAssign, add_assign, Add, |a, b| a + b);
operator!(f32, Sub, sub, SubAssign, sub_assign, Sub, |a, b| a - b);
operator!(f32, Mul, mul, MulAssign, mul_assign, Mul, |a, b| a * b);
operator!(f32, Div, div, DivAssign, div_assign, Div, |a, b| a / b);
operator!(bool, BitAnd, bitand, BitAndAssign, bitand_assign, And, |a, b| a & b);
operator!(bool, BitOr, bitor, BitOrAssign, bitor_assign, Or, |a, b| a | b);
operator!(bool, BitXor, bitxor, BitXorAssign, bitxor_assign, Xor, |a, b| a ^ b);

impl Neg for Scalar<'_, i32> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(Unary::Neg, i32::wrapping_neg)
    }
}
impl Neg for Scalar<'_, f32> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(Unary::Neg, |a| -a)
    }
}
impl Not for Scalar<'_, i32> {
    type Output = Self;
    fn not(self) -> Self {
        self.unary(Unary::Not, |a| !a)
    }
}
impl Not for Scalar<'_, bool> {
    type Output = Self;
    fn not(self) -> Self {
        self.unary(Unary::Not, |a| !a)
    }
}
