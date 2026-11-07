use std::marker::PhantomData;
use std::ops::*;

use super::ir::{Binary, Expression, Unary};
use super::{Arithmetic, Bf16, DotElement, Element, Float, Scope};

/// A real handle to one immutable IR value in a specific build scope.
/// Copying or assigning it rebinds a value; use a memory capability's `store`
/// method to write an allocation. Fields and construction are private.
#[derive(Clone, Copy)]
pub struct Tile<'k, T: Element, const R: usize, const C: usize> {
    pub(super) scope: &'k Scope<'k>,
    pub(super) value: usize,
    element: PhantomData<T>,
}
impl<'k, T: Element, const R: usize, const C: usize> Tile<'k, T, R, C> {
    pub(super) fn new(scope: &'k Scope<'k>, value: usize) -> Self {
        Self { scope, value, element: PhantomData }
    }
    fn expression<U: Element, const M: usize, const N: usize>(
        self,
        e: Expression,
    ) -> Tile<'k, U, M, N> {
        Tile::new(self.scope, self.scope.graph.borrow_mut().value(e))
    }
    fn binary(self, rhs: Self, op: Binary) -> Self {
        if let Err(error) = self.scope.same(rhs.scope) {
            self.scope.graph.borrow_mut().poison(error);
            return self;
        }
        self.expression(Expression::Binary { op, lhs: self.value, rhs: rhs.value })
    }
    fn scalar(self, value: f64, op: Binary, left: bool) -> Self {
        let constant = self.expression(Expression::Splat { value, like: self.value });
        if left { constant.binary(self, op) } else { self.binary(constant, op) }
    }
    fn unary(self, op: Unary) -> Self {
        self.expression(Expression::Unary { op, value: self.value })
    }
    /// Convert vector elements explicitly, preserving the shape. Numerical
    /// behavior follows Mosaic; this is not a checked scalar Rust `as` cast.
    pub fn cast<U: Element>(self) -> Tile<'k, U, R, C> {
        self.expression(Expression::Cast { value: self.value, dtype: U::DTYPE })
    }
    /// Swap the two vector dimensions.
    pub fn transpose(self) -> Tile<'k, T, C, R> {
        self.expression(Expression::Transpose(self.value))
    }
    /// The static vector shape.
    pub const fn shape(&self) -> [usize; 2] {
        [R, C]
    }
}
impl<'k, T: Float, const R: usize, const C: usize> Tile<'k, T, R, C> {
    /// Elementwise exponential.
    pub fn exp(self) -> Self {
        self.unary(Unary::Exp)
    }
    /// Elementwise square root.
    pub fn sqrt(self) -> Self {
        self.unary(Unary::Sqrt)
    }
    /// Elementwise hyperbolic tangent.
    pub fn tanh(self) -> Self {
        self.unary(Unary::Tanh)
    }
}
macro_rules! arithmetic {
    ($trait:ident,$method:ident,$assign:ident,$assign_method:ident,$op:ident) => {
        impl<'k, T: Arithmetic, const R: usize, const C: usize> $trait for Tile<'k, T, R, C> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                self.binary(rhs, Binary::$op)
            }
        }
        impl<T: Arithmetic, const R: usize, const C: usize> $assign for Tile<'_, T, R, C> {
            fn $assign_method(&mut self, rhs: Self) {
                *self = self.binary(rhs, Binary::$op);
            }
        }
        impl<'k, T: Float, const R: usize, const C: usize> $trait<f32> for Tile<'k, T, R, C> {
            type Output = Self;
            fn $method(self, rhs: f32) -> Self {
                self.scalar(f64::from(rhs), Binary::$op, false)
            }
        }
        impl<T: Float, const R: usize, const C: usize> $assign<f32> for Tile<'_, T, R, C> {
            fn $assign_method(&mut self, rhs: f32) {
                *self = self.scalar(f64::from(rhs), Binary::$op, false);
            }
        }
        impl<'k, T: Float, const R: usize, const C: usize> $trait<Tile<'k, T, R, C>> for f32 {
            type Output = Tile<'k, T, R, C>;
            fn $method(self, rhs: Tile<'k, T, R, C>) -> Self::Output {
                rhs.scalar(f64::from(self), Binary::$op, true)
            }
        }
    };
}
arithmetic!(Add, add, AddAssign, add_assign, Add);
arithmetic!(Sub, sub, SubAssign, sub_assign, Sub);
arithmetic!(Mul, mul, MulAssign, mul_assign, Mul);
arithmetic!(Div, div, DivAssign, div_assign, Div);
macro_rules! integer {
    ($trait:ident,$method:ident,$assign:ident,$assign_method:ident,$op:ident) => {
        impl<'k, const R: usize, const C: usize> $trait for Tile<'k, i32, R, C> {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                self.binary(rhs, Binary::$op)
            }
        }
        impl<const R: usize, const C: usize> $assign for Tile<'_, i32, R, C> {
            fn $assign_method(&mut self, rhs: Self) {
                *self = self.binary(rhs, Binary::$op);
            }
        }
        integer_scalar!($trait, $method, $assign, $assign_method, $op);
    };
}
macro_rules! integer_scalar {
    ($trait:ident,$method:ident,$assign:ident,$assign_method:ident,$op:ident) => {
        impl<'k, const R: usize, const C: usize> $trait<i32> for Tile<'k, i32, R, C> {
            type Output = Self;
            fn $method(self, rhs: i32) -> Self {
                self.scalar(f64::from(rhs), Binary::$op, false)
            }
        }
        impl<const R: usize, const C: usize> $assign<i32> for Tile<'_, i32, R, C> {
            fn $assign_method(&mut self, rhs: i32) {
                *self = self.scalar(f64::from(rhs), Binary::$op, false);
            }
        }
        impl<'k, const R: usize, const C: usize> $trait<Tile<'k, i32, R, C>> for i32 {
            type Output = Tile<'k, i32, R, C>;
            fn $method(self, rhs: Tile<'k, i32, R, C>) -> Self::Output {
                rhs.scalar(f64::from(self), Binary::$op, true)
            }
        }
    };
}
integer_scalar!(Add, add, AddAssign, add_assign, Add);
integer_scalar!(Sub, sub, SubAssign, sub_assign, Sub);
integer_scalar!(Mul, mul, MulAssign, mul_assign, Mul);
integer_scalar!(Div, div, DivAssign, div_assign, Div);
integer!(Rem, rem, RemAssign, rem_assign, Rem);
integer!(BitAnd, bitand, BitAndAssign, bitand_assign, And);
integer!(BitOr, bitor, BitOrAssign, bitor_assign, Or);
integer!(BitXor, bitxor, BitXorAssign, bitxor_assign, Xor);
integer!(Shl, shl, ShlAssign, shl_assign, Shl);
integer!(Shr, shr, ShrAssign, shr_assign, Shr);
impl<T: Arithmetic, const R: usize, const C: usize> Neg for Tile<'_, T, R, C> {
    type Output = Self;
    fn neg(self) -> Self {
        self.unary(Unary::Neg)
    }
}
impl<const R: usize, const C: usize> Not for Tile<'_, i32, R, C> {
    type Output = Self;
    fn not(self) -> Self {
        self.unary(Unary::Not)
    }
}

macro_rules! exact_conversion {
    ($from:ty => $to:ty) => {
        impl<'k, const R: usize, const C: usize> From<Tile<'k, $from, R, C>>
            for Tile<'k, $to, R, C>
        {
            fn from(value: Tile<'k, $from, R, C>) -> Self {
                value.cast()
            }
        }
    };
}
exact_conversion!(Bf16=>f32);
exact_conversion!(i8=>i32);
exact_conversion!(u8=>i32);
exact_conversion!(i8=>f32);
exact_conversion!(u8=>f32);

/// Matrix product with an f32 accumulator for floats and i32 for int8.
pub fn dot<'k, T: DotElement, const M: usize, const K: usize, const N: usize>(
    a: Tile<'k, T, M, K>,
    b: Tile<'k, T, K, N>,
) -> Tile<'k, T::Accumulator, M, N> {
    if let Err(error) = a.scope.same(b.scope) {
        a.scope.graph.borrow_mut().poison(error);
    }
    a.expression(Expression::Dot { lhs: a.value, rhs: b.value })
}
