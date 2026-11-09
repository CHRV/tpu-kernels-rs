//! Types and intrinsics for the Rust view of a TPU device module.
//!
//! `#[tpu_dsl::module]` preserves a private copy of device functions for rustc
//! and separately lowers their syntax to Mosaic. These uninhabited types are
//! compile-time witnesses, not CPU arrays or handles to physical allocations.
//! Intrinsics such as [`vmem`] must only appear inside a device module.
//!
//! Rust checks helper return shapes:
//! ```compile_fail
//! #[tpu_dsl::module]
//! mod bad {
//!     use tpu_dsl::device::*;
//!     fn wrong<const R: usize, const C: usize>(x: Tile<f32,R,C>) -> Tile<f32,C,R> { x }
//!     #[entry]
//!     pub fn run(x: &Vmem<f32,16,128>, out: &mut Vmem<f32,16,128>) { store(out, load(x)); }
//! }
//! ```
//!
//! MXU bf16 products return f32, requiring an explicit cast for bf16 output:
//! ```compile_fail
//! #[tpu_dsl::module]
//! mod bad {
//!     use tpu_dsl::device::*;
//!     #[entry]
//!     pub fn run(a: &Vmem<Bf16,128,128>, b: &Vmem<Bf16,128,128>, out: &mut Vmem<Bf16,128,128>) {
//!         store(out, dot(load(a), load(b)));
//!     }
//! }
//! ```
//!
//! A DMA owns the buffer until wait, even if its contents were initialized:
//! ```compile_fail
//! #[tpu_dsl::module]
//! mod bad {
//!     use tpu_dsl::device::*;
//!     #[entry]
//!     pub fn run(x: &Hbm<f32,16,128>, out: &mut Hbm<f32,16,128>) {
//!         let b = vmem::<f32,16,128>();
//!         let s = semaphore();
//!         let d = copy_in(x, b, s);
//!         let (b, s) = wait(d);
//!         let d = copy_out(b, out, s);
//!         let invalid = load(&b);
//!         let (_, _) = wait(d);
//!     }
//! }
//! ```
//!
//! The frontend also rejects uninitialized scratch and missing waits:
//! ```compile_fail
//! #[tpu_dsl::module]
//! mod bad {
//!     use tpu_dsl::device::*;
//!     #[entry]
//!     pub fn run(out: &mut Vmem<f32,16,128>) {
//!         let b = vmem::<f32,16,128>();
//!         store(out, load(&b));
//!     }
//! }
//! ```
//! ```compile_fail
//! #[tpu_dsl::module]
//! mod bad {
//!     use tpu_dsl::device::*;
//!     #[entry]
//!     pub fn run(x: &Hbm<f32,16,128>, out: &mut Hbm<f32,16,128>) {
//!         let b = vmem::<f32,16,128>();
//!         let s = semaphore();
//!         let d = copy_in(x, b, s);
//!         let (b, s) = wait(d);
//!         let unfinished = copy_out(b, out, s);
//!     }
//! }
//! ```
//!
//! HBM and VMEM are different types; HBM requires an explicit transfer:
//! ```compile_fail
//! #[tpu_dsl::module]
//! mod bad {
//!     use tpu_dsl::device::*;
//!     #[entry]
//!     pub fn run(x: &Hbm<f32,16,128>, out: &mut Vmem<f32,16,128>) { store(out, load(x)); }
//! }
//! ```
//!
//! An outstanding outgoing DMA keeps its exclusive HBM borrow:
//! ```compile_fail
//! #[tpu_dsl::module]
//! mod bad {
//!     use tpu_dsl::device::*;
//!     #[entry]
//!     pub fn run(x: &Vmem<f32,16,128>, out: &mut Hbm<f32,16,128>) {
//!         let mut a = vmem::<f32,16,128>();
//!         let mut b = vmem::<f32,16,128>();
//!         store(&mut a, load(x));
//!         store(&mut b, load(x));
//!         let sa = semaphore();
//!         let sb = semaphore();
//!         let first = copy_out(a, out, sa);
//!         let second = copy_out(b, out, sb);
//!         let (_, _) = wait(first);
//!         let (_, _) = wait(second);
//!     }
//! }
//! ```
use std::convert::Infallible;
use std::marker::PhantomData;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use tpu_types::DType;

mod sealed {
    pub trait Sealed {}
}

/// A supported TPU storage element. Implementations are sealed.
pub trait Element: sealed::Sealed + Copy + 'static {
    /// Element type used by Mosaic and the runtime signature.
    const DTYPE: DType;
}

/// An element supporting the DSL's ordinary arithmetic operators.
pub trait Arithmetic: Element {}

/// A floating-point element supporting transcendental operations.
pub trait Float: Arithmetic + DotElement<Accumulator = f32> {}

/// An MXU input element, with its actual accumulator element type.
pub trait DotElement: Element {
    /// f32 for floating inputs, i32 for int8 inputs.
    type Accumulator: Element;
}

/// A bfloat16 storage/type marker (not a host floating-point implementation).
#[derive(Clone, Copy)]
pub struct Bf16;

macro_rules! element {
    ($ty:ty, $dtype:ident) => {
        impl sealed::Sealed for $ty {}
        impl Element for $ty {
            const DTYPE: DType = DType::$dtype;
        }
    };
}
element!(f32, F32);
element!(Bf16, BF16);
element!(i32, S32);
element!(i8, S8);
element!(u8, U8);
impl Arithmetic for f32 {}
impl Arithmetic for Bf16 {}
impl Arithmetic for i32 {}
impl Float for f32 {}
impl Float for Bf16 {}
impl DotElement for f32 {
    type Accumulator = f32;
}
impl DotElement for Bf16 {
    type Accumulator = f32;
}
impl DotElement for i8 {
    type Accumulator = i32;
}

/// A rank-two vector value, with element and shape checked by rustc.
#[derive(Clone, Copy)]
pub struct Tile<T: Element, const R: usize, const C: usize> {
    never: Infallible,
    element: PhantomData<T>,
}

/// A VMEM allocation/view. It is not `Copy` or `Clone`.
pub struct Vmem<T: Element, const R: usize, const C: usize> {
    never: Infallible,
    element: PhantomData<T>,
}

/// A whole static HBM operand. It cannot be loaded as a vector directly.
pub struct Hbm<T: Element, const R: usize, const C: usize> {
    never: Infallible,
    element: PhantomData<T>,
}

/// An owned DMA semaphore, unavailable until the matching wait.
pub struct Semaphore {
    never: Infallible,
}

/// An in-flight local transfer, owning its VMEM buffer and semaphore.
/// The lifetime retains the HBM operand borrow until [`wait`].
#[must_use = "a DMA must be waited for before returning from the kernel"]
pub struct Dma<'a, T: Element, const R: usize, const C: usize> {
    never: Infallible,
    borrow: PhantomData<(&'a mut (), T)>,
}

macro_rules! arithmetic {
    ($trait:ident, $method:ident) => {
        impl<T: Arithmetic, const R: usize, const C: usize> $trait for Tile<T, R, C> {
            type Output = Self;
            fn $method(self, _: Self) -> Self {
                match self.never {}
            }
        }
    };
}
arithmetic!(Add, add);
arithmetic!(Sub, sub);
arithmetic!(Mul, mul);
arithmetic!(Div, div);
macro_rules! assign {
    ($trait:ident, $method:ident) => {
        impl<T: Arithmetic, const R: usize, const C: usize> $trait for Tile<T, R, C> {
            fn $method(&mut self, _: Self) {
                match self.never {}
            }
        }
    };
}
assign!(AddAssign, add_assign);
assign!(SubAssign, sub_assign);
assign!(MulAssign, mul_assign);
assign!(DivAssign, div_assign);

macro_rules! literal_ops {
    ($trait:ident, $method:ident, $assign:ident, $assign_method:ident) => {
        impl<T: Float, const R: usize, const C: usize> $trait<f32> for Tile<T, R, C> {
            type Output = Self;
            fn $method(self, _: f32) -> Self {
                match self.never {}
            }
        }
        impl<T: Float, const R: usize, const C: usize> $trait<Tile<T, R, C>> for f32 {
            type Output = Tile<T, R, C>;
            fn $method(self, tile: Tile<T, R, C>) -> Self::Output {
                match tile.never {}
            }
        }
        impl<T: Float, const R: usize, const C: usize> $assign<f32> for Tile<T, R, C> {
            fn $assign_method(&mut self, _: f32) {
                match self.never {}
            }
        }
        impl<const R: usize, const C: usize> $trait<i32> for Tile<i32, R, C> {
            type Output = Self;
            fn $method(self, _: i32) -> Self {
                match self.never {}
            }
        }
        impl<const R: usize, const C: usize> $trait<Tile<i32, R, C>> for i32 {
            type Output = Tile<i32, R, C>;
            fn $method(self, tile: Tile<i32, R, C>) -> Self::Output {
                match tile.never {}
            }
        }
        impl<const R: usize, const C: usize> $assign<i32> for Tile<i32, R, C> {
            fn $assign_method(&mut self, _: i32) {
                match self.never {}
            }
        }
    };
}
literal_ops!(Add, add, AddAssign, add_assign);
literal_ops!(Sub, sub, SubAssign, sub_assign);
literal_ops!(Mul, mul, MulAssign, mul_assign);
literal_ops!(Div, div, DivAssign, div_assign);
impl<T: Arithmetic, const R: usize, const C: usize> Neg for Tile<T, R, C> {
    type Output = Self;
    fn neg(self) -> Self {
        match self.never {}
    }
}

impl<T: Element, const R: usize, const C: usize> Tile<T, R, C> {
    /// Convert vector elements, preserving the shape.
    pub fn cast<U: Element>(self) -> Tile<U, R, C> {
        match self.never {}
    }
    /// Swap the two vector dimensions.
    pub fn transpose(self) -> Tile<T, C, R> {
        match self.never {}
    }
}

/// An elementwise condition on a tile of `R x C` elements, from a tile
/// comparison; combine with `&`, `|` and `!`, use with [`select`].
#[derive(Clone, Copy)]
pub struct Mask<const R: usize, const C: usize> {
    never: Infallible,
}

/// What a tile combines with elementwise: a tile of the same element and
/// shape, an `f32` for floating tiles, or an `i32` for `i32` tiles.
pub trait Operand<T: Element, const R: usize, const C: usize>: sealed::Sealed + Copy {}
impl<T: Element, const R: usize, const C: usize> sealed::Sealed for Tile<T, R, C> {}
impl<T: Element, const R: usize, const C: usize> Operand<T, R, C> for Tile<T, R, C> {}
impl<T: Float, const R: usize, const C: usize> Operand<T, R, C> for f32 {}
impl<const R: usize, const C: usize> Operand<i32, R, C> for i32 {}

macro_rules! comparison {
    ($($name:ident: $doc:literal),*) => {
        impl<T: Arithmetic, const R: usize, const C: usize> Tile<T, R, C> {
            $(
                #[doc = $doc]
                pub fn $name(self, _: impl Operand<T, R, C>) -> Mask<R, C> {
                    match self.never {}
                }
            )*
            /// Elementwise maximum.
            pub fn max(self, _: impl Operand<T, R, C>) -> Self {
                match self.never {}
            }
            /// Elementwise minimum.
            pub fn min(self, _: impl Operand<T, R, C>) -> Self {
                match self.never {}
            }
        }
    };
}
comparison!(
    lt: "Elementwise `<`; false where an operand is NaN.",
    le: "Elementwise `<=`; false where an operand is NaN.",
    gt: "Elementwise `>`; false where an operand is NaN.",
    ge: "Elementwise `>=`; false where an operand is NaN.",
    eq: "Elementwise `==`; false where an operand is NaN.",
    ne: "Elementwise `!=`; true where an operand is NaN."
);

impl<const R: usize, const C: usize> std::ops::BitAnd for Mask<R, C> {
    type Output = Self;
    fn bitand(self, _: Self) -> Self {
        match self.never {}
    }
}
impl<const R: usize, const C: usize> std::ops::BitOr for Mask<R, C> {
    type Output = Self;
    fn bitor(self, _: Self) -> Self {
        match self.never {}
    }
}
impl<const R: usize, const C: usize> std::ops::Not for Mask<R, C> {
    type Output = Self;
    fn not(self) -> Self {
        match self.never {}
    }
}

/// `on_true` where `mask` holds, `on_false` elsewhere (`jnp.where`); one of
/// the two can be a scalar, splatted to the other's shape.
pub fn select<T: Element, const R: usize, const C: usize>(
    mask: Mask<R, C>,
    _on_true: impl Operand<T, R, C>,
    _on_false: impl Operand<T, R, C>,
) -> Tile<T, R, C> {
    match mask.never {}
}

/// Load a complete VMEM tile. HBM first requires a DMA into VMEM.
pub fn load<T: Element, const R: usize, const C: usize>(x: &Vmem<T, R, C>) -> Tile<T, R, C> {
    match x.never {}
}

/// Store a complete tile through an exclusive VMEM borrow.
pub fn store<T: Element, const R: usize, const C: usize>(x: &mut Vmem<T, R, C>, _: Tile<T, R, C>) {
    match x.never {}
}

/// Matrix multiply with the MXU's accumulator type, rather than the input type.
pub fn dot<T: DotElement, const M: usize, const K: usize, const N: usize>(
    x: Tile<T, M, K>,
    _: Tile<T, K, N>,
) -> Tile<T::Accumulator, M, N> {
    match x.never {}
}

macro_rules! math {
    ($name:ident, $doc:literal) => {
        #[doc = $doc]
        pub fn $name<T: Float, const R: usize, const C: usize>(x: Tile<T, R, C>) -> Tile<T, R, C> {
            match x.never {}
        }
    };
}
math!(exp, "Elementwise exponential.");
math!(tanh, "Elementwise hyperbolic tangent.");
math!(sqrt, "Elementwise square root.");

/// Declare an uninitialized whole VMEM scratch tile inside the device module.
/// The DSL rejects reading it before a whole store or an incoming DMA wait.
pub fn vmem<T: Element, const R: usize, const C: usize>() -> Vmem<T, R, C> {
    unreachable!("vmem is a TPU DSL intrinsic, not a CPU allocation")
}

/// Declare a DMA semaphore inside a device module.
pub fn semaphore() -> Semaphore {
    unreachable!("semaphore is a TPU DSL intrinsic, not a CPU semaphore")
}

/// Start HBM → VMEM, consuming the destination and semaphore until wait.
pub fn copy_in<'a, T: Element, const R: usize, const C: usize>(
    source: &'a Hbm<T, R, C>,
    buffer: Vmem<T, R, C>,
    semaphore: Semaphore,
) -> Dma<'a, T, R, C> {
    let _ = (&source.never, &semaphore.never);
    match buffer.never {}
}

/// Start VMEM → HBM, holding an exclusive output borrow until wait.
pub fn copy_out<'a, T: Element, const R: usize, const C: usize>(
    buffer: Vmem<T, R, C>,
    destination: &'a mut Hbm<T, R, C>,
    semaphore: Semaphore,
) -> Dma<'a, T, R, C> {
    let _ = (&destination.never, &semaphore.never);
    match buffer.never {}
}

/// Wait and recover the buffer and semaphore. No HBM borrow escapes the wait.
pub fn wait<T: Element, const R: usize, const C: usize>(
    dma: Dma<'_, T, R, C>,
) -> (Vmem<T, R, C>, Semaphore) {
    match dma.never {}
}
