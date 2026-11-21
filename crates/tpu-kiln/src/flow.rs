//! What `#[tpu_kiln::flow]` expands to: Rust `for`, `while`, `if`, `match`, `&&` and `||` that
//! record device regions when their operands are computed by the kernel, and run in Rust when
//! they are known while the kernel is built. Reached through `tpu_kiln::__private`.

use std::cell::RefCell;

use crate::cx::Kx;
use crate::kind::{Arith, Int, Mask};
use crate::mem::Vmem;
use crate::region::Carry;
use crate::scalar::{Index, Scalar, Smem};
use crate::tile::Tile;

/// Values that know the context they belong to: `#[tpu_kiln::flow]` records the device regions
/// of a function in the context of its first parameter of one of these types.
pub trait Scoped<'c> {
    /// The context.
    fn kx(&self) -> Kx<'c>;
}

impl<'c> Scoped<'c> for Kx<'c> {
    fn kx(&self) -> Kx<'c> {
        *self
    }
}
impl<'c, const D: usize, K: crate::kind::Kind> Scoped<'c> for Tile<'c, D, K> {
    fn kx(&self) -> Kx<'c> {
        Tile::kx(*self)
    }
}
impl<'c, K: crate::scalar::ScalarKind> Scoped<'c> for Scalar<'c, K> {
    fn kx(&self) -> Kx<'c> {
        Scalar::kx(*self)
    }
}
impl<'c, const D: usize, K: crate::kind::Data> Scoped<'c> for Vmem<'c, D, K> {
    fn kx(&self) -> Kx<'c> {
        Vmem::kx(self)
    }
}
impl<'c, const D: usize, K: crate::scalar::ScalarKind> Scoped<'c> for Smem<'c, D, K> {
    fn kx(&self) -> Kx<'c> {
        Smem::kx(self)
    }
}
impl<'c> Scoped<'c> for crate::dma::DmaSem<'c> {
    fn kx(&self) -> Kx<'c> {
        crate::dma::DmaSem::kx(self)
    }
}
impl<'c, const D: usize, K: crate::kind::Data> Scoped<'c> for crate::dma::Hbm<'c, D, K> {
    fn kx(&self) -> Kx<'c> {
        crate::dma::Hbm::kx(self)
    }
}
impl<'c, const D: usize, K: crate::kind::Data> Scoped<'c> for crate::dma::VmemBuf<'c, D, K> {
    fn kx(&self) -> Kx<'c> {
        crate::dma::VmemBuf::kx(self)
    }
}
impl<'c, const D: usize, K: crate::kind::Data> Scoped<'c> for crate::dma::HbmView<'c, D, K> {
    fn kx(&self) -> Kx<'c> {
        crate::dma::HbmView::kx(self)
    }
}
impl<'c, T: Scoped<'c> + ?Sized> Scoped<'c> for &T {
    fn kx(&self) -> Kx<'c> {
        (**self).kx()
    }
}
impl<'c, T: Scoped<'c> + ?Sized> Scoped<'c> for &mut T {
    fn kx(&self) -> Kx<'c> {
        (**self).kx()
    }
}

/// A bound or step of a device `for` loop.
#[diagnostic::on_unimplemented(
    message = "a device `for` loop counts with `i32`s, not `{Self}`",
    note = "bounds and steps are `i32`, `usize` or `Scalar<Int>`"
)]
pub trait Bound<'c> {
    /// The bound as an index.
    #[doc(hidden)]
    fn bound(self, kx: Kx<'c>) -> Index<'c>;
}
impl<'c> Bound<'c> for i32 {
    fn bound(self, _: Kx<'c>) -> Index<'c> {
        Index::Known(self)
    }
}
impl<'c> Bound<'c> for usize {
    fn bound(self, kx: Kx<'c>) -> Index<'c> {
        match i32::try_from(self) {
            Ok(value) => Index::Known(value),
            Err(_) => {
                kx.fail(crate::KilnError::Kernel(tpu_kernel::KernelError::Grid(format!(
                    "the loop bound {self} does not fit an i32"
                ))));
                Index::Known(0)
            }
        }
    }
}
impl<'c> Bound<'c> for Scalar<'c, Int> {
    fn bound(self, _: Kx<'c>) -> Index<'c> {
        Index::Scalar(self)
    }
}

/// `for index in lower..upper` (`..=` when `inclusive`) advancing by `step`, as an `scf.for`:
/// `body` is recorded once, with the index and `init` as device values, and the result is the
/// carry it returns.
#[track_caller]
pub fn for_loop<'c, C: Carry<'c>>(
    kx: Kx<'c>,
    lower: impl Bound<'c>,
    upper: impl Bound<'c>,
    step: impl Bound<'c>,
    inclusive: bool,
    init: C,
    body: impl FnOnce(Scalar<'c, Int>, C) -> C,
) -> C {
    let (lower, mut upper, step) = (lower.bound(kx), upper.bound(kx), step.bound(kx));
    if inclusive {
        upper = upper.successor(kx);
    }
    kx.for_step(lower, upper, step, init, body)
}

/// The condition of a `while` loop: a `bool` known while the kernel is built, or a mask
/// scalar computed by the device.
#[diagnostic::on_unimplemented(
    message = "a `while` condition is a `bool` or a `Scalar<Mask>`, not `{Self}`",
    note = "compare scalars with `<`, `==`...; a tile comparison is a tile of booleans"
)]
pub trait Test<'c> {
    /// The condition as a mask scalar.
    #[doc(hidden)]
    fn test(self, kx: Kx<'c>) -> Scalar<'c, Mask>;
}
impl<'c> Test<'c> for bool {
    fn test(self, kx: Kx<'c>) -> Scalar<'c, Mask> {
        kx.bool(self)
    }
}
impl<'c> Test<'c> for Scalar<'c, Mask> {
    fn test(self, _: Kx<'c>) -> Scalar<'c, Mask> {
        self
    }
}

/// `while condition { body }` as an `scf.while`: `condition` and `body` are recorded once, with
/// the carry as device values.
#[track_caller]
pub fn while_loop<'c, C: Carry<'c>, T: Test<'c>>(
    kx: Kx<'c>,
    init: C,
    condition: impl FnOnce(C) -> T,
    body: impl FnOnce(C) -> C,
) -> C {
    kx.while_loop(init, |carry| condition(carry).test(kx), body)
}

/// The condition of `if`: a `bool` picks the branch while the kernel is built, a mask scalar
/// computed on the TPU records an `scf.if`.
///
/// `arms(taken)` is the whole `if`, run on the arm `taken` picks; it gives the branch's value
/// `R` and the new values `S` of the outer variables the arms assign, which it copies in from
/// its environment. A `bool` calls it once, so it is an `FnOnce` whose arms may move anything,
/// and `R` and `S` can be anything. A mask records both arms, calling it twice: it is an `FnMut`,
/// whose arms may borrow but not move what they capture, and `R` and `S` must be carries.
///
/// The arms are one closure, not one per arm, so that both arms may move the same value or
/// borrow it mutably, as they may in Rust; the impls choose the closure's kind.
#[diagnostic::on_unimplemented(
    message = "`if` needs a `bool` or a `Scalar<Mask>`, not `{Self}`",
    note = "when the condition is computed on the TPU both branches are recorded, so their value \
            and the variables they assign must be tiles or scalars"
)]
pub trait Branch<'c, R, S, F>: Sized {
    /// `arms(true)` or `arms(false)`; both recorded for a computed condition.
    #[doc(hidden)]
    fn branch(self, kx: Kx<'c>, arms: F) -> (R, S);
}
impl<'c, R, S, F: FnOnce(bool) -> (R, S)> Branch<'c, R, S, F> for bool {
    fn branch(self, _: Kx<'c>, arms: F) -> (R, S) {
        arms(self)
    }
}
impl<'c, R: Carry<'c>, S: Carry<'c>, F: FnMut(bool) -> (R, S)> Branch<'c, R, S, F>
    for Scalar<'c, Mask>
{
    #[track_caller]
    fn branch(self, kx: Kx<'c>, arms: F) -> (R, S) {
        // `cond` takes one closure per arm and records them one after the other, each calling
        // the same `arms`: the cell lends it to one at a time.
        let arms = RefCell::new(arms);
        kx.cond(self, || (arms.borrow_mut())(true), || (arms.borrow_mut())(false))
    }
}

/// `if condition { .. } else { .. }`: the branch's value and the new values of the variables the
/// branches assign.
#[track_caller]
pub fn branch<'c, B: Branch<'c, R, S, F>, R, S, F>(kx: Kx<'c>, condition: B, arms: F) -> (R, S) {
    condition.branch(kx, arms)
}

/// The condition of an `if` that assigns nothing and has no `else`.
#[diagnostic::on_unimplemented(message = "`if` needs a `bool` or a `Scalar<Mask>`, not `{Self}`")]
pub trait Guard<'c> {
    /// `body` when the condition holds.
    #[doc(hidden)]
    fn when(self, kx: Kx<'c>, body: impl FnOnce());
}
impl<'c> Guard<'c> for bool {
    fn when(self, _: Kx<'c>, body: impl FnOnce()) {
        if self {
            body();
        }
    }
}
impl<'c> Guard<'c> for Scalar<'c, Mask> {
    #[track_caller]
    fn when(self, kx: Kx<'c>, body: impl FnOnce()) {
        kx.when(self, body);
    }
}

/// `if condition { body }` with nothing assigned and no `else`.
#[track_caller]
pub fn when<'c, B: Guard<'c>>(kx: Kx<'c>, condition: B, body: impl FnOnce()) {
    condition.when(kx, body);
}

/// `==` and `!=`: a `bool` for Rust values, a mask for scalars and tiles.
#[diagnostic::on_unimplemented(message = "cannot compare `{Self}` with `{Rhs}`")]
pub trait Equal<Rhs: ?Sized> {
    /// `bool`, `Scalar<Mask>` or `Tile<D, Mask>`.
    type Output;
    /// `self == rhs`.
    fn equal(&self, rhs: &Rhs) -> Self::Output;
    /// `self != rhs`.
    fn not_equal(&self, rhs: &Rhs) -> Self::Output;
}
impl<T: PartialEq<U> + ?Sized, U: ?Sized> Equal<U> for T {
    type Output = bool;
    fn equal(&self, rhs: &U) -> bool {
        self == rhs
    }
    fn not_equal(&self, rhs: &U) -> bool {
        self != rhs
    }
}

/// `<`, `<=`, `>` and `>=`, like [`Equal`].
#[diagnostic::on_unimplemented(message = "cannot compare `{Self}` with `{Rhs}`")]
pub trait Order<Rhs: ?Sized> {
    /// `bool`, `Scalar<Mask>` or `Tile<D, Mask>`.
    type Output;
    /// `self < rhs`.
    fn less(&self, rhs: &Rhs) -> Self::Output;
    /// `self <= rhs`.
    fn less_equal(&self, rhs: &Rhs) -> Self::Output;
    /// `self > rhs`.
    fn greater(&self, rhs: &Rhs) -> Self::Output;
    /// `self >= rhs`.
    fn greater_equal(&self, rhs: &Rhs) -> Self::Output;
}
impl<T: PartialOrd<U> + ?Sized, U: ?Sized> Order<U> for T {
    type Output = bool;
    fn less(&self, rhs: &U) -> bool {
        self < rhs
    }
    fn less_equal(&self, rhs: &U) -> bool {
        self <= rhs
    }
    fn greater(&self, rhs: &U) -> bool {
        self > rhs
    }
    fn greater_equal(&self, rhs: &U) -> bool {
        self >= rhs
    }
}

impl<'c> Equal<Scalar<'c, Int>> for Scalar<'c, Int> {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        self.eq_scalar(*rhs)
    }
    #[track_caller]
    fn not_equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        self.ne_scalar(*rhs)
    }
}
impl<'c> Equal<i32> for Scalar<'c, Int> {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn equal(&self, rhs: &i32) -> Scalar<'c, Mask> {
        self.eq_scalar(self.kx().int(*rhs))
    }
    #[track_caller]
    fn not_equal(&self, rhs: &i32) -> Scalar<'c, Mask> {
        self.ne_scalar(self.kx().int(*rhs))
    }
}
impl<'c> Equal<Scalar<'c, Int>> for i32 {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        rhs.kx().int(*self).eq_scalar(*rhs)
    }
    #[track_caller]
    fn not_equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        rhs.kx().int(*self).ne_scalar(*rhs)
    }
}
impl<'c> Order<Scalar<'c, Int>> for Scalar<'c, Int> {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn less(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        self.lt(*rhs)
    }
    #[track_caller]
    fn less_equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        self.le(*rhs)
    }
    #[track_caller]
    fn greater(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        self.gt(*rhs)
    }
    #[track_caller]
    fn greater_equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        self.ge(*rhs)
    }
}
impl<'c> Order<i32> for Scalar<'c, Int> {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn less(&self, rhs: &i32) -> Scalar<'c, Mask> {
        self.lt(self.kx().int(*rhs))
    }
    #[track_caller]
    fn less_equal(&self, rhs: &i32) -> Scalar<'c, Mask> {
        self.le(self.kx().int(*rhs))
    }
    #[track_caller]
    fn greater(&self, rhs: &i32) -> Scalar<'c, Mask> {
        self.gt(self.kx().int(*rhs))
    }
    #[track_caller]
    fn greater_equal(&self, rhs: &i32) -> Scalar<'c, Mask> {
        self.ge(self.kx().int(*rhs))
    }
}
impl<'c> Order<Scalar<'c, Int>> for i32 {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn less(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        rhs.kx().int(*self).lt(*rhs)
    }
    #[track_caller]
    fn less_equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        rhs.kx().int(*self).le(*rhs)
    }
    #[track_caller]
    fn greater(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        rhs.kx().int(*self).gt(*rhs)
    }
    #[track_caller]
    fn greater_equal(&self, rhs: &Scalar<'c, Int>) -> Scalar<'c, Mask> {
        rhs.kx().int(*self).ge(*rhs)
    }
}

impl<'c, const D: usize, K: Arith> Equal<Tile<'c, D, K>> for Tile<'c, D, K> {
    type Output = Tile<'c, D, Mask>;
    #[track_caller]
    fn equal(&self, rhs: &Tile<'c, D, K>) -> Tile<'c, D, Mask> {
        self.eq_tile(*rhs)
    }
    #[track_caller]
    fn not_equal(&self, rhs: &Tile<'c, D, K>) -> Tile<'c, D, Mask> {
        self.ne_tile(*rhs)
    }
}
impl<'c, const D: usize, K: Arith> Order<Tile<'c, D, K>> for Tile<'c, D, K> {
    type Output = Tile<'c, D, Mask>;
    #[track_caller]
    fn less(&self, rhs: &Tile<'c, D, K>) -> Tile<'c, D, Mask> {
        self.lt(*rhs)
    }
    #[track_caller]
    fn less_equal(&self, rhs: &Tile<'c, D, K>) -> Tile<'c, D, Mask> {
        self.le(*rhs)
    }
    #[track_caller]
    fn greater(&self, rhs: &Tile<'c, D, K>) -> Tile<'c, D, Mask> {
        self.gt(*rhs)
    }
    #[track_caller]
    fn greater_equal(&self, rhs: &Tile<'c, D, K>) -> Tile<'c, D, Mask> {
        self.ge(*rhs)
    }
}

/// `a == b`.
#[track_caller]
pub fn eq<A: Equal<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.equal(b)
}
/// `a != b`.
#[track_caller]
pub fn ne<A: Equal<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.not_equal(b)
}
/// `a < b`.
#[track_caller]
pub fn lt<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.less(b)
}
/// `a <= b`.
#[track_caller]
pub fn le<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.less_equal(b)
}
/// `a > b`.
#[track_caller]
pub fn gt<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.greater(b)
}
/// `a >= b`.
#[track_caller]
pub fn ge<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.greater_equal(b)
}

/// `&&` and `||`: short-circuiting on `bool`s and known scalars, both sides recorded otherwise.
#[diagnostic::on_unimplemented(message = "`&&` and `||` take `bool`s or `Scalar<Mask>`s")]
pub trait Logic<'c, Rhs> {
    /// `bool` or `Scalar<Mask>`.
    type Output;
    /// `self && rhs()`.
    fn and(self, kx: Kx<'c>, rhs: impl FnOnce() -> Rhs) -> Self::Output;
    /// `self || rhs()`.
    fn or(self, kx: Kx<'c>, rhs: impl FnOnce() -> Rhs) -> Self::Output;
}
impl<'c> Logic<'c, bool> for bool {
    type Output = bool;
    fn and(self, _: Kx<'c>, rhs: impl FnOnce() -> bool) -> bool {
        self && rhs()
    }
    fn or(self, _: Kx<'c>, rhs: impl FnOnce() -> bool) -> bool {
        self || rhs()
    }
}
impl<'c> Logic<'c, Scalar<'c, Mask>> for bool {
    type Output = Scalar<'c, Mask>;
    fn and(self, kx: Kx<'c>, rhs: impl FnOnce() -> Scalar<'c, Mask>) -> Scalar<'c, Mask> {
        // `false && x` does not evaluate `x`.
        if self { rhs() } else { kx.bool(false) }
    }
    fn or(self, kx: Kx<'c>, rhs: impl FnOnce() -> Scalar<'c, Mask>) -> Scalar<'c, Mask> {
        if self { kx.bool(true) } else { rhs() }
    }
}
impl<'c> Logic<'c, Scalar<'c, Mask>> for Scalar<'c, Mask> {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn and(self, _: Kx<'c>, rhs: impl FnOnce() -> Scalar<'c, Mask>) -> Scalar<'c, Mask> {
        match self.known() {
            Some(false) => self,
            _ => self & rhs(),
        }
    }
    #[track_caller]
    fn or(self, _: Kx<'c>, rhs: impl FnOnce() -> Scalar<'c, Mask>) -> Scalar<'c, Mask> {
        match self.known() {
            Some(true) => self,
            _ => self | rhs(),
        }
    }
}
impl<'c> Logic<'c, bool> for Scalar<'c, Mask> {
    type Output = Scalar<'c, Mask>;
    #[track_caller]
    fn and(self, kx: Kx<'c>, rhs: impl FnOnce() -> bool) -> Scalar<'c, Mask> {
        match self.known() {
            Some(false) => self,
            _ => self & kx.bool(rhs()),
        }
    }
    #[track_caller]
    fn or(self, kx: Kx<'c>, rhs: impl FnOnce() -> bool) -> Scalar<'c, Mask> {
        match self.known() {
            Some(true) => self,
            _ => self | kx.bool(rhs()),
        }
    }
}

/// `a && b`.
#[track_caller]
pub fn and<'c, A: Logic<'c, B>, B>(kx: Kx<'c>, a: A, b: impl FnOnce() -> B) -> A::Output {
    a.and(kx, b)
}
/// `a || b`.
#[track_caller]
pub fn or<'c, A: Logic<'c, B>, B>(kx: Kx<'c>, a: A, b: impl FnOnce() -> B) -> A::Output {
    a.or(kx, b)
}
