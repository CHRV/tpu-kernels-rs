//! Scalars: values of the kernel that are not tiles, known while building or computed on the
//! device, with the kind of a tile element.

use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Mul, MulAssign, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};

use tpu_kernel::{
    Args, CmpIPredicate, FloatScalar, KernelError, Pred, Scalar as RawInt, ScalarArg, SmemRef,
    UScalar,
};

use crate::cx::{KilnError, Kx};
use crate::kind::{Float, Int, Kind, Mask, UInt};
use crate::tile::Tile;

/// A kind that has scalars: the element kinds and booleans. Each has one dtype.
pub trait ScalarKind: Kind {
    /// The Rust literal that stands for one value.
    type Lit: Copy;
    /// The `tpu-kernel` scalar a computed value of this kind is.
    type Dev: Copy;
}

impl ScalarKind for Int {
    type Lit = i32;
    type Dev = RawInt;
}
impl ScalarKind for UInt {
    type Lit = u32;
    type Dev = UScalar;
}
impl ScalarKind for Float {
    type Lit = f32;
    type Dev = FloatScalar;
}
impl ScalarKind for Mask {
    type Lit = bool;
    type Dev = Pred;
}

pub(crate) enum Repr<K: ScalarKind> {
    /// Known while the kernel is built: folded in Rust, and passed to `tpu-kernel` as a constant
    /// where it takes one, so that the constant is materialized where it is used.
    Known(K::Lit),
    /// Computed by the kernel, in the region of this scope.
    Device(K::Dev, u32),
    /// An operation was refused.
    Poisoned,
}

impl<K: ScalarKind> Clone for Repr<K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K: ScalarKind> Copy for Repr<K> {}

/// A scalar of kind `K`.
pub struct Scalar<'c, K: ScalarKind> {
    pub(crate) kx: Kx<'c>,
    pub(crate) repr: Repr<K>,
}

impl<K: ScalarKind> Clone for Scalar<'_, K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<K: ScalarKind> Copy for Scalar<'_, K> {}

impl<'c, K: ScalarKind> Scalar<'c, K> {
    pub(crate) fn device(kx: Kx<'c>, raw: Option<K::Dev>) -> Self {
        Self { kx, repr: raw.map_or(Repr::Poisoned, |raw| Repr::Device(raw, kx.scope())) }
    }

    /// The `tpu-kernel` scalar, when the kernel computes the value: what a raw region takes
    /// (`when`'s condition) or a raw helper receives.
    #[track_caller]
    pub fn device_value(self) -> Option<K::Dev> {
        match self.checked() {
            Repr::Device(raw, _) => Some(raw),
            Repr::Known(_) | Repr::Poisoned => None,
        }
    }

    /// The context the scalar was recorded in.
    pub fn kx(self) -> Kx<'c> {
        self.kx
    }

    /// The representation, poisoned when the region that computed the value is closed.
    #[track_caller]
    pub(crate) fn checked(self) -> Repr<K> {
        match self.repr {
            Repr::Device(_, scope) if !self.kx.check_open(scope) => Repr::Poisoned,
            repr => repr,
        }
    }

    /// The value, when it is known while the kernel is built.
    pub fn known(self) -> Option<K::Lit> {
        match self.repr {
            Repr::Known(value) => Some(value),
            Repr::Device(..) | Repr::Poisoned => None,
        }
    }
}

/// What a condition is: known while building (the branch is chosen by Rust), computed by the
/// device, or poisoned.
pub(crate) enum Cond {
    Known(bool),
    Device(Pred),
    Poisoned,
}

impl<'c> Scalar<'c, Mask> {
    #[track_caller]
    pub(crate) fn cond(self) -> Cond {
        match self.checked() {
            Repr::Known(value) => Cond::Known(value),
            Repr::Device(pred, _) => Cond::Device(pred),
            Repr::Poisoned => Cond::Poisoned,
        }
    }
}

impl<'c> Kx<'c> {
    /// Types a `tpu-kernel` scalar as computed by the kernel: the way a typed helper receives
    /// the scalars of raw code.
    pub fn scalar<K: ScalarKind>(self, raw: K::Dev) -> Scalar<'c, K> {
        Scalar { kx: self, repr: Repr::Device(raw, self.scope()) }
    }

    /// A boolean known while the kernel is built.
    pub fn bool(self, value: bool) -> Scalar<'c, Mask> {
        Scalar { kx: self, repr: Repr::Known(value) }
    }

    /// An `i32` constant materialized now, as a value of the kernel (a loop that carries one
    /// starts from it; [`Kx::int`] is folded in Rust and materialized where it is used).
    #[track_caller]
    pub fn constant(self, value: i32) -> Scalar<'c, Int> {
        Scalar::device(self, self.emit(|b| Ok(b.constant(value))))
    }

    /// An `i32` known while the kernel is built.
    pub fn int(self, value: i32) -> Scalar<'c, Int> {
        Scalar { kx: self, repr: Repr::Known(value) }
    }

    /// Index `axis` of the current grid point (`pl.program_id`).
    #[track_caller]
    pub fn program_id(self, axis: usize) -> Scalar<'c, Int> {
        Scalar::device(self, self.emit(|b| b.program_id(axis)))
    }
}

impl<'c> Scalar<'c, Int> {
    /// As an argument of `tpu-kernel`: a known value stays a constant.
    #[track_caller]
    pub(crate) fn arg(self) -> Option<ScalarArg> {
        match self.checked() {
            Repr::Known(value) => Some(ScalarArg::Const(value)),
            Repr::Device(raw, _) => Some(ScalarArg::Value(raw)),
            Repr::Poisoned => None,
        }
    }

    #[track_caller]
    fn combine(
        self,
        rhs: Self,
        fold: impl FnOnce(i32, i32) -> Option<i32>,
        emit: impl FnOnce(&mut tpu_kernel::KernelBuilder<'_>, ScalarArg, ScalarArg) -> RawInt,
    ) -> Self {
        if let (Repr::Known(a), Repr::Known(b)) = (self.repr, rhs.repr)
            && let Some(value) = fold(a, b)
        {
            return Self { kx: self.kx, repr: Repr::Known(value) };
        }
        let raw = match (self.arg(), rhs.arg()) {
            (Some(a), Some(b)) => self.kx.emit(|builder| Ok(emit(builder, a, b))),
            _ => None,
        };
        Self::device(self.kx, raw)
    }

    #[track_caller]
    fn compare(self, predicate: CmpIPredicate, rhs: Self) -> Scalar<'c, Mask> {
        // Known operands are compared in Rust: no operation, and a branch on the result is
        // chosen while the kernel is built.
        if let (Repr::Known(a), Repr::Known(b)) = (self.repr, rhs.repr) {
            let holds = match predicate {
                CmpIPredicate::Slt => a < b,
                CmpIPredicate::Sle => a <= b,
                CmpIPredicate::Sgt => a > b,
                CmpIPredicate::Sge => a >= b,
                CmpIPredicate::Eq => a == b,
                CmpIPredicate::Ne => a != b,
                _ => return self.compare_on_device(predicate, rhs),
            };
            return self.kx.bool(holds);
        }
        self.compare_on_device(predicate, rhs)
    }

    #[track_caller]
    fn compare_on_device(self, predicate: CmpIPredicate, rhs: Self) -> Scalar<'c, Mask> {
        let raw = match (self.arg(), rhs.arg()) {
            (Some(a), Some(b)) => self.kx.emit(|builder| Ok(builder.compare(a, predicate, b))),
            _ => None,
        };
        Scalar::device(self.kx, raw)
    }

    /// `self < rhs`.
    #[track_caller]
    pub fn lt(self, rhs: Self) -> Scalar<'c, Mask> {
        self.compare(CmpIPredicate::Slt, rhs)
    }

    /// `self <= rhs`.
    #[track_caller]
    pub fn le(self, rhs: Self) -> Scalar<'c, Mask> {
        self.compare(CmpIPredicate::Sle, rhs)
    }

    /// `self > rhs`.
    #[track_caller]
    pub fn gt(self, rhs: Self) -> Scalar<'c, Mask> {
        self.compare(CmpIPredicate::Sgt, rhs)
    }

    /// `self >= rhs`.
    #[track_caller]
    pub fn ge(self, rhs: Self) -> Scalar<'c, Mask> {
        self.compare(CmpIPredicate::Sge, rhs)
    }

    /// `self == rhs`.
    #[track_caller]
    pub fn eq_scalar(self, rhs: Self) -> Scalar<'c, Mask> {
        self.compare(CmpIPredicate::Eq, rhs)
    }

    /// `self != rhs`.
    #[track_caller]
    pub fn ne_scalar(self, rhs: Self) -> Scalar<'c, Mask> {
        self.compare(CmpIPredicate::Ne, rhs)
    }

    /// Tells Mosaic that the value is a multiple of `multiple` (`pl.multiple_of`), which
    /// dynamic offsets along the last two dimensions of a window need.
    #[track_caller]
    pub fn multiple_of(self, multiple: i32) -> Self {
        match self.checked() {
            Repr::Device(raw, _) => {
                Self::device(self.kx, self.kx.emit(|b| Ok(b.multiple_of(raw, multiple))))
            }
            Repr::Known(_) | Repr::Poisoned => self,
        }
    }

    /// A tile of the shape and type of `like` (an `s32` tile), filled with the scalar.
    #[track_caller]
    pub fn broadcast_like<const D: usize>(self, like: Tile<'c, D, Int>) -> Tile<'c, D, Int> {
        let raw = match (self.checked(), like.live()) {
            (Repr::Known(value), Some(like)) => self.kx.emit(|b| b.splat(f64::from(value), like)),
            (Repr::Device(raw, _), Some(like)) => self.kx.emit(|b| b.broadcast(raw, like)),
            _ => None,
        };
        Tile::wrap(self.kx, raw)
    }

    /// The scalar as an `f32`.
    #[track_caller]
    pub fn to_float(self) -> Scalar<'c, Float> {
        let raw = self.arg().and_then(|arg| self.kx.emit(|b| Ok(b.to_float(arg))));
        Scalar::device(self.kx, raw)
    }
}

impl<'c> Scalar<'c, Float> {
    /// A tile of the shape and type of `like` (an `f32` tile), filled with the scalar.
    #[track_caller]
    pub fn broadcast_like<const D: usize>(self, like: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
        let raw = match (self.checked(), like.live()) {
            (Repr::Known(value), Some(like)) => self.kx.emit(|b| b.splat(f64::from(value), like)),
            (Repr::Device(raw, _), Some(like)) => self.kx.emit(|b| b.broadcast_float(raw, like)),
            _ => None,
        };
        Tile::wrap(self.kx, raw)
    }
}

macro_rules! int_operators {
    ($($trait:ident, $method:ident, $emit:ident, |$a:ident, $b:ident| $fold:expr);+) => {$(
        impl<'c> $trait for Scalar<'c, Int> {
            type Output = Self;
            #[track_caller]
            fn $method(self, rhs: Self) -> Self {
                self.combine(rhs, |$a, $b| $fold, |builder, a, b| builder.$emit(a, b))
            }
        }
        impl<'c> $trait<i32> for Scalar<'c, Int> {
            type Output = Self;
            #[track_caller]
            fn $method(self, rhs: i32) -> Self {
                $trait::$method(self, self.kx.int(rhs))
            }
        }
        impl<'c> $trait<Scalar<'c, Int>> for i32 {
            type Output = Scalar<'c, Int>;
            #[track_caller]
            fn $method(self, rhs: Scalar<'c, Int>) -> Scalar<'c, Int> {
                $trait::$method(rhs.kx.int(self), rhs)
            }
        }
    )+};
}
// Known operands fold as `tpu-kernel` computes them: wrapping, and a division by zero is left
// to the device.
int_operators!(
    Add, add, iadd, |a, b| Some(a.wrapping_add(b));
    Sub, sub, isub, |a, b| Some(a.wrapping_sub(b));
    Mul, mul, imul, |a, b| Some(a.wrapping_mul(b));
    Div, div, idiv, |a, b| a.checked_div(b);
    Rem, rem, irem, |a, b| a.checked_rem(b)
);

// Bit operators: a known shift by 0..32 folds, any other known operands are left to the device
// (a shift by 32 or more is not defined the same way everywhere).
int_operators!(
    BitAnd, bitand, iand, |a, b| Some(a & b);
    BitOr, bitor, ior, |a, b| Some(a | b);
    BitXor, bitxor, ixor, |a, b| Some(a ^ b);
    Shl, shl, ishl, |a, b| u32::try_from(b).ok().and_then(|b| a.checked_shl(b));
    Shr, shr, ishr, |a, b| u32::try_from(b).ok().and_then(|b| a.checked_shr(b))
);

impl<'c> Scalar<'c, Int> {
    /// The smaller of two scalars (signed).
    #[track_caller]
    pub fn min(self, rhs: impl Into<Index<'c>>) -> Self {
        let rhs = rhs.into().scalar(self.kx);
        self.combine(rhs, |a, b| Some(a.min(b)), |builder, a, b| builder.imin(a, b))
    }

    /// The larger of two scalars (signed).
    #[track_caller]
    pub fn max(self, rhs: impl Into<Index<'c>>) -> Self {
        let rhs = rhs.into().scalar(self.kx);
        self.combine(rhs, |a, b| Some(a.max(b)), |builder, a, b| builder.imax(a, b))
    }
}

macro_rules! int_assign {
    ($($trait:ident, $method:ident, $op:ident, $fn:ident);+) => {$(
        impl<'c> $trait for Scalar<'c, Int> {
            #[track_caller]
            fn $method(&mut self, rhs: Self) {
                *self = $op::$fn(*self, rhs);
            }
        }
        impl<'c> $trait<i32> for Scalar<'c, Int> {
            #[track_caller]
            fn $method(&mut self, rhs: i32) {
                *self = $op::$fn(*self, rhs);
            }
        }
    )+};
}
int_assign!(
    AddAssign, add_assign, Add, add;
    SubAssign, sub_assign, Sub, sub;
    MulAssign, mul_assign, Mul, mul;
    DivAssign, div_assign, Div, div;
    RemAssign, rem_assign, Rem, rem;
    BitAndAssign, bitand_assign, BitAnd, bitand;
    BitOrAssign, bitor_assign, BitOr, bitor;
    BitXorAssign, bitxor_assign, BitXor, bitxor;
    ShlAssign, shl_assign, Shl, shl;
    ShrAssign, shr_assign, Shr, shr
);

/// An index into a scalar array: a position known now or computed.
#[derive(Clone, Copy)]
pub enum Index<'c> {
    /// A position known while the kernel is built.
    Known(i32),
    /// A position computed by the kernel.
    Scalar(Scalar<'c, Int>),
}

impl From<i32> for Index<'_> {
    fn from(position: i32) -> Self {
        Index::Known(position)
    }
}

impl<'c> From<Scalar<'c, Int>> for Index<'c> {
    fn from(scalar: Scalar<'c, Int>) -> Self {
        Index::Scalar(scalar)
    }
}

impl<'c> Index<'c> {
    /// The index as a scalar.
    pub(crate) fn scalar(self, kx: Kx<'c>) -> Scalar<'c, Int> {
        match self {
            Index::Known(position) => kx.int(position),
            Index::Scalar(scalar) => scalar,
        }
    }

    /// The index after this one, for an inclusive bound.
    #[track_caller]
    pub(crate) fn successor(self, kx: Kx<'c>) -> Self {
        match self {
            Index::Known(position) => match position.checked_add(1) {
                Some(next) => Index::Known(next),
                None => {
                    kx.fail(KilnError::Kernel(KernelError::Grid(format!(
                        "the range ..={position} overflows i32"
                    ))));
                    Index::Known(position)
                }
            },
            Index::Scalar(scalar) => Index::Scalar(scalar + 1),
        }
    }

    #[track_caller]
    pub(crate) fn arg(self) -> Option<ScalarArg> {
        match self {
            Index::Known(position) => Some(ScalarArg::Const(position)),
            Index::Scalar(scalar) => scalar.arg(),
        }
    }
}

/// An array in SMEM (scalar prefetch or an SMEM operand) of `D` dimensions holding scalars
/// of kind `K`.
#[derive(Clone, Copy)]
pub struct Smem<'c, const D: usize, K: ScalarKind> {
    kx: Kx<'c>,
    handle: SmemRef,
    /// The scope that holds the array: a `run_scoped` array is usable inside it only.
    scope: u32,
    kind: std::marker::PhantomData<K>,
}

impl<'c, const D: usize, K: ScalarKind> Smem<'c, D, K> {
    /// The context the array was opened in.
    pub fn kx(&self) -> Kx<'c> {
        self.kx
    }

    /// The `tpu-kernel` array, for raw code and DMAs.
    pub(crate) fn raw(&self) -> SmemRef {
        self.handle
    }

    pub(crate) fn new(kx: Kx<'c>, handle: SmemRef) -> Self {
        Self { kx, handle, scope: kx.scope(), kind: std::marker::PhantomData }
    }

    #[track_caller]
    fn arguments(&self, index: [Index<'c>; D]) -> Option<Vec<ScalarArg>> {
        let open = self.kx.check_open(self.scope);
        let arguments: Option<Vec<ScalarArg>> = index.iter().map(|i| i.arg()).collect();
        arguments.filter(|_| open)
    }
}

/// `&` and `|` on conditions: a known side decides or disappears (`false & x` is false,
/// `true & x` is `x`), two computed ones record an `arith.andi` / `arith.ori`.
macro_rules! mask_operator {
    ($trait:ident, $method:ident, $absorbing:expr, $known:expr, $emit:ident) => {
        impl<'c> $trait for Scalar<'c, Mask> {
            type Output = Self;
            #[track_caller]
            fn $method(self, rhs: Self) -> Self {
                match (self.checked(), rhs.checked()) {
                    (Repr::Poisoned, _) | (_, Repr::Poisoned) => {
                        Scalar { kx: self.kx, repr: Repr::Poisoned }
                    }
                    (Repr::Known(a), Repr::Known(b)) => self.kx.bool($known(a, b)),
                    (Repr::Known(a), Repr::Device(..)) => {
                        if a == $absorbing {
                            self.kx.bool(a)
                        } else {
                            rhs
                        }
                    }
                    (Repr::Device(..), Repr::Known(_)) => rhs.$method(self),
                    (Repr::Device(a, _), Repr::Device(b, _)) => {
                        Scalar::device(self.kx, self.kx.emit(|builder| Ok(builder.$emit(a, b))))
                    }
                }
            }
        }
    };
}
mask_operator!(BitAnd, bitand, false, |a: bool, b: bool| a & b, and);
mask_operator!(BitOr, bitor, true, |a: bool, b: bool| a | b, or);

impl<'c> Scalar<'c, Mask> {
    /// `self ? on_true : on_false`; a condition known while building chooses in Rust.
    #[track_caller]
    pub fn select(self, on_true: Scalar<'c, Int>, on_false: Scalar<'c, Int>) -> Scalar<'c, Int> {
        match self.cond() {
            Cond::Known(true) => on_true,
            Cond::Known(false) => on_false,
            Cond::Device(pred) => {
                let raw = match (on_true.arg(), on_false.arg()) {
                    (Some(t), Some(f)) => self.kx.emit(|b| Ok(b.select(pred, t, f))),
                    _ => None,
                };
                Scalar::device(self.kx, raw)
            }
            Cond::Poisoned => Scalar { kx: self.kx, repr: Repr::Poisoned },
        }
    }
}

impl<'c, const D: usize> Smem<'c, D, Int> {
    /// Stores `value` at `index`.
    #[track_caller]
    pub fn store(&self, index: [Index<'c>; D], value: Scalar<'c, Int>) {
        if let (Some(indices), Some(value)) = (self.arguments(index), value.arg()) {
            let handle = self.handle;
            self.kx.emit(|b| b.smem_store(&handle, &indices, value));
        }
    }
}

impl<'c, const D: usize> Smem<'c, D, Float> {
    /// Stores `value` at `index`.
    #[track_caller]
    pub fn store(&self, index: [Index<'c>; D], value: Scalar<'c, Float>) {
        let (indices, value) = (self.arguments(index), value.checked());
        if let (Some(indices), value @ (Repr::Known(_) | Repr::Device(..))) = (indices, value) {
            let handle = self.handle;
            self.kx.emit(|b| {
                let value = match value {
                    Repr::Known(v) => b.float_constant(v),
                    Repr::Device(raw, _) => raw,
                    Repr::Poisoned => return Ok(()),
                };
                b.smem_store_f32(&handle, &indices, value)
            });
        }
    }
}

impl<'c, const D: usize> Smem<'c, D, UInt> {
    /// Stores `value` at `index`.
    #[track_caller]
    pub fn store(&self, index: [Index<'c>; D], value: Scalar<'c, UInt>) {
        let (indices, value) = (self.arguments(index), value.checked());
        if let (Some(indices), value @ (Repr::Known(_) | Repr::Device(..))) = (indices, value) {
            let handle = self.handle;
            self.kx.emit(|b| {
                let value = match value {
                    Repr::Known(v) => b.unsigned_constant(v),
                    Repr::Device(raw, _) => raw,
                    Repr::Poisoned => return Ok(()),
                };
                b.smem_store_u32(&handle, &indices, value)
            });
        }
    }
}

macro_rules! smem_load {
    ($kind:ident, $method:ident) => {
        impl<'c, const D: usize> Smem<'c, D, $kind> {
            /// Element `index`.
            #[track_caller]
            pub fn load(&self, index: [Index<'c>; D]) -> Scalar<'c, $kind> {
                let handle = self.handle;
                let raw = self
                    .arguments(index)
                    .and_then(|arguments| self.kx.emit(|b| b.$method(&handle, &arguments)));
                Scalar::device(self.kx, raw)
            }
        }
    };
}
smem_load!(Int, smem_load);
smem_load!(UInt, smem_load_u32);
smem_load!(Float, smem_load_f32);

impl<'c> Kx<'c> {
    /// Types an SMEM array of `tpu-kernel`, of kind `K`.
    #[track_caller]
    pub fn wrap_smem<const D: usize, K: ScalarKind>(self, handle: SmemRef) -> Smem<'c, D, K> {
        match self.smem::<D, K>(Ok(handle), 0) {
            Ok(smem) => smem,
            Err(error) => {
                self.fail(error);
                Smem::new(self, handle)
            }
        }
    }

    /// Scalar-prefetch array `index` of the kernel.
    #[track_caller]
    pub(crate) fn smem<const D: usize, K: ScalarKind>(
        self,
        handle: Result<SmemRef, KernelError>,
        index: usize,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        let handle = handle?;
        if !K::admits(handle.dtype()) {
            return Err(KilnError::Declared {
                index,
                expected: K::NAME,
                actual: handle.dtype(),
                location: std::panic::Location::caller(),
            });
        }
        Ok(Smem::new(self, handle))
    }

    /// Opens scalar-prefetch array `index`.
    #[track_caller]
    pub fn prefetch<const D: usize, K: ScalarKind>(
        self,
        args: &Args,
        index: usize,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.smem(args.prefetch(index), index)
    }

    /// Opens SMEM input `index`.
    #[track_caller]
    pub fn smem_input<const D: usize, K: ScalarKind>(
        self,
        args: &Args,
        index: usize,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.smem(args.smem_input(index), index)
    }

    /// SMEM output `index`.
    #[track_caller]
    pub fn smem_output<const D: usize, K: ScalarKind>(
        self,
        args: &Args,
        index: usize,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.smem(args.smem_output(index), index)
    }

    /// SMEM scratch `index`, taken once.
    #[track_caller]
    pub fn take_smem<const D: usize, K: ScalarKind>(
        self,
        args: &mut Args,
        index: usize,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.smem(args.take_smem(index), index)
    }
}
