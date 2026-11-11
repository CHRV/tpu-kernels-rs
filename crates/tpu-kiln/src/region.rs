//! Regions: `when`, `cond`, `for_range` and `while_loop` over the closures of `tpu-kernel`.
//!
//! A region body is an ordinary Rust closure that uses the same [`Kx`] and the tiles of the
//! enclosing regions it captured. Every value remembers the region that defined it, and an
//! operation refuses one whose region is closed (`formal/KilnRegions.lean`: `no_escape`);
//! what a region gives back goes through its result, a [`Carry`], whose kinds and ranks are
//! Rust types and whose dtype and dimensions are compared when the region ends (`region_sound`).

use std::panic::Location;

use tpu_kernel::{Carried, CmpIPredicate, KernelBuilder, KernelError, Pred, ScalarArg};

use crate::cx::{KilnError, Kx};
use crate::kind::{Data, Float, Int, Mask, UInt};
use crate::scalar::{Cond, Index, Repr, Scalar};
use crate::tile::Tile;

/// A carried value that is either a `tpu-kernel` value or a constant still to materialize.
#[doc(hidden)]
pub enum Lowered {
    /// A value the kernel computes.
    Value(Carried),
    /// An `i32` known while the kernel is built.
    Int(i32),
    /// An `f32` known while the kernel is built.
    Float(f32),
    /// A `u32` known while the kernel is built.
    UInt(u32),
}

impl Lowered {
    pub(crate) fn materialize(self, b: &mut KernelBuilder<'_>) -> Carried {
        match self {
            Lowered::Value(value) => value,
            Lowered::Int(value) => Carried::Scalar(b.constant(value)),
            Lowered::Float(value) => Carried::Float(b.float_constant(value)),
            Lowered::UInt(value) => Carried::Unsigned(b.unsigned_constant(value)),
        }
    }
}

mod sealed {
    /// The carries are a closed set: tiles and scalars of the data kinds, and tuples and
    /// arrays of them.
    pub trait Sealed {}
}

/// What a region gives back, or a loop carries: a tile or a scalar of a data kind (not a
/// mask), `()`, a tuple of up to twelve carries, or an array of them. Its kinds and ranks are
/// types, so a body that gives back another kind than it was given does not compile.
pub trait Carry<'c>: Copy + sealed::Sealed {
    /// Appends the values of `self` to `out`; `false` when one is poisoned or out of scope.
    #[doc(hidden)]
    #[track_caller]
    fn lower(self, out: &mut Vec<Lowered>) -> bool;

    /// Rebuilds the carry from the values a region received or gave back.
    #[doc(hidden)]
    fn raise(kx: Kx<'c>, values: &mut dyn Iterator<Item = Carried>) -> Self;

    /// A carry that holds nothing, once the kernel is refused.
    #[doc(hidden)]
    fn poisoned(kx: Kx<'c>) -> Self;
}

impl<'c, const D: usize, K: Data> sealed::Sealed for Tile<'c, D, K> {}

impl<'c, const D: usize, K: Data> Carry<'c> for Tile<'c, D, K> {
    fn lower(self, out: &mut Vec<Lowered>) -> bool {
        match self.live() {
            Some(raw) => {
                out.push(Lowered::Value(Carried::Tile(raw)));
                true
            }
            None => false,
        }
    }

    fn raise(kx: Kx<'c>, values: &mut dyn Iterator<Item = Carried>) -> Self {
        match values.next() {
            Some(Carried::Tile(raw)) => kx.wrap(raw),
            _ => Self::poisoned(kx),
        }
    }

    fn poisoned(kx: Kx<'c>) -> Self {
        Tile::wrap(kx, None)
    }
}

macro_rules! scalar_carry {
    ($kind:ident, $variant:ident, $known:ident) => {
        impl<'c> sealed::Sealed for Scalar<'c, $kind> {}

        impl<'c> Carry<'c> for Scalar<'c, $kind> {
            fn lower(self, out: &mut Vec<Lowered>) -> bool {
                match self.checked() {
                    Repr::Known(value) => {
                        out.push(Lowered::$known(value));
                        true
                    }
                    Repr::Device(raw, _) => {
                        out.push(Lowered::Value(Carried::$variant(raw)));
                        true
                    }
                    Repr::Poisoned => false,
                }
            }

            fn raise(kx: Kx<'c>, values: &mut dyn Iterator<Item = Carried>) -> Self {
                match values.next() {
                    Some(Carried::$variant(raw)) => kx.scalar::<$kind>(raw),
                    _ => Self::poisoned(kx),
                }
            }

            fn poisoned(kx: Kx<'c>) -> Self {
                Scalar { kx, repr: Repr::Poisoned }
            }
        }
    };
}
scalar_carry!(Int, Scalar, Int);
scalar_carry!(Float, Float, Float);
scalar_carry!(UInt, Unsigned, UInt);

impl sealed::Sealed for () {}

impl<'c> Carry<'c> for () {
    fn lower(self, _out: &mut Vec<Lowered>) -> bool {
        true
    }

    fn raise(_kx: Kx<'c>, _values: &mut dyn Iterator<Item = Carried>) -> Self {}

    fn poisoned(_kx: Kx<'c>) -> Self {}
}

macro_rules! tuple_carry {
    ($($name:ident),+) => {
        impl<$($name: sealed::Sealed),+> sealed::Sealed for ($($name,)+) {}

        impl<'c, $($name: Carry<'c>),+> Carry<'c> for ($($name,)+) {
            #[allow(non_snake_case)]
            fn lower(self, out: &mut Vec<Lowered>) -> bool {
                let ($($name,)+) = self;
                // Every component is lowered: each reports its own refusal.
                let mut all = true;
                $(all &= $name.lower(out);)+
                all
            }

            fn raise(kx: Kx<'c>, values: &mut dyn Iterator<Item = Carried>) -> Self {
                ($($name::raise(kx, values),)+)
            }

            fn poisoned(kx: Kx<'c>) -> Self {
                ($($name::poisoned(kx),)+)
            }
        }
    };
}
tuple_carry!(A);
tuple_carry!(A, B);
tuple_carry!(A, B, C);
tuple_carry!(A, B, C, D);
tuple_carry!(A, B, C, D, E);
tuple_carry!(A, B, C, D, E, F);
tuple_carry!(A, B, C, D, E, F, G);
tuple_carry!(A, B, C, D, E, F, G, H);
tuple_carry!(A, B, C, D, E, F, G, H, I);
tuple_carry!(A, B, C, D, E, F, G, H, I, J);
tuple_carry!(A, B, C, D, E, F, G, H, I, J, K);
tuple_carry!(A, B, C, D, E, F, G, H, I, J, K, L);

impl<C: sealed::Sealed, const N: usize> sealed::Sealed for [C; N] {}

impl<'c, C: Carry<'c>, const N: usize> Carry<'c> for [C; N] {
    fn lower(self, out: &mut Vec<Lowered>) -> bool {
        let mut all = true;
        for item in self {
            all &= item.lower(out);
        }
        all
    }

    fn raise(kx: Kx<'c>, values: &mut dyn Iterator<Item = Carried>) -> Self {
        std::array::from_fn(|_| C::raise(kx, values))
    }

    fn poisoned(kx: Kx<'c>) -> Self {
        std::array::from_fn(|_| C::poisoned(kx))
    }
}

/// How a carried value looks to the builder, to compare what a loop starts with and what its
/// body gives back.
pub(crate) fn describe(b: &KernelBuilder<'_>, value: &Carried) -> String {
    match value {
        Carried::Tile(tile) => format!("a {} tile of {:?}", tile.dtype(), b.dims(*tile)),
        Carried::Scalar(_) => "an i32 scalar".to_owned(),
        Carried::Float(_) => "an f32 scalar".to_owned(),
        Carried::Unsigned(_) => "a u32 scalar".to_owned(),
    }
}

/// The values a loop starts with, materialized, and how each looks to the
/// builder (to compare with what the body gives back).
pub(crate) fn start_carry(
    b: &mut KernelBuilder<'_>,
    lowered: Vec<Lowered>,
) -> (Vec<Carried>, Vec<String>) {
    let init: Vec<Carried> = lowered.into_iter().map(|l| l.materialize(b)).collect();
    let shape = init.iter().map(|value| describe(b, value)).collect();
    (init, shape)
}

impl<'c> Kx<'c> {
    /// What a region's closure gives `tpu-kernel` once the body ran: refused
    /// when an operation of the body was.
    pub(crate) fn region_done(self) -> Result<(), KernelError> {
        if self.failed() { Err(Self::refused()) } else { Ok(()) }
    }

    /// The carry the values a region gave back make, poisoned without them.
    pub(crate) fn carry<C: Carry<'c>>(self, values: Option<Vec<Carried>>) -> C {
        match values {
            Some(values) => C::raise(self, &mut values.into_iter()),
            None => C::poisoned(self),
        }
    }

    /// Lowers what a region gives back, materializing the constants, in the region.
    pub(crate) fn finish<C: Carry<'c>>(self, value: C) -> Result<Vec<Carried>, KernelError> {
        let mut lowered = Vec::new();
        if !value.lower(&mut lowered) {
            return Err(Self::refused());
        }
        let carried = self.emit(|b| Ok(lowered.into_iter().map(|l| l.materialize(b)).collect()));
        carried.ok_or_else(Self::refused)
    }

    /// Records one arm of a conditional, or one body of a loop.
    fn arm<C: Carry<'c>>(
        self,
        builder: &mut KernelBuilder<'_>,
        at: &'static Location<'static>,
        body: impl FnOnce() -> C,
    ) -> Result<Vec<Carried>, KernelError> {
        self.within(builder, at, || self.finish(body()))
    }

    /// Runs `body` when `condition` holds (`pl.when`). A condition known while the kernel is
    /// built chooses in Rust, and records nothing.
    ///
    /// The body can use the tiles of the enclosing regions; what it defines is usable inside it
    /// only, and a DMA started in it must be waited for in it.
    #[track_caller]
    pub fn when(self, condition: Scalar<'c, Mask>, body: impl FnOnce()) {
        let at = Location::caller();
        match condition.cond() {
            Cond::Known(true) => body(),
            Cond::Known(false) | Cond::Poisoned => {}
            Cond::Device(pred) => {
                self.emit(move |b| {
                    b.when(pred, |inner| {
                        self.within(inner, at, || {
                            body();
                            self.region_done()
                        })
                    })
                });
            }
        }
    }

    /// Runs `then` when `condition` holds and `otherwise` when it does not.
    #[track_caller]
    pub fn when_else(
        self,
        condition: Scalar<'c, Mask>,
        then: impl FnOnce(),
        otherwise: impl FnOnce(),
    ) {
        let at = Location::caller();
        match condition.cond() {
            Cond::Known(true) => then(),
            Cond::Known(false) => otherwise(),
            Cond::Poisoned => {}
            Cond::Device(pred) => {
                self.emit(move |b| {
                    b.when_else(
                        pred,
                        |inner| self.arm(inner, at, then).map(|_| ()),
                        |inner| self.arm(inner, at, otherwise).map(|_| ()),
                    )
                });
            }
        }
    }

    /// `then` when `condition` holds, `otherwise` when it does not (`lax.cond`): both give a
    /// carry of one type, and the result is the one that ran.
    #[track_caller]
    pub fn cond<C: Carry<'c>>(
        self,
        condition: Scalar<'c, Mask>,
        then: impl FnOnce() -> C,
        otherwise: impl FnOnce() -> C,
    ) -> C {
        let at = Location::caller();
        match condition.cond() {
            Cond::Known(true) => then(),
            Cond::Known(false) => otherwise(),
            Cond::Poisoned => C::poisoned(self),
            Cond::Device(pred) => {
                let arms = self.emit(move |b| {
                    b.cond_inferred(
                        pred,
                        |inner| self.arm(inner, at, then),
                        |inner| self.arm(inner, at, otherwise),
                    )
                });
                self.carry(arms)
            }
        }
    }

    /// `body(i, carry)` for `i` in `lower..upper` (`lax.fori_loop`), the carry going from
    /// each iteration to the next, starting from `init`; returns the last carry. The body is
    /// recorded once. For a loop that Rust unrolls, write a Rust `for`.
    #[track_caller]
    pub fn for_range<C: Carry<'c>>(
        self,
        lower: impl Into<Index<'c>>,
        upper: impl Into<Index<'c>>,
        init: C,
        body: impl FnOnce(Scalar<'c, Int>, C) -> C,
    ) -> C {
        self.for_step(lower, upper, 1, init, body)
    }

    /// [`Kx::for_range`] with `i` advancing by `step`, which must be positive (a constant step
    /// is checked, a computed one is the kernel's responsibility).
    #[track_caller]
    pub fn for_step<C: Carry<'c>>(
        self,
        lower: impl Into<Index<'c>>,
        upper: impl Into<Index<'c>>,
        step: impl Into<Index<'c>>,
        init: C,
        body: impl FnOnce(Scalar<'c, Int>, C) -> C,
    ) -> C {
        let at = Location::caller();
        let (lower, upper, step) = (lower.into().arg(), upper.into().arg(), step.into().arg());
        let mut lowered = Vec::new();
        let starts = init.lower(&mut lowered);
        let (Some(lower), Some(upper), Some(step), true) = (lower, upper, step, starts) else {
            return C::poisoned(self);
        };
        let results = self.emit(move |b| {
            let (init, shape) = start_carry(b, lowered);
            b.fori_loop_dynamic(lower, upper, step, init, |b, index, carried| {
                self.within(b, at, || {
                    let carry = C::raise(self, &mut carried.into_iter());
                    self.next_carry(&shape, body(self.scalar::<Int>(index), carry), at)
                })
            })
        });
        self.carry(results)
    }

    /// `body` as long as `condition` holds (`lax.while_loop`), carrying `init`; `condition`
    /// sees the carry before each iteration. Returns the carry for which it first fails.
    #[track_caller]
    pub fn while_loop<C: Carry<'c>>(
        self,
        init: C,
        condition: impl FnOnce(C) -> Scalar<'c, Mask>,
        body: impl FnOnce(C) -> C,
    ) -> C {
        let at = Location::caller();
        let mut lowered = Vec::new();
        if !init.lower(&mut lowered) {
            return C::poisoned(self);
        }
        let results = self.emit(move |b| {
            let (init, shape) = start_carry(b, lowered);
            b.while_loop(
                init,
                |b, carried| {
                    self.within(b, at, || {
                        let test = condition(C::raise(self, &mut carried.into_iter()));
                        self.predicate(test, at)
                    })
                },
                |b, carried| {
                    self.within(b, at, || {
                        let carry = C::raise(self, &mut carried.into_iter());
                        self.next_carry(&shape, body(carry), at)
                    })
                },
            )
        });
        self.carry(results)
    }

    /// The `tpu-kernel` predicate of a condition, materializing a known one.
    #[track_caller]
    fn predicate(
        self,
        test: Scalar<'c, Mask>,
        at: &'static Location<'static>,
    ) -> Result<Pred, KernelError> {
        match test.cond() {
            Cond::Device(pred) => Ok(pred),
            Cond::Known(true) => {
                self.fail(KilnError::NeverEnds { location: at });
                Err(Self::refused())
            }
            Cond::Known(false) => self
                .emit(|b| {
                    Ok(b.compare(ScalarArg::Const(0), CmpIPredicate::Ne, ScalarArg::Const(0)))
                })
                .ok_or_else(Self::refused),
            Cond::Poisoned => Err(Self::refused()),
        }
    }

    /// What the body of a loop gives back, lowered; the kernel is poisoned
    /// unless it is what the loop started with (`shape`).
    pub(crate) fn next_carry<C: Carry<'c>>(
        self,
        shape: &[String],
        next: C,
        at: &'static Location<'static>,
    ) -> Result<Vec<Carried>, KernelError> {
        let next = self.finish(next)?;
        let actual = self.emit(|b| Ok(next.iter().map(|v| describe(b, v)).collect::<Vec<_>>()));
        let actual = actual.ok_or_else(Self::refused)?;
        if let Some(index) = (0..shape.len()).find(|&i| actual.get(i) != Some(&shape[i])) {
            self.fail(KilnError::Carry {
                index,
                expected: shape[index].clone(),
                actual: actual.get(index).cloned().unwrap_or_else(|| "nothing".to_owned()),
                location: at,
            });
            return Err(Self::refused());
        }
        Ok(next)
    }
}
