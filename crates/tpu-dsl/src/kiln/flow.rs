//! Device loops and branches, which `#[kiln::kernel]` writes as Rust `for`,
//! `while`, `if` and `match`, and the traits that make one syntax a Rust
//! computation or a device one depending on the types: a `bool` condition
//! picks a branch while the kernel is built, a `Scalar<bool>` records an
//! `scf.if`.
use tpu_kernel::Comparison;

use super::ir::{Instruction, Operand, Region};
use super::scalar::{Scalar, ScalarType};
use super::{Element, Result, Scope, Tile, error};

mod sealed {
    pub trait Sealed {}
}

/// Values that can change inside a device loop or branch: tiles, `i32` and
/// `f32` [`Scalar`]s, and tuples of them. A known scalar becomes a device
/// value when it is carried.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot change inside a device loop or branch",
    label = "assigned in a device loop or branch, or the value of a device `if`",
    note = "only tiles and `kiln::Scalar<i32>` / `Scalar<f32>` (and tuples of them) are computed on \
            the TPU: start a counter as `Scalar::from(0)`, or put `#[unroll]` on the loop to repeat \
            its body while the kernel is built"
)]
pub trait Carry<'k>: Copy + sealed::Sealed {
    /// Appends the ids of the values, recording the known ones as constants.
    #[doc(hidden)]
    fn ids(self, scope: &'k Scope<'k>, ids: &mut Vec<usize>) -> Result<()>;
    /// The same structure, with the values `ids` gives.
    #[doc(hidden)]
    fn with(self, scope: &'k Scope<'k>, ids: &mut dyn Iterator<Item = usize>) -> Self;
    /// The scope of the first value computed on the device.
    #[doc(hidden)]
    fn scope(self) -> Option<&'k Scope<'k>>;
}

impl<T: Element, const R: usize, const C: usize> sealed::Sealed for Tile<'_, T, R, C> {}
impl<'k, T: Element, const R: usize, const C: usize> Carry<'k> for Tile<'k, T, R, C> {
    fn ids(self, scope: &'k Scope<'k>, ids: &mut Vec<usize>) -> Result<()> {
        scope.same(self.scope)?;
        ids.push(self.value);
        Ok(())
    }
    fn with(self, _: &'k Scope<'k>, ids: &mut dyn Iterator<Item = usize>) -> Self {
        Tile::new(self.scope, ids.next().unwrap_or(self.value))
    }
    fn scope(self) -> Option<&'k Scope<'k>> {
        Some(self.scope)
    }
}

macro_rules! carry_scalar {
    ($t:ty) => {
        impl sealed::Sealed for Scalar<'_, $t> {}
        impl<'k> Carry<'k> for Scalar<'k, $t> {
            fn ids(self, scope: &'k Scope<'k>, ids: &mut Vec<usize>) -> Result<()> {
                ids.push(self.id(scope)?);
                Ok(())
            }
            fn with(self, scope: &'k Scope<'k>, ids: &mut dyn Iterator<Item = usize>) -> Self {
                ids.next().map_or(self, |id| Scalar::device(scope, id))
            }
            fn scope(self) -> Option<&'k Scope<'k>> {
                self.device_scope()
            }
        }
    };
}
carry_scalar!(i32);
carry_scalar!(f32);

impl sealed::Sealed for () {}
impl<'k> Carry<'k> for () {
    fn ids(self, _: &'k Scope<'k>, _: &mut Vec<usize>) -> Result<()> {
        Ok(())
    }
    fn with(self, _: &'k Scope<'k>, _: &mut dyn Iterator<Item = usize>) -> Self {}
    fn scope(self) -> Option<&'k Scope<'k>> {
        None
    }
}

macro_rules! carry_tuple {
    ($($name:ident),+) => {
        impl<$($name: sealed::Sealed),+> sealed::Sealed for ($($name,)+) {}
        impl<'k, $($name: Carry<'k>),+> Carry<'k> for ($($name,)+) {
            #[allow(non_snake_case)]
            fn ids(self, scope: &'k Scope<'k>, ids: &mut Vec<usize>) -> Result<()> {
                let ($($name,)+) = self;
                $($name.ids(scope, ids)?;)+
                Ok(())
            }
            #[allow(non_snake_case)]
            fn with(self, scope: &'k Scope<'k>, ids: &mut dyn Iterator<Item = usize>) -> Self {
                let ($($name,)+) = self;
                ($($name.with(scope, ids),)+)
            }
            #[allow(non_snake_case)]
            fn scope(self) -> Option<&'k Scope<'k>> {
                let ($($name,)+) = self;
                None$(.or_else(|| $name.scope()))+
            }
        }
    };
}
carry_tuple!(A);
carry_tuple!(A, B);
carry_tuple!(A, B, C);
carry_tuple!(A, B, C, D);
carry_tuple!(A, B, C, D, E);
carry_tuple!(A, B, C, D, E, F);
carry_tuple!(A, B, C, D, E, F, G);
carry_tuple!(A, B, C, D, E, F, G, H);
carry_tuple!(A, B, C, D, E, F, G, H, I);
carry_tuple!(A, B, C, D, E, F, G, H, I, J);
carry_tuple!(A, B, C, D, E, F, G, H, I, J, K);
carry_tuple!(A, B, C, D, E, F, G, H, I, J, K, L);

/// Values that know the build scope they belong to: tiles, device scalars,
/// operands and the scope itself. `#[kiln::function]` takes the scope of
/// its device loops from its parameters of these types.
pub trait Scoped<'k> {
    /// The scope, if this value has one (a known scalar has none).
    fn scope(&self) -> Option<&'k Scope<'k>>;
}
impl<'k, T: Element, const R: usize, const C: usize> Scoped<'k> for Tile<'k, T, R, C> {
    fn scope(&self) -> Option<&'k Scope<'k>> {
        Some(self.scope)
    }
}
impl<'k, T: ScalarType> Scoped<'k> for Scalar<'k, T> {
    fn scope(&self) -> Option<&'k Scope<'k>> {
        self.device_scope()
    }
}
impl<'k> Scoped<'k> for &'k Scope<'k> {
    fn scope(&self) -> Option<&'k Scope<'k>> {
        Some(self)
    }
}
impl<'k, T: Scoped<'k> + ?Sized> Scoped<'k> for &T {
    fn scope(&self) -> Option<&'k Scope<'k>> {
        (**self).scope()
    }
}
impl<'k, T: Scoped<'k> + ?Sized> Scoped<'k> for &mut T {
    fn scope(&self) -> Option<&'k Scope<'k>> {
        (**self).scope()
    }
}

/// The scope a device loop is recorded in: the one given (that of a kernel,
/// or found in a function's parameters), else one of `found`.
fn resolve<'k>(
    given: Option<&'k Scope<'k>>,
    found: impl IntoIterator<Item = Option<&'k Scope<'k>>>,
) -> Result<&'k Scope<'k>> {
    given.or_else(|| found.into_iter().flatten().next()).ok_or_else(|| {
        error(
            "a device loop in a `#[kiln::function]` needs a build scope: give the function a \
             tile, an operand or a `&Scope` parameter",
        )
    })
}

/// Records `body` in a region of its own, and returns its value, its block
/// and the allocations written at its end.
fn record<'k, T>(
    scope: &'k Scope<'k>,
    body: impl FnOnce() -> Result<T>,
) -> Result<(T, Vec<Instruction>, Vec<bool>)> {
    let mark = scope.graph.borrow_mut().begin();
    let result = body();
    let ended = scope.graph.borrow_mut().end(mark);
    let value = result?;
    let (block, written) = ended?;
    Ok((value, block, written))
}

/// A region recorded from a closure, the value the closure returned, and
/// the allocations written at the region's end.
struct Recorded<T> {
    value: T,
    region: Region,
    written: Vec<bool>,
}

/// Records `body` with `value` rebuilt from `arguments`; the region yields
/// the value `body` returns.
fn record_carry<'k, S: Carry<'k>, T: Carry<'k>>(
    scope: &'k Scope<'k>,
    value: S,
    arguments: Vec<usize>,
    body: impl FnOnce(S) -> Result<T>,
) -> Result<Recorded<T>> {
    let ((value, yields), block, written) = record(scope, || {
        let next = body(value.with(scope, &mut arguments.iter().copied()))?;
        let mut yields = Vec::new();
        next.ids(scope, &mut yields)?;
        Ok((next, yields))
    })?;
    Ok(Recorded { value, region: Region { arguments, body: block, yields }, written })
}

fn fresh(scope: &Scope<'_>, count: usize) -> Vec<usize> {
    let mut graph = scope.graph.borrow_mut();
    (0..count).map(|_| graph.fresh()).collect()
}

fn ids<'k>(scope: &'k Scope<'k>, value: impl Carry<'k>) -> Result<Vec<usize>> {
    let mut ids = Vec::new();
    value.ids(scope, &mut ids)?;
    Ok(ids)
}

fn operand<'k>(scope: &'k Scope<'k>, value: Scalar<'k, i32>) -> Result<Operand> {
    Ok(match value.known() {
        Some(value) => Operand::Const(value),
        None => Operand::Value(value.id(scope)?),
    })
}

/// A bound or step of a device `for` loop.
#[diagnostic::on_unimplemented(
    message = "a device `for` loop counts with `i32`s, not `{Self}`",
    note = "bounds and steps are `i32`, `usize` or `kiln::Scalar<i32>`"
)]
pub trait Bound<'k> {
    #[doc(hidden)]
    fn bound(self) -> Result<Scalar<'k, i32>>;
}
impl<'k> Bound<'k> for i32 {
    fn bound(self) -> Result<Scalar<'k, i32>> {
        Ok(Scalar::from(self))
    }
}
impl<'k> Bound<'k> for usize {
    fn bound(self) -> Result<Scalar<'k, i32>> {
        i32::try_from(self)
            .map(Scalar::from)
            .map_err(|_| error(format!("the loop bound {self} does not fit an i32")))
    }
}
impl<'k> Bound<'k> for Scalar<'k, i32> {
    fn bound(self) -> Result<Scalar<'k, i32>> {
        Ok(self)
    }
}

/// `for index in lower..upper` (`..=` when `inclusive`) advancing by `step`,
/// as an `scf.for`: `body` is recorded once, with the index and `init` as
/// device values, and the result is the carry it returns.
pub fn for_loop<'k, S: Carry<'k>>(
    scope: Option<&'k Scope<'k>>,
    lower: impl Bound<'k>,
    upper: impl Bound<'k>,
    step: impl Bound<'k>,
    inclusive: bool,
    init: S,
    body: impl FnOnce(Scalar<'k, i32>, S) -> Result<S>,
) -> Result<S> {
    let (lower, mut upper, step) = (lower.bound()?, upper.bound()?, step.bound()?);
    if inclusive {
        upper = match upper.known() {
            Some(last) => Scalar::from(
                last.checked_add(1)
                    .ok_or_else(|| error(format!("the range ..={last} overflows i32")))?,
            ),
            None => upper + 1,
        };
    }
    if let Some(step) = step.known()
        && step <= 0
    {
        return Err(error(format!("a loop step must be positive, got {step}")));
    }
    let found = [lower, upper, step].map(Scalar::device_scope);
    let scope = resolve(scope, found.into_iter().chain([init.scope()]))?;
    // Writes in the body count after the loop only if it surely runs.
    let runs = matches!((lower.known(), upper.known()), (Some(l), Some(u)) if l < u);
    let (lower, upper, step) =
        (operand(scope, lower)?, operand(scope, upper)?, operand(scope, step)?);
    let init_ids = ids(scope, init)?;
    let index = scope.graph.borrow_mut().fresh();
    let arguments = fresh(scope, init_ids.len());
    let Recorded { value, mut region, written } =
        record_carry(scope, init, arguments, |current| {
            body(Scalar::device(scope, index), current)
        })?;
    region.arguments.insert(0, index);
    let results = fresh(scope, region.yields.len());
    let mut graph = scope.graph.borrow_mut();
    graph.push(Instruction::For {
        lower,
        upper,
        step,
        init: init_ids,
        body: region,
        results: results.clone(),
    });
    if runs {
        graph.restore(&written);
    }
    drop(graph);
    Ok(value.with(scope, &mut results.into_iter()))
}

/// The condition of `if`: a `bool` picks the branch while the kernel is
/// built, a `Scalar<bool>` computed on the TPU records an `scf.if`.
#[diagnostic::on_unimplemented(
    message = "`if` needs a `bool` or a `kiln::Scalar<bool>`, not `{Self}`",
    note = "when the condition is a `Scalar<bool>` computed on the TPU, both branches are \
            recorded, so their value and the variables they assign must be tiles or \
            `Scalar<i32>` / `Scalar<f32>`"
)]
pub trait Branch<'k, R, S> {
    #[doc(hidden)]
    fn branch(
        self,
        scope: Option<&'k Scope<'k>>,
        state: S,
        arms: impl FnMut(bool, S) -> Result<(R, S)>,
    ) -> Result<(R, S)>;
}
impl<'k, R, S> Branch<'k, R, S> for bool {
    fn branch(
        self,
        _: Option<&'k Scope<'k>>,
        state: S,
        mut arms: impl FnMut(bool, S) -> Result<(R, S)>,
    ) -> Result<(R, S)> {
        arms(self, state)
    }
}
impl<'k, R: Carry<'k>, S: Carry<'k>> Branch<'k, R, S> for Scalar<'k, bool> {
    fn branch(
        self,
        scope: Option<&'k Scope<'k>>,
        state: S,
        mut arms: impl FnMut(bool, S) -> Result<(R, S)>,
    ) -> Result<(R, S)> {
        if let Some(condition) = self.known() {
            return arms(condition, state);
        }
        // A device condition knows its scope.
        let scope = resolve(self.device_scope(), [scope])?;
        let condition = self.id(scope)?;
        let then = record_carry(scope, state, Vec::new(), |state| arms(true, state))?;
        let otherwise = record_carry(scope, state, Vec::new(), |state| arms(false, state))?;
        let results = fresh(scope, then.region.yields.len());
        // A write counts after the branch when both arms make it.
        let written: Vec<bool> =
            then.written.iter().zip(&otherwise.written).map(|(a, b)| *a && *b).collect();
        let mut graph = scope.graph.borrow_mut();
        graph.push(Instruction::If {
            condition,
            then: then.region,
            otherwise: otherwise.region,
            results: results.clone(),
        });
        graph.restore(&written);
        drop(graph);
        Ok(then.value.with(scope, &mut results.into_iter()))
    }
}

/// `if condition { .. } else { .. }`: `arms(true, state)` or `arms(false,
/// state)` for a `bool`, both recorded in an `scf.if` for a device
/// condition. `state` holds the variables the branches assign; the result
/// is the branch's value and their new values.
pub fn branch<'k, C: Branch<'k, R, S>, R, S>(
    scope: Option<&'k Scope<'k>>,
    condition: C,
    state: S,
    arms: impl FnMut(bool, S) -> Result<(R, S)>,
) -> Result<(R, S)> {
    condition.branch(scope, state, arms)
}

/// `while condition { body }` as an `scf.while`: `condition` and `body`
/// are recorded once, with the carry as device values. A condition known
/// to be false gives `init`; one known to be true is an error.
pub fn while_loop<'k, S: Carry<'k>, C: Into<Scalar<'k, bool>>>(
    scope: Option<&'k Scope<'k>>,
    init: S,
    condition: impl FnOnce(S) -> Result<C>,
    body: impl FnOnce(S) -> Result<S>,
) -> Result<S> {
    let scope = resolve(scope, [init.scope()])?;
    let init_ids = ids(scope, init)?;
    let before = fresh(scope, init_ids.len());
    let (test, before_body, _) = record(scope, || {
        let test: Scalar<'k, bool> =
            condition(init.with(scope, &mut before.iter().copied()))?.into();
        Ok(test)
    })?;
    let test = match test.known() {
        Some(false) => return Ok(init),
        Some(true) => {
            return Err(error(
                "this `while` loop never ends: its condition is true when the kernel is built",
            ));
        }
        None => test.id(scope)?,
    };
    let after = fresh(scope, init_ids.len());
    let after = record_carry(scope, init, after, body)?;
    let results = fresh(scope, after.region.yields.len());
    scope.graph.borrow_mut().push(Instruction::While {
        init: init_ids,
        before: Region { arguments: before, body: before_body, yields: vec![test] },
        after: after.region,
        results: results.clone(),
    });
    Ok(after.value.with(scope, &mut results.into_iter()))
}

/// `==` and `!=` in a `#[kiln::kernel]`: a `bool` for Rust values, a
/// `Scalar<bool>` when a side is a [`Scalar`].
#[diagnostic::on_unimplemented(message = "cannot compare `{Self}` with `{Rhs}`")]
pub trait Equal<Rhs: ?Sized> {
    /// `bool` or `Scalar<bool>`.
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

/// `<`, `<=`, `>` and `>=` in a `#[kiln::kernel]`, like [`Equal`].
#[diagnostic::on_unimplemented(message = "cannot compare `{Self}` with `{Rhs}`")]
pub trait Order<Rhs: ?Sized> {
    /// `bool` or `Scalar<bool>`.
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

macro_rules! compare_scalars {
    ($trait:ident, $t:ty, $($method:ident: $comparison:ident, $fold:expr;)+) => {
        impl<'k> $trait<Scalar<'k, $t>> for Scalar<'k, $t> {
            type Output = Scalar<'k, bool>;
            $(fn $method(&self, rhs: &Scalar<'k, $t>) -> Scalar<'k, bool> {
                self.compare(*rhs, Comparison::$comparison, $fold)
            })+
        }
        impl<'k> $trait<$t> for Scalar<'k, $t> {
            type Output = Scalar<'k, bool>;
            $(fn $method(&self, rhs: &$t) -> Scalar<'k, bool> {
                self.compare(Scalar::from(*rhs), Comparison::$comparison, $fold)
            })+
        }
        impl<'k> $trait<Scalar<'k, $t>> for $t {
            type Output = Scalar<'k, bool>;
            $(fn $method(&self, rhs: &Scalar<'k, $t>) -> Scalar<'k, bool> {
                Scalar::from(*self).compare(*rhs, Comparison::$comparison, $fold)
            })+
        }
    };
}
macro_rules! equal {
    ($($t:ty),+) => {$(
        compare_scalars!(Equal, $t, equal: Eq, |a, b| a == b; not_equal: Ne, |a, b| a != b;);
    )+};
}
equal!(i32, f32, bool);
macro_rules! order {
    ($($t:ty),+) => {$(
        compare_scalars!(
            Order, $t,
            less: Lt, |a, b| a < b;
            less_equal: Le, |a, b| a <= b;
            greater: Gt, |a, b| a > b;
            greater_equal: Ge, |a, b| a >= b;
        );
    )+};
}
order!(i32, f32);

/// `a == b`.
pub fn eq<A: Equal<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.equal(b)
}
/// `a != b`.
pub fn ne<A: Equal<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.not_equal(b)
}
/// `a < b`.
pub fn lt<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.less(b)
}
/// `a <= b`.
pub fn le<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.less_equal(b)
}
/// `a > b`.
pub fn gt<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.greater(b)
}
/// `a >= b`.
pub fn ge<A: Order<B> + ?Sized, B: ?Sized>(a: &A, b: &B) -> A::Output {
    a.greater_equal(b)
}

/// `&&` and `||` in a `#[kiln::kernel]`: short-circuiting on `bool`s and
/// known scalars, both sides recorded otherwise.
#[diagnostic::on_unimplemented(message = "`&&` and `||` take `bool`s or `kiln::Scalar<bool>`s")]
pub trait Logic<Rhs> {
    /// `bool` or `Scalar<bool>`.
    type Output;
    /// `self && rhs()`.
    fn and(self, rhs: impl FnOnce() -> Rhs) -> Self::Output;
    /// `self || rhs()`.
    fn or(self, rhs: impl FnOnce() -> Rhs) -> Self::Output;
}
impl Logic<bool> for bool {
    type Output = bool;
    fn and(self, rhs: impl FnOnce() -> bool) -> bool {
        self && rhs()
    }
    fn or(self, rhs: impl FnOnce() -> bool) -> bool {
        self || rhs()
    }
}
impl<'k> Logic<Scalar<'k, bool>> for bool {
    type Output = Scalar<'k, bool>;
    fn and(self, rhs: impl FnOnce() -> Scalar<'k, bool>) -> Scalar<'k, bool> {
        if self { rhs() } else { Scalar::from(false) }
    }
    fn or(self, rhs: impl FnOnce() -> Scalar<'k, bool>) -> Scalar<'k, bool> {
        if self { Scalar::from(true) } else { rhs() }
    }
}
impl<'k, B: Into<Scalar<'k, bool>>> Logic<B> for Scalar<'k, bool> {
    type Output = Scalar<'k, bool>;
    fn and(self, rhs: impl FnOnce() -> B) -> Scalar<'k, bool> {
        match self.known() {
            Some(false) => self,
            Some(true) => rhs().into(),
            None => self & rhs().into(),
        }
    }
    fn or(self, rhs: impl FnOnce() -> B) -> Scalar<'k, bool> {
        match self.known() {
            Some(true) => self,
            Some(false) => rhs().into(),
            None => self | rhs().into(),
        }
    }
}

/// `a && b`.
pub fn and<A: Logic<B>, B>(a: A, b: impl FnOnce() -> B) -> A::Output {
    a.and(b)
}
/// `a || b`.
pub fn or<A: Logic<B>, B>(a: A, b: impl FnOnce() -> B) -> A::Output {
    a.or(b)
}
