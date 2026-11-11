//! The build context: the `tpu-kernel` builder behind a shared handle, and the first error.

use std::cell::{Cell, RefCell};
use std::panic::Location;

use tpu_kernel::{Args, Kernel, KernelBuilder, KernelDef, KernelError};

use crate::kind::Kind;

/// A failed operation and where the kernel source asked for it.
#[derive(Debug, thiserror::Error)]
pub enum KilnError {
    /// An operation was refused by the builder (shape, dtype or target limit).
    #[error("{location}: {error}")]
    Op {
        /// What the builder said.
        error: KernelError,
        /// The line of the kernel that wrote the operation.
        location: &'static Location<'static>,
    },
    /// An operand does not have the kind its handle was declared with.
    #[error("{location}: operand {index} is {actual}, not a {expected} tile")]
    Declared {
        /// The operand's index.
        index: usize,
        /// The kind the kernel body asked for.
        expected: &'static str,
        /// The operand's dtype.
        actual: tpu_types::DType,
        /// The line of the kernel that asked.
        location: &'static Location<'static>,
    },
    /// An operation was recorded while another was running: a tile of an enclosing scope was
    /// used inside `Kx::raw`.
    #[error(
        "{location}: a tile of the kernel was used inside a raw region (use the region's own context)"
    )]
    Reentrant {
        /// The line of the kernel that wrote the operation.
        location: &'static Location<'static>,
    },
    /// A buffer or a semaphore was used while a DMA still owned it (not waited for yet, or
    /// dropped without a wait).
    #[error("{location}: the buffer or the semaphore belongs to a DMA that was not waited for")]
    InFlight {
        /// The line that used it.
        location: &'static Location<'static>,
    },
    /// A DMA was waited for in another region than the one that started it.
    #[error("{waited}: the DMA started at {started} is waited for in another region")]
    DmaScope {
        /// The line that started it.
        started: &'static Location<'static>,
        /// The line that waited for it.
        waited: &'static Location<'static>,
    },
    /// A semaphore of a grid was asked for twice: two handles would be one semaphore.
    #[error(
        "{location}: semaphore {index:?} of the grid was already taken; keep its handle and reuse it after the wait"
    )]
    SemaphoreTaken {
        /// The position in the grid.
        index: Vec<i32>,
        /// The line that asked again.
        location: &'static Location<'static>,
    },
    /// A semaphore of a grid was asked for at a computed position with the checked form.
    #[error(
        "{location}: the position in the grid is computed by the kernel; use `at_computed`, which does not check that two handles differ"
    )]
    SemaphoreComputed {
        /// The line that asked.
        location: &'static Location<'static>,
    },
    /// A DMA was dropped without being waited for.
    #[error("{location}: the DMA started here is never waited for")]
    Unawaited {
        /// The line that started it.
        location: &'static Location<'static>,
    },
    /// A `while` whose condition is true when the kernel is built never ends.
    #[error(
        "{location}: this `while` loop never ends: its condition is true when the kernel is built"
    )]
    NeverEnds {
        /// The line of the loop.
        location: &'static Location<'static>,
    },
    /// A value was used outside the region that defined it (or in the other arm of an `if`).
    #[error("{used}: a value defined in the region opened at {opened} is used outside it")]
    Escaped {
        /// The line that opened the region the value belongs to.
        opened: &'static Location<'static>,
        /// The line that used it.
        used: &'static Location<'static>,
    },
    /// A loop's body gives back a value that differs from the one it was given.
    #[error("{location}: loop carry {index} was {expected} and the body gives {actual}")]
    Carry {
        /// The position in the carried values.
        index: usize,
        /// What the carry was when the loop started.
        expected: String,
        /// What the body gave back.
        actual: String,
        /// The line of the loop.
        location: &'static Location<'static>,
    },
    /// The kernel could not be declared or recorded.
    #[error(transparent)]
    Kernel(#[from] KernelError),
}

/// Refuses operand `index`, of `dtype`, unless `dtype` is of kind `K`.
#[track_caller]
pub(crate) fn check_declared<K: Kind>(
    dtype: tpu_types::DType,
    index: usize,
) -> Result<(), KilnError> {
    if K::admits(dtype) {
        return Ok(());
    }
    Err(KilnError::Declared {
        index,
        expected: K::NAME,
        actual: dtype,
        location: Location::caller(),
    })
}

/// The part of a builder the frontend needs, with the builder's lifetime erased: a
/// `KernelBuilder<'a>` is invariant in `'a`, which would otherwise leak into every tile type.
pub(crate) trait Host {
    fn run(&mut self, f: &mut dyn FnMut(&mut KernelBuilder<'_>));
}

impl Host for KernelBuilder<'_> {
    fn run(&mut self, f: &mut dyn FnMut(&mut KernelBuilder<'_>)) {
        f(self);
    }
}

pub(crate) trait Backend {
    fn run(&self, f: &mut dyn FnMut(&mut KernelBuilder<'_>));
    fn failed(&self) -> bool;
    fn fail(&self, error: KilnError);
    /// Records an error that only counts when nothing else failed: the report of a value that
    /// was dropped, which a `?` leaving the body also causes.
    fn fail_late(&self, error: KilnError);
    /// The scope new values belong to.
    fn scope(&self) -> u32;
    fn is_open(&self, scope: u32) -> bool;
    fn opened_at(&self, scope: u32) -> &'static Location<'static>;
    /// Makes `builder` the one operations are recorded on, in a new scope opened at `at`;
    /// returns the scope and whether an operation was running.
    fn enter(
        &self,
        builder: *mut KernelBuilder<'static>,
        at: &'static Location<'static>,
    ) -> (u32, bool);
    fn leave(&self, scope: u32, was_busy: bool);
}

/// The context of one kernel: the builder, the first error and the regions being recorded.
///
/// `tpu-kernel` records a region by calling a closure with the builder of the region (it is
/// the same builder, positioned inside it). While that closure runs, the typed body must
/// record on it, and on tiles of the enclosing regions it captured, through the one `Kx`:
/// `inner` is the stack of the builders of the regions open, and operations go to the top.
/// `scopes` tags what is defined where: a value is usable while the scope that defined it is
/// open (`formal/KilnRegions.lean`: `no_escape`).
struct Cx<'b> {
    host: RefCell<&'b mut dyn Host>,
    failure: RefCell<Option<KilnError>>,
    late: RefCell<Option<KilnError>>,
    inner: RefCell<Vec<*mut KernelBuilder<'static>>>,
    /// The scopes open, innermost last; the kernel's own is 0.
    scopes: RefCell<Vec<u32>>,
    /// Where each scope was opened, by tag.
    sites: RefCell<Vec<&'static Location<'static>>>,
    /// Whether an operation is being recorded (the builder is in use).
    busy: Cell<bool>,
}

impl Backend for Cx<'_> {
    fn run(&self, f: &mut dyn FnMut(&mut KernelBuilder<'_>)) {
        // Refused when an operation is already running (`Kx::emit` then reports it).
        if self.busy.replace(true) {
            return;
        }
        let _idle = Idle(&self.busy, false);
        let top = self.inner.borrow().last().copied();
        match top {
            // SAFETY: `enter` pushed this pointer from the `&mut KernelBuilder` that
            // `tpu-kernel` handed to the region's closure, and `leave` pops it when that
            // closure ends (a guard, so on panic too): the builder is alive. No other
            // reference to it is used meanwhile: the closure uses only this stack, and
            // `busy` refuses an operation that starts while another one is running.
            Some(builder) => f(unsafe { &mut *builder }),
            None => {
                if let Ok(mut host) = self.host.try_borrow_mut() {
                    host.run(f);
                }
            }
        }
    }

    fn failed(&self) -> bool {
        self.failure.borrow().is_some()
    }

    fn fail(&self, error: KilnError) {
        let mut failure = self.failure.borrow_mut();
        if failure.is_none() {
            *failure = Some(error);
        }
    }

    fn fail_late(&self, error: KilnError) {
        let mut late = self.late.borrow_mut();
        if late.is_none() {
            *late = Some(error);
        }
    }

    fn scope(&self) -> u32 {
        self.scopes.borrow().last().copied().unwrap_or(0)
    }

    fn is_open(&self, scope: u32) -> bool {
        self.scopes.borrow().contains(&scope)
    }

    fn opened_at(&self, scope: u32) -> &'static Location<'static> {
        self.sites.borrow()[scope as usize]
    }

    fn enter(
        &self,
        builder: *mut KernelBuilder<'static>,
        at: &'static Location<'static>,
    ) -> (u32, bool) {
        let mut sites = self.sites.borrow_mut();
        let scope = sites.len() as u32;
        sites.push(at);
        self.scopes.borrow_mut().push(scope);
        self.inner.borrow_mut().push(builder);
        (scope, self.busy.replace(false))
    }

    fn leave(&self, scope: u32, was_busy: bool) {
        self.inner.borrow_mut().pop();
        let mut scopes = self.scopes.borrow_mut();
        debug_assert_eq!(scopes.last(), Some(&scope));
        scopes.pop();
        self.busy.set(was_busy);
    }
}

/// Sets a flag to `value` when dropped.
struct Idle<'a>(&'a Cell<bool>, bool);

impl Drop for Idle<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// Closes a region on every path out of its body.
struct Region<'c> {
    backend: &'c dyn Backend,
    scope: u32,
    was_busy: bool,
}

impl Drop for Region<'_> {
    fn drop(&mut self) {
        self.backend.leave(self.scope, self.was_busy);
    }
}

/// The handle every tile carries: operations are recorded through it.
///
/// After the first refused operation the kernel is poisoned: later operations record
/// nothing and return poisoned tiles, so the first error, with the line that caused
/// it, is the one [`build`] returns.
#[derive(Clone, Copy)]
pub struct Kx<'c> {
    backend: &'c dyn Backend,
    /// `'c` is invariant: a tile of one kernel cannot be used in the context of another.
    brand: std::marker::PhantomData<fn(&'c ()) -> &'c ()>,
}

impl<'c> Kx<'c> {
    /// The scope new values belong to.
    pub(crate) fn scope(self) -> u32 {
        self.backend.scope()
    }

    /// Whether a value of `scope` can be used here; if not, the kernel is poisoned with the
    /// line that used it.
    #[track_caller]
    pub(crate) fn check_open(self, scope: u32) -> bool {
        if self.backend.is_open(scope) {
            return true;
        }
        if !self.backend.failed() {
            self.backend.fail(KilnError::Escaped {
                opened: self.backend.opened_at(scope),
                used: Location::caller(),
            });
        }
        false
    }

    /// Whether the kernel is poisoned.
    pub(crate) fn failed(self) -> bool {
        self.backend.failed()
    }

    /// Records `error` to report if the body ends without another one (see [`build`]).
    pub(crate) fn fail_late(self, error: KilnError) {
        self.backend.fail_late(error);
    }

    /// Poisons the kernel with `error`, if it is not poisoned yet.
    pub fn fail(self, error: KilnError) {
        self.backend.fail(error);
    }

    /// Runs `body`, a typed region, inside the region `tpu-kernel` is recording on `builder`:
    /// the operations of `body` go there, in a scope of their own opened at `at`. Called from
    /// the closure that `tpu-kernel` runs for the region.
    pub(crate) fn within<R>(
        self,
        builder: &mut KernelBuilder<'_>,
        at: &'static Location<'static>,
        body: impl FnOnce() -> R,
    ) -> R {
        // Only the lifetime of the pointee changes: `leave` removes the pointer before the
        // builder's own lifetime ends.
        let pointer = std::ptr::from_mut(builder).cast::<KernelBuilder<'static>>();
        let (scope, was_busy) = self.backend.enter(pointer, at);
        let _region = Region { backend: self.backend, scope, was_busy };
        body()
    }

    /// Records one `tpu-kernel` operation; `None` when it failed now or earlier.
    #[track_caller]
    pub(crate) fn emit<R>(
        self,
        f: impl FnOnce(&mut KernelBuilder<'_>) -> Result<R, KernelError>,
    ) -> Option<R> {
        if self.backend.failed() {
            return None;
        }
        let location = Location::caller();
        let (mut f, mut out) = (Some(f), None);
        self.backend.run(&mut |b| {
            if let Some(f) = f.take() {
                out = Some(f(b));
            }
        });
        match out {
            Some(Ok(value)) => Some(value),
            Some(Err(error)) => {
                self.backend.fail(KilnError::Op { error, location });
                None
            }
            None => {
                self.backend.fail(KilnError::Reentrant { location });
                None
            }
        }
    }

    /// Runs `f` on the `tpu-kernel` builder: the escape hatch for what the typed surface
    /// does not cover yet. What it returns is the caller's to type.
    #[track_caller]
    pub fn raw<R>(
        self,
        f: impl FnOnce(&mut KernelBuilder<'_>) -> Result<R, KernelError>,
    ) -> Option<R> {
        self.emit(f)
    }
}

impl From<KilnError> for KernelError {
    /// The error `tpu-kernel` callers see: the builder's own, without the line of the kernel
    /// (the caller's error type has nowhere to keep it).
    fn from(error: KilnError) -> Self {
        match error {
            KilnError::Op { error, .. } | KilnError::Kernel(error) => error,
            other => KernelError::Operand(other.to_string()),
        }
    }
}

/// Runs `body` with typed tiles recorded into an existing `tpu-kernel` builder: the way a
/// kernel written with raw tiles calls a helper written with typed ones. Returns the first
/// error of any operation `body` recorded.
#[track_caller]
pub fn with_builder<R>(
    builder: &mut KernelBuilder<'_>,
    body: impl FnOnce(Kx<'_>) -> R,
) -> Result<R, KilnError> {
    let (out, failure, _late) = record(builder, body, Location::caller());
    match failure {
        Some(error) => Err(error),
        None => Ok(out),
    }
}

/// Runs `body` in a fresh context on `builder`; returns its value, the first error recorded, and
/// the first late error (a DMA dropped without a wait).
fn record<R>(
    builder: &mut KernelBuilder<'_>,
    body: impl FnOnce(Kx<'_>) -> R,
    at: &'static Location<'static>,
) -> (R, Option<KilnError>, Option<KilnError>) {
    let cx = Cx {
        host: RefCell::new(builder),
        failure: RefCell::new(None),
        late: RefCell::new(None),
        inner: RefCell::new(Vec::new()),
        scopes: RefCell::new(vec![0]),
        sites: RefCell::new(vec![at]),
        busy: Cell::new(false),
    };
    let out = body(Kx { backend: &cx, brand: std::marker::PhantomData });
    (out, cx.failure.take(), cx.late.take())
}

/// Records `def` with `body`, which receives the context and the operand handles of
/// the kernel; returns the first error of the body or of any operation in it. A DMA the body
/// dropped without a wait is reported only when nothing else failed.
#[track_caller]
pub fn build(
    def: KernelDef,
    body: impl FnOnce(Kx<'_>, &mut Args) -> Result<(), KilnError>,
) -> Result<Kernel, KilnError> {
    let at = Location::caller();
    let stash = RefCell::new(None);
    let built = def.build(|builder, args| {
        let (out, failure, late) = record(builder, |kx| body(kx, args), at);
        let error = match (failure, out) {
            (Some(error), _) | (None, Err(error)) => Some(error),
            (None, Ok(())) => late,
        };
        match error {
            None => Ok(()),
            Some(error) => {
                *stash.borrow_mut() = Some(error);
                Err(KernelError::Operand("the kernel body failed".to_owned()))
            }
        }
    });
    built.map_err(|error| stash.take().unwrap_or(KilnError::Kernel(error)))
}
