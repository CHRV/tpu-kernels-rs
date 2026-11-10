//! The build context: the `tpu-kernel` builder behind a shared handle, and the first error.

use std::cell::RefCell;
use std::panic::Location;

use tpu_kernel::{Args, Kernel, KernelBuilder, KernelDef, KernelError};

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
    /// The kernel could not be declared or recorded.
    #[error(transparent)]
    Kernel(#[from] KernelError),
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
}

struct Cx<'b> {
    host: RefCell<&'b mut dyn Host>,
    failure: RefCell<Option<KilnError>>,
}

impl Backend for Cx<'_> {
    fn run(&self, f: &mut dyn FnMut(&mut KernelBuilder<'_>)) {
        // The closures `Kx::emit` passes never emit: a nested borrow cannot happen.
        if let Ok(mut host) = self.host.try_borrow_mut() {
            host.run(f);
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
}

/// The handle every tile carries: operations are recorded through it.
///
/// After the first refused operation the kernel is poisoned: later operations record
/// nothing and return poisoned tiles, so the first error, with the line that caused
/// it, is the one [`build`] returns.
#[derive(Clone, Copy)]
pub struct Kx<'c> {
    backend: &'c dyn Backend,
}

impl Kx<'_> {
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
            None => None,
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
            declared @ KilnError::Declared { .. } => KernelError::Operand(declared.to_string()),
        }
    }
}

/// Runs `body` with typed tiles recorded into an existing `tpu-kernel` builder: the way a
/// kernel written with raw tiles calls a helper written with typed ones. Returns the first
/// error of any operation `body` recorded.
pub fn with_builder<R>(
    builder: &mut KernelBuilder<'_>,
    body: impl FnOnce(Kx<'_>) -> R,
) -> Result<R, KilnError> {
    let cx = Cx { host: RefCell::new(builder), failure: RefCell::new(None) };
    let out = body(Kx { backend: &cx });
    match cx.failure.take() {
        Some(error) => Err(error),
        None => Ok(out),
    }
}

/// Records `def` with `body`, which receives the context and the operand handles of
/// the kernel; returns the first error of the body or of any operation in it.
pub fn build(
    def: KernelDef,
    body: impl FnOnce(Kx<'_>, &mut Args) -> Result<(), KilnError>,
) -> Result<Kernel, KilnError> {
    let stash = RefCell::new(None);
    let built = def.build(|builder, args| match with_builder(builder, |kx| body(kx, args)) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) | Err(error) => {
            *stash.borrow_mut() = Some(error);
            Err(KernelError::Operand("the kernel body failed".to_owned()))
        }
    });
    built.map_err(|error| stash.take().unwrap_or(KilnError::Kernel(error)))
}
