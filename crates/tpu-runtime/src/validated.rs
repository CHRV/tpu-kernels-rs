use tpu_kernel::Kernel;
use tpu_types::TensorSpec;

use crate::{ExportOptions, Lowered, Result, lower};

/// A single static lowering, prepared without opening a TPU client.
///
/// All fields are private to prevent changing the Mosaic or its StableHLO
/// wrapper between validation and compilation. The wrapper and argument
/// metadata still rely on the ordinary, trusted runtime lowering code.
pub struct PreparedKernel {
    pub(super) lowered: Lowered,
    pub(super) inputs: Vec<TensorSpec>,
    pub(super) outputs: Vec<TensorSpec>,
    pub(super) aliases: Vec<(usize, usize)>,
}

impl PreparedKernel {
    /// Lowers a static kernel once. No device or libtpu is needed.
    /// Input/output aliases are rejected: the initial validation path assumes
    /// immutable inputs and separately allocated outputs.
    pub fn new(kernel: &Kernel, options: ExportOptions) -> Result<Self> {
        if !kernel.aliases().is_empty() {
            return Err(crate::Error::Arguments(
                "prepared validation does not support input/output aliases".into(),
            ));
        }
        Ok(Self {
            lowered: lower(kernel, options)?,
            inputs: kernel.inputs().iter().map(|s| s.array.clone()).collect(),
            outputs: kernel.outputs().iter().map(|s| s.array.clone()).collect(),
            aliases: kernel.aliases().to_vec(),
        })
    }

    /// Read-only access to the prepared texts, for inspection or logging.
    pub fn lowered(&self) -> &Lowered {
        &self.lowered
    }

    /// Runs a validator on the actual Mosaic and seals this same artifact.
    ///
    /// A failed check produces no [`ValidatedKernel`]. The callback is part
    /// of the caller's trusted boundary; an always-successful callback provides
    /// no proof. This is an opt-in compilation path, not a hardware sandbox.
    pub fn validate<E>(
        self,
        check: impl FnOnce(&str) -> std::result::Result<(), E>,
    ) -> std::result::Result<ValidatedKernel, E> {
        check(&self.lowered.mosaic)?;
        Ok(ValidatedKernel(self))
    }
}

/// An immutable prepared artifact whose caller-supplied validation succeeded.
///
/// Construct only through [`PreparedKernel::validate`], then pass to
/// [`crate::Runtime::compile_validated`]. The type records successful validation,
/// not the soundness of an arbitrary callback or of libtpu's compiler.
pub struct ValidatedKernel(PreparedKernel);

impl ValidatedKernel {
    /// The accepted texts; no mutable access or replacement is exposed.
    pub fn lowered(&self) -> &Lowered {
        self.0.lowered()
    }

    pub(super) fn into_prepared(self) -> PreparedKernel {
        self.0
    }
}
