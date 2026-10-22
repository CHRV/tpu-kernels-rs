//! From a [`Kernel`] to results computed on a TPU.
//!
//! The pipeline has two halves:
//!
//! * [`lower`] (no TPU needed): export the kernel to serialized Mosaic and
//!   wrap it in a StableHLO `tpu_custom_call` module;
//! * [`Runtime::compile`] / [`CompiledKernel::run`]: compile that module with
//!   the PJRT plugin of libtpu and execute it.
//!
//! The plugin path comes from `TPU_LIBRARY_PATH`, the variable JAX uses for
//! the same purpose.

use std::ffi::OsStr;

use mosaic_export::{ExportError, ExportOptions, export};
use tpu_hlo::MosaicCall;
use tpu_kernel::Kernel;
use tpu_pjrt::{Client, CompileOptions, Device, LoadedExecutable, Plugin};
use tpu_types::{HostArray, TensorSpec};

/// Environment variable holding the path of `libtpu.so`.
pub const TPU_LIBRARY_PATH: &str = "TPU_LIBRARY_PATH";

/// Errors of the runtime.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The kernel could not be exported to Mosaic.
    #[error("Mosaic export failed: {0}")]
    Export(#[from] ExportError),
    /// A PJRT call failed.
    #[error(transparent)]
    Pjrt(#[from] tpu_pjrt::Error),
    /// `TPU_LIBRARY_PATH` is not set.
    #[error("set {TPU_LIBRARY_PATH} to the path of libtpu.so")]
    NoLibrary,
    /// The host data given to [`CompiledKernel::run`] does not match the
    /// kernel signature.
    #[error("bad kernel arguments: {0}")]
    Arguments(String),
}

/// Result type of the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// A kernel lowered to the texts handed to PJRT.
#[derive(Clone, Debug)]
pub struct Lowered {
    /// Serialized Mosaic module (MLIR generic form).
    pub mosaic: String,
    /// StableHLO module calling the kernel through `tpu_custom_call`.
    pub stablehlo: String,
}

/// Lowers `kernel` without touching any device.
pub fn lower(kernel: &Kernel, options: ExportOptions) -> Result<Lowered> {
    let mosaic = export(kernel.context(), kernel.module(), options)?;
    let call = MosaicCall::new(
        kernel.name(),
        mosaic.as_bytes().to_vec(),
        kernel.inputs().iter().map(|s| s.array.clone()).collect(),
        kernel.outputs().iter().map(|s| s.array.clone()).collect(),
    );
    let stablehlo = call.to_stablehlo(&format!("{}_module", kernel.name()));
    Ok(Lowered { mosaic, stablehlo })
}

/// A PJRT client bound to the first TPU core.
pub struct Runtime {
    client: Client,
    device: Device,
    export_options: ExportOptions,
}

impl Runtime {
    /// Loads the plugin at `libtpu` and selects its first device.
    pub fn new(libtpu: impl AsRef<OsStr>) -> Result<Self> {
        let plugin = Plugin::load(libtpu)?;
        let client = plugin.create_client()?;
        let device = client
            .addressable_devices()?
            .into_iter()
            .next()
            .ok_or_else(|| Error::Arguments("the plugin exposes no device".to_owned()))?;
        Ok(Self { client, device, export_options: ExportOptions::default() })
    }

    /// Like [`Runtime::new`], with the path taken from `TPU_LIBRARY_PATH`.
    pub fn from_env() -> Result<Self> {
        let path = std::env::var_os(TPU_LIBRARY_PATH).ok_or(Error::NoLibrary)?;
        Self::new(path)
    }

    /// Sets the Mosaic version kernels are exported with.
    pub fn with_export_options(mut self, options: ExportOptions) -> Self {
        self.export_options = options;
        self
    }

    /// The loaded plugin.
    pub fn plugin(&self) -> &Plugin {
        self.client.plugin()
    }

    /// Lowers and compiles `kernel`.
    pub fn compile(&self, kernel: &Kernel) -> Result<CompiledKernel> {
        let lowered = lower(kernel, self.export_options)?;
        let executable =
            self.client.compile_mlir(&lowered.stablehlo, &CompileOptions::single_device())?;
        Ok(CompiledKernel {
            client: self.client.clone(),
            device: self.device.clone(),
            executable,
            inputs: kernel.inputs().iter().map(|s| s.array.clone()).collect(),
            outputs: kernel.outputs().iter().map(|s| s.array.clone()).collect(),
            lowered,
        })
    }
}

/// A kernel compiled for one TPU core.
pub struct CompiledKernel {
    client: Client,
    device: Device,
    executable: LoadedExecutable,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    lowered: Lowered,
}

impl CompiledKernel {
    /// The texts the kernel was compiled from.
    pub fn lowered(&self) -> &Lowered {
        &self.lowered
    }

    /// Runs the kernel and returns its outputs. Each input must match the
    /// element type and dimensions the kernel declares.
    pub fn run(&self, inputs: &[HostArray]) -> Result<Vec<HostArray>> {
        if inputs.len() != self.inputs.len() {
            return Err(Error::Arguments(format!(
                "expected {} inputs, got {}",
                self.inputs.len(),
                inputs.len()
            )));
        }
        for (i, (given, declared)) in inputs.iter().zip(&self.inputs).enumerate() {
            if given.spec() != declared {
                return Err(Error::Arguments(format!(
                    "input {i} is {}x{} but the kernel declares {}x{}",
                    given.spec().dims_mlir(),
                    given.spec().dtype,
                    declared.dims_mlir(),
                    declared.dtype
                )));
            }
        }
        let buffers = inputs
            .iter()
            .map(|a| {
                let spec = a.spec();
                self.client.buffer_from_bytes(spec.dtype, a.bytes(), &spec.dims, &self.device)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let arguments: Vec<&tpu_pjrt::Buffer> = buffers.iter().collect();
        let outputs = self.executable.execute(&arguments)?;
        outputs
            .iter()
            .zip(&self.outputs)
            .map(|(buffer, spec)| {
                HostArray::from_bytes(spec.clone(), buffer.to_bytes()?)
                    .map_err(|e| Error::Arguments(e.to_string()))
            })
            .collect()
    }
}
