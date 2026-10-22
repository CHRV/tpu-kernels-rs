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
use tpu_kernel::{Kernel, OperandSpec};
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

/// Lowers `kernel` without touching any device. A kernel with dynamic
/// dimensions needs [`lower_for`].
pub fn lower(kernel: &Kernel, options: ExportOptions) -> Result<Lowered> {
    let inputs: Vec<TensorSpec> = kernel.inputs().iter().map(|s| s.array.clone()).collect();
    let outputs: Vec<TensorSpec> = kernel.outputs().iter().map(|s| s.array.clone()).collect();
    lower_for(kernel, options, &inputs, &outputs)
}

/// Lowers `kernel` for operands of the given shapes. Each spec must be the
/// declared one with every dynamic dimension given a size: the Mosaic body
/// is the same for all shapes, the StableHLO call is not.
pub fn lower_for(
    kernel: &Kernel,
    options: ExportOptions,
    inputs: &[TensorSpec],
    outputs: &[TensorSpec],
) -> Result<Lowered> {
    check_shapes("input", kernel.inputs(), inputs)?;
    check_shapes("output", kernel.outputs(), outputs)?;
    let mosaic = export(kernel.context(), kernel.module(), options)?;
    let mut call = MosaicCall::new(
        kernel.name(),
        mosaic.as_bytes().to_vec(),
        inputs.to_vec(),
        outputs.to_vec(),
    );
    call.has_communication = kernel.has_communication();
    call.collective_id = kernel.collective_id();
    let stablehlo = call.to_stablehlo(&format!("{}_module", kernel.name()));
    Ok(Lowered { mosaic, stablehlo })
}

fn check_shapes(role: &str, declared: &[OperandSpec], given: &[TensorSpec]) -> Result<()> {
    if declared.len() != given.len() {
        return Err(Error::Arguments(format!(
            "expected {} {role}s, got {}",
            declared.len(),
            given.len()
        )));
    }
    for (i, (declared, given)) in declared.iter().zip(given).enumerate() {
        if !given.is_static() {
            return Err(Error::Arguments(format!(
                "{role} {i} still has dynamic dimensions ({}); give them sizes with `lower_for`",
                given.dims_mlir()
            )));
        }
        if !declared.array.accepts(given) {
            return Err(Error::Arguments(format!(
                "{role} {i} is {}x{} but the kernel declares {}x{}",
                given.dims_mlir(),
                given.dtype,
                declared.array.dims_mlir(),
                declared.array.dtype
            )));
        }
    }
    Ok(())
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

    /// Copies `array` to the TPU. The result stays in device memory until it
    /// is dropped or read with [`DeviceArray::to_host`].
    pub fn upload(&self, array: &HostArray) -> Result<DeviceArray> {
        let spec = array.spec();
        let buffer =
            self.client.buffer_from_bytes(spec.dtype, array.bytes(), &spec.dims, &self.device)?;
        Ok(DeviceArray { buffer, spec: spec.clone() })
    }

    /// Lowers and compiles `kernel`. A kernel with dynamic dimensions needs
    /// [`Runtime::compile_for`].
    pub fn compile(&self, kernel: &Kernel) -> Result<CompiledKernel> {
        let inputs: Vec<TensorSpec> = kernel.inputs().iter().map(|s| s.array.clone()).collect();
        let outputs: Vec<TensorSpec> = kernel.outputs().iter().map(|s| s.array.clone()).collect();
        self.compile_for(kernel, &inputs, &outputs)
    }

    /// Lowers and compiles `kernel` for operands of the given shapes (see
    /// [`lower_for`]). The result runs on arrays of exactly these shapes;
    /// compile again for other ones.
    pub fn compile_for(
        &self,
        kernel: &Kernel,
        inputs: &[TensorSpec],
        outputs: &[TensorSpec],
    ) -> Result<CompiledKernel> {
        let lowered = lower_for(kernel, self.export_options, inputs, outputs)?;
        let executable =
            self.client.compile_mlir(&lowered.stablehlo, &CompileOptions::single_device())?;
        Ok(CompiledKernel {
            client: self.client.clone(),
            device: self.device.clone(),
            executable,
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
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
        let uploaded = inputs
            .iter()
            .map(|a| {
                let spec = a.spec();
                let buffer = self.client.buffer_from_bytes(
                    spec.dtype,
                    a.bytes(),
                    &spec.dims,
                    &self.device,
                )?;
                Ok(DeviceArray { buffer, spec: spec.clone() })
            })
            .collect::<Result<Vec<_>>>()?;
        let arguments: Vec<&DeviceArray> = uploaded.iter().collect();
        self.run_device(&arguments)?.iter().map(DeviceArray::to_host).collect()
    }

    /// Runs the kernel on arrays that already live on the TPU, and leaves
    /// the outputs there. Each input must match the element type and
    /// dimensions the kernel declares.
    pub fn run_device(&self, inputs: &[&DeviceArray]) -> Result<Vec<DeviceArray>> {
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
        let arguments: Vec<&tpu_pjrt::Buffer> = inputs.iter().map(|a| &a.buffer).collect();
        let outputs = self.executable.execute(&arguments)?;
        Ok(outputs
            .into_iter()
            .zip(&self.outputs)
            .map(|(buffer, spec)| DeviceArray { buffer, spec: spec.clone() })
            .collect())
    }
}

/// An array in TPU memory: the weights of a model, or the activations
/// passed from one kernel to the next without going through the host.
pub struct DeviceArray {
    buffer: tpu_pjrt::Buffer,
    spec: TensorSpec,
}

impl DeviceArray {
    /// Element type and dimensions.
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }

    /// Copies the array back to the host.
    pub fn to_host(&self) -> Result<HostArray> {
        HostArray::from_bytes(self.spec.clone(), self.buffer.to_bytes()?)
            .map_err(|e| Error::Arguments(e.to_string()))
    }
}
