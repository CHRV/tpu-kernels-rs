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
    call.aliases = kernel.aliases().to_vec();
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

/// A PJRT client. Arrays and single-device kernels use the first TPU core;
/// replicated kernels use the first `n`.
pub struct Runtime {
    client: Client,
    devices: Vec<Device>,
    export_options: ExportOptions,
}

impl Runtime {
    /// Loads the plugin at `libtpu` and selects its first device.
    pub fn new(libtpu: impl AsRef<OsStr>) -> Result<Self> {
        let plugin = Plugin::load(libtpu)?;
        let client = plugin.create_client()?;
        let devices = client.addressable_devices()?;
        if devices.is_empty() {
            return Err(Error::Arguments("the plugin exposes no device".to_owned()));
        }
        Ok(Self { client, devices, export_options: ExportOptions::default() })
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

    /// Number of TPU cores the client can use.
    pub fn num_devices(&self) -> usize {
        self.devices.len()
    }

    /// Copies `array` to the first TPU core. The result stays in device
    /// memory until it is dropped or read with [`DeviceArray::to_host`].
    pub fn upload(&self, array: &HostArray) -> Result<DeviceArray> {
        self.upload_to(0, array)
    }

    /// Copies `array` to core number `device`.
    pub fn upload_to(&self, device: usize, array: &HostArray) -> Result<DeviceArray> {
        let device =
            self.devices.get(device).ok_or_else(|| no_such_device(device, &self.devices))?;
        upload(&self.client, device, array)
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
        self.compile_on(kernel, 1, inputs, outputs)
    }

    /// Lowers and compiles `kernel` to run on the first `devices` cores at
    /// once, the same program on each (SPMD). A kernel with remote DMAs
    /// addresses its peers by index among these cores. Run it with
    /// [`CompiledKernel::run_replicated`].
    pub fn compile_replicated(&self, kernel: &Kernel, devices: usize) -> Result<CompiledKernel> {
        let inputs: Vec<TensorSpec> = kernel.inputs().iter().map(|s| s.array.clone()).collect();
        let outputs: Vec<TensorSpec> = kernel.outputs().iter().map(|s| s.array.clone()).collect();
        self.compile_on(kernel, devices, &inputs, &outputs)
    }

    fn compile_on(
        &self,
        kernel: &Kernel,
        devices: usize,
        inputs: &[TensorSpec],
        outputs: &[TensorSpec],
    ) -> Result<CompiledKernel> {
        if devices == 0 || devices > self.devices.len() {
            return Err(Error::Arguments(format!(
                "a program on {devices} devices needs that many cores; the client has {}",
                self.devices.len()
            )));
        }
        let lowered = lower_for(kernel, self.export_options, inputs, outputs)?;
        let options = if devices == 1 {
            CompileOptions::single_device()
        } else {
            CompileOptions::replicated(devices as i64)
        };
        let executable = self.client.compile_mlir(&lowered.stablehlo, &options)?;
        Ok(CompiledKernel {
            client: self.client.clone(),
            devices: self.devices[..devices].to_vec(),
            executable,
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            aliases: kernel.aliases().to_vec(),
            lowered,
        })
    }
}

/// A kernel compiled for one TPU core, or for several (replicated).
pub struct CompiledKernel {
    client: Client,
    devices: Vec<Device>,
    executable: LoadedExecutable,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    aliases: Vec<(usize, usize)>,
    lowered: Lowered,
}

/// An input of [`CompiledKernel::call`].
pub enum Arg<'a> {
    /// The array stays valid. An output aliased to it starts from a copy.
    Keep(&'a DeviceArray),
    /// The array gives its memory to the output aliased to it: nothing is
    /// copied, and the array is consumed. Only aliased inputs can be donated.
    Donate(DeviceArray),
}

impl<'a> From<&'a DeviceArray> for Arg<'a> {
    fn from(array: &'a DeviceArray) -> Self {
        Arg::Keep(array)
    }
}

impl Arg<'_> {
    fn array(&self) -> &DeviceArray {
        match self {
            Arg::Keep(array) => array,
            Arg::Donate(array) => array,
        }
    }
}

impl CompiledKernel {
    /// The texts the kernel was compiled from.
    pub fn lowered(&self) -> &Lowered {
        &self.lowered
    }

    /// Number of cores the kernel runs on.
    pub fn num_devices(&self) -> usize {
        self.devices.len()
    }

    /// Runs the kernel and returns its outputs. Each input must match the
    /// element type and dimensions the kernel declares.
    pub fn run(&self, inputs: &[HostArray]) -> Result<Vec<HostArray>> {
        let mut outputs = self.run_replicated(&[inputs.to_vec()])?;
        Ok(outputs.remove(0))
    }

    /// Runs a replicated kernel: `inputs[r]` are the arguments of core `r`,
    /// and the result holds the outputs of every core. There must be one list
    /// per core the kernel was compiled for.
    pub fn run_replicated(&self, inputs: &[Vec<HostArray>]) -> Result<Vec<Vec<HostArray>>> {
        let uploaded = inputs
            .iter()
            .enumerate()
            .map(|(r, list)| {
                let device = self.devices.get(r).ok_or_else(|| no_such_device(r, &self.devices))?;
                list.iter().map(|a| upload(&self.client, device, a)).collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let arguments: Vec<Vec<&DeviceArray>> =
            uploaded.iter().map(|l| l.iter().collect()).collect();
        self.run_devices(&arguments)?
            .iter()
            .map(|list| list.iter().map(DeviceArray::to_host).collect())
            .collect()
    }

    /// Runs the kernel on arrays that already live on the TPU, and leaves
    /// the outputs there. Each input must match the element type and
    /// dimensions the kernel declares.
    pub fn run_device(&self, inputs: &[&DeviceArray]) -> Result<Vec<DeviceArray>> {
        let mut outputs = self.run_devices(&[inputs.to_vec()])?;
        Ok(outputs.remove(0))
    }

    /// [`Self::run_replicated`] on arrays that already live on the TPU:
    /// `inputs[r]` must have been uploaded to core `r`.
    pub fn run_devices(&self, inputs: &[Vec<&DeviceArray>]) -> Result<Vec<Vec<DeviceArray>>> {
        if inputs.len() != self.devices.len() {
            return Err(Error::Arguments(format!(
                "the kernel runs on {} devices but {} argument lists were given",
                self.devices.len(),
                inputs.len()
            )));
        }
        for list in inputs {
            self.check_inputs(list)?;
        }
        let arguments: Vec<Vec<&tpu_pjrt::Buffer>> =
            inputs.iter().map(|l| l.iter().map(|a| &a.buffer).collect()).collect();
        let outputs = self.executable.execute_replicated(&arguments)?;
        Ok(outputs
            .into_iter()
            .map(|list| {
                list.into_iter()
                    .zip(&self.outputs)
                    .map(|(buffer, spec)| DeviceArray { buffer, spec: spec.clone() })
                    .collect()
            })
            .collect())
    }

    /// Runs the kernel on one core, donating the inputs marked
    /// [`Arg::Donate`]: their outputs (see [`tpu_kernel::KernelDef::alias`])
    /// are written in place, which is how a cache is updated without
    /// copying it.
    pub fn call(&self, inputs: Vec<Arg<'_>>) -> Result<Vec<DeviceArray>> {
        if self.devices.len() != 1 {
            return Err(Error::Arguments("`call` runs kernels compiled for one core".to_owned()));
        }
        let mut donated = Vec::new();
        for (i, input) in inputs.iter().enumerate() {
            if matches!(input, Arg::Donate(_)) {
                if !self.aliases.iter().any(|&(operand, _)| operand == i) {
                    return Err(Error::Arguments(format!(
                        "input {i} is donated but no output is aliased to it"
                    )));
                }
                donated.push(i);
            }
        }
        let arrays: Vec<&DeviceArray> = inputs.iter().map(Arg::array).collect();
        self.check_inputs(&arrays)?;
        let buffers: Vec<&tpu_pjrt::Buffer> = arrays.iter().map(|a| &a.buffer).collect();
        let mut outputs = self.executable.execute_donating(&[buffers], &donated)?;
        // The donated arrays are dropped here, after the execution consumed
        // them.
        drop(inputs);
        Ok(outputs
            .remove(0)
            .into_iter()
            .zip(&self.outputs)
            .map(|(buffer, spec)| DeviceArray { buffer, spec: spec.clone() })
            .collect())
    }

    fn check_inputs(&self, inputs: &[&DeviceArray]) -> Result<()> {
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
        Ok(())
    }
}

fn upload(client: &Client, device: &Device, array: &HostArray) -> Result<DeviceArray> {
    let spec = array.spec();
    let buffer = client.buffer_from_bytes(spec.dtype, array.bytes(), &spec.dims, device)?;
    Ok(DeviceArray { buffer, spec: spec.clone() })
}

fn no_such_device(index: usize, devices: &[Device]) -> Error {
    Error::Arguments(format!("core {index} does not exist: the client has {}", devices.len()))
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
