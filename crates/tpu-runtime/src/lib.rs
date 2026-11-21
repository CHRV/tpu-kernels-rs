//! From a [`Kernel`] to results computed on a TPU.
//!
//! The pipeline has two halves:
//!
//! * [`lower`] (no TPU needed): export the kernel to serialized Mosaic and
//!   wrap it in a StableHLO `tpu_custom_call` module;
//! * [`Runtime::compile`] / [`CompiledKernel::run`]: compile that module with
//!   the PJRT plugin of libtpu and execute it.
//!
//! Several kernels can also run as one program: [`lower_call`] (or
//! [`Runtime::lower_kernel`]) gives each kernel's call, a [`Graph`] chains them, and
//! [`Runtime::compile_graph`] compiles the whole chain into a
//! [`CompiledProgram`], which one PJRT execution runs.
//!
//! [`Runtime::from_env`] finds the plugin with `tpu-libtpu`:
//! `TPU_LIBRARY_PATH` (the variable JAX reads), else a release fetched into
//! the cache by `scripts/libtpu-fetch.sh` (`TPU_LIBTPU_VERSION`, else the
//! pin of `libtpu.lock`), else a host Python package; it identifies the file
//! by its sha256 and applies `TPU_LIBTPU_POLICY` before loading it.
//! Compiled programs can be kept on disk ([`Runtime::with_compilation_cache`],
//! `TPU_COMPILATION_CACHE_DIR`).

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

mod cache;
mod validated;

pub use validated::{PreparedKernel, ValidatedKernel};

pub use mosaic_export::ExportOptions;
use mosaic_export::{ExportError, export};
pub use tpu_hlo::{Graph, GraphError, Groups, MosaicCall, ReduceOp, Value};
use tpu_kernel::{Kernel, OperandSpec};
use tpu_libtpu::{Env, Lock, Probe, Source, Verify};
pub use tpu_libtpu::{Libtpu, Policy};
use tpu_pjrt::{Client, CompileOptions, Device, LoadedExecutable, Plugin};
pub use tpu_pjrt::{OptionOverride, Profiler};
use tpu_types::{HostArray, TensorSpec};

/// Environment variable holding the path of `libtpu.so`.
pub const TPU_LIBRARY_PATH: &str = tpu_libtpu::TPU_LIBRARY_PATH;

/// Environment variable that, set to anything, makes [`Runtime::load`] print
/// what it loaded on stderr: the file, its release, its PJRT C API, the
/// platform version and the attributes the plugin reports.
pub const TPU_LIBTPU_VERBOSE: &str = "TPU_LIBTPU_VERBOSE";

/// Environment variable of XLA options [`Runtime::from_env`] overrides in
/// every compilation ([`Runtime::with_xla_option`]): `name=value` pairs
/// separated by commas, such as `xla_tpu_autofdo=false`. See
/// [`parse_xla_options`] for the types.
pub const TPU_XLA_OPTIONS: &str = "TPU_XLA_OPTIONS";

/// Environment variable naming a directory where [`Runtime::from_env`] keeps
/// compiled programs ([`Runtime::with_compilation_cache`]).
pub const TPU_COMPILATION_CACHE_DIR: &str = "TPU_COMPILATION_CACHE_DIR";

/// Errors of the runtime.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The kernel could not be exported to Mosaic.
    #[error("Mosaic export failed: {0}")]
    Export(#[from] ExportError),
    /// A PJRT call failed.
    #[error(transparent)]
    Pjrt(#[from] tpu_pjrt::Error),
    /// A program was put together wrongly.
    #[error(transparent)]
    Graph(#[from] GraphError),
    /// No `libtpu.so` was found, or the policy refuses the one found.
    #[error(transparent)]
    Libtpu(#[from] tpu_libtpu::Error),
    /// `TPU_XLA_OPTIONS` is malformed.
    #[error("{TPU_XLA_OPTIONS}: {0}")]
    XlaOptions(String),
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
    let (inputs, outputs) = declared_specs(kernel);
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
    let (mosaic, call) = kernel_call(kernel, options, inputs, outputs)?;
    let stablehlo = call.to_stablehlo(&format!("{}_module", kernel.name()));
    Ok(Lowered { mosaic, stablehlo })
}

/// Lowers `kernel` (static shapes only) to the call a [`Graph`] takes,
/// without touching any device.
pub fn lower_call(kernel: &Kernel, options: ExportOptions) -> Result<MosaicCall> {
    let (inputs, outputs) = declared_specs(kernel);
    Ok(kernel_call(kernel, options, &inputs, &outputs)?.1)
}

/// The types of `kernel`'s inputs and outputs, as it declares them.
fn declared_specs(kernel: &Kernel) -> (Vec<TensorSpec>, Vec<TensorSpec>) {
    let arrays = |specs: &[OperandSpec]| specs.iter().map(|s| s.array.clone()).collect();
    (arrays(kernel.inputs()), arrays(kernel.outputs()))
}

/// The Mosaic text of `kernel` and its `tpu_custom_call`.
fn kernel_call(
    kernel: &Kernel,
    options: ExportOptions,
    inputs: &[TensorSpec],
    outputs: &[TensorSpec],
) -> Result<(String, MosaicCall)> {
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
    call.vmem_limit_bytes = kernel.vmem_limit();
    call.needs_hlo_passes = kernel.needs_hlo_passes();
    Ok((mosaic, call))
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

/// A PJRT client. Arrays, kernels and programs use the first TPU core, or
/// the first `n` ([`Runtime::with_cores`]); replicated kernels use the
/// first `n` they are compiled for, replica `r` on core `r`.
#[derive(Clone)]
pub struct Runtime {
    client: Client,
    /// The cores, in the order of PJRT's default assignment for all of them.
    devices: Vec<Device>,
    /// Their device ids.
    ids: Vec<i64>,
    /// The cores arrays are uploaded to and kernels compiled for.
    cores: usize,
    export_options: ExportOptions,
    /// The plugin file and what it is; its sha256 identifies cached programs.
    libtpu: Libtpu,
    /// Compiler flags in effect when the plugin was loaded.
    libtpu_init_args: Option<OsString>,
    /// XLA options overridden in every compilation.
    xla_options: BTreeMap<String, OptionOverride>,
    /// Where compiled programs are kept, if anywhere.
    cache: Option<PathBuf>,
    cache_identity: Option<u128>,
}

impl Runtime {
    /// Loads the plugin at `libtpu` and selects its devices. They are
    /// numbered in the order PJRT would run one replica on each, which
    /// follows the chips' interconnect (on a v5e-8 it differs from the
    /// order the client lists them in). The file is identified and
    /// `TPU_LIBTPU_POLICY` applied as for [`Runtime::from_env`].
    pub fn new(libtpu: impl AsRef<OsStr>) -> Result<Self> {
        let env = Env::from_process();
        let lock = Lock::embedded()?;
        let path = Path::new(libtpu.as_ref());
        let libtpu = tpu_libtpu::identify(path, Source::Explicit, lock, Verify::from_env(&env)?)?;
        Self::load(libtpu, Policy::from_env(&env)?)
    }

    /// Loads an identified plugin ([`tpu_libtpu::resolve`],
    /// [`tpu_libtpu::identify`]) if `policy` accepts it, printing its
    /// warning, if any, on stderr; then checks its PJRT C API by XLA's rule
    /// ([`tpu_libtpu::check_api`]).
    pub fn load(libtpu: Libtpu, policy: Policy) -> Result<Self> {
        let env = Env::from_process();
        // Before dlopen, which runs the plugin's initializers.
        if let Some(warning) = policy.check(&libtpu, Lock::embedded()?)? {
            eprintln!("{warning}");
        }
        let libtpu_init_args = std::env::var_os("LIBTPU_INIT_ARGS");
        let plugin = Plugin::load(&libtpu.path)?;
        tpu_libtpu::check_api(&libtpu, plugin.api_version(), Plugin::header_version(), &env)?;
        let client = plugin.create_client()?;
        if env.get(TPU_LIBTPU_VERBOSE).is_some() {
            print_plugin(&libtpu, &client);
        }
        let mut devices = client.addressable_devices()?;
        if devices.is_empty() {
            return Err(Error::Arguments("the plugin exposes no device".to_owned()));
        }
        let mut ids =
            devices.iter().map(|d| d.id().map(i64::from)).collect::<Result<Vec<_>, _>>()?;
        let order = client.default_device_assignment(devices.len())?;
        let position = |id: i64| order.iter().position(|&o| i64::from(o) == id);
        if ids.iter().all(|&id| position(id).is_some()) {
            let mut paired: Vec<(Device, i64)> = devices.into_iter().zip(ids).collect();
            paired.sort_by_key(|&(_, id)| position(id));
            (devices, ids) = paired.into_iter().unzip();
        }
        Ok(Self {
            client,
            devices,
            ids,
            cores: 1,
            export_options: ExportOptions::default(),
            libtpu,
            libtpu_init_args,
            xla_options: BTreeMap::new(),
            cache: None,
            cache_identity: None,
        })
    }

    /// Keeps every program compiled from now on in `dir`, and loads it from
    /// there instead of compiling it again (in this process or a later one):
    /// a large model's passes take minutes to compile. A program is found by
    /// a hash of its StableHLO, compile options, the plugin's sha256 (the one
    /// [`Runtime::libtpu`] gives) and hardware. If the device kinds cannot
    /// be read, caching is skipped.
    pub fn with_compilation_cache(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_identity =
            self.devices.iter().map(Device::kind).collect::<Result<Vec<_>, _>>().ok().and_then(
                |kinds| {
                    let version = self.client.plugin().api_version();
                    cache::identity(&self.libtpu.sha256, &kinds, version).ok()
                },
            );
        self.cache = Some(dir.into());
        self
    }

    /// Runs everything on the first `cores` cores, the same program on each
    /// (SPMD): [`Runtime::upload`] puts an array on each, kernels are
    /// compiled for each, and a [`DeviceArray`] has a buffer on each, which
    /// a kernel reads and writes on its own core only. Collectives of a
    /// program ([`Graph::all_reduce_sum`]) combine the cores' buffers.
    pub fn with_cores(mut self, cores: usize) -> Result<Self> {
        if cores == 0 || cores > self.devices.len() {
            return Err(no_such_device(cores.saturating_sub(1), &self.devices));
        }
        self.cores = cores;
        Ok(self)
    }

    /// Number of cores arrays and kernels use (1 unless
    /// [`Runtime::with_cores`] says otherwise).
    pub fn cores(&self) -> usize {
        self.cores
    }

    /// A single-core view of this client, sharing plugin and compilation
    /// cache ownership. Compiles and uploads only to the selected core.
    pub fn for_device(&self, core: usize) -> Result<Self> {
        let device = self.devices.get(core).ok_or_else(|| no_such_device(core, &self.devices))?;
        let mut view = self.clone();
        view.devices = vec![device.clone()];
        view.ids = vec![self.ids[core]];
        view.cores = 1;
        Ok(view)
    }

    /// Copies one unsharded activation to this view's first device through
    /// PJRT, without a host round trip. Source and destination must share a client.
    pub fn copy_here(&self, array: &DeviceArray) -> Result<DeviceArray> {
        if self.cores != 1 || array.cores() != 1 {
            return Err(Error::Arguments("copy_here needs single-device arrays and views".into()));
        }
        let buffer = self.client.copy_buffer_to_device(&array.buffers[0], &self.devices[0])?;
        Ok(DeviceArray { buffers: vec![buffer], spec: array.spec.clone() })
    }

    /// Like [`Runtime::new`], with the plugin found by
    /// [`tpu_libtpu::resolve`] (`TPU_LIBRARY_PATH`, `TPU_LIBTPU_VERSION` or
    /// the pin in the cache, a host Python package) and `TPU_LIBTPU_POLICY`
    /// applied, the XLA options of `TPU_XLA_OPTIONS` overridden, and a
    /// compilation cache in `TPU_COMPILATION_CACHE_DIR` if it is set.
    pub fn from_env() -> Result<Self> {
        let probe = Probe::from_env();
        let options = parse_xla_options(&probe.env.text(TPU_XLA_OPTIONS).unwrap_or_default())?;
        let libtpu = tpu_libtpu::resolve(&probe, Lock::embedded()?)?;
        let mut runtime = Self::load(libtpu, Policy::from_env(&probe.env)?)?;
        runtime.xla_options = options;
        Ok(match std::env::var_os(TPU_COMPILATION_CACHE_DIR) {
            Some(dir) => runtime.with_compilation_cache(dir),
            None => runtime,
        })
    }

    /// Overrides the XLA option `name` with `value` in every compilation from
    /// now on (`CompileOptionsProto.env_option_overrides`): torch_tpu, for
    /// instance, turns `xla_tpu_autofdo` off. The value must have the
    /// option's type, and the options are part of the compilation-cache key.
    pub fn with_xla_option(mut self, name: impl Into<String>, value: OptionOverride) -> Self {
        self.xla_options.insert(name.into(), value);
        self
    }

    /// The XLA options overridden in every compilation.
    pub fn xla_options(&self) -> &BTreeMap<String, OptionOverride> {
        &self.xla_options
    }

    /// Sets the Mosaic version kernels are exported with.
    pub fn with_export_options(mut self, options: ExportOptions) -> Self {
        self.export_options = options;
        self
    }

    /// The Mosaic version kernels are exported with.
    pub fn export_options(&self) -> ExportOptions {
        self.export_options
    }

    /// The plugin file and what it is.
    pub fn libtpu(&self) -> &Libtpu {
        &self.libtpu
    }

    /// The platform version the plugin reports (`PJRT_Client_PlatformVersion`;
    /// its format is libtpu's). [`Runtime::plugin`] gives its attributes.
    pub fn platform_version(&self) -> Result<String> {
        Ok(self.client.platform_version()?)
    }

    /// The loaded plugin.
    pub fn plugin(&self) -> &Plugin {
        self.client.plugin()
    }

    /// Number of TPU cores the client can use.
    pub fn num_devices(&self) -> usize {
        self.devices.len()
    }

    /// Copies `array` to the first TPU core, or to each of the
    /// [`Runtime::cores`]. The result stays in device memory until it is
    /// dropped or read with [`DeviceArray::to_host`].
    pub fn upload(&self, array: &HostArray) -> Result<DeviceArray> {
        replicate(&self.client, &self.devices[..self.cores], array)
    }

    /// Copies `shards[r]` to core `r`, one per core of [`Runtime::cores`]:
    /// one array, with each core's own values. The shards must have the
    /// same type.
    pub fn upload_shards(&self, shards: &[HostArray]) -> Result<DeviceArray> {
        let Some(first) = shards.first() else {
            return Err(Error::Arguments("no shard to upload".to_owned()));
        };
        if shards.len() != self.cores || shards.iter().any(|s| s.spec() != first.spec()) {
            return Err(Error::Arguments(format!(
                "{} shards for {} cores, or shards of different types",
                shards.len(),
                self.cores
            )));
        }
        let buffers = shards
            .iter()
            .zip(&self.devices)
            .map(|(shard, device)| {
                let spec = shard.spec();
                Ok(self.client.buffer_from_bytes(spec.dtype, shard.bytes(), &spec.dims, device)?)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(DeviceArray { buffers, spec: first.spec().clone() })
    }

    /// Copies `array` to core number `device` only.
    pub fn upload_to(&self, device: usize, array: &HostArray) -> Result<DeviceArray> {
        let device =
            self.devices.get(device).ok_or_else(|| no_such_device(device, &self.devices))?;
        upload(&self.client, device, array)
    }

    /// Lowers and compiles `kernel`. A kernel with dynamic dimensions needs
    /// [`Runtime::compile_for`].
    pub fn compile(&self, kernel: &Kernel) -> Result<CompiledKernel> {
        let (inputs, outputs) = declared_specs(kernel);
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
        self.compile_on(kernel, self.cores, inputs, outputs)
    }

    /// Lowers and compiles `kernel` to run on the first `devices` cores at
    /// once, the same program on each (SPMD). A kernel with remote DMAs
    /// addresses its peers by index among these cores. Run it with
    /// [`CompiledKernel::run_replicated`].
    pub fn compile_replicated(&self, kernel: &Kernel, devices: usize) -> Result<CompiledKernel> {
        let (inputs, outputs) = declared_specs(kernel);
        self.compile_on(kernel, devices, &inputs, &outputs)
    }

    /// Lowers `kernel` (static shapes only) to the call a [`Graph`] takes.
    pub fn lower_kernel(&self, kernel: &Kernel) -> Result<MosaicCall> {
        lower_call(kernel, self.export_options)
    }

    /// Compiles `graph` for the first [`Graph::replicas`] cores, or, for a
    /// graph of one replica, for the [`Runtime::cores`]. Its arguments are the program's inputs, in
    /// order; the donated ones ([`Graph::donate`]) can be given up with
    /// [`Arg::Donate`].
    pub fn compile_graph(&self, graph: &Graph, name: &str) -> Result<CompiledProgram> {
        // A program without collectives runs on each core alone.
        let devices = if graph.replicas() > 1 { graph.replicas() } else { self.cores };
        if devices > self.devices.len() {
            return Err(Error::Arguments(format!(
                "a program of {devices} replicas needs that many cores; the client has {}",
                self.devices.len()
            )));
        }
        self.compile_module(
            graph.to_stablehlo(name),
            devices,
            graph.arguments().to_vec(),
            graph.output_specs(),
            graph.donations().to_vec(),
        )
    }

    /// Compiles a StableHLO module already printed (a [`Graph`]'s, which the
    /// caller keeps as text, as `burn-tpu` does to look its programs up), for
    /// the [`Runtime::cores`]. `inputs` and `outputs` are the types of
    /// `@main`'s arguments and results, and `donations` the pairs
    /// `(argument, output)` its `tf.aliasing_output` attributes declare,
    /// which [`Arg::Donate`] may then give up.
    pub fn compile_stablehlo(
        &self,
        stablehlo: String,
        inputs: Vec<TensorSpec>,
        outputs: Vec<TensorSpec>,
        donations: Vec<(usize, usize)>,
    ) -> Result<CompiledProgram> {
        self.compile_module(stablehlo, self.cores, inputs, outputs, donations)
    }

    /// Compiles `stablehlo` for the first `devices` cores.
    fn compile_module(
        &self,
        stablehlo: String,
        devices: usize,
        inputs: Vec<TensorSpec>,
        outputs: Vec<TensorSpec>,
        donations: Vec<(usize, usize)>,
    ) -> Result<CompiledProgram> {
        let executable = self.executable(&stablehlo, devices, inputs, outputs, donations)?;
        Ok(CompiledProgram { executable, stablehlo })
    }

    /// Compiles `stablehlo` for the first `devices` cores, with the
    /// signature it was printed for.
    fn executable(
        &self,
        stablehlo: &str,
        devices: usize,
        inputs: Vec<TensorSpec>,
        outputs: Vec<TensorSpec>,
        aliases: Vec<(usize, usize)>,
    ) -> Result<Executable> {
        let mut options = CompileOptions::on_devices(&self.ids[..devices]);
        options.env_option_overrides = self.xla_options.clone();
        let executable = self.compile_text(stablehlo, &options)?;
        Ok(Executable {
            client: self.client.clone(),
            devices: self.devices[..devices].to_vec(),
            executable,
            inputs,
            outputs,
            aliases,
        })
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
        let executable = self.executable(
            &lowered.stablehlo,
            devices,
            inputs.to_vec(),
            outputs.to_vec(),
            kernel.aliases().to_vec(),
        )?;
        Ok(CompiledKernel { executable, lowered })
    }
}

impl Runtime {
    /// Compiles the exact, immutable artifact accepted by a caller's validator.
    ///
    /// No kernel is lowered again. The validation callback is trusted: this
    /// method does not itself establish that the callback used a proof checker.
    /// Ordinary compilation remains available and is not gated by this API.
    pub fn compile_validated(&self, kernel: ValidatedKernel) -> Result<CompiledKernel> {
        let PreparedKernel { lowered, inputs, outputs, aliases } = kernel.into_prepared();
        let executable =
            self.executable(&lowered.stablehlo, self.cores, inputs, outputs, aliases)?;
        Ok(CompiledKernel { executable, lowered })
    }

    /// Compiles `stablehlo`, or loads it from the compilation cache.
    fn compile_text(&self, stablehlo: &str, options: &CompileOptions) -> Result<LoadedExecutable> {
        let (Some(dir), Some(identity)) = (&self.cache, self.cache_identity) else {
            return Ok(self.client.compile_mlir(stablehlo, options)?);
        };
        let encoded = options.encode();
        let flags = self.libtpu_init_args.as_deref().unwrap_or(OsStr::new(""));
        let key = cache::program_key(identity, stablehlo, &encoded, flags.as_encoded_bytes());
        let path = dir.join(format!("{key:032x}.pjrt"));
        if let Ok(bytes) = std::fs::read(&path)
            && let Ok(executable) = self.client.deserialize(&bytes)
        {
            return Ok(executable);
        }
        let executable = self.client.compile_mlir(stablehlo, options)?;
        // A cache that cannot be written only costs a later compilation.
        if let Ok(bytes) = executable.serialize()
            && std::fs::create_dir_all(dir).is_ok()
        {
            let _ = cache::write_atomic(&path, &bytes);
        }
        Ok(executable)
    }
}

/// Parses XLA option overrides written `name=value,name=value` (the form of
/// [`TPU_XLA_OPTIONS`]). A value is a [`OptionOverride::Bool`] if it is
/// `true` or `false`, an [`OptionOverride::Int`] if it is an integer, an
/// [`OptionOverride::Double`] if it is another number with a `.` or an
/// exponent, and an [`OptionOverride::String`] otherwise; double quotes
/// (`name="1"`) make it a string.
pub fn parse_xla_options(text: &str) -> Result<BTreeMap<String, OptionOverride>> {
    let mut options = BTreeMap::new();
    for pair in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let Some((name, value)) = pair.split_once('=') else {
            return Err(Error::XlaOptions(format!("{pair:?} is not name=value")));
        };
        let (name, value) = (name.trim(), value.trim());
        if name.is_empty() || name.contains(char::is_whitespace) {
            return Err(Error::XlaOptions(format!("bad option name {name:?}")));
        }
        let value = if let Some(quoted) = value.strip_prefix('"').and_then(|v| v.strip_suffix('"'))
        {
            OptionOverride::String(quoted.to_owned())
        } else if let Ok(flag) = value.parse::<bool>() {
            OptionOverride::Bool(flag)
        } else if let Ok(int) = value.parse::<i64>() {
            OptionOverride::Int(int)
        } else if let (true, Ok(double)) = (value.contains(['.', 'e', 'E']), value.parse::<f64>()) {
            OptionOverride::Double(double)
        } else {
            OptionOverride::String(value.to_owned())
        };
        if options.insert(name.to_owned(), value).is_some() {
            return Err(Error::XlaOptions(format!("{name} given twice")));
        }
    }
    Ok(options)
}

/// What [`TPU_LIBTPU_VERBOSE`] prints. The plugin's own reports are only
/// informational, so a plugin that lacks them is still loaded.
fn print_plugin(libtpu: &Libtpu, client: &Client) {
    let (major, minor) = client.plugin().api_version();
    eprintln!("loaded {}; PJRT C API {major}.{minor}", libtpu.describe());
    match client.platform_version() {
        Ok(version) => eprintln!("platform version: {version:?}"),
        Err(error) => eprintln!("platform version: {error}"),
    }
    match client.plugin().attributes() {
        Ok(attributes) => {
            for (name, value) in attributes {
                eprintln!("attribute {name}: {value:?}");
            }
        }
        Err(error) => eprintln!("attributes: {error}"),
    }
}

/// A compiled module and the signature it was compiled for: what kernels and
/// programs share.
struct Executable {
    client: Client,
    devices: Vec<Device>,
    executable: LoadedExecutable,
    inputs: Vec<TensorSpec>,
    outputs: Vec<TensorSpec>,
    /// Pairs `(input, output)` whose buffers can be shared.
    aliases: Vec<(usize, usize)>,
}

/// A kernel compiled for one TPU core, or for several (replicated).
pub struct CompiledKernel {
    executable: Executable,
    lowered: Lowered,
}

/// A [`Graph`] of kernels compiled for one TPU core, or for each of
/// [`Graph::replicas`] cores.
pub struct CompiledProgram {
    executable: Executable,
    stablehlo: String,
}

impl CompiledProgram {
    /// The StableHLO module the program was compiled from.
    pub fn stablehlo(&self) -> &str {
        &self.stablehlo
    }

    /// Runs the program on arrays that already live on the TPU, and leaves
    /// the outputs there. On several cores, each array has a buffer on each
    /// of them (see [`Runtime::with_cores`]), and so do the outputs.
    pub fn run_device(&self, inputs: &[&DeviceArray]) -> Result<Vec<DeviceArray>> {
        self.executable.call(inputs.iter().map(|&a| Arg::Keep(a)).collect())
    }

    /// Runs the program, donating the inputs marked [`Arg::Donate`] to the
    /// outputs [`Graph::donate`] gave them.
    pub fn call(&self, inputs: Vec<Arg<'_>>) -> Result<Vec<DeviceArray>> {
        self.executable.call(inputs)
    }

    /// Number of cores the program runs on.
    pub fn num_devices(&self) -> usize {
        self.executable.devices.len()
    }

    /// Runs a replicated program on arrays of one buffer each: `inputs[r]`
    /// are the arguments of core `r` (arrays uploaded to it with
    /// [`Runtime::upload_to`]), donated the same way on every core. Returns
    /// the outputs of every core.
    pub fn call_devices(&self, inputs: Vec<Vec<Arg<'_>>>) -> Result<Vec<Vec<DeviceArray>>> {
        self.executable.call_devices(inputs)
    }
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
        self.executable.devices.len()
    }

    /// Runs the kernel and returns its outputs. Each input must match the
    /// element type and dimensions the kernel declares. A kernel compiled
    /// for several cores gets the inputs on each, and the outputs are the
    /// first core's.
    pub fn run(&self, inputs: &[HostArray]) -> Result<Vec<HostArray>> {
        let e = &self.executable;
        let uploaded = inputs
            .iter()
            .map(|a| replicate(&e.client, &e.devices, a))
            .collect::<Result<Vec<_>>>()?;
        let arguments: Vec<&DeviceArray> = uploaded.iter().collect();
        self.run_device(&arguments)?.iter().map(DeviceArray::to_host).collect()
    }

    /// Runs a replicated kernel: `inputs[r]` are the arguments of core `r`,
    /// and the result holds the outputs of every core. There must be one list
    /// per core the kernel was compiled for.
    pub fn run_replicated(&self, inputs: &[Vec<HostArray>]) -> Result<Vec<Vec<HostArray>>> {
        let e = &self.executable;
        let uploaded = inputs
            .iter()
            .enumerate()
            .map(|(r, list)| {
                let device = e.devices.get(r).ok_or_else(|| no_such_device(r, &e.devices))?;
                list.iter().map(|a| upload(&e.client, device, a)).collect::<Result<Vec<_>>>()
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
    /// dimensions the kernel declares, and have a buffer on each core the
    /// kernel runs on.
    pub fn run_device(&self, inputs: &[&DeviceArray]) -> Result<Vec<DeviceArray>> {
        self.executable.call(inputs.iter().map(|&a| Arg::Keep(a)).collect())
    }

    /// [`Self::run_replicated`] on arrays that already live on the TPU:
    /// `inputs[r]` must have been uploaded to core `r`.
    pub fn run_devices(&self, inputs: &[Vec<&DeviceArray>]) -> Result<Vec<Vec<DeviceArray>>> {
        let lists = inputs.iter().map(|l| l.iter().map(|&a| Arg::Keep(a)).collect()).collect();
        self.executable.call_devices(lists)
    }

    /// Runs the kernel, donating the inputs marked [`Arg::Donate`]: their
    /// outputs (see [`tpu_kernel::KernelDef::alias`]) are written in place,
    /// which is how a cache is updated without copying it.
    pub fn call(&self, inputs: Vec<Arg<'_>>) -> Result<Vec<DeviceArray>> {
        self.executable.call(inputs)
    }
}

impl Executable {
    /// Runs on arrays with a buffer on each core of the executable: core `r`
    /// gets buffer `r` of every input, and the outputs have one buffer per
    /// core.
    fn call(&self, inputs: Vec<Arg<'_>>) -> Result<Vec<DeviceArray>> {
        let cores = self.devices.len();
        if let Some(i) = inputs.iter().position(|a| a.array().buffers.len() != cores) {
            return Err(Error::Arguments(format!(
                "input {i} is on {} cores but the program runs on {cores}",
                inputs[i].array().buffers.len()
            )));
        }
        let arrays: Vec<&DeviceArray> = inputs.iter().map(Arg::array).collect();
        self.check_inputs(&arrays)?;
        let donated = self.donated(&inputs)?;
        let buffers: Vec<Vec<&tpu_pjrt::Buffer>> =
            (0..cores).map(|r| arrays.iter().map(|a| &a.buffers[r]).collect()).collect();
        let per_core = self.executable.execute_donating(&buffers, &donated)?;
        // The donated arrays are dropped here, after the execution consumed
        // them.
        drop(inputs);
        let mut outputs: Vec<Vec<tpu_pjrt::Buffer>> =
            self.outputs.iter().map(|_| Vec::new()).collect();
        for list in per_core {
            for (output, buffer) in outputs.iter_mut().zip(list) {
                output.push(buffer);
            }
        }
        Ok(outputs
            .into_iter()
            .zip(&self.outputs)
            .map(|(buffers, spec)| DeviceArray { buffers, spec: spec.clone() })
            .collect())
    }

    /// One argument list per core, of arrays of one buffer each; every list
    /// donates the same positions.
    fn call_devices(&self, inputs: Vec<Vec<Arg<'_>>>) -> Result<Vec<Vec<DeviceArray>>> {
        if inputs.len() != self.devices.len() {
            return Err(Error::Arguments(format!(
                "the program runs on {} devices but {} argument lists were given",
                self.devices.len(),
                inputs.len()
            )));
        }
        let donated =
            inputs.first().map(|list| self.donated(list)).transpose()?.unwrap_or_default();
        for list in &inputs {
            if self.donated(list)? != donated {
                return Err(Error::Arguments(
                    "every device must donate the same inputs".to_owned(),
                ));
            }
            if list.iter().any(|a| a.array().buffers.len() != 1) {
                return Err(Error::Arguments(
                    "per-core argument lists take arrays on one core".to_owned(),
                ));
            }
        }
        let arrays: Vec<Vec<&DeviceArray>> =
            inputs.iter().map(|list| list.iter().map(Arg::array).collect()).collect();
        for list in &arrays {
            self.check_inputs(list)?;
        }
        let buffers: Vec<Vec<&tpu_pjrt::Buffer>> =
            arrays.iter().map(|list| list.iter().map(|a| &a.buffers[0]).collect()).collect();
        let outputs = self.executable.execute_donating(&buffers, &donated)?;
        // The donated arrays are dropped here, after the execution consumed
        // them.
        drop(inputs);
        Ok(outputs
            .into_iter()
            .map(|list| {
                list.into_iter()
                    .zip(&self.outputs)
                    .map(|(buffer, spec)| DeviceArray { buffers: vec![buffer], spec: spec.clone() })
                    .collect()
            })
            .collect())
    }

    /// The positions of the donated inputs, which must have an output
    /// aliased to them.
    fn donated(&self, inputs: &[Arg<'_>]) -> Result<Vec<usize>> {
        let donated: Vec<usize> = inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| matches!(input, Arg::Donate(_)))
            .map(|(i, _)| i)
            .collect();
        if let Some(&i) = donated.iter().find(|&&i| !self.aliases.iter().any(|&(a, _)| a == i)) {
            return Err(Error::Arguments(format!(
                "input {i} is donated but no output is aliased to it"
            )));
        }
        Ok(donated)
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
    replicate(client, std::slice::from_ref(device), array)
}

/// `array` on each of `devices`.
fn replicate(client: &Client, devices: &[Device], array: &HostArray) -> Result<DeviceArray> {
    let spec = array.spec();
    let buffers = devices
        .iter()
        .map(|d| Ok(client.buffer_from_bytes(spec.dtype, array.bytes(), &spec.dims, d)?))
        .collect::<Result<Vec<_>>>()?;
    Ok(DeviceArray { buffers, spec: spec.clone() })
}

fn no_such_device(index: usize, devices: &[Device]) -> Error {
    Error::Arguments(format!("core {index} does not exist: the client has {}", devices.len()))
}

/// An array in TPU memory: the weights of a model, or the activations
/// passed from one kernel to the next without going through the host.
///
/// It has a buffer on each core it lives on, of the same type: the same
/// values on each ([`Runtime::upload`] on several cores), or each core's own
/// ([`Runtime::upload_shards`], and what the cores of a program compute).
pub struct DeviceArray {
    buffers: Vec<tpu_pjrt::Buffer>,
    spec: TensorSpec,
}

impl DeviceArray {
    /// Element type and dimensions.
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }

    /// Number of cores the array has a buffer on.
    pub fn cores(&self) -> usize {
        self.buffers.len()
    }

    /// Copies the array back to the host: the buffer of its first core.
    pub fn to_host(&self) -> Result<HostArray> {
        self.shard_to_host(0)
    }

    /// Copies the buffer of each core back to the host.
    pub fn to_host_shards(&self) -> Result<Vec<HostArray>> {
        (0..self.buffers.len()).map(|r| self.shard_to_host(r)).collect()
    }

    fn shard_to_host(&self, core: usize) -> Result<HostArray> {
        let buffer = self
            .buffers
            .get(core)
            .ok_or_else(|| Error::Arguments(format!("the array has no buffer on core {core}")))?;
        HostArray::from_bytes(self.spec.clone(), buffer.to_bytes()?)
            .map_err(|e| Error::Arguments(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xla_options_parse_with_their_types() {
        let options = parse_xla_options(
            " xla_tpu_autofdo=false, xla_jf_program_hbm_alignment_in_kib=1,\
             xla_tpu_vmem_scavenging_mode=SAFE_IFF_KERNEL_REQUIRED, f=2.5, q=\"1\", n=-3,",
        )
        .unwrap();
        let expected = [
            ("f", OptionOverride::Double(2.5)),
            ("n", OptionOverride::Int(-3)),
            ("q", OptionOverride::String("1".into())),
            ("xla_jf_program_hbm_alignment_in_kib", OptionOverride::Int(1)),
            ("xla_tpu_autofdo", OptionOverride::Bool(false)),
            (
                "xla_tpu_vmem_scavenging_mode",
                OptionOverride::String("SAFE_IFF_KERNEL_REQUIRED".into()),
            ),
        ];
        assert_eq!(
            options.into_iter().collect::<Vec<_>>(),
            expected.map(|(k, v)| (k.to_owned(), v))
        );
        assert!(parse_xla_options("").unwrap().is_empty());
        for bad in ["novalue", "=1", "a=1,a=2", "a b=1"] {
            assert!(matches!(parse_xla_options(bad), Err(Error::XlaOptions(_))), "{bad}");
        }
    }

    #[test]
    fn xla_options_change_the_cache_key_and_nothing_else_by_default() {
        let plain = CompileOptions::on_devices(&[0]);
        let mut overridden = plain.clone();
        overridden.env_option_overrides = parse_xla_options("xla_tpu_autofdo=false").unwrap();
        let key =
            |options: &CompileOptions| cache::program_key(1, "module {}", &options.encode(), b"");
        assert_ne!(key(&plain), key(&overridden));
        let mut empty = plain.clone();
        empty.env_option_overrides = parse_xla_options("").unwrap();
        assert_eq!(key(&plain), key(&empty));
    }
}
