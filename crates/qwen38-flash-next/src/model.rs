//! Native model-parallel text execution with bounded per-core HBM residency.
//! This baseline streams checkpoint weights and selected experts as needed;
//! contiguous layer stages retain their own weights, kernels and request state.
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use tpu_kernel::{Kernel, KernelError};
use tpu_kv_cache::{HierarchicalKvCache, KvLayout, KvScope, KvStats, KvToken, TpuKvStore};
use tpu_runtime::{Arg, CompiledKernel, DeviceArray, Runtime};
use tpu_transformer_kernels::{self as common, DeltaStepOptions, Heads, LinearOptions, Numerics};
use tpu_types::{Bf16, DType, HostArray, TensorSpec};

use crate::kernels::{self, Unary};
use crate::parallel::LayerPartition;
use crate::weights::{WeightCache, array};
use crate::{Error, FlashCheckpoint, FlashConfig, FlashLayerKind, NgramContext, Result};

/// KV storage precision, independent of the original checkpoint weights.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum KvPrecision {
    /// Lossy signed int4 with a float32 scale per token and 128 channels.
    #[default]
    Int4,
    /// Original bf16 KV, useful for numerical reference comparisons.
    Bf16,
}

/// Memory and context policy. Quantization is read from the checkpoint and
/// cannot be overridden: this backend uses its AutoRound GPTQ W4A16 profile.
#[derive(Clone, Debug)]
pub struct ModelOptions {
    /// Total prompt plus output context, at most the checkpoint limit.
    pub max_len: usize,
    /// Resident weight payload budget per core, excluding activations and KV state.
    pub weight_cache_bytes: usize,
    /// Hot KV page budget per core. Zero selects a single-request bound across
    /// that core's QSA layers; page size is 16 tokens. RAM keeps the full history.
    pub hot_pages: usize,
    /// RAM and hot-HBM KV encoding; does not affect DeltaNet or index state.
    pub kv_precision: KvPrecision,
}
impl Default for ModelOptions {
    fn default() -> Self {
        Self {
            max_len: 4096,
            weight_cache_bytes: 6 << 30,
            hot_pages: 0,
            kv_precision: KvPrecision::Int4,
        }
    }
}
/// Sampling does not change weight or activation quantization.
#[derive(Clone, Copy, Debug, Default)]
pub enum Sampling {
    /// First maximum, with argmax computed on TPU.
    #[default]
    Greedy,
    /// Gumbel-max temperature sampling on TPU with a reproducible seed.
    Temperature {
        /// Positive finite softmax temperature.
        temperature: f32,
        /// Counter-based random seed.
        seed: u64,
    },
}
/// Generation limit and extra stop tokens (checkpoint EOS always stops).
#[derive(Clone, Debug)]
pub struct GenerateOptions {
    /// Maximum number of generated tokens, clipped to remaining context.
    pub max_new_tokens: usize,
    /// Greedy or temperature sampling.
    pub sampling: Sampling,
    /// Additional stop IDs, e.g. the tokenizer's im_end token.
    pub stop: Vec<u32>,
}
impl Default for GenerateOptions {
    fn default() -> Self {
        Self { max_new_tokens: 128, sampling: Sampling::Greedy, stop: Vec::new() }
    }
}
/// Generated IDs, including any terminal stop ID.
pub struct Generation {
    /// Output sequence.
    pub tokens: Vec<u32>,
    /// Whether generation ended on a stop ID rather than its budget.
    pub stopped: bool,
}
enum LayerState {
    Delta {
        conv: Option<DeviceArray>,
        memory: Option<DeviceArray>,
    },
    Qsa {
        index: Option<DeviceArray>,
        partial: Vec<Vec<f32>>,
        staging: Option<(DeviceArray, DeviceArray)>,
    },
}
struct PleState {
    context: NgramContext,
    history: Option<DeviceArray>,
}
/// Mutable request state owned by one model. A failed partial forward poisons
/// it; release it and start a new request rather than retrying modified state.
/// Manually managed requests must call Model::release to free their RAM KV.
pub struct State {
    owner: u64,
    request: u64,
    position: usize,
    poisoned: bool,
    released: bool,
    layers: Vec<LayerState>,
    ple: Vec<PleState>,
    draw: u32,
}
impl State {
    /// Number of input tokens consumed into the recurrent/KV state.
    pub fn position(&self) -> usize {
        self.position
    }
    /// Whether another input token may be consumed.
    pub fn is_valid(&self) -> bool {
        !self.poisoned && !self.released
    }
}
static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);
fn owner() -> Result<u64> {
    let mut n = NEXT_OWNER.load(Ordering::Relaxed);
    loop {
        let next =
            n.checked_add(1).ok_or_else(|| Error::Request("model identity overflow".into()))?;
        match NEXT_OWNER.compare_exchange_weak(n, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(n),
            Err(v) => n = v,
        }
    }
}
fn next(out: &mut impl Iterator<Item = DeviceArray>) -> Result<DeviceArray> {
    out.next().ok_or_else(|| Error::Request("kernel omitted an output".into()))
}
fn one(out: Vec<DeviceArray>) -> Result<DeviceArray> {
    if out.len() != 1 {
        return Err(Error::Request("expected one kernel output".into()));
    }
    next(&mut out.into_iter())
}
const N: Numerics = Numerics::Bf16;
const ROWS: usize = 16;

struct Stage {
    runtime: Runtime,
    weights: WeightCache,
    kernels: HashMap<String, Rc<CompiledKernel>>,
    kv: HierarchicalKvCache<TpuKvStore<'static>>,
}

/// Complete native text path: PLE, gated residuals, DeltaNet, QSA sparse
/// attention, routed W4A16 experts and untied output projection. Heavy math
/// executes on TPU; the host handles weight paging, routing/top-k and KV I/O.
pub struct Model<'r> {
    _source: &'r Runtime,
    stages: Vec<Stage>,
    active: usize,
    partition: LayerPartition,
    checkpoint: FlashCheckpoint,
    options: ModelOptions,
    identity: u64,
    request_counter: u64,
    index_blocks: usize,
    selected_rows: usize,
}
impl<'r> Model<'r> {
    /// Opens the original checkpoint, partitions layers over Runtime::cores,
    /// and initializes independent bounded per-core caches. Activations move
    /// through PJRT device copies; the model never runs in Python.
    pub fn load(runtime: &'r Runtime, dir: &Path, options: ModelOptions) -> Result<Self> {
        let checkpoint = FlashCheckpoint::open(dir)?;
        let c = &checkpoint.config;
        if options.max_len == 0
            || options.max_len > c.max_positions
            || options.max_len > i32::MAX as usize
        {
            return Err(Error::Config("invalid total context limit".into()));
        }
        if c.quant_group != 128 {
            return Err(Error::Config("this execution path preserves the notebook's symmetric W4A16 group-128 profile only".into()));
        }
        if c.head_dim != 256
            || c.delta_key_dim != 128
            || c.delta_value_dim != 128
            || c.conv_taps != 4
            || c.delta_values > 128
            || c.qsa.head_dim() % 128 != 0
            || c.qsa.compress_ratio() > 16
            || !16usize.is_multiple_of(c.qsa.compress_ratio())
            || c.branches > 128
            || !c.hidden.is_multiple_of(128)
            || !c.ple_dim.is_multiple_of(128)
            || c.ple_conv_taps > 16
            || c.ple_conv_taps < 2
            || (c.ple_conv_taps - 1) * c.ngram_size >= 16
        {
            return Err(Error::Config(
                "Flash architecture exceeds the implemented kernel layouts".into(),
            ));
        }
        let largest = c
            .vocab
            .checked_mul(c.hidden)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| Error::Config("output projection size overflow".into()))?;
        if options.weight_cache_bytes < largest {
            return Err(Error::Config(format!(
                "weight cache must hold the bf16 output projection ({largest} bytes)"
            )));
        }
        let partition = LayerPartition::new(c.layers.len(), runtime.cores())?;
        let bound = c.qsa.hot_page_bound(16, options.max_len)?;
        let mut stages = Vec::new();
        for (core, range) in partition.ranges().iter().enumerate() {
            let qsa_layers =
                c.layers[range.clone()].iter().filter(|&&k| k == FlashLayerKind::Qsa).count();
            let hot_pages = if options.hot_pages == 0 {
                if qsa_layers == 0 { 1 } else { bound * qsa_layers }
            } else {
                options.hot_pages
            };
            if qsa_layers > 0 && hot_pages < bound {
                return Err(Error::Config(format!(
                    "core {core}: hot pool needs at least {bound} pages for a complete query"
                )));
            }
            let layout = KvLayout::new(16, c.kv_width(), hot_pages, DType::BF16)?;
            let layout = if options.kv_precision == KvPrecision::Int4 {
                layout.with_int4()?
            } else {
                layout
            };
            let view = runtime.for_device(core)?;
            stages.push(Stage {
                weights: WeightCache::new(&view, options.weight_cache_bytes),
                kv: HierarchicalKvCache::new(TpuKvStore::new_owned(view.clone(), layout)?),
                runtime: view,
                kernels: HashMap::new(),
            });
        }
        let index_blocks = options.max_len.div_ceil(c.qsa.compress_ratio()).next_multiple_of(128);
        let selected_rows = options
            .max_len
            .min(c.qsa.token_budget() + c.qsa.compress_ratio() - 1)
            .next_multiple_of(128);
        Ok(Self {
            _source: runtime,
            stages,
            active: 0,
            partition,
            checkpoint,
            options,
            identity: owner()?,
            request_counter: 0,
            index_blocks,
            selected_rows,
        })
    }
    /// Exact architecture and quantization group parsed from the checkpoint.
    pub fn config(&self) -> &FlashConfig {
        &self.checkpoint.config
    }
    /// Current resident weight payload (not total peak HBM).
    pub fn weight_bytes(&self) -> usize {
        self.stages.iter().map(|s| s.weights.bytes()).sum()
    }
    /// Placement counters for every request served by this model.
    pub fn kv_stats(&self) -> KvStats {
        let mut total = KvStats::default();
        for stage in &self.stages {
            let s = stage.kv.stats();
            total.resolutions += s.resolutions;
            total.hits += s.hits;
            total.misses += s.misses;
            total.evictions += s.evictions;
            total.kv_upload_bytes += s.kv_upload_bytes;
            total.failed_uploads += s.failed_uploads;
        }
        total
    }
    /// Layer ownership in global model order; weights and states are not replicated.
    pub fn partition(&self) -> &LayerPartition {
        &self.partition
    }
    /// Current resident weight payload per core, in partition order.
    pub fn weight_bytes_per_core(&self) -> Vec<usize> {
        self.stages.iter().map(|s| s.weights.bytes()).collect()
    }
    /// Allocated hot-KV payload per core (excluding temporary attention staging).
    pub fn hot_kv_bytes_per_core(&self) -> Vec<usize> {
        self.stages.iter().map(|s| s.kv.layout().device_bytes()).collect()
    }
    fn kernel(
        &mut self,
        key: String,
        build: impl FnOnce() -> std::result::Result<Kernel, KernelError>,
    ) -> Result<Rc<CompiledKernel>> {
        if let Some(k) = self.stages[self.active].kernels.get(&key) {
            return Ok(k.clone());
        }
        let k = Rc::new(self.stages[self.active].runtime.compile(&build()?)?);
        self.stages[self.active].kernels.insert(key, k.clone());
        Ok(k)
    }
    fn run(
        &mut self,
        key: String,
        build: impl FnOnce() -> std::result::Result<Kernel, KernelError>,
        args: &[&DeviceArray],
    ) -> Result<Vec<DeviceArray>> {
        Ok(self.kernel(key, build)?.run_device(args)?)
    }
    fn zeros(&self, rows: usize, width: usize, dtype: DType) -> Result<DeviceArray> {
        let s = TensorSpec::new(dtype, vec![rows as i64, width as i64]);
        let bytes = s.size_in_bytes().ok_or_else(|| Error::Config("state size overflow".into()))?;
        Ok(self.stages[self.active]
            .runtime
            .upload(&HostArray::from_bytes(s, vec![0; bytes]).map_err(array)?)?)
    }
    fn ints(&self, values: &[i32]) -> Result<DeviceArray> {
        Ok(self.stages[self.active]
            .runtime
            .upload(&HostArray::s32([values.len() as i64], values).map_err(array)?)?)
    }
    fn row(&self, a: &HostArray, branches: usize) -> Result<DeviceArray> {
        let values = a.to_f32().map_err(array)?;
        let row = values.repeat(branches);
        Ok(self.stages[self.active]
            .runtime
            .upload(&HostArray::bf16([16, row.len() as i64], &row.repeat(16)).map_err(array)?)?)
    }
    fn resize(&mut self, x: &DeviceArray, width: usize) -> Result<DeviceArray> {
        let old = x.spec().dims[1];
        one(self.run(
            format!("resize:{old}:{width}"),
            || kernels::resize(old, width as i64, N),
            &[x],
        )?)
    }
    fn unary(&mut self, x: &DeviceArray, op: Unary) -> Result<DeviceArray> {
        let w = x.spec().dims[1];
        one(self.run(format!("unary:{w}:{op:?}"), || kernels::elementwise(w, op, N), &[x])?)
    }
    fn binary(&mut self, x: &DeviceArray, y: &DeviceArray, op: Unary) -> Result<DeviceArray> {
        let w = x.spec().dims[1];
        one(self.run(format!("binary:{w}:{op:?}"), || kernels::elementwise(w, op, N), &[x, y])?)
    }
    fn dense(
        &mut self,
        x: &DeviceArray,
        prefix: &str,
        logical_output: usize,
    ) -> Result<DeviceArray> {
        let input = x.spec().dims[1] as usize;
        let output = logical_output.next_multiple_of(128);
        let w = self.stages[self.active].weights.dense(
            &self.checkpoint.tensors,
            &format!("{prefix}.weight"),
            input,
            output,
        )?;
        one(self.run(
            format!("linear:{input}:{output}"),
            || {
                common::linear_with(
                    16,
                    input as i64,
                    output as i64,
                    LinearOptions { numerics: N, ..Default::default() },
                )
            },
            &[x, &w],
        )?)
    }
    fn norm(
        &mut self,
        x: &DeviceArray,
        name: &str,
        groups: usize,
        width: usize,
    ) -> Result<DeviceArray> {
        let gamma = self.stages[self.active].weights.vector(
            &self.checkpoint.tensors,
            name,
            groups * width,
            1.,
        )?;
        let eps = self.config().norm_eps;
        one(self.run(
            format!("norm:{groups}:{width}:{eps}"),
            || kernels::group_norm(groups as i64, width as i64, eps, N),
            &[x, &gamma],
        )?)
    }
    fn hc(
        &mut self,
        x: &DeviceArray,
        prefix: &str,
        c: &FlashConfig,
        inject: bool,
    ) -> Result<(DeviceArray, Option<DeviceArray>)> {
        let normed = self.norm(x, &format!("{prefix}.hc_norm.weight"), c.branches, c.hidden)?;
        let down =
            self.dense(&normed, &format!("{prefix}.input_mix_weight_down"), c.residual_rank)?;
        let hidden = self.unary(&down, Unary::ScaledSilu(c.branches as f32))?;
        let up =
            self.dense(&hidden, &format!("{prefix}.input_mix_weight_up"), c.branches * c.hidden)?;
        let mixed = one(self.run(
            format!("hc_mix:{}:{}", c.branches, c.hidden),
            || kernels::residual_mix(c.branches as i64, c.hidden as i64, N),
            &[&normed, &up],
        )?)?;
        let gates = if inject {
            Some(self.dense(&normed, &format!("{prefix}.block_inject_weight"), c.branches)?)
        } else {
            None
        };
        Ok((mixed, gates))
    }
    fn inject(
        &mut self,
        hyper: &DeviceArray,
        block: &DeviceArray,
        gates: &DeviceArray,
        c: &FlashConfig,
    ) -> Result<DeviceArray> {
        one(self.run(
            format!("hc_inject:{}:{}", c.branches, c.hidden),
            || kernels::residual_inject(c.branches as i64, c.hidden as i64, N),
            &[hyper, block, gates],
        )?)
    }
    /// Allocates recurrence and index state. KV history is created lazily in
    /// the shared RAM cache. Call release when abandoning a manual request.
    pub fn new_state(&mut self) -> Result<State> {
        self.request_counter = self
            .request_counter
            .checked_add(1)
            .ok_or_else(|| Error::Request("request identity overflow".into()))?;
        let c = self.config().clone();
        let mut layers = Vec::new();
        for (layer, kind) in c.layers.iter().enumerate() {
            self.active = self.partition.owner(layer)?;
            layers.push(match kind {
                FlashLayerKind::DeltaNet => LayerState::Delta {
                    conv: Some(self.zeros(
                        16,
                        2 * c.delta_keys * c.delta_key_dim + c.delta_values * c.delta_value_dim,
                        DType::BF16,
                    )?),
                    memory: Some(self.zeros(
                        c.delta_values * c.delta_key_dim,
                        c.delta_value_dim,
                        DType::F32,
                    )?),
                },
                FlashLayerKind::Qsa => LayerState::Qsa {
                    index: Some(self.zeros(self.index_blocks, c.qsa.head_dim(), DType::BF16)?),
                    partial: Vec::new(),
                    staging: Some((
                        self.zeros(self.selected_rows, c.kv_width(), DType::BF16)?,
                        self.zeros(self.selected_rows, c.kv_width(), DType::BF16)?,
                    )),
                },
            });
        }
        let ple = c
            .ple_layers
            .iter()
            .map(|&layer| {
                self.active = self.partition.owner(layer - 1)?;
                Ok(PleState {
                    context: NgramContext::default(),
                    history: Some(self.zeros(16, c.hidden * c.branches, DType::BF16)?),
                })
            })
            .collect::<Result<_>>()?;
        Ok(State {
            owner: self.identity,
            request: self.request_counter,
            position: 0,
            poisoned: false,
            released: false,
            layers,
            ple,
            draw: 0,
        })
    }
    /// Releases a manually managed request's RAM history and device state.
    pub fn release(&mut self, state: &mut State) -> Result<()> {
        if state.owner != self.identity {
            return Err(Error::Request("state belongs to another model".into()));
        }
        for stage in &mut self.stages {
            stage.kv.remove_request(state.request);
        }
        state.layers.clear();
        state.ple.clear();
        state.released = true;
        Ok(())
    }
    fn ple(
        &mut self,
        hyper: &DeviceArray,
        token: u32,
        layer: usize,
        index: usize,
        state: &mut PleState,
        c: &FlashConfig,
    ) -> Result<DeviceArray> {
        let embeddings = self.checkpoint.ngram[index].lookup(
            &self.checkpoint.tensors,
            &[token],
            &mut state.context,
        )?;
        let embeddings = self.row(&embeddings, 1)?;
        let prefix = format!("model.language_model.layers.{layer}.ple");
        let w = c.hidden * c.branches;
        let key = self.dense(&embeddings, &format!("{prefix}.key_proj"), w)?;
        let key = self.norm(&key, &format!("{prefix}.norm_key.weight"), c.branches, c.hidden)?;
        let value = self.dense(&embeddings, &format!("{prefix}.value_proj"), c.hidden)?;
        let query =
            self.norm(hyper, &format!("{prefix}.norm_query.weight"), c.branches, c.hidden)?;
        let gated = one(self.run(
            format!("ple_gate:{}:{}", c.branches, c.hidden),
            || kernels::ple_gate(c.branches as i64, c.hidden as i64, N),
            &[&key, &query, &value],
        )?)?;
        let normed =
            self.norm(&gated, &format!("{prefix}.norm_conv.weight"), c.branches, c.hidden)?;
        let taps = self.stages[self.active].weights.taps(
            &self.checkpoint.tensors,
            &format!("{prefix}.conv1d.weight"),
            w,
            c.ple_conv_taps,
        )?;
        let history =
            state.history.take().ok_or_else(|| Error::Request("PLE state lost".into()))?;
        let mut out = self
            .run(
                format!("ple_conv:{w}:{}:{}", c.ple_conv_taps, c.ngram_size),
                || kernels::ple_conv(w as i64, c.ple_conv_taps as i64, c.ngram_size as i64, N),
                &[&gated, &normed, &history, &taps],
            )?
            .into_iter();
        let injection = next(&mut out)?;
        state.history = Some(next(&mut out)?);
        self.binary(hyper, &injection, Unary::Add)
    }
    fn delta(
        &mut self,
        x: &DeviceArray,
        layer: usize,
        state: &mut LayerState,
        c: &FlashConfig,
    ) -> Result<DeviceArray> {
        let LayerState::Delta { conv, memory } = state else {
            return Err(Error::Request("wrong DeltaNet state".into()));
        };
        let prefix = format!("model.language_model.layers.{layer}.linear_attn");
        let width = 2 * c.delta_keys * c.delta_key_dim + c.delta_values * c.delta_value_dim;
        let qkv = self.dense(x, &format!("{prefix}.in_proj_qkv"), width)?;
        let z =
            self.dense(x, &format!("{prefix}.in_proj_z"), c.delta_values * c.delta_value_dim)?;
        let beta = self.dense(x, &format!("{prefix}.in_proj_b"), c.delta_values)?;
        let decay = self.dense(x, &format!("{prefix}.in_proj_a"), c.delta_values)?;
        let taps = self.stages[self.active].weights.taps(
            &self.checkpoint.tensors,
            &format!("{prefix}.conv1d.weight"),
            width,
            4,
        )?;
        let log = self.stages[self.active].weights.vector(
            &self.checkpoint.tensors,
            &format!("{prefix}.A_log"),
            128,
            0.,
        )?;
        let bias = self.stages[self.active].weights.vector(
            &self.checkpoint.tensors,
            &format!("{prefix}.dt_bias"),
            128,
            0.,
        )?;
        let norm = self.stages[self.active].weights.vector(
            &self.checkpoint.tensors,
            &format!("{prefix}.norm.weight"),
            128,
            0.,
        )?;
        let heads = Heads {
            delta_keys: c.delta_keys as i64,
            delta_values: c.delta_values as i64,
            attention: c.attention_heads as i64,
            attention_kv: c.kv_heads as i64,
        };
        let options = DeltaStepOptions {
            sigmoid_gate: c.output_gate == "sigmoid",
            checkpoint_rounding: true,
            in_place: true,
        };
        let eps = c.norm_eps;
        let kernel = self.kernel(format!("delta:{heads:?}:{}", options.sigmoid_gate), || {
            common::delta_step_with(heads, eps, N, options)
        })?;
        let conv_in = conv.take().ok_or_else(|| Error::Request("convolution state lost".into()))?;
        let mem_in = memory.take().ok_or_else(|| Error::Request("delta memory lost".into()))?;
        let mut outputs = kernel
            .call(vec![
                Arg::Keep(&qkv),
                Arg::Keep(&z),
                Arg::Keep(&beta),
                Arg::Keep(&decay),
                Arg::Donate(conv_in),
                Arg::Keep(&taps),
                Arg::Keep(&log),
                Arg::Keep(&bias),
                Arg::Keep(&norm),
                Arg::Donate(mem_in),
            ])?
            .into_iter();
        let mixed = next(&mut outputs)?;
        *conv = Some(next(&mut outputs)?);
        *memory = Some(next(&mut outputs)?);
        self.dense(&mixed, &format!("{prefix}.out_proj"), c.hidden)
    }
    fn rope(&self, position: usize, c: &FlashConfig) -> Result<(DeviceArray, DeviceArray)> {
        let mut cos = vec![0.; 128];
        let mut sin = vec![0.; 128];
        for i in 0..c.rotary_dim / 2 {
            let inv = c.rope_theta.powf(-2. * i as f64 / c.rotary_dim as f64) as f32;
            let angle = position as f32 * inv;
            cos[i] = Bf16::from_f32(angle.cos()).to_f32();
            sin[i] = Bf16::from_f32(angle.sin()).to_f32();
        }
        Ok((
            self.stages[self.active]
                .runtime
                .upload(&HostArray::f32([1, 128], &cos).map_err(array)?)?,
            self.stages[self.active]
                .runtime
                .upload(&HostArray::f32([1, 128], &sin).map_err(array)?)?,
        ))
    }
    fn qsa(
        &mut self,
        x: &DeviceArray,
        layer: usize,
        request: u64,
        position: usize,
        state: &mut LayerState,
        c: &FlashConfig,
    ) -> Result<DeviceArray> {
        let LayerState::Qsa { index, partial, staging } = state else {
            return Err(Error::Request("wrong QSA state".into()));
        };
        let prefix = format!("model.language_model.layers.{layer}.self_attn");
        let (heads, kv, hd, ih, id, rot) = (
            c.attention_heads,
            c.kv_heads,
            c.head_dim,
            c.qsa.heads(),
            c.qsa.head_dim(),
            c.rotary_dim,
        );
        let ratio = c.qsa.compress_ratio();
        let visible = position + 1;
        let qg = self.dense(x, &format!("{prefix}.q_proj"), heads * hd * 2)?;
        let key = self.dense(x, &format!("{prefix}.k_proj"), kv * hd)?;
        let value = self.dense(x, &format!("{prefix}.v_proj"), kv * hd)?;
        let iqk = self.dense(x, &format!("{prefix}.indexer.index_qk_proj"), (ih + 1) * id)?;
        let qn = self.stages[self.active].weights.vector(
            &self.checkpoint.tensors,
            &format!("{prefix}.q_norm.weight"),
            hd,
            1.,
        )?;
        let kn = self.stages[self.active].weights.vector(
            &self.checkpoint.tensors,
            &format!("{prefix}.k_norm.weight"),
            hd,
            1.,
        )?;
        let iqn = self.stages[self.active].weights.vector(
            &self.checkpoint.tensors,
            &format!("{prefix}.indexer.q_layernorm.weight"),
            id,
            1.,
        )?;
        let (cos, sin) = self.rope(position, c)?;
        let eps = c.norm_eps;
        let mut outputs = self
            .run(
                format!("qsa_prepare:{heads}:{kv}:{hd}:{ih}:{id}:{rot}"),
                || {
                    kernels::qsa_prepare(
                        heads as i64,
                        kv as i64,
                        hd as i64,
                        ih as i64,
                        id as i64,
                        rot as i64,
                        eps,
                        N,
                    )
                },
                &[&qg, &key, &value, &iqk, &qn, &kn, &iqn, &cos, &sin],
            )?
            .into_iter();
        let queries = next(&mut outputs)?;
        let gates = next(&mut outputs)?;
        let iq = next(&mut outputs)?;
        let keys = next(&mut outputs)?.to_host()?;
        let values = next(&mut outputs)?.to_host()?;
        let raw = next(&mut outputs)?.to_host()?.to_f32().map_err(array)?;
        let scope = KvScope { request, layer: layer as u32 };
        self.stages[self.active].kv.write_token(
            KvToken { scope, position },
            &keys.bytes()[..kv * hd * 2],
            &values.bytes()[..kv * hd * 2],
        )?;
        partial.push(raw[..id].to_vec());
        if partial.len() == ratio {
            let mut data = vec![0.; ROWS * id];
            for (row, values) in partial.iter().enumerate() {
                data[row * id..(row + 1) * id].copy_from_slice(values);
            }
            let raw = self.stages[self.active]
                .runtime
                .upload(&HostArray::bf16([16, id as i64], &data).map_err(array)?)?;
            let scale = self.stages[self.active].weights.vector(
                &self.checkpoint.tensors,
                &format!("{prefix}.indexer.k_layernorm.weight"),
                id,
                1.,
            )?;
            let (cos, sin) = self.rope(visible - ratio, c)?;
            let compressed = one(self.run(
                format!("qsa_compress:{id}:{ratio}:{rot}"),
                || kernels::qsa_compress(id as i64, ratio as i64, rot as i64, eps, N),
                &[&raw, &scale, &cos, &sin],
            )?)?;
            let block = self.ints(&[(visible / ratio - 1) as i32])?;
            let nblocks = self.index_blocks;
            let write = self.kernel(format!("index_write:{id}:{nblocks}"), || {
                kernels::index_write(id as i64, nblocks as i64, N)
            })?;
            let old = index.take().ok_or_else(|| Error::Request("index cache lost".into()))?;
            *index = Some(one(write.call(vec![
                Arg::Keep(&block),
                Arg::Keep(&compressed),
                Arg::Donate(old),
            ])?)?);
            partial.clear();
        }
        let completed = visible / ratio;
        let selection = if completed == 0 {
            c.qsa.select_scores(&[], visible)?
        } else {
            let count = self.ints(&[completed as i32])?;
            let blocks = self.index_blocks;
            let active = completed.max(128).next_power_of_two().min(blocks);
            let cache = index.as_ref().ok_or_else(|| Error::Request("index cache lost".into()))?;
            let scores = one(self.run(
                format!("qsa_scores:{ih}:{id}:{blocks}:{active}"),
                || kernels::qsa_scores(ih as i64, id as i64, blocks as i64, active as i64, N),
                &[&count, &iq, cache],
            )?)?
            .to_host()?
            .to_f32()
            .map_err(array)?;
            c.qsa.select_scores(&scores[..completed], visible)?
        };
        let layout = self.stages[self.active].kv.layout();
        let hot_rows = layout.hot_pages() * layout.page_rows();
        let limit = self.selected_rows;
        let width = c.kv_width();
        // Compile before borrowing the resolver, so its borrow protects the
        // hot arrays through gather and the attention execution.
        let gather = if layout.is_int4() {
            self.kernel(format!("kv_gather_int4:{width}:{hot_rows}:{limit}"), || {
                kernels::kv_gather_int4(
                    width as i64,
                    layout.hot_pages() as i64,
                    layout.page_rows() as i64,
                    layout.int4_page_words() as i64,
                    limit as i64,
                )
            })?
        } else {
            self.kernel(format!("kv_gather:{width}:{hot_rows}:{limit}:{ratio}"), || {
                kernels::kv_gather(width as i64, hot_rows as i64, limit as i64, ratio as i64, N)
            })?
        };
        let attend = self.kernel(format!("sparse_attention:{heads}:{kv}:{hd}:{limit}"), || {
            kernels::sparse_attention(heads as i64, kv as i64, hd as i64, limit as i64, N)
        })?;
        let view = self.stages[self.active].runtime.clone();
        let resolved = self.stages[self.active].kv.resolve(&selection.kv_tokens(scope))?;
        let count = resolved.physical_rows.len();
        let mut groups = vec![0i32; 1 + if layout.is_int4() { limit } else { limit / ratio }];
        groups[0] = count as i32;
        if layout.is_int4() {
            groups[1..1 + count].copy_from_slice(&resolved.physical_rows);
        } else {
            for (i, chunk) in resolved.physical_rows.chunks(ratio).enumerate() {
                if chunk.iter().enumerate().any(|(j, &r)| r != chunk[0] + j as i32) {
                    return Err(Error::Request(
                        "QSA compression block is not contiguous in the hot page".into(),
                    ));
                }
                groups[i + 1] = chunk[0];
            }
        }
        let groups =
            view.upload(&HostArray::s32([groups.len() as i64], &groups).map_err(array)?)?;
        let count_array = view.upload(&HostArray::s32([1], &[count as i32]).map_err(array)?)?;
        let (hotk, hotv) = resolved.store.buffers()?;
        let (oldk, oldv) =
            staging.take().ok_or_else(|| Error::Request("attention staging lost".into()))?;
        let mut gathered = gather
            .call(vec![
                Arg::Keep(&groups),
                Arg::Keep(hotk),
                Arg::Keep(hotv),
                Arg::Donate(oldk),
                Arg::Donate(oldv),
            ])?
            .into_iter();
        let sk = next(&mut gathered)?;
        let sv = next(&mut gathered)?;
        let attended = one(attend.run_device(&[&count_array, &queries, &gates, &sk, &sv])?)?;
        *staging = Some((sk, sv));
        drop(resolved);
        self.dense(&attended, &format!("{prefix}.o_proj"), c.hidden)
    }
    #[allow(clippy::too_many_arguments)] // Original and padded matrix dimensions must remain explicit.
    fn quant_run(
        &mut self,
        x: &DeviceArray,
        prefix: &str,
        input: usize,
        output: usize,
        k: usize,
        n: usize,
        group: usize,
    ) -> Result<DeviceArray> {
        let (w, s) = self.stages[self.active].weights.quant(
            &self.checkpoint.tensors,
            prefix,
            input,
            output,
            k,
            n,
            group,
        )?;
        one(self.run(
            format!("int4_reconstruct:{k}:{n}:{group}"),
            || {
                common::linear_int4_with(
                    16,
                    k as i64,
                    n as i64,
                    (group as i64, DType::F32),
                    false,
                    N,
                    true,
                )
            },
            &[x, &w, &s],
        )?)
    }
    fn moe(&mut self, x: &DeviceArray, layer: usize, c: &FlashConfig) -> Result<DeviceArray> {
        let prefix = format!("model.language_model.layers.{layer}.mlp");
        let logits = self
            .dense(x, &format!("{prefix}.gate"), c.experts)?
            .to_host()?
            .to_f32()
            .map_err(array)?;
        let logits = &logits[..c.experts];
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(Error::Request("non-finite expert routing logits".into()));
        }
        let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let probs: Vec<_> = logits.iter().map(|x| (x - maximum).exp()).collect();
        let denom: f32 = probs.iter().sum();
        let probs: Vec<_> = probs.iter().map(|x| x / denom).collect();
        let mut ids: Vec<_> = (0..c.experts).collect();
        ids.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        ids.truncate(c.experts_per_token);
        let total: f32 = ids.iter().map(|&i| probs[i]).sum();
        ids.sort_unstable();
        let mut acc = self.zeros(16, c.hidden, DType::BF16)?;
        // Padding adds only zero coefficients/groups, preserving every real
        // notebook int4 nibble and original f16 scale exactly.
        let input_k = c.hidden.next_multiple_of(8 * c.quant_group.max(128));
        let expert_input = self.resize(x, input_k)?;
        for expert in ids {
            let p = format!("{prefix}.experts.{expert}");
            let n = c.expert_width.next_multiple_of(128);
            let gate = self.quant_run(
                &expert_input,
                &format!("{p}.gate_proj"),
                c.hidden,
                c.expert_width,
                input_k,
                n,
                c.quant_group,
            )?;
            let up = self.quant_run(
                &expert_input,
                &format!("{p}.up_proj"),
                c.hidden,
                c.expert_width,
                input_k,
                n,
                c.quant_group,
            )?;
            let gate = self.unary(&gate, Unary::ScaledSilu(1.))?;
            let hidden = self.binary(&gate, &up, Unary::Product)?;
            let k = c.expert_width.next_multiple_of(8 * c.quant_group.max(128));
            let hidden = self.resize(&hidden, k)?;
            let y = self.quant_run(
                &hidden,
                &format!("{p}.down_proj"),
                c.expert_width,
                c.hidden,
                k,
                c.hidden,
                c.quant_group,
            )?;
            let weight = Bf16::from_f32(probs[expert] / total).to_f32();
            let weight = self.stages[self.active]
                .runtime
                .upload(&HostArray::f32([1, 128], &[weight; 128]).map_err(array)?)?;
            acc = one(self.run(
                format!("weighted:{}", c.hidden),
                || kernels::weighted_add(c.hidden as i64, false, N),
                &[&acc, &y, &weight],
            )?)?;
        }
        let gate = self.dense(x, &format!("{prefix}.shared_expert.gate_proj"), c.shared_width)?;
        let gate = self.unary(&gate, Unary::ScaledSilu(1.))?;
        let up = self.dense(x, &format!("{prefix}.shared_expert.up_proj"), c.shared_width)?;
        let hidden = self.binary(&gate, &up, Unary::Product)?;
        let shared = self.dense(&hidden, &format!("{prefix}.shared_expert.down_proj"), c.hidden)?;
        let gate = self.dense(x, &format!("{prefix}.shared_expert_gate"), 1)?;
        one(self.run(
            format!("shared_add:{}", c.hidden),
            || kernels::weighted_add(c.hidden as i64, true, N),
            &[&acc, &shared, &gate],
        )?)
    }
    fn check_state(&self, state: &State) -> Result<()> {
        if state.owner != self.identity || !state.is_valid() {
            return Err(Error::Request("foreign, released or poisoned request state".into()));
        }
        Ok(())
    }
    fn consume(
        &mut self,
        state: &mut State,
        token: u32,
        logits: bool,
    ) -> Result<Option<DeviceArray>> {
        self.check_state(state)?;
        if token as usize >= self.config().vocab || state.position >= self.options.max_len {
            return Err(Error::Request("token or context position outside limits".into()));
        }
        state.poisoned = true;
        let result = self.forward(state, token, logits);
        if result.is_ok() {
            state.position += 1;
            state.poisoned = false;
        }
        result
    }
    fn forward(
        &mut self,
        state: &mut State,
        token: u32,
        logits: bool,
    ) -> Result<Option<DeviceArray>> {
        self.active = 0;
        let c = self.config().clone();
        let embedding = self
            .checkpoint
            .tensors
            .read_rows("model.language_model.embed_tokens.weight", &[token as usize])?;
        let mut hyper = self.row(&embedding, c.branches)?;
        for layer in 0..c.layers.len() {
            let owner = self.partition.owner(layer)?;
            if owner != self.active {
                hyper = self.stages[owner].runtime.copy_here(&hyper)?;
                self.active = owner;
            }
            if let Some(i) = c.ple_layers.iter().position(|&id| id == layer + 1) {
                hyper = self.ple(&hyper, token, layer, i, &mut state.ple[i], &c)?;
            }
            let prefix = format!("model.language_model.layers.{layer}");
            let (mixed, gates) =
                self.hc(&hyper, &format!("{prefix}.attn_hyper_connection"), &c, true)?;
            let mixed = match c.layers[layer] {
                FlashLayerKind::DeltaNet => {
                    self.delta(&mixed, layer, &mut state.layers[layer], &c)?
                }
                FlashLayerKind::Qsa => self.qsa(
                    &mixed,
                    layer,
                    state.request,
                    state.position,
                    &mut state.layers[layer],
                    &c,
                )?,
            };
            let gates =
                gates.ok_or_else(|| Error::Request("missing attention injection gate".into()))?;
            hyper = self.inject(&hyper, &mixed, &gates, &c)?;
            let (mixed, gates) =
                self.hc(&hyper, &format!("{prefix}.mlp_hyper_connection"), &c, true)?;
            let mixed = self.moe(&mixed, layer, &c)?;
            let gates = gates.ok_or_else(|| Error::Request("missing MLP injection gate".into()))?;
            hyper = self.inject(&hyper, &mixed, &gates, &c)?;
        }
        if !logits {
            return Ok(None);
        }
        let (hidden, _) =
            self.hc(&hyper, "model.language_model.hyper_connection_mixer", &c, false)?;
        Ok(Some(self.dense(&hidden, "lm_head", c.vocab)?))
    }
    /// Consumes one token and returns its next-token logits on the TPU.
    pub fn step(&mut self, state: &mut State, token: u32) -> Result<DeviceArray> {
        self.consume(state, token, true)?
            .ok_or_else(|| Error::Request("missing next-token logits".into()))
    }
    /// Token-by-token autoregressive prefill. Intermediate tokens skip the final
    /// output projection; chunked prefill is an optimization for later work.
    pub fn read(&mut self, state: &mut State, prompt: &[u32]) -> Result<DeviceArray> {
        self.check_state(state)?;
        if prompt.is_empty()
            || prompt.len() > self.options.max_len.saturating_sub(state.position)
            || prompt.iter().any(|&t| t as usize >= self.config().vocab)
        {
            return Err(Error::Request("empty/oversized prompt or invalid token".into()));
        }
        let mut result = None;
        for (i, &token) in prompt.iter().enumerate() {
            result = self.consume(state, token, i + 1 == prompt.len())?;
        }
        result.ok_or_else(|| Error::Request("prefill produced no logits".into()))
    }
    /// Picks row zero using the checkpoint's bf16 logits and device sampling.
    pub fn choose(
        &mut self,
        state: &mut State,
        logits: &DeviceArray,
        sampling: Sampling,
    ) -> Result<u32> {
        self.check_state(state)?;
        self.active = self.stages.len() - 1;
        let vocab = self.config().vocab;
        let mut args = vec![logits];
        let extra = match sampling {
            Sampling::Greedy => None,
            Sampling::Temperature { temperature, seed } => {
                if !temperature.is_finite() || temperature <= 0. || !(1. / temperature).is_finite()
                {
                    return Err(Error::Request("temperature must be finite and positive".into()));
                }
                let key = common::sample_key(seed, u64::from(state.draw)) as i32;
                let keys = self.ints(&[key; 16])?;
                let inv = self.stages[self.active]
                    .runtime
                    .upload(&HostArray::f32([16], &[1. / temperature; 16]).map_err(array)?)?;
                Some((keys, inv))
            }
        };
        if let Some((ref keys, ref inv)) = extra {
            args.extend([keys, inv]);
        }
        let sample = extra.is_some();
        let picks = one(self.run(
            format!("pick:{vocab}:{sample}"),
            || common::pick(16, vocab as i64, sample, N),
            &args,
        )?)?
        .to_host()?
        .to_s32()
        .map_err(array)?;
        let chosen =
            picks.first().copied().ok_or_else(|| Error::Request("empty argmax result".into()))?;
        if chosen < 0 || chosen as usize >= vocab {
            return Err(Error::Request("invalid sampled token".into()));
        }
        state.draw = state.draw.wrapping_add(1);
        Ok(chosen as u32)
    }
    /// Generates text IDs and releases all request RAM/device state on both
    /// success and execution error. The prompt and answer share max_len.
    pub fn generate(&mut self, prompt: &[u32], options: &GenerateOptions) -> Result<Generation> {
        if options.max_new_tokens == 0
            || prompt.is_empty()
            || prompt.len() >= self.options.max_len
            || prompt.iter().any(|&t| t as usize >= self.config().vocab)
            || options.stop.iter().any(|&t| t as usize >= self.config().vocab)
        {
            return Err(Error::Request(
                "generation needs a positive budget within total context".into(),
            ));
        }
        let mut state = self.new_state()?;
        let result = (|| {
            let mut logits = self.read(&mut state, prompt)?;
            let count = options.max_new_tokens.min(self.options.max_len - prompt.len());
            let mut tokens = Vec::new();
            let mut stopped = false;
            for i in 0..count {
                let token = self.choose(&mut state, &logits, options.sampling)?;
                tokens.push(token);
                if token == self.config().eos || options.stop.contains(&token) {
                    stopped = true;
                    break;
                }
                if i + 1 < count {
                    logits = self.step(&mut state, token)?;
                }
            }
            Ok(Generation { tokens, stopped })
        })();
        self.release(&mut state)?;
        result
    }
}
