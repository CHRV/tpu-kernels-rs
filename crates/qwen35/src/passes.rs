//! The passes of the model as programs: the kernels of a whole pass over the
//! layers chained in one [`Graph`], compiled once and run with one PJRT
//! execution, instead of one execution per kernel (a dozen per layer, whose
//! fixed cost was most of a decoding step).
//!
//! The arguments of every pass are all the model's weights (in
//! [`Weights::map`] order), then the pass's own inputs, then the memory it
//! reads, two arrays per layer ([`Memory`]); its outputs are its results,
//! then the memory it wrote, in the same order. Key-value caches are donated
//! to their outputs, so the attention kernels update them in place.
//!
//! A model split over cores ([`Split`]) runs the same passes on every core,
//! each on its own weights and memory, with an all-reduce after each
//! projection split by inputs, and an argmax over the cores' best tokens.

use tpu_kernel::{AllReduce, AllReduceStrategy};
use tpu_runtime::{
    Arg, CompiledProgram, DeviceArray, ExportOptions, Graph, Groups, MosaicCall, Runtime, Value,
    lower_call,
};
use tpu_types::{DType, TensorSpec, spec};

use crate::batch::{SLOTS, rows_for_slots};
use crate::config::{Config, LayerKind};
use crate::error::{Error, Result};
use crate::kernels::{self, DELTA_HEAD_DIM, Numerics, ROWS};
use crate::model::{CHUNK, LANES};
use crate::split::{CoreSum, Split};
use crate::weights::{Layer, Matrix, Mixer, Weights, weight_specs};

/// What a layer remembers between passes, as arrays or as program values:
/// the DeltaNet convolution inputs and state, or the key and value caches.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Memory<T> {
    Linear { conv: T, memory: T },
    Full { keys: T, values: T },
}

impl<T> Memory<T> {
    /// The two arrays, in argument order.
    pub(crate) fn pair(self) -> [T; 2] {
        match self {
            Memory::Linear { conv, memory } => [conv, memory],
            Memory::Full { keys, values } => [keys, values],
        }
    }
}

/// The memory of every layer (each core's, for the heads `split` gives it)
/// for `slots` sequences side by side (1 outside of batching): slot `s` of
/// each array starts at row `s` times its rows for one sequence.
pub(crate) fn memory_specs(
    c: &Config,
    split: &Split,
    max_len: usize,
    numerics: Numerics,
    slots: i64,
) -> Vec<Memory<TensorSpec>> {
    let heads = split.heads;
    let kv_width = heads.kv_width();
    c.layer_kinds
        .iter()
        .map(|kind| match kind {
            // The convolution inputs are activations; the DeltaNet state
            // stays `f32`.
            LayerKind::LinearAttention => Memory::Linear {
                conv: numerics.spec([slots * ROWS, heads.conv_width()]),
                memory: spec::f32([slots * heads.memory_rows(), DELTA_HEAD_DIM]),
            },
            LayerKind::FullAttention => Memory::Full {
                keys: numerics.spec([slots * max_len as i64, kv_width]),
                values: numerics.spec([slots * max_len as i64, kv_width]),
            },
        })
        .collect()
}

/// The cache of a multi-token head with the shapes of `c`'s attention.
pub(crate) fn mtp_memory(
    c: &Config,
    max_len: usize,
    numerics: Numerics,
) -> Option<Memory<TensorSpec>> {
    let kv_width = (c.num_key_value_heads * c.head_dim) as i64;
    Some(Memory::Full {
        keys: numerics.spec([max_len as i64, kv_width]),
        values: numerics.spec([max_len as i64, kv_width]),
    })
}

/// The StableHLO programs of the model's passes, `(name, text)`, built from
/// the configuration alone with the default Mosaic version: what
/// [`crate::Model::load`] (and [`crate::Server::new`], for `batch_step`)
/// compile, for checking without a TPU. `mtp` adds the multi-token head
/// (on one core only); `int4` makes the layers' projections int4, with that
/// group size and scale type; `cores` splits the model over that many
/// cores, the parts of split sums added up as `sum` says.
pub fn programs(
    c: &Config,
    max_len: usize,
    numerics: Numerics,
    mtp: bool,
    int4: Option<(i64, DType)>,
    cores: usize,
    sum: CoreSum,
) -> Result<Vec<(&'static str, String)>> {
    let options = ExportOptions::default();
    let split = Split::new(c, cores, sum)?;
    let calls = Calls::lower(options, c, &split, max_len, numerics, int4)?;
    let specs = || weight_specs(c, &split, mtp, int4);
    let single = PassModel::new(c, split, specs(), max_len, numerics, 1);
    let batch = PassModel::new(c, split, specs(), max_len, numerics, SLOTS as i64);
    let mut graphs = vec![calls.step(&single)?, calls.chunk(&single)?, calls.head_of(&single)?];
    graphs.extend(calls.mtp(&single)?);
    graphs.push(batch_step(options, c, &batch, max_len)?);
    Ok(graphs.into_iter().map(|g| (g.name, g.graph.to_stablehlo(g.name))).collect())
}

/// Which rows a pass over the layers reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rows {
    /// One token, copied on [`ROWS`] rows.
    Step,
    /// [`CHUNK`] tokens, one per row.
    Chunk,
    /// Up to [`SLOTS`] sequences, one token each, each with its own memory
    /// slot.
    Batch {
        /// Sequences.
        slots: i64,
    },
}

/// The kernels of a projection: its `bf16` form, and its int4 form when the
/// model's projections are int4 ([`Matrix`] decides which one a call uses).
pub(crate) struct Projection {
    dense: MosaicCall,
    int4: Option<MosaicCall>,
}

/// The kernel calls of one pass over the layers.
pub(crate) struct LayerCalls {
    rows: Rows,
    rmsnorm: MosaicCall,
    /// `hidden -> 2 * key_dim + value_dim`.
    in_proj_qkv: Projection,
    /// `hidden -> value_dim`.
    in_proj_z: Projection,
    /// `hidden -> 128` (`b` and `a`, padded, never quantized).
    in_proj_head: MosaicCall,
    /// `hidden -> 2 * heads * head_dim` (query and gate).
    q_proj: Projection,
    /// `hidden -> kv_heads * head_dim`.
    kv_proj: Projection,
    /// `heads * head_dim -> hidden`, plus the residual; split over cores,
    /// each core's part of the sum, in `f32`.
    o_proj: Projection,
    swiglu: Projection,
    /// Like `o_proj`.
    down_proj: Projection,
    /// How the sums of `o_proj` and `down_proj` are finished.
    finish: Finish,
    /// `delta_step`, `delta_chunk` (which takes the token count first) or
    /// `delta_batch`.
    delta: MosaicCall,
    /// `attention_chunk` (which takes `[start, count]` first) or
    /// `attention_batch` (one position per row).
    attention: MosaicCall,
}

impl LayerCalls {
    /// The calls for `rows`, with int4 kernels for the group size and scale
    /// type of `int4` if given.
    pub(crate) fn lower(
        options: ExportOptions,
        c: &Config,
        split: &Split,
        rows: Rows,
        max_len: usize,
        numerics: Numerics,
        int4: Option<(i64, DType)>,
    ) -> Result<Self> {
        let n = match rows {
            Rows::Step => ROWS,
            Rows::Chunk => CHUNK as i64,
            Rows::Batch { slots } => rows_for_slots(slots as usize) as i64,
        };
        let (h, m) = (c.hidden_size as i64, split.intermediate);
        let (eps, t) = (c.rms_norm_eps, max_len as i64);
        let heads = split.heads;
        let lower = |kernel: tpu_kernel::Kernel| -> Result<MosaicCall> {
            Ok(lower_call(&kernel, options)?)
        };
        let linear = |k: i64, out: i64, residual: bool| -> Result<MosaicCall> {
            lower(kernels::linear(n, k, out, residual, numerics)?)
        };
        let projection = |k: i64, out: i64, residual: bool| -> Result<Projection> {
            let int4 = int4
                .map(|format| lower(kernels::linear_int4(n, k, out, format, residual, numerics)?))
                .transpose()?;
            Ok(Projection { dense: linear(k, out, residual)?, int4 })
        };
        // A projection out of the heads or the MLP: the residual is added
        // after the sum over cores.
        let reducing = |k: i64| -> Result<Projection> {
            if !split.is_split() {
                return projection(k, h, true);
            }
            let int4 = int4
                .map(|format| lower(kernels::linear_int4_partial(n, k, h, format, numerics)?))
                .transpose()?;
            Ok(Projection { dense: lower(kernels::linear_partial(n, k, h, numerics)?)?, int4 })
        };
        let swiglu = Projection {
            dense: lower(kernels::swiglu(n, h, m, numerics)?)?,
            int4: int4
                .map(|format| lower(kernels::swiglu_int4(n, h, m, format, numerics)?))
                .transpose()?,
        };
        Ok(Self {
            rows,
            rmsnorm: lower(kernels::rmsnorm(n, h, eps, numerics)?)?,
            in_proj_qkv: projection(h, heads.conv_width(), false)?,
            in_proj_z: projection(h, heads.delta_value_width(), false)?,
            in_proj_head: linear(h, LANES as i64, false)?,
            q_proj: projection(h, heads.query_width(), false)?,
            kv_proj: projection(h, heads.kv_width(), false)?,
            o_proj: reducing(heads.attention_width())?,
            swiglu,
            down_proj: reducing(m)?,
            finish: match (split.is_split(), split.sum) {
                (false, _) => Finish::Whole,
                (true, CoreSum::AllReduce) => Finish::AllReduce,
                (true, CoreSum::Ordered) => {
                    Finish::Ordered(lower(kernels::sum_parts(split.cores, n, h, numerics)?)?)
                }
                (true, CoreSum::Rdma) => {
                    // On a v5e-8, with `f32[16, 5120]` parts, 28 us in two
                    // shots and 34 around the ring, which waits on 14 hops
                    // one after the other; with 128 rows, 132 and 74.
                    let strategy = match rows {
                        Rows::Chunk => AllReduceStrategy::Ring,
                        _ => AllReduceStrategy::TwoShot,
                    };
                    let all_reduce = AllReduce::new(split.cores, n, h)
                        .residual(numerics.dtype())
                        .strategy(strategy);
                    Finish::Rdma(lower(all_reduce.kernel()?)?)
                }
            },
            delta: lower(match rows {
                Rows::Step => kernels::delta_step(heads, eps, numerics)?,
                Rows::Chunk => kernels::delta_chunk(heads, eps, numerics)?,
                Rows::Batch { slots } => kernels::delta_batch(heads, n, slots, eps, numerics)?,
            })?,
            attention: lower(match rows {
                Rows::Batch { slots } => {
                    kernels::attention_batch(heads, n, slots, t, eps, numerics)?
                }
                _ => kernels::attention_chunk(heads, n, t, eps, numerics)?,
            })?,
        })
    }
}

/// How a layer finishes a projection out of its heads or MLP.
enum Finish {
    /// On one core, the projection adds the residual itself.
    Whole,
    /// Split over cores: XLA's all-reduce of the parts, then the residual.
    AllReduce,
    /// Split over cores: every part gathered, then `sum_parts` (this call)
    /// adds them up in core order, and the residual.
    Ordered(MosaicCall),
    /// Split over cores: the parts and the residual added up by remote DMAs,
    /// by this call (`tpu_kernel::AllReduce`).
    Rdma(MosaicCall),
}

/// The calls of the passes outside of batching.
pub(crate) struct Calls {
    step: LayerCalls,
    chunk: LayerCalls,
    /// One token, copied on [`ROWS`] rows.
    embed: MosaicCall,
    embed_chunk: MosaicCall,
    /// [`ROWS`] rows of a chunk.
    take_rows: MosaicCall,
    head: HeadCalls,
    /// The two halves of the multi-token head's `fc`: `hidden -> hidden` on
    /// a chunk, without and with a sum.
    mtp_fc: MosaicCall,
    mtp_fc_sum: MosaicCall,
}

impl Calls {
    /// The calls of the passes, with int4 projections of the format `int4`
    /// if given.
    pub(crate) fn lower(
        options: ExportOptions,
        c: &Config,
        split: &Split,
        max_len: usize,
        numerics: Numerics,
        int4: Option<(i64, DType)>,
    ) -> Result<Self> {
        let (h, v) = (c.hidden_size as i64, c.vocab_size as i64);
        let lower = |kernel: tpu_kernel::Kernel| -> Result<MosaicCall> {
            Ok(lower_call(&kernel, options)?)
        };
        let layers = |rows| LayerCalls::lower(options, c, split, rows, max_len, numerics, int4);
        Ok(Self {
            step: layers(Rows::Step)?,
            chunk: layers(Rows::Chunk)?,
            embed: lower(kernels::embed(v, h, numerics)?)?,
            embed_chunk: lower(kernels::embed_chunk(CHUNK as i64, v, h, numerics)?)?,
            take_rows: lower(kernels::take_rows(CHUNK as i64, h, numerics)?)?,
            head: HeadCalls::lower(options, c, split, numerics, ROWS)?,
            mtp_fc: lower(kernels::linear(CHUNK as i64, h, h, false, numerics)?)?,
            mtp_fc_sum: lower(kernels::linear(CHUNK as i64, h, h, true, numerics)?)?,
        })
    }

    /// One token: `(ids, [position, 1], rope) -> (logits, picks)`, where
    /// `ids` are `[token / 16, token % 16]` and `rope` the three rotation
    /// tables of [`ROWS`] rows.
    pub(crate) fn step(&self, model: &PassModel) -> Result<PassGraph> {
        let (mut b, w) = Builder::new(model);
        let ids = b.input(spec::s32([2]));
        let span = b.input(spec::s32([2]));
        let rope = b.rope(ROWS);
        let memory = b.memory(&model.memory);
        let mut x = b.call1(&self.embed, &[ids, w.embedding])?;
        let mut written = Vec::new();
        for (layer, &m) in w.layers.iter().zip(&memory) {
            let (y, m) = b.layer(&self.step, layer, m, x, span, &rope)?;
            x = y;
            written.push(m);
        }
        let (logits, picks) = b.head(&self.head, &self.step, &w, x)?;
        b.finish("step", &[logits, picks], &memory, written)
    }

    /// A chunk of [`CHUNK`] embedded tokens: `(x, [start, count], [count],
    /// rope) -> (x)`, the output of the last layer for every row.
    pub(crate) fn chunk(&self, model: &PassModel) -> Result<PassGraph> {
        let (mut b, w) = Builder::new(model);
        let h = model.width();
        let mut x = b.input(model.numerics.spec([CHUNK as i64, h]));
        let span = b.input(spec::s32([2]));
        let counted = b.input(spec::s32([1]));
        let rope = b.rope(CHUNK as i64);
        let memory = b.memory(&model.memory);
        let mut written = Vec::new();
        b.counted = Some(counted);
        for (layer, &m) in w.layers.iter().zip(&memory) {
            let (y, m) = b.layer(&self.chunk, layer, m, x, span, &rope)?;
            x = y;
            written.push(m);
        }
        b.finish("chunk", &[x], &memory, written)
    }

    /// The prediction after one row of a chunk's last-layer output: `(x,
    /// [row]) -> (logits, picks)`, from [`ROWS`] rows starting at `row`.
    pub(crate) fn head_of(&self, model: &PassModel) -> Result<PassGraph> {
        let (mut b, w) = Builder::new(model);
        let h = model.width();
        let x = b.input(model.numerics.spec([CHUNK as i64, h]));
        let first = b.input(spec::s32([1]));
        let rows = b.call1(&self.take_rows, &[first, x])?;
        let (logits, picks) = b.head(&self.head, &self.step, &w, rows)?;
        b.finish("head", &[logits, picks], &[], Vec::new())
    }

    /// The multi-token prediction head on a chunk: `(x, ids, [start, count],
    /// [count], rope, [count - 1]) -> (picks)`. Row `r` of `x` (the model's
    /// last-layer output) is paired with token `r` of `ids` (the token after
    /// it, as `embed_chunk` takes them); the head's cache is the memory, and
    /// `picks` its guess after the last pair.
    pub(crate) fn mtp(&self, model: &PassModel) -> Result<Option<PassGraph>> {
        let (mut b, w) = Builder::new(model);
        let Some(mtp) = &w.mtp else { return Ok(None) };
        let h = model.width();
        let x = b.input(model.numerics.spec([CHUNK as i64, h]));
        let ids = b.input(spec::s32([2 * CHUNK as i64]));
        let span = b.input(spec::s32([2]));
        let counted = b.input(spec::s32([1]));
        let rope = b.rope(CHUNK as i64);
        let last = b.input(spec::s32([1]));
        let Some(cache) = model.mtp_memory.clone() else { return Ok(None) };
        let memory = b.memory(&[cache]);
        let k = &self.chunk;
        let embedded = b.call1(&self.embed_chunk, &[ids, w.embedding])?;
        let embedded = b.call1(&k.rmsnorm, &[embedded, mtp.norm_embedding])?;
        // The head reads the hidden state after the model's final norm, as
        // vLLM feeds it: on a v5e that accepts 80% of the guesses, against 73%
        // for the state before the norm.
        let normed = b.call1(&k.rmsnorm, &[x, w.final_norm])?;
        let hidden = b.call1(&k.rmsnorm, &[normed, mtp.norm_hidden])?;
        // `fc([embedding, hidden])`, as two products.
        let u = b.call1(&self.mtp_fc, &[embedded, mtp.fc_embedding])?;
        let u = b.call1(&self.mtp_fc_sum, &[hidden, mtp.fc_hidden, u])?;
        b.counted = Some(counted);
        let (u, cache) = b.layer(k, &mtp.layer, memory[0], u, span, &rope)?;
        let rows = b.call1(&self.take_rows, &[last, u])?;
        let normed = b.call1(&self.step.rmsnorm, &[rows, mtp.norm])?;
        let logits = b.call1(&self.head.lm_head, &[normed, *w.output()])?;
        let picks = b.pick(&self.head, &w, logits)?;
        Ok(Some(b.finish("mtp", &[picks], &memory, vec![cache])?))
    }
}

/// A decoding step for up to [`SLOTS`] sequences at once: `(ids, positions, rope)
/// -> (logits, picks)`, row `r` reading token `r` (`ids[2r..2r + 2]`, as
/// `embed_chunk` takes them) at cache position `positions[r]` of slot `r`.
pub(crate) fn batch_step(
    options: ExportOptions,
    c: &Config,
    model: &PassModel,
    max_len: usize,
) -> Result<PassGraph> {
    let numerics = model.numerics;
    let n = rows_for_slots(model.slots as usize) as i64;
    let rows = Rows::Batch { slots: model.slots };
    let int4 = model.weights.int4_format();
    let k = LayerCalls::lower(options, c, &model.split, rows, max_len, numerics, int4)?;
    let (h, v) = (c.hidden_size as i64, c.vocab_size as i64);
    let embed = lower_call(&kernels::embed_chunk(n, v, h, numerics)?, options)?;
    let head = HeadCalls::lower(options, c, &model.split, numerics, n)?;
    let (mut b, w) = Builder::new(model);
    let ids = b.input(spec::s32([2 * n]));
    let positions = b.input(spec::s32([n]));
    let rope = b.rope(n);
    let memory = b.memory(&model.memory);
    let mut x = b.call1(&embed, &[ids, w.embedding])?;
    let mut written = Vec::new();
    for (layer, &m) in w.layers.iter().zip(&memory) {
        let (y, m) = b.layer(&k, layer, m, x, positions, &rope)?;
        x = y;
        written.push(m);
    }
    let (logits, picks) = b.head(&head, &k, &w, x)?;
    b.donate_linear = true;
    b.finish("batch_step", &[logits, picks], &memory, written)
}

/// The output projection and the greedy choice of a pass's last rows.
struct HeadCalls {
    /// `hidden -> vocab` (each core's rows of the vocabulary, when split).
    lm_head: MosaicCall,
    /// `pick` without sampling, or `pick_shard` when split.
    argmax: MosaicCall,
    /// `merge_picks`, when split.
    merge: Option<MosaicCall>,
}

impl HeadCalls {
    fn lower(
        options: ExportOptions,
        c: &Config,
        split: &Split,
        numerics: Numerics,
        rows: i64,
    ) -> Result<Self> {
        let h = c.hidden_size as i64;
        let lower = |kernel: tpu_kernel::Kernel| -> Result<MosaicCall> {
            Ok(lower_call(&kernel, options)?)
        };
        let lm_head = lower(kernels::linear(rows, h, split.vocab, false, numerics)?)?;
        if !split.is_split() {
            let argmax = lower(kernels::pick(rows, split.vocab, false, numerics)?)?;
            return Ok(Self { lm_head, argmax, merge: None });
        }
        Ok(Self {
            lm_head,
            argmax: lower(kernels::pick_shard(rows, split.vocab, numerics)?)?,
            merge: Some(lower(kernels::merge_picks(rows, split.cores)?)?),
        })
    }
}

/// What the passes are built for: the types of the weights, and the memory
/// of one sequence, or of a batch.
pub(crate) struct PassModel {
    /// How the model is shared out among cores.
    pub(crate) split: Split,
    pub(crate) weights: Weights<TensorSpec>,
    pub(crate) numerics: Numerics,
    /// Sequences the memory is for.
    pub(crate) slots: i64,
    pub(crate) memory: Vec<Memory<TensorSpec>>,
    /// The multi-token head's cache, when the model has one.
    pub(crate) mtp_memory: Option<Memory<TensorSpec>>,
}

impl PassModel {
    /// The passes for `weights`, and the memory of `slots` sequences: the
    /// multi-token head's cache only outside of batching.
    pub(crate) fn new(
        c: &Config,
        split: Split,
        weights: Weights<TensorSpec>,
        max_len: usize,
        numerics: Numerics,
        slots: i64,
    ) -> Self {
        let mtp_memory = if slots == 1 && weights.mtp.is_some() {
            mtp_memory(c, max_len, numerics)
        } else {
            None
        };
        let memory = memory_specs(c, &split, max_len, numerics, slots);
        Self { split, memory, weights, numerics, slots, mtp_memory }
    }

    /// The width of the activations.
    fn width(&self) -> i64 {
        self.weights.final_norm.dims[1]
    }
}

/// A pass put together, not compiled yet.
pub(crate) struct PassGraph {
    pub(crate) graph: Graph,
    pub(crate) name: &'static str,
    results: usize,
}

impl PassGraph {
    pub(crate) fn compile(&self, runtime: &Runtime) -> Result<Pass> {
        Ok(Pass { program: runtime.compile_graph(&self.graph, self.name)?, results: self.results })
    }
}

/// A compiled pass.
pub(crate) struct Pass {
    program: CompiledProgram,
    results: usize,
}

impl Pass {
    /// Runs the pass on the model's `weights` ([`Weights::list`]), its
    /// `inputs` and its `memory` (two arguments per layer); returns the
    /// results and the memory written.
    pub(crate) fn run(
        &self,
        weights: &[&DeviceArray],
        inputs: &[&DeviceArray],
        memory: Vec<Arg<'_>>,
    ) -> Result<(Vec<DeviceArray>, Vec<DeviceArray>)> {
        let mut args: Vec<Arg<'_>> = weights.iter().map(|&w| Arg::Keep(w)).collect();
        args.extend(inputs.iter().map(|&a| Arg::Keep(a)));
        args.extend(memory);
        let mut outputs = self.program.call(args)?;
        if outputs.len() < self.results {
            return Err(Error::Request("a pass returned too few outputs".into()));
        }
        let memory = outputs.split_off(self.results);
        Ok((outputs, memory))
    }
}

fn int4_kernel(p: &Projection) -> Result<&MosaicCall> {
    p.int4.as_ref().ok_or_else(|| Error::Request("int4 weights, but no int4 kernels".into()))
}

/// Puts a pass together.
struct Builder {
    g: Graph,
    numerics: Numerics,
    /// The token count of a chunk, which `delta_chunk` reads.
    counted: Option<Value>,
    /// Whether the DeltaNet memory is donated too (batching: `delta_batch`
    /// updates it in place).
    donate_linear: bool,
}

impl Builder {
    /// A program whose first arguments are the model's weights, on each
    /// of the cores the model is split over.
    fn new(model: &PassModel) -> (Self, Weights<Value>) {
        let cores = model.split.cores as usize;
        let mut g = if cores > 1 { Graph::replicated(cores) } else { Graph::new() };
        let w = model.weights.map(&mut |spec| g.argument(spec.clone()));
        let numerics = model.numerics;
        (Self { g, numerics, counted: None, donate_linear: false }, w)
    }

    fn input(&mut self, spec: TensorSpec) -> Value {
        self.g.argument(spec)
    }

    /// The three rotation tables (`cos`, `-sin` on the low half, `sin` on
    /// the high half) of `rows` rows.
    fn rope(&mut self, rows: i64) -> [Value; 3] {
        let table = || TensorSpec::new(DType::F32, vec![rows, LANES as i64]);
        [self.input(table()), self.input(table()), self.input(table())]
    }

    fn memory(&mut self, specs: &[Memory<TensorSpec>]) -> Vec<Memory<Value>> {
        specs
            .iter()
            .map(|m| match m {
                Memory::Linear { conv, memory } => Memory::Linear {
                    conv: self.input(conv.clone()),
                    memory: self.input(memory.clone()),
                },
                Memory::Full { keys, values } => Memory::Full {
                    keys: self.input(keys.clone()),
                    values: self.input(values.clone()),
                },
            })
            .collect()
    }

    fn call(&mut self, kernel: &MosaicCall, inputs: &[Value]) -> Result<Vec<Value>> {
        Ok(self.g.call(kernel, inputs).map_err(tpu_runtime::Error::from)?)
    }

    fn call1(&mut self, kernel: &MosaicCall, inputs: &[Value]) -> Result<Value> {
        self.call(kernel, inputs)?
            .first()
            .copied()
            .ok_or_else(|| Error::Request(format!("{} has no output", kernel.kernel_name)))
    }

    fn call3(&mut self, kernel: &MosaicCall, inputs: &[Value]) -> Result<[Value; 3]> {
        self.call(kernel, inputs)?
            .try_into()
            .map_err(|_| Error::Request(format!("{} has not 3 outputs", kernel.kernel_name)))
    }

    /// One decoder layer on `x`: returns its output and the memory it
    /// wrote. `at` is the attention kernel's first input: `[start, count]`,
    /// or the positions of a batch.
    fn layer(
        &mut self,
        k: &LayerCalls,
        layer: &Layer<Value>,
        memory: Memory<Value>,
        x: Value,
        at: Value,
        rope: &[Value; 3],
    ) -> Result<(Value, Memory<Value>)> {
        let normed = self.call1(&k.rmsnorm, &[x, layer.input_norm])?;
        let (x, written) = match (&layer.mixer, memory) {
            (
                Mixer::Linear { qkv, z, b, a, conv_weight, a_log, dt_bias, norm, out },
                Memory::Linear { conv, memory },
            ) => {
                let qkv = self.project(&k.in_proj_qkv, normed, qkv, None)?;
                let z = self.project(&k.in_proj_z, normed, z, None)?;
                let b = self.call1(&k.in_proj_head, &[normed, *b])?;
                let a = self.call1(&k.in_proj_head, &[normed, *a])?;
                let weights = [*conv_weight, *a_log, *dt_bias, *norm];
                let mut inputs = Vec::new();
                match k.rows {
                    Rows::Step => {
                        inputs.extend([qkv, z, b, a, conv]);
                        inputs.extend(weights);
                        inputs.push(memory);
                    }
                    Rows::Chunk => {
                        let counted = self.counted.ok_or_else(|| {
                            Error::Request("a chunk pass needs the token count".into())
                        })?;
                        inputs.extend([counted, qkv, z, b, a, conv]);
                        inputs.extend(weights);
                        inputs.push(memory);
                    }
                    Rows::Batch { .. } => {
                        inputs.extend([qkv, z, b, a]);
                        inputs.extend(weights);
                        inputs.extend([conv, memory]);
                    }
                }
                let [attended, conv, memory] = self.call3(&k.delta, &inputs)?;
                (self.reduce(k, &k.o_proj, attended, out, x)?, Memory::Linear { conv, memory })
            }
            (Mixer::Full { q, k: key, v, o, q_norm, k_norm }, Memory::Full { keys, values }) => {
                let qg = self.project(&k.q_proj, normed, q, None)?;
                let new_key = self.project(&k.kv_proj, normed, key, None)?;
                let new_value = self.project(&k.kv_proj, normed, v, None)?;
                let [attended, keys, values] = self.call3(
                    &k.attention,
                    &[at, qg, new_key, new_value, *q_norm, *k_norm, rope[0], rope[1], rope[2]]
                        .into_iter()
                        .chain([keys, values])
                        .collect::<Vec<_>>(),
                )?;
                (self.reduce(k, &k.o_proj, attended, o, x)?, Memory::Full { keys, values })
            }
            _ => return Err(Error::Request("memory does not match the layer kinds".into())),
        };
        Ok((self.mlp(k, layer, x)?, written))
    }

    /// The second half of a layer: norm, SwiGLU and the down projection,
    /// with the residual.
    fn mlp(&mut self, k: &LayerCalls, layer: &Layer<Value>, x: Value) -> Result<Value> {
        let normed = self.call1(&k.rmsnorm, &[x, layer.post_norm])?;
        let hidden = match (&layer.gate, &layer.up) {
            (Matrix::Dense(gate), Matrix::Dense(up)) => {
                self.call1(&k.swiglu.dense, &[normed, *gate, *up])?
            }
            (
                Matrix::Int4 { packed: gate, scales: gate_scales },
                Matrix::Int4 { packed: up, scales: up_scales },
            ) => {
                let kernel = int4_kernel(&k.swiglu)?;
                self.call1(kernel, &[normed, *gate, *gate_scales, *up, *up_scales])?
            }
            _ => return Err(Error::Request("gate and up are not of one kind".into())),
        };
        self.reduce(k, &k.down_proj, hidden, &layer.down, x)
    }

    /// `x` through `w`, a projection out of the heads or the MLP, plus
    /// `residual`. Split over cores, each core's part of the product is
    /// summed over the cores in `f32`, and the residual added before the
    /// sum is rounded, as one core rounds it.
    fn reduce(
        &mut self,
        k: &LayerCalls,
        p: &Projection,
        x: Value,
        w: &Matrix<Value>,
        residual: Value,
    ) -> Result<Value> {
        let graph = |e| Error::Runtime(tpu_runtime::Error::Graph(e));
        let sum_parts = match &k.finish {
            Finish::Whole => return self.project(p, x, w, Some(residual)),
            Finish::Ordered(sum_parts) => sum_parts,
            Finish::AllReduce => {
                let part = self.project(p, x, w, None)?;
                return self.all_reduce_residual(part, residual);
            }
            Finish::Rdma(all_reduce) => {
                let part = self.project(p, x, w, None)?;
                return self.call1(all_reduce, &[part, residual]);
            }
        };
        let part = self.project(p, x, w, None)?;
        let parts = self.g.all_gather(part, 0, &Groups::All).map_err(graph)?;
        self.call1(sum_parts, &[parts, residual])
    }

    /// `numerics(residual + sum over cores of part)`, the sum by XLA's
    /// all-reduce.
    fn all_reduce_residual(&mut self, part: Value, residual: Value) -> Result<Value> {
        let g = &mut self.g;
        let graph = |e| Error::Runtime(tpu_runtime::Error::Graph(e));
        let total = g.all_reduce_sum(part).map_err(graph)?;
        if self.numerics == Numerics::F32 {
            return g.add(total, residual).map_err(graph);
        }
        let residual = g.convert(residual, DType::F32).map_err(graph)?;
        let sum = g.add(total, residual).map_err(graph)?;
        g.convert(sum, self.numerics.dtype()).map_err(graph)
    }

    /// `x` through the projection `w`, dense or int4, plus `residual`.
    fn project(
        &mut self,
        p: &Projection,
        x: Value,
        w: &Matrix<Value>,
        residual: Option<Value>,
    ) -> Result<Value> {
        let mut inputs = vec![x];
        let kernel = match w {
            Matrix::Dense(w) => {
                inputs.push(*w);
                &p.dense
            }
            Matrix::Int4 { packed, scales } => {
                inputs.extend([*packed, *scales]);
                int4_kernel(p)?
            }
        };
        inputs.extend(residual);
        self.call1(kernel, &inputs)
    }

    /// The final norm (`k`'s), the output projection and the greedy
    /// choice, on the activation rows of the pass.
    fn head(
        &mut self,
        head: &HeadCalls,
        k: &LayerCalls,
        w: &Weights<Value>,
        x: Value,
    ) -> Result<(Value, Value)> {
        let normed = self.call1(&k.rmsnorm, &[x, w.final_norm])?;
        let logits = self.call1(&head.lm_head, &[normed, *w.output()])?;
        let picks = self.pick(head, w, logits)?;
        Ok((logits, picks))
    }

    /// The argmax of each row of `logits`: over each core's rows of the
    /// vocabulary, then over the cores' best when split.
    fn pick(&mut self, head: &HeadCalls, w: &Weights<Value>, logits: Value) -> Result<Value> {
        let Some(merge) = &head.merge else {
            return self.call1(&head.argmax, &[logits]);
        };
        let shard = w
            .vocab_shard
            .ok_or_else(|| Error::Request("a split output projection needs its shard".into()))?;
        let best = self.call1(&head.argmax, &[logits, shard])?;
        let graph = |e| Error::Runtime(tpu_runtime::Error::Graph(e));
        let every = self.g.all_reduce_sum(best).map_err(graph)?;
        self.call1(merge, &[every])
    }

    /// Outputs `results`, then the memory written, donating the memory read
    /// (the caches, and the DeltaNet memory if [`Self::donate_linear`]).
    fn finish(
        mut self,
        name: &'static str,
        results: &[Value],
        read: &[Memory<Value>],
        written: Vec<Memory<Value>>,
    ) -> Result<PassGraph> {
        let graph_error = |e| Error::Runtime(tpu_runtime::Error::Graph(e));
        for &value in results {
            self.g.output(value).map_err(graph_error)?;
        }
        for (before, after) in read.iter().zip(written) {
            let donate = matches!(before, Memory::Full { .. }) || self.donate_linear;
            for (argument, value) in before.pair().into_iter().zip(after.pair()) {
                let output = self.g.output(value).map_err(graph_error)?;
                if donate {
                    self.g.donate(argument, output).map_err(graph_error)?;
                }
            }
        }
        Ok(PassGraph { graph: self.g, name, results: results.len() })
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn batch32_pads_activations_but_keeps_state_tiles_at_16_rows() {
        let config =
            Config::from_dir(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")).unwrap();
        let split = Split::new(&config, 1, CoreSum::default()).unwrap();
        let weights = weight_specs(&config, &split, false, None);
        let model = PassModel::new(&config, split, weights, 4096, Numerics::Bf16, 32);
        let graph = batch_step(ExportOptions::default(), &config, &model, 4096).unwrap().graph;
        let args = &graph.arguments()[model.weights.list().len()..];
        assert_eq!(args[0], spec::s32([64]));
        assert_eq!(args[1], spec::s32([32]));
        for rope in &args[2..5] {
            assert_eq!(*rope, spec::f32([32, 128]));
        }
        let outputs = graph.output_specs();
        assert_eq!(outputs[0], Numerics::Bf16.spec([32, config.vocab_size as i64]));
        assert_eq!(outputs[1], spec::s32([32, 128]));
        for memory in &model.memory {
            match memory {
                Memory::Linear { conv, memory } => {
                    assert_eq!(conv.dims, [32 * 16, 6144]);
                    assert_eq!(memory.dims, [32 * 2048, 128]);
                }
                Memory::Full { keys, values } => {
                    assert_eq!(keys.dims, [32 * 4096, 512]);
                    assert_eq!(keys, values);
                }
            }
        }
    }

    #[test]
    fn every_pass_is_one_program() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
        let config = Config::from_dir(&dir).unwrap();
        let dense =
            programs(&config, 1024, Numerics::Bf16, true, None, 1, CoreSum::default()).unwrap();
        let calls: Vec<(&str, usize)> =
            dense.iter().map(|(name, text)| (*name, text.matches("func.call").count())).collect();
        // 18 DeltaNet layers of 10 calls, 6 attention layers of 9; a step
        // adds the embedding and the head (norm, projection, argmax).
        assert_eq!(
            calls,
            [("step", 238), ("chunk", 234), ("head", 4), ("mtp", 19), ("batch_step", 238)]
        );
        let step = &dense[0].1;
        // The six caches are donated, the DeltaNet states are not.
        assert_eq!(step.matches("tf.aliasing_output").count(), 12);
        let batch = &dense[4].1;
        assert_eq!(batch.matches("tf.aliasing_output").count(), 48);

        // With int4 projections the passes keep their calls; the head's own
        // layer (in `mtp`) stays `bf16`.
        let int4 = programs(
            &config,
            1024,
            Numerics::Bf16,
            true,
            Some((32, DType::F32)),
            1,
            CoreSum::default(),
        )
        .unwrap();
        let counts: Vec<usize> =
            int4.iter().map(|(_, text)| text.matches("func.call").count()).collect();
        assert_eq!(counts, [238, 234, 4, 19, 238]);
        assert!(int4[0].1.contains("kernel_name = \"linear_int4\""));
        assert!(int4[0].1.contains("kernel_name = \"swiglu_int4\""));
        assert!(!int4[3].1.contains("int4"));

        // Split over eight cores: the same calls plus `merge_picks` in the
        // head and `sum_parts` after each layer's two projections out of its
        // heads and MLP (whose parts are gathered), an all-reduce for the
        // argmax, and no multi-token head.
        let split = programs(
            &config,
            1024,
            Numerics::Bf16,
            true,
            Some((32, DType::F32)),
            8,
            CoreSum::Ordered,
        )
        .unwrap();
        let counts: Vec<(&str, usize, usize, usize)> = split
            .iter()
            .map(|(name, text)| {
                let all_reduces = text.matches("stablehlo.all_reduce").count();
                let gathers = text.matches("stablehlo.all_gather").count();
                (*name, text.matches("func.call").count(), all_reduces, gathers)
            })
            .collect();
        assert_eq!(
            counts,
            [
                ("step", 287, 1, 48),
                ("chunk", 282, 0, 48),
                ("head", 5, 1, 0),
                ("batch_step", 287, 1, 48)
            ]
        );
        assert!(split[0].1.contains("mhlo.num_replicas = 8"));
        assert!(split[0].1.contains("kernel_name = \"linear_int4_partial\""));

        // With the remote-DMA kernels, one call instead of each gather and
        // `sum_parts`: two shots for one row group, the ring for a chunk.
        let rdma =
            programs(&config, 1024, Numerics::Bf16, true, Some((32, DType::F32)), 8, CoreSum::Rdma)
                .unwrap();
        let counts: Vec<(&str, usize, usize)> = rdma
            .iter()
            .map(|(name, text)| {
                (*name, text.matches("func.call").count(), text.matches("all_gather").count())
            })
            .collect();
        assert_eq!(
            counts,
            [("step", 287, 0), ("chunk", 282, 0), ("head", 5, 0), ("batch_step", 287, 0)]
        );
        assert!(rdma[0].1.contains("kernel_name = \"rdma_all_reduce_residual_two_shot\""));
        assert!(rdma[1].1.contains("kernel_name = \"rdma_all_reduce_residual_ring\""));
        assert!(rdma[3].1.contains("kernel_name = \"rdma_all_reduce_residual_two_shot\""));
    }
}
