//! The model on a TPU: weights in device memory, prompts read a chunk of
//! tokens at a time, and generation one token at a time.

use std::path::Path;
use std::time::{Duration, Instant};

use tpu_runtime::{Arg, CompiledKernel, DeviceArray, Runtime};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::checkpoint::Checkpoint;
use crate::config::{Config, LayerKind};
use crate::error::{Error, Result};
use crate::kernels::{
    self, CACHE_BLOCK, CONV_TAPS, CONV_WIDTH, DELTA_CHUNK, DELTA_HEAD_DIM, DELTA_HEADS, ROWS,
};
use crate::sampling::Sampling;

/// Lanes the per-head vectors of the linear layers are padded to.
const LANES: usize = 128;
/// Tokens of a prompt read at once by [`Model::read`].
pub const CHUNK: usize = DELTA_CHUNK as usize;

/// The kernels of one pass over the layers, for activations of `rows` rows.
struct LayerKernels {
    rmsnorm: CompiledKernel,
    /// `hidden -> 2 * key_dim + value_dim`.
    in_proj_qkv: CompiledKernel,
    /// `hidden -> value_dim`.
    in_proj_z: CompiledKernel,
    /// `hidden -> 128` (`b` and `a`, padded).
    in_proj_head: CompiledKernel,
    /// `hidden -> 2 * heads * head_dim` (query and gate).
    q_proj: CompiledKernel,
    /// `hidden -> kv_heads * head_dim`.
    kv_proj: CompiledKernel,
    /// `heads * head_dim -> hidden`, plus the residual.
    o_proj: CompiledKernel,
    swiglu: CompiledKernel,
    down_proj: CompiledKernel,
    /// `delta_step` for one token, `delta_chunk` (which takes the token
    /// count first) for a chunk.
    delta: CompiledKernel,
    chunked: bool,
    attention: CompiledKernel,
}

impl LayerKernels {
    fn compile(runtime: &Runtime, c: &Config, rows: i64, max_len: usize) -> Result<Self> {
        let (h, m) = (c.hidden_size as i64, c.intermediate_size as i64);
        let q_width = (c.num_attention_heads * c.head_dim) as i64;
        let kv_width = (c.num_key_value_heads * c.head_dim) as i64;
        let value_width = DELTA_HEADS * DELTA_HEAD_DIM;
        let eps = c.rms_norm_eps;
        let linear = |k: i64, n: i64, residual: bool| -> Result<CompiledKernel> {
            Ok(runtime.compile(&kernels::linear(rows, k, n, residual)?)?)
        };
        let chunked = rows != ROWS;
        let delta = if chunked { kernels::delta_chunk(eps)? } else { kernels::delta_step(eps)? };
        Ok(Self {
            rmsnorm: runtime.compile(&kernels::rmsnorm(rows, h, eps)?)?,
            in_proj_qkv: linear(h, CONV_WIDTH, false)?,
            in_proj_z: linear(h, value_width, false)?,
            in_proj_head: linear(h, LANES as i64, false)?,
            q_proj: linear(h, 2 * q_width, false)?,
            kv_proj: linear(h, kv_width, false)?,
            o_proj: linear(q_width, h, true)?,
            swiglu: runtime.compile(&kernels::swiglu(rows, h, m)?)?,
            down_proj: linear(m, h, true)?,
            delta: runtime.compile(&delta)?,
            chunked,
            attention: runtime.compile(&kernels::attention_chunk(rows, max_len as i64, eps)?)?,
        })
    }
}

/// Every kernel of the model, compiled once.
struct Kernels {
    /// One token, copied on [`ROWS`] rows.
    step: LayerKernels,
    /// [`CHUNK`] tokens, one per row.
    chunk: LayerKernels,
    embed: CompiledKernel,
    embed_chunk: CompiledKernel,
    take_rows: CompiledKernel,
    lm_head: CompiledKernel,
    argmax: CompiledKernel,
    sample: CompiledKernel,
}

enum Mixer {
    Linear {
        qkv: DeviceArray,
        z: DeviceArray,
        b: DeviceArray,
        a: DeviceArray,
        conv_weight: DeviceArray,
        a_log: DeviceArray,
        dt_bias: DeviceArray,
        norm: DeviceArray,
        out: DeviceArray,
    },
    Full {
        q: DeviceArray,
        k: DeviceArray,
        v: DeviceArray,
        o: DeviceArray,
        q_norm: DeviceArray,
        k_norm: DeviceArray,
    },
}

struct Layer {
    input_norm: DeviceArray,
    post_norm: DeviceArray,
    mixer: Mixer,
    gate: DeviceArray,
    up: DeviceArray,
    down: DeviceArray,
}

/// What a layer remembers between tokens.
enum LayerState {
    Linear {
        conv: DeviceArray,
        memory: DeviceArray,
    },
    /// The key and value caches, in HBM. They are lent to the attention
    /// kernel, which updates them in place, and are missing only if that
    /// call failed.
    Full {
        cache: Option<(DeviceArray, DeviceArray)>,
    },
}

/// The memory of a generation: recurrent states and key-value caches.
pub struct State {
    layers: Vec<LayerState>,
}

/// The output of the last layer for a token, before the final norm: what
/// the logits, or the multi-token prediction head, are computed from.
///
/// It holds [`ROWS`] rows, the token's in row 0.
pub struct Hidden {
    array: DeviceArray,
}

/// What [`Model::generate`] produced.
#[derive(Clone, Debug)]
pub struct Generation {
    /// The new tokens, the end-of-text token included if it came.
    pub tokens: Vec<u32>,
    /// The logits that chose the first new token.
    pub first_logits: Vec<f32>,
    /// Time spent reading the prompt.
    pub prompt_time: Duration,
    /// Time spent producing the tokens after the first.
    pub decode_time: Duration,
}

/// How [`Model::generate`] works.
#[derive(Clone, Copy, Debug)]
pub struct GenerateOptions {
    /// Most tokens to produce.
    pub max_new: usize,
    /// How each token is chosen.
    pub sampling: Sampling,
    /// Read the prompt [`CHUNK`] tokens at a time; otherwise one token at a
    /// time, like generated tokens.
    pub chunked_prompt: bool,
}

impl GenerateOptions {
    /// Greedy decoding of up to `max_new` tokens, the prompt read in chunks.
    pub fn greedy(max_new: usize) -> Self {
        Self { max_new, sampling: Sampling::greedy(), chunked_prompt: true }
    }
}

/// Qwen3.5 text weights on a TPU, with the kernels that run them.
pub struct Model {
    runtime: Runtime,
    config: Config,
    max_len: usize,
    kernels: Kernels,
    embedding: DeviceArray,
    final_norm: DeviceArray,
    layers: Vec<Layer>,
}

fn array_error(e: tpu_types::HostArrayError) -> Error {
    Error::Array(e.0)
}

impl Model {
    /// Loads the checkpoint in `dir` onto the TPU of `runtime`, and
    /// compiles the kernels for contexts of up to `max_len` tokens (a
    /// multiple of 128).
    pub fn load(runtime: Runtime, dir: &Path, max_len: usize) -> Result<Self> {
        let config = Config::from_dir(dir)?;
        check_supported(&config, max_len)?;
        let checkpoint = Checkpoint::open(dir)?;
        let loader = Loader { runtime: &runtime, checkpoint: &checkpoint };
        let prefix = "model.language_model";
        let (h, v) = (config.hidden_size as i64, config.vocab_size as i64);

        let embedding = loader.matrix(&format!("{prefix}.embed_tokens.weight"), &[v, h])?;
        let final_norm = loader.norm(&format!("{prefix}.norm.weight"), h)?;
        let mut layers = Vec::new();
        for (i, kind) in config.layer_kinds.iter().enumerate() {
            let p = format!("{prefix}.layers.{i}");
            let mixer = match kind {
                LayerKind::LinearAttention => {
                    loader.linear_mixer(&config, &format!("{p}.linear_attn"))?
                }
                LayerKind::FullAttention => {
                    loader.full_mixer(&config, &format!("{p}.self_attn"))?
                }
            };
            let m = config.intermediate_size as i64;
            layers.push(Layer {
                input_norm: loader.norm(&format!("{p}.input_layernorm.weight"), h)?,
                post_norm: loader.norm(&format!("{p}.post_attention_layernorm.weight"), h)?,
                mixer,
                gate: loader.matrix(&format!("{p}.mlp.gate_proj.weight"), &[m, h])?,
                up: loader.matrix(&format!("{p}.mlp.up_proj.weight"), &[m, h])?,
                down: loader.matrix(&format!("{p}.mlp.down_proj.weight"), &[h, m])?,
            });
        }
        let kernels = compile_kernels(&runtime, &config, max_len)?;
        Ok(Self { runtime, config, max_len, kernels, embedding, final_norm, layers })
    }

    /// The hyperparameters of the model.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Longest context, in tokens.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// A fresh memory: nothing has been read yet.
    pub fn new_state(&self) -> Result<State> {
        let zeros = |dims: &[i64]| -> Result<DeviceArray> {
            let n: i64 = dims.iter().product();
            let array =
                HostArray::f32(dims.to_vec(), &vec![0.0; n as usize]).map_err(array_error)?;
            Ok(self.runtime.upload(&array)?)
        };
        let kv_width = (self.config.num_key_value_heads * self.config.head_dim) as i64;
        let layers = self
            .config
            .layer_kinds
            .iter()
            .map(|kind| match kind {
                LayerKind::LinearAttention => Ok(LayerState::Linear {
                    conv: zeros(&[ROWS, CONV_WIDTH])?,
                    memory: zeros(&[DELTA_HEADS * DELTA_HEAD_DIM, DELTA_HEAD_DIM])?,
                }),
                LayerKind::FullAttention => {
                    let cache = || zeros(&[self.max_len as i64, kv_width]);
                    Ok(LayerState::Full { cache: Some((cache()?, cache()?)) })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(State { layers })
    }

    /// Reads `tokens` at positions `start..`, [`CHUNK`] tokens at a time,
    /// and returns the hidden state of the last one.
    pub fn read(&self, state: &mut State, tokens: &[u32], start: usize) -> Result<Hidden> {
        self.check_tokens(tokens, start)?;
        let mut last = None;
        for (n, chunk) in tokens.chunks(CHUNK).enumerate() {
            let at = start + n * CHUNK;
            // Padding rows read token 0; they change nothing.
            let ids: Vec<i32> = (0..CHUNK)
                .flat_map(|r| {
                    let token = chunk.get(r).copied().unwrap_or(0);
                    [(token / 16) as i32, (token % 16) as i32]
                })
                .collect();
            let x =
                one(self.kernels.embed_chunk.run_device(&[&self.ints(&ids)?, &self.embedding])?)?;
            let rope = self.rotation(CHUNK, |r| at + r)?;
            let x = self.layers(&self.kernels.chunk, state, x, at, chunk.len(), &rope)?;
            last = Some((x, chunk.len()));
        }
        let (x, count) = last.ok_or_else(|| Error::Request("nothing to read".into()))?;
        let first = self.ints(&[(count - 1) as i32])?;
        let array = one(self.kernels.take_rows.run_device(&[&first, &x])?)?;
        Ok(Hidden { array })
    }

    /// Reads `token` at `position` and returns its hidden state.
    pub fn step(&self, state: &mut State, token: u32, position: usize) -> Result<Hidden> {
        self.check_tokens(&[token], position)?;
        let ids = self.ints(&[(token / 16) as i32, (token % 16) as i32])?;
        let x = one(self.kernels.embed.run_device(&[&ids, &self.embedding])?)?;
        // Every row is the token, at its position.
        let rope = self.rotation(ROWS as usize, |_| position)?;
        let array = self.layers(&self.kernels.step, state, x, position, 1, &rope)?;
        Ok(Hidden { array })
    }

    /// The logits of the token whose hidden state is `hidden`.
    pub fn logits(&self, hidden: &Hidden) -> Result<Vec<f32>> {
        let logits = self.head(hidden)?;
        self.first_row(&logits)
    }

    /// Chooses the token that follows `hidden`; `draw` numbers the choice
    /// within the generation, so that each one gets its own random value.
    pub fn choose(&self, hidden: &Hidden, sampling: &Sampling, draw: u64) -> Result<u32> {
        let logits = self.head(hidden)?;
        self.choose_from(&logits, sampling, draw)
    }

    /// Reads `prompt`, then produces up to `options.max_new` tokens,
    /// stopping after the end-of-text token or at the end of the context.
    pub fn generate(&self, prompt: &[u32], options: &GenerateOptions) -> Result<Generation> {
        if prompt.is_empty() {
            return Err(Error::Request("the prompt is empty".into()));
        }
        let started = Instant::now();
        let mut state = self.new_state()?;
        let mut hidden = if options.chunked_prompt {
            self.read(&mut state, prompt, 0)?
        } else {
            let mut last = None;
            for (position, &token) in prompt.iter().enumerate() {
                last = Some(self.step(&mut state, token, position)?);
            }
            last.ok_or_else(|| Error::Request("the prompt is empty".into()))?
        };
        let logits = self.head(&hidden)?;
        let mut tokens = vec![self.choose_from(&logits, &options.sampling, 0)?];
        let prompt_time = started.elapsed();
        let first_logits = self.first_row(&logits)?;

        let started = Instant::now();
        let mut position = prompt.len();
        while tokens.len() < options.max_new && position < self.max_len {
            let Some(&last) = tokens.last() else { break };
            if last == self.config.eos_token_id {
                break;
            }
            hidden = self.step(&mut state, last, position)?;
            position += 1;
            let logits = self.head(&hidden)?;
            tokens.push(self.choose_from(&logits, &options.sampling, tokens.len() as u64)?);
        }
        Ok(Generation { tokens, first_logits, prompt_time, decode_time: started.elapsed() })
    }

    /// One pass over the layers for `count` tokens at `start` (the rows of
    /// `x`), with the rotation tables `rope`.
    fn layers(
        &self,
        k: &LayerKernels,
        state: &mut State,
        mut x: DeviceArray,
        start: usize,
        count: usize,
        rope: &[DeviceArray; 3],
    ) -> Result<DeviceArray> {
        let span = self.ints(&[start as i32, count as i32])?;
        let counted = self.ints(&[count as i32])?;
        for (layer, memory) in self.layers.iter().zip(&mut state.layers) {
            let normed = one(k.rmsnorm.run_device(&[&x, &layer.input_norm])?)?;
            x = match (&layer.mixer, memory) {
                (
                    Mixer::Linear { qkv, z, b, a, conv_weight, a_log, dt_bias, norm, out },
                    LayerState::Linear { conv, memory },
                ) => {
                    let qkv = one(k.in_proj_qkv.run_device(&[&normed, qkv])?)?;
                    let z = one(k.in_proj_z.run_device(&[&normed, z])?)?;
                    let b = one(k.in_proj_head.run_device(&[&normed, b])?)?;
                    let a = one(k.in_proj_head.run_device(&[&normed, a])?)?;
                    let mut inputs: Vec<&DeviceArray> = Vec::new();
                    if k.chunked {
                        inputs.push(&counted);
                    }
                    inputs.extend([&qkv, &z, &b, &a, conv, conv_weight, a_log, dt_bias, norm]);
                    inputs.push(memory);
                    let [attended, new_conv, new_memory] = three(k.delta.run_device(&inputs)?)?;
                    *conv = new_conv;
                    *memory = new_memory;
                    one(k.o_proj.run_device(&[&attended, out, &x])?)?
                }
                (Mixer::Full { q, k: key, v, o, q_norm, k_norm }, LayerState::Full { cache }) => {
                    let qg = one(k.q_proj.run_device(&[&normed, q])?)?;
                    let new_key = one(k.kv_proj.run_device(&[&normed, key])?)?;
                    let new_value = one(k.kv_proj.run_device(&[&normed, v])?)?;
                    let (keys, values) = cache.take().ok_or_else(|| {
                        Error::Request("the cache was lost by a failed step".into())
                    })?;
                    let outputs = k.attention.call(vec![
                        Arg::Keep(&span),
                        Arg::Keep(&qg),
                        Arg::Keep(&new_key),
                        Arg::Keep(&new_value),
                        Arg::Keep(q_norm),
                        Arg::Keep(k_norm),
                        Arg::Keep(&rope[0]),
                        Arg::Keep(&rope[1]),
                        Arg::Keep(&rope[2]),
                        Arg::Donate(keys),
                        Arg::Donate(values),
                    ])?;
                    let [attended, keys, values] = three(outputs)?;
                    *cache = Some((keys, values));
                    one(k.o_proj.run_device(&[&attended, o, &x])?)?
                }
                _ => return Err(Error::Request("state does not match the layer kinds".into())),
            };
            let normed = one(k.rmsnorm.run_device(&[&x, &layer.post_norm])?)?;
            let hidden = one(k.swiglu.run_device(&[&normed, &layer.gate, &layer.up])?)?;
            x = one(k.down_proj.run_device(&[&hidden, &layer.down, &x])?)?;
        }
        Ok(x)
    }

    /// The final norm and the output projection: `f32[ROWS, vocab]` logits.
    fn head(&self, hidden: &Hidden) -> Result<DeviceArray> {
        let normed =
            one(self.kernels.step.rmsnorm.run_device(&[&hidden.array, &self.final_norm])?)?;
        one(self.kernels.lm_head.run_device(&[&normed, &self.embedding])?)
    }

    fn first_row(&self, logits: &DeviceArray) -> Result<Vec<f32>> {
        let logits = logits.to_host()?.to_f32().map_err(array_error)?;
        Ok(logits[..self.config.vocab_size].to_vec())
    }

    fn choose_from(&self, logits: &DeviceArray, sampling: &Sampling, draw: u64) -> Result<u32> {
        let picked = if sampling.is_greedy() {
            one(self.kernels.argmax.run_device(&[logits])?)?
        } else if sampling.is_unrestricted() {
            let key = kernels::sample_key(sampling.seed, draw);
            let key = self.ints(&[key as i32])?;
            let inverse =
                HostArray::f32([1], &[1.0 / sampling.temperature]).map_err(array_error)?;
            let inverse = self.runtime.upload(&inverse)?;
            one(self.kernels.sample.run_device(&[logits, &key, &inverse])?)?
        } else {
            return Ok(sampling.draw(&self.first_row(logits)?, draw));
        };
        let picked = picked.to_host()?.to_f32().map_err(array_error)?;
        Ok(picked.first().map_or(0, |&t| t as u32))
    }

    /// The RoPE tables of `rows` rows, row `r` at `position(r)`, in the
    /// layout of [`kernels::attention_chunk`].
    fn rotation(&self, rows: usize, position: impl Fn(usize) -> usize) -> Result<[DeviceArray; 3]> {
        let c = &self.config;
        let mut tables = [Vec::new(), Vec::new(), Vec::new()];
        for r in 0..rows {
            let angle = |lane: usize| {
                position(r) as f64
                    * c.rope_theta.powf(-2.0 * (lane % 32) as f64 / c.rotary_dim as f64)
            };
            let mut cos = vec![1.0f32; LANES];
            let mut sin_lo = vec![0.0f32; LANES];
            let mut sin_hi = vec![0.0f32; LANES];
            for lane in 0..c.rotary_dim {
                cos[lane] = angle(lane).cos() as f32;
                if lane < c.rotary_dim / 2 {
                    sin_lo[lane] = -angle(lane).sin() as f32;
                } else {
                    sin_hi[lane] = angle(lane).sin() as f32;
                }
            }
            for (table, row) in tables.iter_mut().zip([cos, sin_lo, sin_hi]) {
                table.extend(row);
            }
        }
        let upload = |values: &[f32]| -> Result<DeviceArray> {
            let array = HostArray::f32([rows as i64, LANES as i64], values).map_err(array_error)?;
            Ok(self.runtime.upload(&array)?)
        };
        Ok([upload(&tables[0])?, upload(&tables[1])?, upload(&tables[2])?])
    }

    fn ints(&self, values: &[i32]) -> Result<DeviceArray> {
        let array = HostArray::s32([values.len() as i64], values).map_err(array_error)?;
        Ok(self.runtime.upload(&array)?)
    }

    fn check_tokens(&self, tokens: &[u32], start: usize) -> Result<()> {
        if tokens.is_empty() {
            return Err(Error::Request("no tokens to read".into()));
        }
        if start + tokens.len() > self.max_len {
            return Err(Error::Request(format!(
                "positions {start}..{} go beyond the context of {}",
                start + tokens.len(),
                self.max_len
            )));
        }
        if let Some(&token) = tokens.iter().find(|&&t| t as usize >= self.config.vocab_size) {
            return Err(Error::Request(format!("token {token} is not in the vocabulary")));
        }
        Ok(())
    }
}

/// The only output of a single-output kernel.
fn one(outputs: Vec<DeviceArray>) -> Result<DeviceArray> {
    outputs.into_iter().next().ok_or_else(|| Error::Request("a kernel returned no output".into()))
}

/// The three outputs of a three-output kernel.
fn three(outputs: Vec<DeviceArray>) -> Result<[DeviceArray; 3]> {
    outputs.try_into().map_err(|_| Error::Request("a kernel returned too few outputs".into()))
}

/// Fails when the checkpoint does not have the shapes the kernels are
/// written for.
fn check_supported(c: &Config, max_len: usize) -> Result<()> {
    let ok = c.hidden_size == 2048
        && c.num_attention_heads == kernels::HEADS as usize
        && c.num_key_value_heads == kernels::KV_HEADS as usize
        && c.head_dim == kernels::HEAD_DIM as usize
        && c.rotary_dim == 64
        && c.linear_num_key_heads == DELTA_HEADS as usize
        && c.linear_num_value_heads == DELTA_HEADS as usize
        && c.linear_key_head_dim == DELTA_HEAD_DIM as usize
        && c.linear_value_head_dim == DELTA_HEAD_DIM as usize
        && c.linear_conv_kernel_dim == CONV_TAPS as usize
        && c.tie_word_embeddings
        && c.vocab_size.is_multiple_of(128);
    if !ok {
        return Err(Error::Config("the kernels are written for Qwen3.5-2B shapes".into()));
    }
    if max_len == 0 || !max_len.is_multiple_of(CACHE_BLOCK as usize) {
        return Err(Error::Request(format!(
            "max_len {max_len} is not a positive multiple of {CACHE_BLOCK}"
        )));
    }
    Ok(())
}

fn compile_kernels(runtime: &Runtime, c: &Config, max_len: usize) -> Result<Kernels> {
    let (h, v) = (c.hidden_size as i64, c.vocab_size as i64);
    Ok(Kernels {
        step: LayerKernels::compile(runtime, c, ROWS, max_len)?,
        chunk: LayerKernels::compile(runtime, c, CHUNK as i64, max_len)?,
        embed: runtime.compile(&kernels::embed(v, h)?)?,
        embed_chunk: runtime.compile(&kernels::embed_chunk(CHUNK as i64, v, h)?)?,
        take_rows: runtime.compile(&kernels::take_rows(CHUNK as i64, h)?)?,
        lm_head: runtime.compile(&kernels::linear(ROWS, h, v, false)?)?,
        argmax: runtime.compile(&kernels::pick(ROWS, v, false)?)?,
        sample: runtime.compile(&kernels::pick(ROWS, v, true)?)?,
    })
}

/// Reads tensors of the checkpoint in the form the kernels take, and
/// uploads them.
struct Loader<'a> {
    runtime: &'a Runtime,
    checkpoint: &'a Checkpoint,
}

impl Loader<'_> {
    fn upload(&self, array: HostArray) -> Result<DeviceArray> {
        Ok(self.runtime.upload(&array)?)
    }

    /// A weight matrix as `bf16`, in the checkpoint's `[out, in]` layout.
    fn matrix(&self, name: &str, dims: &[i64]) -> Result<DeviceArray> {
        let array = self.checkpoint.read_shaped(name, dims)?;
        self.upload(to_bf16(array)?)
    }

    /// Like [`Loader::matrix`], with zero rows added up to `rows`.
    fn padded_matrix(&self, name: &str, dims: &[i64], rows: i64) -> Result<DeviceArray> {
        let array = to_bf16(self.checkpoint.read_shaped(name, dims)?)?;
        let mut bytes = array.bytes().to_vec();
        bytes.resize((rows * dims[1]) as usize * 2, 0);
        let spec = TensorSpec::new(DType::BF16, vec![rows, dims[1]]);
        self.upload(HostArray::from_bytes(spec, bytes).map_err(array_error)?)
    }

    fn floats(&self, name: &str, dims: &[i64]) -> Result<Vec<f32>> {
        self.checkpoint.read_shaped(name, dims)?.to_f32().map_err(array_error)
    }

    /// The scale of a norm of this model: its weight plus one.
    fn norm(&self, name: &str, width: i64) -> Result<DeviceArray> {
        let scale: Vec<f32> = self.floats(name, &[width])?.iter().map(|w| w + 1.0).collect();
        self.upload(HostArray::f32([1, width], &scale).map_err(array_error)?)
    }

    /// A per-head vector, in the first lanes of `f32[1, 128]`.
    fn per_head(&self, name: &str, width: i64) -> Result<DeviceArray> {
        let mut values = self.floats(name, &[width])?;
        values.resize(LANES, 0.0);
        self.upload(HostArray::f32([1, LANES as i64], &values).map_err(array_error)?)
    }

    fn linear_mixer(&self, c: &Config, p: &str) -> Result<Mixer> {
        let h = c.hidden_size as i64;
        let heads = DELTA_HEADS;
        let value = DELTA_HEADS * DELTA_HEAD_DIM;
        // The convolution weight `[channels, 1, taps]` as `f32[ROWS,
        // channels]` with tap `j` in row `j`.
        let weights = self.floats(&format!("{p}.conv1d.weight"), &[CONV_WIDTH, 1, CONV_TAPS])?;
        let mut taps = vec![0.0f32; (ROWS * CONV_WIDTH) as usize];
        for channel in 0..CONV_WIDTH as usize {
            for tap in 0..CONV_TAPS as usize {
                taps[tap * CONV_WIDTH as usize + channel] =
                    weights[channel * CONV_TAPS as usize + tap];
            }
        }
        Ok(Mixer::Linear {
            qkv: self.matrix(&format!("{p}.in_proj_qkv.weight"), &[CONV_WIDTH, h])?,
            z: self.matrix(&format!("{p}.in_proj_z.weight"), &[value, h])?,
            b: self.padded_matrix(&format!("{p}.in_proj_b.weight"), &[heads, h], LANES as i64)?,
            a: self.padded_matrix(&format!("{p}.in_proj_a.weight"), &[heads, h], LANES as i64)?,
            conv_weight: self
                .upload(HostArray::f32([ROWS, CONV_WIDTH], &taps).map_err(array_error)?)?,
            a_log: self.per_head(&format!("{p}.A_log"), heads)?,
            dt_bias: self.per_head(&format!("{p}.dt_bias"), heads)?,
            norm: self.per_head(&format!("{p}.norm.weight"), DELTA_HEAD_DIM)?,
            out: self.matrix(&format!("{p}.out_proj.weight"), &[h, value])?,
        })
    }

    fn full_mixer(&self, c: &Config, p: &str) -> Result<Mixer> {
        let h = c.hidden_size as i64;
        let q_width = (c.num_attention_heads * c.head_dim) as i64;
        let kv_width = (c.num_key_value_heads * c.head_dim) as i64;
        let head = c.head_dim as i64;
        Ok(Mixer::Full {
            q: self.matrix(&format!("{p}.q_proj.weight"), &[2 * q_width, h])?,
            k: self.matrix(&format!("{p}.k_proj.weight"), &[kv_width, h])?,
            v: self.matrix(&format!("{p}.v_proj.weight"), &[kv_width, h])?,
            o: self.matrix(&format!("{p}.o_proj.weight"), &[h, q_width])?,
            q_norm: self.norm(&format!("{p}.q_norm.weight"), head)?,
            k_norm: self.norm(&format!("{p}.k_norm.weight"), head)?,
        })
    }
}

/// `array` as `bf16` (checkpoints are `bf16` already; this converts others).
fn to_bf16(array: HostArray) -> Result<HostArray> {
    if array.spec().dtype == DType::BF16 {
        return Ok(array);
    }
    let values = array.to_f32().map_err(array_error)?;
    HostArray::bf16(array.spec().dims.clone(), &values).map_err(array_error)
}
