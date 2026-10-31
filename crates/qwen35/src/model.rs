//! The model on a TPU: weights in device memory and the decoding step.

use std::path::Path;

use tpu_runtime::{CompiledKernel, DeviceArray, Runtime};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::checkpoint::Checkpoint;
use crate::config::{Config, LayerKind};
use crate::error::{Error, Result};
use crate::kernels::{self, CONV_TAPS, CONV_WIDTH, DELTA_HEAD_DIM, DELTA_HEADS, ROWS};

/// Lanes the per-head vectors of the linear layers are padded to.
const LANES: usize = 128;

/// The kernels of a decoding step, compiled once.
struct Kernels {
    embed: CompiledKernel,
    rmsnorm: CompiledKernel,
    lm_head: CompiledKernel,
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
    delta: CompiledKernel,
    attention: CompiledKernel,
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
    Linear { conv: DeviceArray, memory: DeviceArray },
    Full { keys: DeviceArray, values: DeviceArray },
}

/// The memory of a generation: recurrent states and key-value caches.
pub struct State {
    layers: Vec<LayerState>,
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
    /// compiles the kernels for contexts of up to `max_len` tokens
    /// (a multiple of 8).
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
                LayerKind::FullAttention => Ok(LayerState::Full {
                    keys: zeros(&[self.max_len as i64, kv_width])?,
                    values: zeros(&[self.max_len as i64, kv_width])?,
                }),
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(State { layers })
    }

    /// Reads `token` at position `position` and updates `state`. Returns
    /// the logits of the next token when `want_logits` is set.
    pub fn step(
        &self,
        state: &mut State,
        token: u32,
        position: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        if position >= self.max_len {
            return Err(Error::Request(format!(
                "position {position} is beyond the context of {}",
                self.max_len
            )));
        }
        if token as usize >= self.config.vocab_size {
            return Err(Error::Request(format!("token {token} is not in the vocabulary")));
        }
        let k = &self.kernels;
        let upload = |array: HostArray| -> Result<DeviceArray> { Ok(self.runtime.upload(&array)?) };
        let ints = |values: &[i32]| -> Result<DeviceArray> {
            upload(HostArray::s32([values.len() as i64], values).map_err(array_error)?)
        };

        let mut x = one(k.embed.run_device(&[
            &ints(&[(token / 16) as i32, (token % 16) as i32])?,
            &self.embedding,
        ])?)?;
        let [cos, sin_lo, sin_hi] = self.rotation(position)?;
        let (cos, sin_lo, sin_hi) = (upload(cos)?, upload(sin_lo)?, upload(sin_hi)?);
        let position_input = ints(&[position as i32])?;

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
                    let mut outputs = k.delta.run_device(&[
                        &qkv,
                        &z,
                        &b,
                        &a,
                        conv,
                        conv_weight,
                        a_log,
                        dt_bias,
                        norm,
                        memory,
                    ])?;
                    let new_memory = outputs.pop();
                    let new_conv = outputs.pop();
                    let attended = outputs.pop();
                    let (Some(attended), Some(new_conv), Some(new_memory)) =
                        (attended, new_conv, new_memory)
                    else {
                        return Err(Error::Request("delta_step returned too few outputs".into()));
                    };
                    *conv = new_conv;
                    *memory = new_memory;
                    one(k.o_proj.run_device(&[&attended, out, &x])?)?
                }
                (
                    Mixer::Full { q, k: key, v, o, q_norm, k_norm },
                    LayerState::Full { keys, values },
                ) => {
                    let qg = one(k.q_proj.run_device(&[&normed, q])?)?;
                    let new_key = one(k.kv_proj.run_device(&[&normed, key])?)?;
                    let new_value = one(k.kv_proj.run_device(&[&normed, v])?)?;
                    let mut outputs = k.attention.run_device(&[
                        &position_input,
                        &qg,
                        &new_key,
                        &new_value,
                        q_norm,
                        k_norm,
                        &cos,
                        &sin_lo,
                        &sin_hi,
                        keys,
                        values,
                    ])?;
                    let new_values = outputs.pop();
                    let new_keys = outputs.pop();
                    let attended = outputs.pop();
                    let (Some(attended), Some(new_keys), Some(new_values)) =
                        (attended, new_keys, new_values)
                    else {
                        return Err(Error::Request(
                            "attention_decode returned too few outputs".into(),
                        ));
                    };
                    *keys = new_keys;
                    *values = new_values;
                    one(k.o_proj.run_device(&[&attended, o, &x])?)?
                }
                _ => return Err(Error::Request("state does not match the layer kinds".into())),
            };
            let normed = one(k.rmsnorm.run_device(&[&x, &layer.post_norm])?)?;
            let hidden = one(k.swiglu.run_device(&[&normed, &layer.gate, &layer.up])?)?;
            x = one(k.down_proj.run_device(&[&hidden, &layer.down, &x])?)?;
        }
        if !want_logits {
            return Ok(None);
        }
        let normed = one(k.rmsnorm.run_device(&[&x, &self.final_norm])?)?;
        let logits = one(k.lm_head.run_device(&[&normed, &self.embedding])?)?;
        let logits = logits.to_host()?.to_f32().map_err(array_error)?;
        Ok(Some(logits[..self.config.vocab_size].to_vec()))
    }

    /// Greedy decoding: reads `prompt`, then appends the most likely token
    /// until `max_new` tokens are produced or the end-of-text token comes.
    /// Returns the new tokens and the logits that chose the first.
    pub fn generate(&self, prompt: &[u32], max_new: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        if prompt.is_empty() {
            return Err(Error::Request("the prompt is empty".into()));
        }
        let mut state = self.new_state()?;
        let mut logits = None;
        for (position, &token) in prompt.iter().enumerate() {
            logits = self.step(&mut state, token, position, position + 1 == prompt.len())?;
        }
        let mut first = Vec::new();
        let mut produced = Vec::new();
        let mut position = prompt.len();
        while produced.len() < max_new {
            let Some(current) = logits.take() else { break };
            if produced.is_empty() {
                first = current.clone();
            }
            let next = argmax(&current);
            produced.push(next);
            if next == self.config.eos_token_id || position >= self.max_len {
                break;
            }
            logits = self.step(&mut state, next, position, true)?;
            position += 1;
        }
        Ok((produced, first))
    }

    /// The RoPE tables of `position`, in the layout of
    /// [`kernels::attention_decode`].
    fn rotation(&self, position: usize) -> Result<[HostArray; 3]> {
        let c = &self.config;
        let angle = |lane: usize| {
            position as f64 * c.rope_theta.powf(-2.0 * (lane % 32) as f64 / c.rotary_dim as f64)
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
        let table = |row: &[f32]| {
            let values: Vec<f32> = (0..ROWS).flat_map(|_| row.iter().copied()).collect();
            HostArray::f32([ROWS, LANES as i64], &values).map_err(array_error)
        };
        Ok([table(&cos)?, table(&sin_lo)?, table(&sin_hi)?])
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &value) in logits.iter().enumerate() {
        if value > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// The only output of a single-output kernel.
fn one(outputs: Vec<DeviceArray>) -> Result<DeviceArray> {
    outputs.into_iter().next().ok_or_else(|| Error::Request("a kernel returned no output".into()))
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
        && c.vocab_size.is_multiple_of(16);
    if !ok {
        return Err(Error::Config("the kernels are written for Qwen3.5-2B shapes".into()));
    }
    if max_len == 0 || !max_len.is_multiple_of(8) {
        return Err(Error::Request(format!("max_len {max_len} is not a positive multiple of 8")));
    }
    Ok(())
}

fn compile_kernels(runtime: &Runtime, c: &Config, max_len: usize) -> Result<Kernels> {
    let (h, m, v) = (c.hidden_size as i64, c.intermediate_size as i64, c.vocab_size as i64);
    let q_width = (c.num_attention_heads * c.head_dim) as i64;
    let kv_width = (c.num_key_value_heads * c.head_dim) as i64;
    let value_width = DELTA_HEADS * DELTA_HEAD_DIM;
    let linear = |k: i64, n: i64| -> Result<CompiledKernel> {
        Ok(runtime.compile(&kernels::linear(ROWS, k, n, false)?)?)
    };
    let residual = |k: i64, n: i64| -> Result<CompiledKernel> {
        Ok(runtime.compile(&kernels::linear(ROWS, k, n, true)?)?)
    };
    Ok(Kernels {
        embed: runtime.compile(&kernels::embed(v, h)?)?,
        rmsnorm: runtime.compile(&kernels::rmsnorm(ROWS, h, c.rms_norm_eps)?)?,
        lm_head: linear(h, v)?,
        in_proj_qkv: linear(h, CONV_WIDTH)?,
        in_proj_z: linear(h, value_width)?,
        in_proj_head: linear(h, LANES as i64)?,
        q_proj: linear(h, 2 * q_width)?,
        kv_proj: linear(h, kv_width)?,
        o_proj: residual(q_width, h)?,
        swiglu: runtime.compile(&kernels::swiglu(ROWS, h, m)?)?,
        down_proj: residual(m, h)?,
        delta: runtime.compile(&kernels::delta_step(c.rms_norm_eps)?)?,
        attention: runtime.compile(&kernels::attention_decode(max_len as i64, c.rms_norm_eps)?)?,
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
