//! The model on a TPU: weights in device memory, prompts read a chunk of
//! tokens at a time, and generation one token at a time.

use std::path::Path;
use std::time::{Duration, Instant};

use tpu_runtime::{Arg, CompiledKernel, DeviceArray, Runtime};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::checkpoint::Checkpoint;
use crate::config::{Config, LayerKind};
use crate::error::{Error, Result};
use crate::image::{self, Image, Video};
use crate::kernels::{
    self, CACHE_BLOCK, CONV_TAPS, CONV_WIDTH, DELTA_CHUNK, DELTA_HEAD_DIM, DELTA_HEADS, ROWS,
};
use crate::sampling::Sampling;
use crate::vision::{ImageEmbedding, VisionTower};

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

/// The multi-token prediction head (`mtp.*`): from the hidden state of a
/// token and the embedding of the next one, a guess at the token after.
struct Mtp {
    /// The halves of `mtp.fc` that read the embedding and the hidden state.
    fc_embedding: DeviceArray,
    fc_hidden: DeviceArray,
    norm_embedding: DeviceArray,
    norm_hidden: DeviceArray,
    norm: DeviceArray,
    /// A full-attention layer, with its own key-value cache.
    layer: Layer,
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

/// A part of a prompt: tokens, or an image whose tokens are its features.
pub enum Segment<'a> {
    /// Token ids.
    Text(&'a [u32]),
    /// An image from [`Model::encode_image`]: it stands for
    /// [`ImageEmbedding::tokens`] placeholder tokens, which the prompt
    /// usually puts between `<|vision_start|>` and `<|vision_end|>`.
    Image(&'a ImageEmbedding),
    /// Pair of frames `.1` of a video from [`Model::encode_video`]. The
    /// processor of transformers writes a video as `<|vision_start|>`, then
    /// for each pair `<T seconds>` (see [`crate::frame_times`]),
    /// `<|vision_start|>`, the pair and `<|vision_end|>`, then
    /// `<|vision_end|>`.
    Video(&'a ImageEmbedding, usize),
}

impl Segment<'_> {
    /// Tokens of the segment in a prompt.
    pub fn len(&self) -> usize {
        match self {
            Segment::Text(tokens) => tokens.len(),
            Segment::Image(embedding) | Segment::Video(embedding, _) => embedding.tokens(),
        }
    }

    /// Whether the segment has no tokens.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The memory of a generation: recurrent states and key-value caches.
pub struct State {
    /// What to add to a cache position to get its rotary position: 0 for
    /// text, negative after an image, whose tokens take fewer positions than
    /// cache rows (M-RoPE).
    rope_delta: i64,
    layers: Vec<LayerState>,
    /// The cache of the multi-token prediction layer, when the model has
    /// one.
    mtp: Option<LayerState>,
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
    /// Tokens of the prompt, an image's included.
    pub prompt_tokens: usize,
    /// The new tokens, the end-of-text token included if it came.
    pub tokens: Vec<u32>,
    /// The logits that chose the first new token.
    pub first_logits: Vec<f32>,
    /// Time spent reading the prompt.
    pub prompt_time: Duration,
    /// Time spent producing the tokens after the first.
    pub decode_time: Duration,
    /// Tokens guessed by the multi-token prediction head (speculative
    /// decoding), and how many of them the model confirmed.
    pub drafted: usize,
    /// See [`Self::drafted`].
    pub accepted: usize,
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
    /// Greedy speculative decoding: the multi-token prediction head guesses
    /// the token after next, and one pass of the model checks the guess while
    /// it computes the next token. The tokens are those of plain greedy
    /// decoding. Needs greedy sampling, a chunked prompt and a checkpoint
    /// with the `mtp.*` weights.
    pub speculative: bool,
}

impl GenerateOptions {
    /// Greedy decoding of up to `max_new` tokens, the prompt read in chunks.
    pub fn greedy(max_new: usize) -> Self {
        Self { max_new, sampling: Sampling::greedy(), chunked_prompt: true, speculative: false }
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
    mtp: Option<Mtp>,
    vision: Option<VisionTower>,
}

pub(crate) fn array_error(e: tpu_types::HostArrayError) -> Error {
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
        let names = checkpoint.names()?;
        let mtp = if names.iter().any(|n| n == "mtp.fc.weight") {
            Some(loader.mtp(&config)?)
        } else {
            None
        };
        let vision = match &config.vision {
            Some(vision) if names.iter().any(|n| n.starts_with("model.visual.")) => {
                Some(VisionTower::load(&loader, vision)?)
            }
            _ => None,
        };
        let kernels = compile_kernels(&runtime, &config, max_len)?;
        Ok(Self { runtime, config, max_len, kernels, embedding, final_norm, layers, mtp, vision })
    }

    /// The hyperparameters of the model.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Longest context, in tokens.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// Whether the checkpoint has a multi-token prediction head, which
    /// speculative decoding needs.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Whether the checkpoint has a vision tower.
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Runs the vision tower on `image` (resized to multiples of 32 pixels
    /// first, as the checkpoint's processor does).
    pub fn encode_image(&self, image: &Image) -> Result<ImageEmbedding> {
        let vision =
            self.vision.as_ref().ok_or_else(|| Error::Request("the model has no vision".into()))?;
        vision.encode(&self.runtime, image)
    }

    /// Runs the vision tower on the frames of `video` (see
    /// [`crate::sample_frames`] for the frames the processor keeps).
    pub fn encode_video(&self, video: &Video) -> Result<ImageEmbedding> {
        let vision =
            self.vision.as_ref().ok_or_else(|| Error::Request("the model has no vision".into()))?;
        vision.encode_video(&self.runtime, video)
    }

    /// Reads a prompt of text and images into a fresh `state`, [`CHUNK`]
    /// tokens at a time, and returns the hidden state of the last token.
    /// Image tokens get the M-RoPE positions of transformers (time, row,
    /// column), and the text after an image continues from the largest.
    pub fn read_segments(&self, state: &mut State, segments: &[Segment<'_>]) -> Result<Hidden> {
        let mut ids = Vec::new();
        let mut positions: Vec<[usize; 3]> = Vec::new();
        let mut images = Vec::new();
        let mut next = 0;
        for segment in segments {
            match segment {
                Segment::Text(tokens) => {
                    ids.extend_from_slice(tokens);
                    positions.extend((next..next + tokens.len()).map(|p| [p; 3]));
                    next += tokens.len();
                }
                Segment::Image(embedding) | Segment::Video(embedding, _) => {
                    let (placeholder, frame) = match segment {
                        Segment::Video(_, frame) => (self.config.video_token_id, *frame),
                        _ => (self.config.image_token_id, 0),
                    };
                    if frame >= embedding.frames()
                        || matches!(segment, Segment::Image(_)) && embedding.frames() != 1
                    {
                        return Err(Error::Request(format!(
                            "frame {frame} of a video of {} pairs of frames",
                            embedding.frames()
                        )));
                    }
                    images.push((ids.len(), *embedding, frame * embedding.tokens()));
                    let (image_positions, after) = image::token_positions(next, embedding.grid());
                    ids.extend(std::iter::repeat_n(placeholder, embedding.tokens()));
                    positions.extend(image_positions);
                    next = after;
                }
            }
        }
        self.check_tokens(&ids, 0)?;
        let vision = self.vision.as_ref();
        let mut last = None;
        for (n, chunk) in ids.chunks(CHUNK).enumerate() {
            let at = n * CHUNK;
            let mut x = self.embed_chunk(chunk)?;
            for &(start, embedding, offset) in &images {
                let (first, end) =
                    (start.max(at), (start + embedding.tokens()).min(at + chunk.len()));
                if first >= end {
                    continue;
                }
                let vision =
                    vision.ok_or_else(|| Error::Request("the model has no vision".into()))?;
                let span = self.ints(&[
                    (first - at) as i32,
                    (offset + first - start) as i32,
                    (end - first) as i32,
                ])?;
                x = vision.with_insert(&self.runtime, embedding, |insert| {
                    one(insert.run_device(&[&span, &x, &embedding.features])?)
                })?;
            }
            let rope = self.rotation(CHUNK, |r| positions[(at + r).min(ids.len() - 1)])?;
            let x = self.layers(&self.kernels.chunk, state, x, (at, chunk.len()), &rope, None)?;
            last = Some((x, chunk.len()));
        }
        state.rope_delta = next as i64 - ids.len() as i64;
        let (x, count) = last.ok_or_else(|| Error::Request("nothing to read".into()))?;
        self.take_rows(&x, count - 1)
    }

    /// [`Self::generate`] for a prompt of text and images, read in chunks.
    pub fn generate_segments(
        &self,
        segments: &[Segment<'_>],
        options: &GenerateOptions,
    ) -> Result<Generation> {
        if segments.iter().all(|s| matches!(s, Segment::Text(_))) {
            let mut tokens = Vec::new();
            for segment in segments {
                if let Segment::Text(t) = segment {
                    tokens.extend_from_slice(t);
                }
            }
            return self.generate(&tokens, options);
        }
        if options.speculative {
            return Err(Error::Request("speculative decoding reads text prompts only".into()));
        }
        let started = Instant::now();
        let mut state = self.new_state()?;
        let hidden = self.read_segments(&mut state, segments)?;
        let prompt_len = segments.iter().map(Segment::len).sum();
        self.continue_from(state, hidden, prompt_len, options, started)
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
        let mtp = match self.mtp {
            Some(_) => {
                let cache = || zeros(&[self.max_len as i64, kv_width]);
                Some(LayerState::Full { cache: Some((cache()?, cache()?)) })
            }
            None => None,
        };
        Ok(State { rope_delta: 0, layers, mtp })
    }

    /// Reads `tokens` at positions `start..`, [`CHUNK`] tokens at a time,
    /// and returns the hidden state of the last one.
    pub fn read(&self, state: &mut State, tokens: &[u32], start: usize) -> Result<Hidden> {
        let chunks = self.read_chunks(state, tokens, start, None)?;
        let (x, count) = chunks.last().ok_or_else(|| Error::Request("nothing to read".into()))?;
        self.take_rows(x, count - 1)
    }

    /// [`Self::read`], returning the output of the last layer for every
    /// chunk (`f32[CHUNK, hidden]`) and its token count.
    fn read_chunks(
        &self,
        state: &mut State,
        tokens: &[u32],
        start: usize,
        mut saved: Option<&mut Vec<(DeviceArray, DeviceArray)>>,
    ) -> Result<Vec<(DeviceArray, usize)>> {
        self.check_tokens(tokens, start)?;
        let mut chunks = Vec::new();
        for (n, chunk) in tokens.chunks(CHUNK).enumerate() {
            let at = start + n * CHUNK;
            let x = self.embed_chunk(chunk)?;
            let rope = self.rotation(CHUNK, |r| [at + r; 3])?;
            let x = self.layers(
                &self.kernels.chunk,
                state,
                x,
                (at, chunk.len()),
                &rope,
                saved.as_deref_mut(),
            )?;
            chunks.push((x, chunk.len()));
        }
        Ok(chunks)
    }

    /// The embeddings of up to [`CHUNK`] tokens, one per row; padding rows
    /// read token 0.
    fn embed_chunk(&self, tokens: &[u32]) -> Result<DeviceArray> {
        let ids: Vec<i32> = (0..CHUNK)
            .flat_map(|r| {
                let token = tokens.get(r).copied().unwrap_or(0);
                [(token / 16) as i32, (token % 16) as i32]
            })
            .collect();
        one(self.kernels.embed_chunk.run_device(&[&self.ints(&ids)?, &self.embedding])?)
    }

    /// Rows `first..first + ROWS` of a chunk, as a [`Hidden`].
    fn take_rows(&self, x: &DeviceArray, first: usize) -> Result<Hidden> {
        let first = self.ints(&[first as i32])?;
        Ok(Hidden { array: one(self.kernels.take_rows.run_device(&[&first, x])?)? })
    }

    /// Reads `token` at `position` and returns its hidden state.
    pub fn step(&self, state: &mut State, token: u32, position: usize) -> Result<Hidden> {
        self.check_tokens(&[token], position)?;
        let ids = self.ints(&[(token / 16) as i32, (token % 16) as i32])?;
        let x = one(self.kernels.embed.run_device(&[&ids, &self.embedding])?)?;
        // Every row is the token, at its position.
        let rotary = (position as i64 + state.rope_delta).max(0) as usize;
        let rope = self.rotation(ROWS as usize, |_| [rotary; 3])?;
        let array = self.layers(&self.kernels.step, state, x, (position, 1), &rope, None)?;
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
        if options.speculative {
            if !options.sampling.is_greedy() || !options.chunked_prompt || self.mtp.is_none() {
                return Err(Error::Request(
                    "speculative decoding needs greedy sampling, a chunked prompt and the \
                     mtp weights"
                        .into(),
                ));
            }
            return self.generate_speculative(prompt, options.max_new);
        }
        let started = Instant::now();
        let mut state = self.new_state()?;
        let hidden = if options.chunked_prompt {
            self.read(&mut state, prompt, 0)?
        } else {
            let mut last = None;
            for (position, &token) in prompt.iter().enumerate() {
                last = Some(self.step(&mut state, token, position)?);
            }
            last.ok_or_else(|| Error::Request("the prompt is empty".into()))?
        };
        self.continue_from(state, hidden, prompt.len(), options, started)
    }

    /// Produces tokens after a prompt of `prompt_len` tokens, read into
    /// `state`, whose last hidden state is `hidden`; `started` is when
    /// reading began.
    fn continue_from(
        &self,
        mut state: State,
        mut hidden: Hidden,
        prompt_len: usize,
        options: &GenerateOptions,
        started: Instant,
    ) -> Result<Generation> {
        let logits = self.head(&hidden)?;
        let mut tokens = vec![self.choose_from(&logits, &options.sampling, 0)?];
        let prompt_time = started.elapsed();
        let first_logits = self.first_row(&logits)?;

        let started = Instant::now();
        let mut position = prompt_len;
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
        Ok(Generation {
            prompt_tokens: prompt_len,
            tokens,
            first_logits,
            prompt_time,
            decode_time: started.elapsed(),
            drafted: 0,
            accepted: 0,
        })
    }

    /// [`Self::generate`] with greedy speculative decoding.
    ///
    /// The model has read the tokens before position `committed`; `pending`
    /// are produced tokens it has yet to read, the last of them is followed
    /// by the guess `draft`. One chunked pass reads `pending + [draft]`: if
    /// its prediction after `pending` is `draft`, both `draft` and the
    /// prediction after it are new tokens and the pass is kept; otherwise its
    /// prediction replaces `draft`, the recurrent states are put back, and
    /// `pending` grows by that token. The multi-token head then guesses the
    /// next draft from the hidden states the pass computed.
    fn generate_speculative(&self, prompt: &[u32], max_new: usize) -> Result<Generation> {
        let eos = self.config.eos_token_id;
        let started = Instant::now();
        let mut state = self.new_state()?;
        let chunks = self.read_chunks(&mut state, prompt, 0, None)?;
        let (last, count) =
            chunks.last().ok_or_else(|| Error::Request("nothing to read".into()))?;
        let logits = self.head(&self.take_rows(last, count - 1)?)?;
        let first = self.choose_from(&logits, &Sampling::greedy(), 0)?;
        let first_logits = self.first_row(&logits)?;
        // The head reads each prompt token's hidden state with the token after.
        let mut next: Vec<u32> = prompt[1..].to_vec();
        next.push(first);
        let mut draft = 0;
        for (n, (x, count)) in chunks.iter().enumerate() {
            let at = n * CHUNK;
            draft = self.mtp_draft(&mut state, x, &next[at..at + count], at)?;
        }
        let prompt_time = started.elapsed();

        let started = Instant::now();
        let mut tokens = vec![first];
        let (mut committed, mut pending) = (prompt.len(), vec![first]);
        let (mut drafted, mut accepted) = (0, 0);
        while tokens.len() < max_new && !tokens.contains(&eos) {
            if committed + pending.len() + 1 > self.max_len || pending.len() + 1 > CHUNK {
                break;
            }
            let mut block = pending.clone();
            block.push(draft);
            let mut saved = Vec::new();
            let chunks = self.read_chunks(&mut state, &block, committed, Some(&mut saved))?;
            let (x, _) = chunks.first().ok_or_else(|| Error::Request("nothing read".into()))?;
            let predicted = self.predictions(x)?;
            let r = pending.len();
            drafted += 1;
            if predicted[r - 1] == draft {
                accepted += 1;
                let bonus = predicted[r];
                tokens.extend([draft, bonus]);
                let mut next = block[1..].to_vec();
                next.push(bonus);
                draft = self.mtp_draft(&mut state, x, &next, committed)?;
                committed += r + 1;
                pending = vec![bonus];
            } else {
                let correct = predicted[r - 1];
                tokens.push(correct);
                self.restore(&mut state, saved);
                let mut next = pending[1..].to_vec();
                next.push(correct);
                draft = self.mtp_draft(&mut state, x, &next, committed)?;
                pending.push(correct);
            }
        }
        if let Some(end) = tokens.iter().position(|&t| t == eos) {
            tokens.truncate(end + 1);
        }
        tokens.truncate(max_new);
        Ok(Generation {
            prompt_tokens: prompt.len(),
            tokens,
            first_logits,
            prompt_time,
            decode_time: started.elapsed(),
            drafted,
            accepted,
        })
    }

    /// The greedy prediction after each of the first [`ROWS`] rows of a
    /// chunk's last-layer output.
    fn predictions(&self, x: &DeviceArray) -> Result<Vec<u32>> {
        let logits = self.head(&self.take_rows(x, 0)?)?;
        let picked = one(self.kernels.argmax.run_device(&[&logits])?)?;
        let picked = picked.to_host()?.to_f32().map_err(array_error)?;
        Ok(picked.chunks(LANES).map(|row| row[0] as u32).collect())
    }

    /// Runs the multi-token head on the chunk `x` of hidden states at
    /// positions `start..`, row `r` paired with `next[r]` (the token after
    /// it), which fills the head's cache; returns its guess at the token
    /// after the last of `next`.
    fn mtp_draft(
        &self,
        state: &mut State,
        x: &DeviceArray,
        next: &[u32],
        start: usize,
    ) -> Result<u32> {
        let (Some(mtp), Some(cache)) = (&self.mtp, &mut state.mtp) else {
            return Err(Error::Request("the model has no multi-token head".into()));
        };
        let k = &self.kernels.chunk;
        let embedded = self.embed_chunk(next)?;
        let embedded = one(k.rmsnorm.run_device(&[&embedded, &mtp.norm_embedding])?)?;
        // The head reads the hidden state after the model's final norm, as
        // vLLM feeds it: on a v5e that accepts 80% of the guesses, against 73%
        // for the state before the norm.
        let normed = one(k.rmsnorm.run_device(&[x, &self.final_norm])?)?;
        let hidden = one(k.rmsnorm.run_device(&[&normed, &mtp.norm_hidden])?)?;
        // `fc([embedding, hidden])`, as two products: `in_proj_z` and `o_proj`
        // are the `hidden -> hidden` products, without and with a sum.
        let u = one(k.in_proj_z.run_device(&[&embedded, &mtp.fc_embedding])?)?;
        let u = one(k.o_proj.run_device(&[&hidden, &mtp.fc_hidden, &u])?)?;
        let rope = self.rotation(CHUNK, |r| [start + r; 3])?;
        let span = self.ints(&[start as i32, next.len() as i32])?;
        let counted = self.ints(&[next.len() as i32])?;
        let u = self.layer(k, &mtp.layer, cache, u, (&span, &counted), &rope, None)?;
        let last = self.take_rows(&u, next.len() - 1)?;
        let normed = one(self.kernels.step.rmsnorm.run_device(&[&last.array, &mtp.norm])?)?;
        let logits = one(self.kernels.lm_head.run_device(&[&normed, &self.embedding])?)?;
        self.choose_from(&logits, &Sampling::greedy(), 0)
    }

    /// One pass over the layers for `count` tokens at `start` (`tokens =
    /// (start, count)`, the rows of `x`), with the rotation tables `rope`.
    /// With `saved`, the recurrent
    /// states the pass replaces are kept there, in layer order, so that
    /// [`Self::restore`] can undo the pass.
    fn layers(
        &self,
        k: &LayerKernels,
        state: &mut State,
        mut x: DeviceArray,
        tokens: (usize, usize),
        rope: &[DeviceArray; 3],
        mut saved: Option<&mut Vec<(DeviceArray, DeviceArray)>>,
    ) -> Result<DeviceArray> {
        let (start, count) = tokens;
        let span = self.ints(&[start as i32, count as i32])?;
        let counted = self.ints(&[count as i32])?;
        for (layer, memory) in self.layers.iter().zip(&mut state.layers) {
            x = self.layer(k, layer, memory, x, (&span, &counted), rope, saved.as_deref_mut())?;
        }
        Ok(x)
    }

    /// One decoder layer; `counts` are the `[start, count]` and `[count]`
    /// inputs of the attention and DeltaNet kernels.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        k: &LayerKernels,
        layer: &Layer,
        memory: &mut LayerState,
        x: DeviceArray,
        counts: (&DeviceArray, &DeviceArray),
        rope: &[DeviceArray; 3],
        saved: Option<&mut Vec<(DeviceArray, DeviceArray)>>,
    ) -> Result<DeviceArray> {
        let (span, counted) = counts;
        let normed = one(k.rmsnorm.run_device(&[&x, &layer.input_norm])?)?;
        let x = match (&layer.mixer, memory) {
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
                    inputs.push(counted);
                }
                inputs.extend([&qkv, &z, &b, &a, conv, conv_weight, a_log, dt_bias, norm]);
                inputs.push(memory);
                let [attended, new_conv, new_memory] = three(k.delta.run_device(&inputs)?)?;
                // The kernel wrote new arrays: the old ones are still valid.
                let old_conv = std::mem::replace(conv, new_conv);
                let old_memory = std::mem::replace(memory, new_memory);
                if let Some(saved) = saved {
                    saved.push((old_conv, old_memory));
                }
                one(k.o_proj.run_device(&[&attended, out, &x])?)?
            }
            (Mixer::Full { q, k: key, v, o, q_norm, k_norm }, LayerState::Full { cache }) => {
                let qg = one(k.q_proj.run_device(&[&normed, q])?)?;
                let new_key = one(k.kv_proj.run_device(&[&normed, key])?)?;
                let new_value = one(k.kv_proj.run_device(&[&normed, v])?)?;
                let (keys, values) = cache
                    .take()
                    .ok_or_else(|| Error::Request("the cache was lost by a failed step".into()))?;
                let outputs = k.attention.call(vec![
                    Arg::Keep(span),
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
        one(k.down_proj.run_device(&[&hidden, &layer.down, &x])?)
    }

    /// Puts back the recurrent states a pass with `saved` replaced. The
    /// key-value caches need nothing: rows past the last token read are never
    /// looked at, and the next pass writes over them.
    fn restore(&self, state: &mut State, saved: Vec<(DeviceArray, DeviceArray)>) {
        let mut saved = saved.into_iter();
        for memory in &mut state.layers {
            if let LayerState::Linear { conv, memory } = memory
                && let Some((old_conv, old_memory)) = saved.next()
            {
                *conv = old_conv;
                *memory = old_memory;
            }
        }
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

    /// The RoPE tables of `rows` rows, row `r` at the M-RoPE positions
    /// `position(r)` (time, row, column; all three equal for text), in the
    /// layout of [`kernels::attention_chunk`]. Frequency pair `i` follows the
    /// row position when `i % 3 == 1` and the column when `i % 3 == 2`,
    /// within the sections of `mrope_section`, and the time otherwise
    /// (interleaved M-RoPE).
    fn rotation(
        &self,
        rows: usize,
        position: impl Fn(usize) -> [usize; 3],
    ) -> Result<[DeviceArray; 3]> {
        let c = &self.config;
        let axis = |pair: usize| -> usize {
            if pair % 3 == 1 && pair < 3 * c.mrope_section[1] {
                1
            } else if pair % 3 == 2 && pair < 3 * c.mrope_section[2] {
                2
            } else {
                0
            }
        };
        let mut tables = [Vec::new(), Vec::new(), Vec::new()];
        for r in 0..rows {
            let at = position(r);
            let angle = |lane: usize| {
                let pair = lane % (c.rotary_dim / 2);
                at[axis(pair)] as f64 * c.rope_theta.powf(-2.0 * pair as f64 / c.rotary_dim as f64)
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
pub(crate) fn one(outputs: Vec<DeviceArray>) -> Result<DeviceArray> {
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
pub(crate) struct Loader<'a> {
    pub(crate) runtime: &'a Runtime,
    pub(crate) checkpoint: &'a Checkpoint,
}

impl Loader<'_> {
    pub(crate) fn upload(&self, array: HostArray) -> Result<DeviceArray> {
        Ok(self.runtime.upload(&array)?)
    }

    /// A weight matrix as `bf16`, in the checkpoint's `[out, in]` layout.
    pub(crate) fn matrix(&self, name: &str, dims: &[i64]) -> Result<DeviceArray> {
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

    pub(crate) fn floats(&self, name: &str, dims: &[i64]) -> Result<Vec<f32>> {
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

    /// The multi-token prediction head.
    fn mtp(&self, c: &Config) -> Result<Mtp> {
        let (h, m) = (c.hidden_size as i64, c.intermediate_size as i64);
        // `mtp.fc.weight` is `[h, 2h]`: columns `0..h` read the embedding,
        // `h..2h` the hidden state.
        let fc = self.floats("mtp.fc.weight", &[h, 2 * h])?;
        let half = |offset: usize| -> Result<DeviceArray> {
            let values: Vec<f32> = fc
                .chunks(2 * h as usize)
                .flat_map(|row| row[offset..offset + h as usize].iter().copied())
                .collect();
            self.upload(HostArray::bf16([h, h], &values).map_err(array_error)?)
        };
        let p = "mtp.layers.0";
        Ok(Mtp {
            fc_embedding: half(0)?,
            fc_hidden: half(h as usize)?,
            norm_embedding: self.norm("mtp.pre_fc_norm_embedding.weight", h)?,
            norm_hidden: self.norm("mtp.pre_fc_norm_hidden.weight", h)?,
            norm: self.norm("mtp.norm.weight", h)?,
            layer: Layer {
                input_norm: self.norm(&format!("{p}.input_layernorm.weight"), h)?,
                post_norm: self.norm(&format!("{p}.post_attention_layernorm.weight"), h)?,
                mixer: self.full_mixer(c, &format!("{p}.self_attn"))?,
                gate: self.matrix(&format!("{p}.mlp.gate_proj.weight"), &[m, h])?,
                up: self.matrix(&format!("{p}.mlp.up_proj.weight"), &[m, h])?,
                down: self.matrix(&format!("{p}.mlp.down_proj.weight"), &[h, m])?,
            },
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
