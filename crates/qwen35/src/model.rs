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
use crate::kernels::{self, CACHE_BLOCK, CONV_TAPS, DELTA_CHUNK, DELTA_HEAD_DIM, Numerics, ROWS};
use crate::passes::{self, Calls, Memory, Pass, PassModel};
use crate::sampling::Sampling;
use crate::split::{CoreSum, Split};
use crate::vision::{ImageEmbedding, VisionTower};
use crate::weights::{Layer, Matrix, Mixer, Mtp, Weights, weight_specs};

/// Lanes the per-head vectors of the linear layers are padded to.
pub(crate) const LANES: usize = 128;
/// Tokens of a prompt read at once by [`Model::read`].
pub const CHUNK: usize = DELTA_CHUNK as usize;

/// The compiled passes ([`passes`]): each one PJRT execution.
struct Passes {
    /// One token, then the logits.
    step: Pass,
    /// A chunk of the prompt.
    chunk: Pass,
    /// The logits after one row of a chunk.
    head: Pass,
    /// The multi-token prediction head on a chunk.
    mtp: Option<Pass>,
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

/// The bytes of `array` on the device.
fn bytes(array: &DeviceArray) -> usize {
    array.spec().size_in_bytes().unwrap_or(0)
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

impl State {
    /// Bytes of the memory on the device: caches and recurrent states.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .chain(&self.mtp)
            .map(|layer| match layer {
                LayerState::Linear { conv, memory } => bytes(conv) + bytes(memory),
                LayerState::Full { cache } => {
                    cache.as_ref().map_or(0, |(k, v)| bytes(k) + bytes(v))
                }
            })
            .sum()
    }
}

/// What the model predicts after a token: the logits and the greedy choice,
/// still on the device.
///
/// Both have [`ROWS`] rows, the token's in row 0.
pub struct Hidden {
    pub(crate) logits: DeviceArray,
    /// The argmax of each row, in lane 0 (`s32[ROWS, 128]`).
    pub(crate) picks: DeviceArray,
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

/// Qwen3.5 text weights on a TPU, with the programs that run them; on
/// several cores, each core's share of them (see [`Model::load`]).
pub struct Model {
    runtime: Runtime,
    config: Config,
    /// How the layers are shared out among the runtime's cores.
    split: Split,
    max_len: usize,
    numerics: Numerics,
    weights: Weights,
    passes: Passes,
    /// Run on their own: the embedding of a chunk, before image features go
    /// in, and sampling from logits.
    embed_chunk: CompiledKernel,
    sample: CompiledKernel,
    vision: Option<VisionTower>,
}

pub(crate) fn array_error(e: tpu_types::HostArrayError) -> Error {
    Error::Array(e.0)
}

impl Model {
    /// Loads the checkpoint in `dir` onto the TPU of `runtime`, and
    /// compiles the kernels for contexts of up to `max_len` tokens (a
    /// multiple of 128), with `bf16` activations.
    ///
    /// On a runtime of several cores ([`Runtime::with_cores`]), the layers
    /// are split over the cores by heads and MLP width (tensor parallelism,
    /// see `split.rs`), the embedding is on each core, and the output
    /// projection is split by vocabulary. The multi-token head and the
    /// vision tower are left out.
    pub fn load(runtime: Runtime, dir: &Path, max_len: usize) -> Result<Self> {
        Self::load_with(runtime, dir, max_len, Numerics::default())
    }

    /// [`Self::load`] with activations of the `numerics` type.
    pub fn load_with(
        runtime: Runtime,
        dir: &Path,
        max_len: usize,
        numerics: Numerics,
    ) -> Result<Self> {
        Self::load_split(runtime, dir, max_len, numerics, CoreSum::default())
    }

    /// [`Self::load_with`], the parts of the sums split over cores added up
    /// as `sum` says (on several cores only).
    pub fn load_split(
        runtime: Runtime,
        dir: &Path,
        max_len: usize,
        numerics: Numerics,
        sum: CoreSum,
    ) -> Result<Self> {
        let config = Config::from_dir(dir)?;
        check_supported(&config, max_len)?;
        let split = Split::new(&config, runtime.cores(), sum)?;
        let checkpoint = Checkpoint::open(dir)?;
        let loader = Loader { runtime: &runtime, checkpoint: &checkpoint, split };
        let prefix = "model.language_model";
        let (h, v) = (config.hidden_size as i64, config.vocab_size as i64);

        let embedding_name = format!("{prefix}.embed_tokens.weight");
        let embedding = loader.matrix(&embedding_name, &[v, h])?;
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
            let mlp = |core| vec![split.mlp_outputs(core)];
            layers.push(Layer {
                input_norm: loader.norm(&format!("{p}.input_layernorm.weight"), h)?,
                post_norm: loader.norm(&format!("{p}.post_attention_layernorm.weight"), h)?,
                mixer,
                gate: loader.projection(
                    &format!("{p}.mlp.gate_proj"),
                    &[m, h],
                    Part::Outputs(&mlp),
                )?,
                up: loader.projection(&format!("{p}.mlp.up_proj"), &[m, h], Part::Outputs(&mlp))?,
                down: loader.projection(
                    &format!("{p}.mlp.down_proj"),
                    &[h, m],
                    Part::Inputs(&|core| split.mlp_outputs(core)),
                )?,
            });
        }
        let names = checkpoint.names()?;
        let mtp = if names.iter().any(|n| n == "mtp.fc.weight") && !split.is_split() {
            Some(loader.mtp(&config)?)
        } else {
            None
        };
        let vision = match &config.vision {
            Some(vision)
                if names.iter().any(|n| n.starts_with("model.visual.")) && !split.is_split() =>
            {
                Some(VisionTower::load(&loader, vision, numerics)?)
            }
            _ => None,
        };
        let head_name = if config.tie_word_embeddings { &embedding_name } else { "lm_head.weight" };
        let (lm_head, vocab_shard) = if split.is_split() {
            let shards = (0..split.cores as usize)
                .map(|core| HostArray::s32([3], &split.vocab_shard(core, v as usize)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(array_error)?;
            let rows = |core| vec![split.vocab_rows(core)];
            let head = loader.dense_part(head_name, &[v, h], Part::Outputs(&rows))?;
            (Some(head), Some(runtime.upload_shards(&shards)?))
        } else if config.tie_word_embeddings {
            (None, None)
        } else {
            (Some(loader.matrix(head_name, &[v, h])?), None)
        };
        let weights = Weights { embedding, final_norm, layers, mtp, lm_head, vocab_shard };
        let specs = weights.map(&mut |a| a.spec().clone());
        if specs != weight_specs(&config, &split, weights.mtp.is_some(), specs.int4_format()) {
            return Err(Error::Checkpoint(
                "the weights do not have the shapes of the passes".into(),
            ));
        }
        let passes = compile_passes(&runtime, &config, &split, specs, max_len, numerics)?;
        Ok(Self {
            embed_chunk: runtime.compile(&kernels::embed_chunk(CHUNK as i64, v, h, numerics)?)?,
            sample: runtime.compile(&kernels::pick(ROWS, v, true, numerics)?)?,
            runtime,
            config,
            split,
            max_len,
            numerics,
            weights,
            passes,
            vision,
        })
    }

    /// The hyperparameters of the model.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Longest context, in tokens.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// The number format of the activations.
    pub fn numerics(&self) -> Numerics {
        self.numerics
    }

    /// Whether the checkpoint has a multi-token prediction head, which
    /// speculative decoding needs.
    pub fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    /// Whether the checkpoint has a vision tower.
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Bytes of the text model's weights on the device, on each core (the
    /// vision tower's included when there is one).
    pub fn weight_bytes(&self) -> usize {
        let text: usize = self.weights.list().into_iter().map(bytes).sum();
        text + self.vision.as_ref().map_or(0, VisionTower::weight_bytes)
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
            let x = self.read_chunk(state, &x, (at, chunk.len()), &rope, None)?;
            last = Some((x, chunk.len()));
        }
        state.rope_delta = next as i64 - ids.len() as i64;
        let (x, count) = last.ok_or_else(|| Error::Request("nothing to read".into()))?;
        self.head_of(&x, count - 1)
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
        let layers =
            passes::memory_specs(&self.config, &self.split, self.max_len, self.numerics, 1)
                .iter()
                .map(|m| match m {
                    Memory::Linear { conv, memory } => Ok(LayerState::Linear {
                        conv: self.zeros(conv)?,
                        memory: self.zeros(memory)?,
                    }),
                    Memory::Full { keys, values } => Ok(LayerState::Full {
                        cache: Some((self.zeros(keys)?, self.zeros(values)?)),
                    }),
                })
                .collect::<Result<Vec<_>>>()?;
        let mtp = match passes::mtp_memory(&self.config, self.max_len, self.numerics) {
            Some(Memory::Full { keys, values }) if self.has_mtp() => {
                Some(LayerState::Full { cache: Some((self.zeros(&keys)?, self.zeros(&values)?)) })
            }
            _ => None,
        };
        Ok(State { rope_delta: 0, layers, mtp })
    }

    /// An array of zeros.
    fn zeros(&self, spec: &TensorSpec) -> Result<DeviceArray> {
        let bytes = vec![0; spec.size_in_bytes().unwrap_or(0)];
        let array = HostArray::from_bytes(spec.clone(), bytes).map_err(array_error)?;
        Ok(self.runtime.upload(&array)?)
    }

    /// Reads `tokens` at positions `start..`, [`CHUNK`] tokens at a time,
    /// and returns the hidden state of the last one.
    pub fn read(&self, state: &mut State, tokens: &[u32], start: usize) -> Result<Hidden> {
        let chunks = self.read_chunks(state, tokens, start, None)?;
        let (x, count) = chunks.last().ok_or_else(|| Error::Request("nothing to read".into()))?;
        self.head_of(x, count - 1)
    }

    /// [`Self::read`], returning the output of the last layer for every
    /// chunk (`f32[CHUNK, hidden]`) and its token count.
    pub(crate) fn read_chunks(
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
            let x = self.read_chunk(state, &x, (at, chunk.len()), &rope, saved.as_deref_mut())?;
            chunks.push((x, chunk.len()));
        }
        Ok(chunks)
    }

    /// The embeddings of up to [`CHUNK`] tokens, one per row; padding rows
    /// read token 0.
    fn embed_chunk(&self, tokens: &[u32]) -> Result<DeviceArray> {
        let ids = self.ints(&token_ids(tokens, CHUNK))?;
        one(self.embed_chunk.run_device(&[&ids, &self.weights.embedding])?)
    }

    /// The prediction after row `row` of a chunk's last-layer output.
    pub(crate) fn head_of(&self, x: &DeviceArray, row: usize) -> Result<Hidden> {
        let row = self.ints(&[row as i32])?;
        let (results, _) = self.passes.head.run(&self.weights.list(), &[x, &row], Vec::new())?;
        hidden(results)
    }

    /// Reads `token` at `position` and returns the prediction after it.
    pub fn step(&self, state: &mut State, token: u32, position: usize) -> Result<Hidden> {
        self.check_tokens(&[token], position)?;
        let ids = self.ints(&[(token / 16) as i32, (token % 16) as i32])?;
        let span = self.ints(&[position as i32, 1])?;
        // Every row is the token, at its position.
        let rotary = (position as i64 + state.rope_delta).max(0) as usize;
        let [cos, sin_lo, sin_hi] = self.rotation(ROWS as usize, |_| [rotary; 3])?;
        let inputs = [&ids, &span, &cos, &sin_lo, &sin_hi];
        hidden(self.run_pass(&self.passes.step, &inputs, &mut state.layers, None)?)
    }

    /// The logits after the token whose prediction is `hidden`.
    pub fn logits(&self, hidden: &Hidden) -> Result<Vec<f32>> {
        self.first_row(&hidden.logits)
    }

    /// Chooses the token that follows `hidden`; `draw` numbers the choice
    /// within the generation, so that each one gets its own random value.
    pub fn choose(&self, hidden: &Hidden, sampling: &Sampling, draw: u64) -> Result<u32> {
        self.choose_from(hidden, sampling, draw)
    }

    /// Reads `prompt`, then produces up to `options.max_new` tokens,
    /// stopping after the end-of-text token or at the end of the context.
    pub fn generate(&self, prompt: &[u32], options: &GenerateOptions) -> Result<Generation> {
        if prompt.is_empty() {
            return Err(Error::Request("the prompt is empty".into()));
        }
        if options.speculative {
            if !options.sampling.is_greedy() || !options.chunked_prompt || !self.has_mtp() {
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
        let mut tokens = vec![self.choose_from(&hidden, &options.sampling, 0)?];
        let prompt_time = started.elapsed();
        let first_logits = self.first_row(&hidden.logits)?;

        let started = Instant::now();
        let mut position = prompt_len;
        while tokens.len() < options.max_new && position < self.max_len {
            let Some(&last) = tokens.last() else { break };
            if last == self.config.eos_token_id {
                break;
            }
            hidden = self.step(&mut state, last, position)?;
            position += 1;
            tokens.push(self.choose_from(&hidden, &options.sampling, tokens.len() as u64)?);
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
        let hidden = self.head_of(last, count - 1)?;
        let first = self.choose_from(&hidden, &Sampling::greedy(), 0)?;
        let first_logits = self.first_row(&hidden.logits)?;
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
        picks(&self.head_of(x, 0)?.picks)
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
        let (Some(pass), Some(cache)) = (&self.passes.mtp, &mut state.mtp) else {
            return Err(Error::Request("the model has no multi-token head".into()));
        };
        let ids = self.ints(&token_ids(next, CHUNK))?;
        let span = self.ints(&[start as i32, next.len() as i32])?;
        let counted = self.ints(&[next.len() as i32])?;
        let [cos, sin_lo, sin_hi] = self.rotation(CHUNK, |r| [start + r; 3])?;
        let last = self.ints(&[next.len() as i32 - 1])?;
        let inputs = [x, &ids, &span, &counted, &cos, &sin_lo, &sin_hi, &last];
        let results = self.run_pass(pass, &inputs, std::slice::from_mut(cache), None)?;
        let chosen = results.first().ok_or_else(lost)?;
        picks(chosen)?.first().copied().ok_or_else(lost)
    }

    /// One pass over the layers for the chunk `x` of `count` tokens at
    /// `start` (`tokens = (start, count)`), with the rotation tables `rope`;
    /// returns the last layer's output. With `saved`, the recurrent states
    /// the pass replaces are kept there, in layer order, so that
    /// [`Self::restore`] can undo the pass.
    fn read_chunk(
        &self,
        state: &mut State,
        x: &DeviceArray,
        tokens: (usize, usize),
        rope: &[DeviceArray; 3],
        saved: Option<&mut Vec<(DeviceArray, DeviceArray)>>,
    ) -> Result<DeviceArray> {
        let (start, count) = tokens;
        let span = self.ints(&[start as i32, count as i32])?;
        let counted = self.ints(&[count as i32])?;
        let inputs = [x, &span, &counted, &rope[0], &rope[1], &rope[2]];
        let results = self.run_pass(&self.passes.chunk, &inputs, &mut state.layers, saved)?;
        results.into_iter().next().ok_or_else(lost)
    }

    /// Runs `pass` on `inputs` and the memory of `layers`, which it updates:
    /// the caches are donated (written in place), the DeltaNet states
    /// replaced by new arrays (the old ones go to `saved`, if given).
    fn run_pass(
        &self,
        pass: &Pass,
        inputs: &[&DeviceArray],
        layers: &mut [LayerState],
        mut saved: Option<&mut Vec<(DeviceArray, DeviceArray)>>,
    ) -> Result<Vec<DeviceArray>> {
        let mut caches: Vec<Option<(DeviceArray, DeviceArray)>> = layers
            .iter_mut()
            .map(|layer| match layer {
                LayerState::Full { cache } => cache.take(),
                LayerState::Linear { .. } => None,
            })
            .collect();
        let mut memory = Vec::new();
        for (layer, cache) in layers.iter().zip(&mut caches) {
            match layer {
                LayerState::Linear { conv, memory: state } => {
                    memory.extend([Arg::Keep(conv), Arg::Keep(state)]);
                }
                LayerState::Full { .. } => {
                    let (keys, values) = cache.take().ok_or_else(lost)?;
                    memory.extend([Arg::Donate(keys), Arg::Donate(values)]);
                }
            }
        }
        let (results, written) = pass.run(&self.weights.list(), inputs, memory)?;
        let mut written = written.into_iter();
        for layer in layers.iter_mut() {
            let (Some(first), Some(second)) = (written.next(), written.next()) else {
                return Err(lost());
            };
            match layer {
                LayerState::Linear { conv, memory } => {
                    let old = (std::mem::replace(conv, first), std::mem::replace(memory, second));
                    if let Some(saved) = saved.as_deref_mut() {
                        saved.push(old);
                    }
                }
                LayerState::Full { cache } => *cache = Some((first, second)),
            }
        }
        Ok(results)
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

    pub(crate) fn first_row(&self, logits: &DeviceArray) -> Result<Vec<f32>> {
        let (logits, _) = self.host_logits(logits)?;
        Ok(logits[..self.config.vocab_size].to_vec())
    }

    /// The logits of every row, on the host, and the length of a row: the
    /// vocabulary padded to whole tiles, or, split over cores, each core's
    /// rows of it side by side.
    fn host_logits(&self, logits: &DeviceArray) -> Result<(Vec<f32>, usize)> {
        let width = logits.spec().dims[1] as usize;
        if !self.split.is_split() {
            return Ok((logits.to_host()?.to_f32().map_err(array_error)?, width));
        }
        let shards = logits
            .to_host_shards()?
            .iter()
            .map(|shard| shard.to_f32().map_err(array_error))
            .collect::<Result<Vec<_>>>()?;
        let rows = logits.spec().dims[0] as usize;
        let mut all = Vec::with_capacity(rows * width * shards.len());
        for r in 0..rows {
            for shard in &shards {
                all.extend_from_slice(&shard[r * width..(r + 1) * width]);
            }
        }
        Ok((all, width * shards.len()))
    }

    pub(crate) fn choose_from(
        &self,
        hidden: &Hidden,
        sampling: &Sampling,
        draw: u64,
    ) -> Result<u32> {
        if sampling.is_greedy() {
            return picks(&hidden.picks)?.first().copied().ok_or_else(lost);
        }
        // The sampling kernel reads the whole vocabulary: split over cores,
        // the host samples.
        if !sampling.is_unrestricted() || self.split.is_split() {
            return Ok(sampling.draw(&self.first_row(&hidden.logits)?, draw));
        }
        // Every row is the token: the same key and temperature on each.
        let key = kernels::sample_key(sampling.seed, draw);
        let key = self.ints(&[key as i32; ROWS as usize])?;
        let inverse = HostArray::f32([ROWS], &[1.0 / sampling.temperature; ROWS as usize])
            .map_err(array_error)?;
        let inverse = self.runtime.upload(&inverse)?;
        let picked = one(self.sample.run_device(&[&hidden.logits, &key, &inverse])?)?;
        picks(&picked)?.first().copied().ok_or_else(lost)
    }

    /// The RoPE tables of `rows` rows, row `r` at the M-RoPE positions
    /// `position(r)` (time, row, column; all three equal for text), in the
    /// layout of [`kernels::attention_chunk`]. Frequency pair `i` follows the
    /// row position when `i % 3 == 1` and the column when `i % 3 == 2`,
    /// within the sections of `mrope_section`, and the time otherwise
    /// (interleaved M-RoPE).
    pub(crate) fn rotation(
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

    pub(crate) fn ints(&self, values: &[i32]) -> Result<DeviceArray> {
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

/// How a batch decodes a step.
pub(crate) enum BatchEngine {
    /// The batched pass: one program of a kernel per operation, up to
    /// [`ROWS`] slots, any sampling.
    Passes {
        /// Sequences decoded at once.
        slots: usize,
    },
    /// One kernel for the whole step ([`kernels::decode_step`]), greedy.
    Mega {
        /// Sequences decoded at once.
        slots: usize,
    },
}

enum BatchStep {
    Pass(Pass),
    Mega(CompiledKernel),
}

/// The programs of continuous batching.
pub(crate) struct BatchKernels {
    slots: usize,
    step: BatchStep,
    copy_conv: CompiledKernel,
    copy_memory: CompiledKernel,
    copy_cache: CompiledKernel,
}

impl BatchKernels {
    /// Sequences decoded at once.
    pub(crate) fn slots(&self) -> usize {
        self.slots
    }

    /// Whether each step only gives the greedy choice of each row.
    pub(crate) fn is_greedy_only(&self) -> bool {
        matches!(self.step, BatchStep::Mega(_))
    }
}

/// What a batched step predicts after each row.
pub(crate) enum Predicted {
    /// The logits and the greedy choices.
    Hidden(Hidden),
    /// The greedy choices only.
    Greedy(Vec<u32>),
}

/// What a layer of a batch remembers: the states of every slot, slot `s` at
/// rows `s * rows_per_slot..`. Every array is donated to each step, and is
/// missing only if a step failed.
enum BatchLayer {
    Linear { states: Option<(DeviceArray, DeviceArray)> },
    Full { cache: Option<(DeviceArray, DeviceArray)> },
}

/// The memory of [`ROWS`] sequences decoded together, one per slot.
pub(crate) struct BatchState {
    layers: Vec<BatchLayer>,
}

impl Model {
    /// Compiles the programs of continuous batching with `engine`.
    pub(crate) fn compile_batch(&self, engine: BatchEngine) -> Result<BatchKernels> {
        let c = &self.config;
        let heads = self.split.heads;
        let kv_width = heads.kv_width();
        let t = self.max_len as i64;
        let act = self.numerics.dtype();
        let r = &self.runtime;
        let (slots, step) = match engine {
            BatchEngine::Passes { slots } => {
                let weights = self.weights.map(&mut |a| a.spec().clone());
                let model = PassModel::new(
                    c,
                    self.split,
                    weights,
                    self.max_len,
                    self.numerics,
                    slots as i64,
                );
                let pass = passes::batch_step(r.export_options(), c, &model, self.max_len)?;
                (slots, BatchStep::Pass(pass.compile(r)?))
            }
            BatchEngine::Mega { slots } => {
                if self.weights.map(&mut |a| a.spec().clone()).int4_format().is_some()
                    || self.weights.lm_head.is_some()
                {
                    return Err(Error::Request(
                        "the megakernel takes bf16 weights and tied embeddings on one core only"
                            .into(),
                    ));
                }
                let shape = kernels::MegaShape {
                    layers: c.layer_kinds.clone(),
                    heads,
                    hidden: c.hidden_size as i64,
                    intermediate: c.intermediate_size as i64,
                    vocab: c.vocab_size as i64,
                    max_len: t,
                    slots: slots as i64,
                    eps: c.rms_norm_eps,
                };
                (slots, BatchStep::Mega(r.compile(&kernels::decode_step(&shape, self.numerics)?)?))
            }
        };
        let n = slots as i64;
        Ok(BatchKernels {
            slots,
            step,
            copy_conv: r.compile(&kernels::copy_into(ROWS, heads.conv_width(), n * ROWS, act)?)?,
            copy_memory: r.compile(&kernels::copy_into(
                heads.memory_rows(),
                DELTA_HEAD_DIM,
                n * heads.memory_rows(),
                DType::F32,
            )?)?,
            copy_cache: r.compile(&kernels::copy_into(t, kv_width, n * t, act)?)?,
        })
    }

    /// The memory of an empty batch of `slots` sequences.
    pub(crate) fn new_batch_state(&self, slots: usize) -> Result<BatchState> {
        let specs = passes::memory_specs(
            &self.config,
            &self.split,
            self.max_len,
            self.numerics,
            slots as i64,
        );
        let layers = specs
            .iter()
            .map(|m| match m {
                Memory::Linear { conv, memory } => Ok(BatchLayer::Linear {
                    states: Some((self.zeros(conv)?, self.zeros(memory)?)),
                }),
                Memory::Full { keys, values } => {
                    Ok(BatchLayer::Full { cache: Some((self.zeros(keys)?, self.zeros(values)?)) })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(BatchState { layers })
    }

    /// Puts the memory of one sequence (`state`, after its prompt) into slot
    /// `slot` of `batch`.
    pub(crate) fn admit(
        &self,
        kernels: &BatchKernels,
        batch: &mut BatchState,
        slot: usize,
        state: State,
    ) -> Result<()> {
        let memory_rows = self.split.heads.memory_rows() as usize;
        let into = |kernel: &CompiledKernel, rows: usize, source: &DeviceArray, target| {
            let offset = self.ints(&[(slot * rows) as i32])?;
            one(kernel.call(vec![Arg::Keep(&offset), Arg::Keep(source), Arg::Donate(target)])?)
        };
        for (layer, single) in batch.layers.iter_mut().zip(state.layers) {
            match (layer, single) {
                (BatchLayer::Linear { states }, LayerState::Linear { conv, memory }) => {
                    let (convs, memories) = states.take().ok_or_else(lost)?;
                    let convs = into(&kernels.copy_conv, ROWS as usize, &conv, convs)?;
                    let memories = into(&kernels.copy_memory, memory_rows, &memory, memories)?;
                    *states = Some((convs, memories));
                }
                (BatchLayer::Full { cache }, LayerState::Full { cache: Some((k, v)) }) => {
                    let (keys, values) = cache.take().ok_or_else(lost)?;
                    let keys = into(&kernels.copy_cache, self.max_len, &k, keys)?;
                    let values = into(&kernels.copy_cache, self.max_len, &v, values)?;
                    *cache = Some((keys, values));
                }
                _ => return Err(Error::Request("state does not match the batch".into())),
            }
        }
        Ok(())
    }

    /// One decoding step of a batch: slot `r` reads `tokens[r]` at its cache
    /// position `positions[r]`, rotated at `rope[r]` (one of each per slot);
    /// returns the prediction after each slot.
    pub(crate) fn step_batch(
        &self,
        kernels: &BatchKernels,
        batch: &mut BatchState,
        tokens: &[u32],
        positions: &[usize],
        rope: &[usize],
    ) -> Result<Predicted> {
        let slots = kernels.slots;
        if tokens.len() != slots || positions.len() != slots || rope.len() != slots {
            return Err(Error::Request(format!("a step of {slots} slots needs one token each")));
        }
        let [cos, sin_lo, sin_hi] =
            self.rotation(ROWS as usize, |r| [rope.get(r).copied().unwrap_or(0); 3])?;
        let mut memory = Vec::new();
        for layer in &mut batch.layers {
            let (first, second) = match layer {
                BatchLayer::Linear { states } => states.take(),
                BatchLayer::Full { cache } => cache.take(),
            }
            .ok_or_else(lost)?;
            memory.extend([Arg::Donate(first), Arg::Donate(second)]);
        }
        let (predicted, written) = match &kernels.step {
            BatchStep::Pass(pass) => {
                let ids = self.ints(&token_ids(tokens, ROWS as usize))?;
                let mut padded: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
                padded.resize(ROWS as usize, 0);
                let positions = self.ints(&padded)?;
                let inputs = [&ids, &positions, &cos, &sin_lo, &sin_hi];
                let (results, written) = pass.run(&self.weights.list(), &inputs, memory)?;
                (Predicted::Hidden(hidden(results)?), written)
            }
            BatchStep::Mega(kernel) => {
                // `[token / 16]`, `[token % 16]` and the positions, slot by slot.
                let mut prefetch: Vec<i32> = tokens.iter().map(|&t| (t / 16) as i32).collect();
                prefetch.extend(tokens.iter().map(|&t| (t % 16) as i32));
                prefetch.extend(positions.iter().map(|&p| p as i32));
                let prefetch = self.ints(&prefetch)?;
                let mut args = vec![Arg::Keep(&prefetch)];
                args.extend(self.weights.text_list().into_iter().map(Arg::Keep));
                args.extend([Arg::Keep(&cos), Arg::Keep(&sin_lo), Arg::Keep(&sin_hi)]);
                args.extend(memory);
                let mut outputs = kernel.call(args)?.into_iter();
                let picked = outputs.next().ok_or_else(lost)?;
                let mut chosen = picks(&picked)?;
                chosen.truncate(slots);
                (Predicted::Greedy(chosen), outputs.collect())
            }
        };
        let mut written = written.into_iter();
        for layer in &mut batch.layers {
            let (Some(first), Some(second)) = (written.next(), written.next()) else {
                return Err(lost());
            };
            match layer {
                BatchLayer::Linear { states } => *states = Some((first, second)),
                BatchLayer::Full { cache } => *cache = Some((first, second)),
            }
        }
        Ok(predicted)
    }

    /// The token each slot chooses from `predicted`: `choices[r]` is how,
    /// and the draw number, or `None` for an unused slot (token 0).
    pub(crate) fn choose_rows(
        &self,
        predicted: &Predicted,
        choices: &[Option<(Sampling, u64)>],
    ) -> Result<Vec<u32>> {
        let hidden = match predicted {
            Predicted::Hidden(hidden) => hidden,
            Predicted::Greedy(chosen) => {
                if choices.iter().flatten().any(|(s, _)| !s.is_greedy()) {
                    return Err(Error::Request("this batch only decodes greedily".into()));
                }
                return Ok(chosen.clone());
            }
        };
        let rows = ROWS as usize;
        let greedy = picks(&hidden.picks)?;
        // The sampling kernel reads the whole vocabulary: split over cores,
        // the host samples every row.
        let on_device = !self.split.is_split();
        let sampled_rows = |s: &Sampling| !s.is_greedy() && s.is_unrestricted() && on_device;
        let sampled = if choices.iter().flatten().any(|(s, _)| sampled_rows(s)) {
            let mut keys = vec![0i32; rows];
            let mut inverses = vec![1.0f32; rows];
            for (r, choice) in choices.iter().enumerate() {
                if let Some((s, draw)) = choice
                    && sampled_rows(s)
                {
                    keys[r] = kernels::sample_key(s.seed, *draw) as i32;
                    inverses[r] = 1.0 / s.temperature;
                }
            }
            let inverses = HostArray::f32([ROWS], &inverses).map_err(array_error)?;
            let inverses = self.runtime.upload(&inverses)?;
            let keys = self.ints(&keys)?;
            Some(picks(&one(self.sample.run_device(&[&hidden.logits, &keys, &inverses])?)?)?)
        } else {
            None
        };
        let host = if choices.iter().flatten().any(|(s, _)| !s.is_greedy() && !sampled_rows(s)) {
            Some(self.host_logits(&hidden.logits)?)
        } else {
            None
        };
        let vocab = self.config.vocab_size;
        Ok(choices
            .iter()
            .enumerate()
            .map(|(r, choice)| match choice {
                None => 0,
                Some((s, _)) if s.is_greedy() => greedy[r],
                Some((s, _)) if sampled_rows(s) => sampled.as_ref().map_or(0, |v| v[r]),
                Some((s, draw)) => host
                    .as_ref()
                    .map_or(0, |(l, width)| s.draw(&l[r * width..r * width + vocab], *draw)),
            })
            .collect())
    }
}

/// `[token / 16, token % 16]` for each of `rows` tokens, as `embed_chunk`
/// reads them; rows past `tokens` read token 0.
fn token_ids(tokens: &[u32], rows: usize) -> Vec<i32> {
    (0..rows)
        .flat_map(|r| {
            let token = tokens.get(r).copied().unwrap_or(0);
            [(token / 16) as i32, (token % 16) as i32]
        })
        .collect()
}

/// The `[logits, picks]` results of a pass.
fn hidden(results: Vec<DeviceArray>) -> Result<Hidden> {
    let [logits, picks]: [DeviceArray; 2] = results.try_into().map_err(|_| lost())?;
    Ok(Hidden { logits, picks })
}

/// The token picked for each row (`s32[ROWS, 128]`, lane 0).
fn picks(array: &DeviceArray) -> Result<Vec<u32>> {
    let values = array.to_host()?.to_f32().map_err(array_error)?;
    Ok(values.chunks(LANES).map(|row| row[0] as u32).collect())
}

fn lost() -> Error {
    Error::Request("a pass lost its memory or returned too little".into())
}

/// The only output of a single-output kernel.
pub(crate) fn one(outputs: Vec<DeviceArray>) -> Result<DeviceArray> {
    outputs.into_iter().next().ok_or_else(|| Error::Request("a kernel returned no output".into()))
}

/// Fails when the checkpoint does not have the shapes the kernels are
/// written for.
fn check_supported(c: &Config, max_len: usize) -> Result<()> {
    let heads = c.heads();
    let ok = c.hidden_size.is_multiple_of(128)
        && c.head_dim == kernels::HEAD_DIM as usize
        && c.rotary_dim == 64
        && heads.attention_kv > 0
        && heads.attention % heads.attention_kv == 0
        && heads.delta_keys > 0
        && heads.delta_values % heads.delta_keys == 0
        && heads.delta_values <= LANES as i64
        && c.linear_key_head_dim == DELTA_HEAD_DIM as usize
        && c.linear_value_head_dim == DELTA_HEAD_DIM as usize
        && c.linear_conv_kernel_dim == CONV_TAPS as usize
        && c.vocab_size.is_multiple_of(128);
    if !ok {
        return Err(Error::Config(
            "the kernels need heads of 256 (attention) and 128 (DeltaNet) lanes, a rotary \
             width of 64, 4 convolution taps and widths of whole lane tiles"
                .into(),
        ));
    }
    if max_len == 0 || !max_len.is_multiple_of(CACHE_BLOCK as usize) {
        return Err(Error::Request(format!(
            "max_len {max_len} is not a positive multiple of {CACHE_BLOCK}"
        )));
    }
    Ok(())
}

/// Lowers the kernels of every pass, puts the passes together and compiles
/// them.
fn compile_passes(
    runtime: &Runtime,
    c: &Config,
    split: &Split,
    weights: Weights<TensorSpec>,
    max_len: usize,
    numerics: Numerics,
) -> Result<Passes> {
    let int4 = weights.int4_format();
    let calls = Calls::lower(runtime.export_options(), c, split, max_len, numerics, int4)?;
    let model = PassModel::new(c, *split, weights, max_len, numerics, 1);
    Ok(Passes {
        step: calls.step(&model)?.compile(runtime)?,
        chunk: calls.chunk(&model)?.compile(runtime)?,
        head: calls.head_of(&model)?.compile(runtime)?,
        mtp: calls.mtp(&model)?.map(|g| g.compile(runtime)).transpose()?,
    })
}

/// Reads tensors of the checkpoint in the form the kernels take, and
/// uploads them: whole to each core, or each core's part of them when the
/// model is split.
pub(crate) struct Loader<'a> {
    pub(crate) runtime: &'a Runtime,
    pub(crate) checkpoint: &'a Checkpoint,
    pub(crate) split: Split,
}

/// Which part of a projection each core of a split model holds.
#[derive(Clone, Copy)]
enum Part<'a> {
    /// All of it.
    Whole,
    /// The outputs in these ranges, side by side (the projection is split
    /// by outputs).
    Outputs(&'a (dyn Fn(usize) -> Vec<std::ops::Range<usize>> + Sync)),
    /// The inputs in this range (the projection is split by inputs).
    Inputs(&'a (dyn Fn(usize) -> std::ops::Range<usize> + Sync)),
}

/// Threads to unpack checkpoints with.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from).min(32)
}

impl Loader<'_> {
    pub(crate) fn upload(&self, array: HostArray) -> Result<DeviceArray> {
        Ok(self.runtime.upload(&array)?)
    }

    /// `part(core)` on each core of a split model; `part(0)` otherwise.
    fn upload_each(&self, part: impl Fn(usize) -> Result<HostArray>) -> Result<DeviceArray> {
        if !self.split.is_split() {
            return self.upload(part(0)?);
        }
        let shards = (0..self.split.cores as usize).map(part).collect::<Result<Vec<_>>>()?;
        Ok(self.runtime.upload_shards(&shards)?)
    }

    /// The `bf16` matrix `name` (`dims = [out, in]`), or each core's `part`
    /// of it when the model is split; output rows past `out` are zeros.
    fn dense_part(&self, name: &str, dims: &[i64], part: Part<'_>) -> Result<DeviceArray> {
        let array = to_bf16(self.checkpoint.read_shaped(name, dims)?)?;
        if !self.split.is_split() || matches!(part, Part::Whole) {
            return self.upload(array);
        }
        let (out, inputs) = (dims[0] as usize, dims[1] as usize);
        let bytes = array.bytes();
        let row = 2 * inputs;
        self.upload_each(|core| {
            let (shape, data) = match part {
                Part::Whole => return Ok(array.clone()),
                Part::Outputs(ranges) => {
                    let mut data = Vec::new();
                    for range in ranges(core) {
                        let real = range.start.min(out)..range.end.min(out);
                        data.extend_from_slice(&bytes[real.start * row..real.end * row]);
                        data.resize(data.len() + (range.len() - real.len()) * row, 0);
                    }
                    ([(data.len() / row) as i64, inputs as i64], data)
                }
                Part::Inputs(range) => {
                    let range = range(core);
                    let mut data = Vec::with_capacity(2 * out * range.len());
                    for o in 0..out {
                        data.extend_from_slice(
                            &bytes[o * row + 2 * range.start..o * row + 2 * range.end],
                        );
                    }
                    ([out as i64, range.len() as i64], data)
                }
            };
            let spec = TensorSpec::new(DType::BF16, shape.to_vec());
            HostArray::from_bytes(spec, data).map_err(array_error)
        })
    }

    /// A weight matrix as `bf16`, in the checkpoint's `[out, in]` layout.
    pub(crate) fn matrix(&self, name: &str, dims: &[i64]) -> Result<DeviceArray> {
        let array = self.checkpoint.read_shaped(name, dims)?;
        self.upload(to_bf16(array)?)
    }

    /// The projection `{prefix}.weight` (`dims = [out, in]`), or its int4
    /// form ([`Loader::int4`]) repacked for [`kernels::linear_int4`]; each
    /// core's `part` of it when the model is split (split by inputs, int4
    /// weights are packed for [`kernels::linear_int4_partial`]).
    fn projection(&self, prefix: &str, dims: &[i64], part: Part<'_>) -> Result<Matrix> {
        let whole = !self.split.is_split() || matches!(part, Part::Whole);
        let Some(int4) = self.int4(prefix, dims)? else {
            let name = format!("{prefix}.weight");
            return Ok(Matrix::Dense(self.dense_part(&name, dims, part)?));
        };
        let (out, inputs) = (dims[0] as usize, dims[1] as usize);
        let group = int4.group;
        let scales = |groups: usize, n: usize, values: &[f32]| -> Result<HostArray> {
            // `bf16` scales stay `bf16`; others (`f16`) widen to `f32`, exactly.
            let dims = [groups as i64, n as i64];
            match int4.scales_dtype {
                DType::BF16 => HostArray::bf16(dims, values),
                _ => HostArray::f32(dims, values),
            }
            .map_err(array_error)
        };
        let by_inputs = |q: &[i8], n: usize| {
            HostArray::s32([(inputs / 8) as i64, n as i64], &kernels::pack_int4(q, inputs, n))
                .map_err(array_error)
        };
        if whole {
            return Ok(Matrix::Int4 {
                packed: self.upload(by_inputs(&int4.weights, out)?)?,
                scales: self.upload(scales(inputs / group, out, &int4.scales)?)?,
            });
        }
        // Each core's part, on a thread of its own.
        let core_part = |core: usize| -> Result<(HostArray, HostArray)> {
            match part {
                Part::Whole => Err(Error::Request("a whole projection has no parts".into())),
                Part::Outputs(ranges) => {
                    let columns: Vec<usize> = ranges(core).into_iter().flatten().collect();
                    let n = columns.len();
                    let pick = |values: &[f32], rows: usize| -> Vec<f32> {
                        (0..rows)
                            .flat_map(|r| columns.iter().map(move |&o| values[r * out + o]))
                            .collect()
                    };
                    let weights = &int4.weights;
                    let q: Vec<i8> = (0..inputs)
                        .flat_map(|i| columns.iter().map(move |&o| weights[i * out + o]))
                        .collect();
                    Ok((
                        by_inputs(&q, n)?,
                        scales(inputs / group, n, &pick(&int4.scales, inputs / group))?,
                    ))
                }
                Part::Inputs(range) => {
                    let rows = range(core);
                    if rows.start % group != 0 || rows.len() % group != 0 {
                        return Err(Error::Checkpoint(format!(
                            "{prefix}: inputs {rows:?} are not whole groups of {group}"
                        )));
                    }
                    let q = &int4.weights[rows.start * out..rows.end * out];
                    let words = kernels::pack_int4_outputs(q, rows.len(), out);
                    let words = HostArray::s32([rows.len() as i64, (out / 8) as i64], &words);
                    let groups = rows.start / group..rows.end / group;
                    let values = &int4.scales[groups.start * out..groups.end * out];
                    Ok((words.map_err(array_error)?, scales(groups.len(), out, values)?))
                }
            }
        };
        let parts = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..self.split.cores as usize)
                .map(|core| scope.spawn(move || core_part(core)))
                .collect();
            threads
                .into_iter()
                .map(|t| {
                    t.join()
                        .unwrap_or_else(|_| Err(Error::Request("a loader thread panicked".into())))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let (packed, scale_parts): (Vec<HostArray>, Vec<HostArray>) = parts.into_iter().unzip();
        Ok(Matrix::Int4 {
            packed: self.runtime.upload_shards(&packed)?,
            scales: self.runtime.upload_shards(&scale_parts)?,
        })
    }

    /// The int4 weights of `{prefix}` (`dims = [out, in]`), if the checkpoint
    /// quantizes it, as `[in, out]` values in `-8..8` and `[in / group, out]`
    /// scales. Two symmetric formats are read:
    ///
    /// * GPTQ (AutoRound, `gptq`): `qweight` `s32[in / 8, out]` (input `8i +
    ///   j` in bits `4j..4j + 4` of row `i`), `scales` `f16[in / group, out]`,
    ///   `qzeros` packed along the outputs, every zero 8 stored as 7;
    /// * compressed-tensors (`pack-quantized`): `weight_packed` `s32[out, in /
    ///   8]` (input `8i + j` in bits `4j..4j + 4` of column `i`), the value
    ///   plus 8, and `weight_scale` `[out, in / group]`.
    fn int4(&self, prefix: &str, dims: &[i64]) -> Result<Option<Int4Weights>> {
        let (out, inputs) = (dims[0] as usize, dims[1] as usize);
        let words_per_row = inputs / 8;
        let gptq = format!("{prefix}.qweight");
        let packed = format!("{prefix}.weight_packed");
        let (weights, scales, scales_dtype) = if self.checkpoint.has(&gptq)? {
            let words = self.checkpoint.read_shaped(&gptq, &[words_per_row as i64, out as i64])?;
            let words = words.to_s32().map_err(array_error)?;
            let zeros = self.checkpoint.read(&format!("{prefix}.qzeros"))?;
            let zeros = zeros.to_s32().map_err(array_error)?;
            if zeros.iter().any(|&w| (0..8).any(|j| (w >> (4 * j)) & 0xF != 7)) {
                return Err(Error::Checkpoint(format!(
                    "{prefix}: only symmetric int4 (zero 8, stored as 7) is supported"
                )));
            }
            let mut q = vec![0i8; inputs * out];
            for (input, row) in q.chunks_mut(out).enumerate() {
                let shift = 4 * (input % 8);
                let words = &words[(input / 8) * out..(input / 8 + 1) * out];
                for (value, &word) in row.iter_mut().zip(words) {
                    *value = ((word >> shift) & 0xF) as i8 - 8;
                }
            }
            let scales = self.checkpoint.read(&format!("{prefix}.scales"))?;
            let dtype = scales.spec().dtype;
            let groups = scales.spec().dims.first().copied().unwrap_or(0) as usize;
            if groups == 0 || scales.spec().dims != [groups as i64, out as i64] {
                return Err(Error::Checkpoint(format!("{prefix}.scales: not [in / group, out]")));
            }
            (q, scales.to_f32().map_err(array_error)?, dtype)
        } else if self.checkpoint.has(&packed)? {
            let words =
                self.checkpoint.read_shaped(&packed, &[out as i64, words_per_row as i64])?;
            let words = words.to_s32().map_err(array_error)?;
            let mut q = vec![0i8; inputs * out];
            // Column `i` of the words fills rows `8i..8i + 8` of `q`, written
            // row by row (writing down the columns of `q` instead is what
            // made Qwen3.8-27B load in minutes), bands of columns on threads
            // of their own.
            let band = words_per_row.div_ceil(threads());
            std::thread::scope(|scope| {
                for (t, rows) in q.chunks_mut(band * 8 * out).enumerate() {
                    let words = &words;
                    scope.spawn(move || {
                        for (k, eight) in rows.chunks_mut(8 * out).enumerate() {
                            let i = t * band + k;
                            for o in 0..out {
                                let word = words[o * words_per_row + i];
                                for j in 0..8 {
                                    eight[j * out + o] = ((word >> (4 * j)) & 0xF) as i8 - 8;
                                }
                            }
                        }
                    });
                }
            });
            let scales = self.checkpoint.read(&format!("{prefix}.weight_scale"))?;
            let dtype = scales.spec().dtype;
            let groups = scales.spec().dims.get(1).copied().unwrap_or(0) as usize;
            if groups == 0 || scales.spec().dims != [out as i64, groups as i64] {
                return Err(Error::Checkpoint(format!(
                    "{prefix}.weight_scale: not [out, in / group]"
                )));
            }
            let by_output = scales.to_f32().map_err(array_error)?;
            let mut scales = vec![0.0f32; groups * out];
            for (o, row) in by_output.chunks(groups).enumerate() {
                for (g, &value) in row.iter().enumerate() {
                    scales[g * out + o] = value;
                }
            }
            (q, scales, dtype)
        } else {
            return Ok(None);
        };
        let groups = scales.len() / out;
        if groups == 0 || inputs % groups != 0 {
            return Err(Error::Checkpoint(format!("{prefix}: {groups} groups of {inputs} inputs")));
        }
        Ok(Some(Int4Weights { weights, scales, group: inputs / groups, scales_dtype }))
    }

    /// The `bf16[rows, in]` matrix of the outputs `heads(core)` of
    /// `{prefix}` (`dims = [out, in]`), zero rows added, whether the
    /// checkpoint stores it in `bf16` or int4 (dequantized here: the kernels
    /// take small matrices in `bf16`).
    fn padded_projection(
        &self,
        prefix: &str,
        dims: &[i64],
        rows: i64,
        heads: &dyn Fn(usize) -> std::ops::Range<usize>,
    ) -> Result<DeviceArray> {
        let (out, inputs) = (dims[0] as usize, dims[1] as usize);
        let values = match self.int4(prefix, dims)? {
            Some(int4) => {
                let mut values = vec![0.0f32; out * inputs];
                for i in 0..inputs {
                    for o in 0..out {
                        let scale = int4.scales[(i / int4.group) * out + o];
                        values[o * inputs + i] = f32::from(int4.weights[i * out + o]) * scale;
                    }
                }
                values
            }
            None => to_bf16(self.checkpoint.read_shaped(&format!("{prefix}.weight"), dims)?)?
                .to_f32()
                .map_err(array_error)?,
        };
        self.upload_each(|core| {
            let range = heads(core);
            let mut padded = vec![0.0f32; rows as usize * inputs];
            padded[..range.len() * inputs]
                .copy_from_slice(&values[range.start * inputs..range.end * inputs]);
            HostArray::bf16([rows, inputs as i64], &padded).map_err(array_error)
        })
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

    /// A vector of one value per DeltaNet value head, each core's in the
    /// first lanes of `f32[1, 128]`.
    fn per_value_head(&self, name: &str) -> Result<DeviceArray> {
        let values = self.floats(name, &[self.split.all.delta_values])?;
        self.upload_each(|core| {
            let mut mine = values[self.split.value_heads(core)].to_vec();
            mine.resize(LANES, 0.0);
            HostArray::f32([1, LANES as i64], &mine).map_err(array_error)
        })
    }

    fn linear_mixer(&self, c: &Config, p: &str) -> Result<Mixer> {
        let h = c.hidden_size as i64;
        let split = &self.split;
        let heads = split.all;
        let (value, width) = (heads.delta_value_width(), heads.conv_width());
        // The convolution weight `[channels, 1, taps]` as `f32[ROWS,
        // channels]` with tap `j` in row `j`, for each core's channels.
        let weights = self.floats(&format!("{p}.conv1d.weight"), &[width, 1, CONV_TAPS])?;
        let conv_weight = self.upload_each(|core| {
            let channels: Vec<usize> = split.qkv_outputs(core).into_iter().flatten().collect();
            let n = channels.len();
            let mut taps = vec![0.0f32; ROWS as usize * n];
            for (i, &channel) in channels.iter().enumerate() {
                for tap in 0..CONV_TAPS as usize {
                    taps[tap * n + i] = weights[channel * CONV_TAPS as usize + tap];
                }
            }
            HostArray::f32([ROWS, n as i64], &taps).map_err(array_error)
        })?;
        let per_value_head = [heads.delta_values, h];
        let values = |core| vec![split.value_outputs(core)];
        let lanes = LANES as i64;
        Ok(Mixer::Linear {
            qkv: self.projection(
                &format!("{p}.in_proj_qkv"),
                &[width, h],
                Part::Outputs(&|core| split.qkv_outputs(core)),
            )?,
            z: self.projection(&format!("{p}.in_proj_z"), &[value, h], Part::Outputs(&values))?,
            b: self.padded_projection(
                &format!("{p}.in_proj_b"),
                &per_value_head,
                lanes,
                &|core| split.value_heads(core),
            )?,
            a: self.padded_projection(
                &format!("{p}.in_proj_a"),
                &per_value_head,
                lanes,
                &|core| split.value_heads(core),
            )?,
            conv_weight,
            a_log: self.per_value_head(&format!("{p}.A_log"))?,
            dt_bias: self.per_value_head(&format!("{p}.dt_bias"))?,
            norm: self.per_head(&format!("{p}.norm.weight"), DELTA_HEAD_DIM)?,
            out: self.projection(
                &format!("{p}.out_proj"),
                &[h, value],
                Part::Inputs(&|core| split.value_outputs(core)),
            )?,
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
                gate: self.projection(&format!("{p}.mlp.gate_proj"), &[m, h], Part::Whole)?,
                up: self.projection(&format!("{p}.mlp.up_proj"), &[m, h], Part::Whole)?,
                down: self.projection(&format!("{p}.mlp.down_proj"), &[h, m], Part::Whole)?,
            },
        })
    }

    fn full_mixer(&self, c: &Config, p: &str) -> Result<Mixer> {
        let h = c.hidden_size as i64;
        let q_width = (c.num_attention_heads * c.head_dim) as i64;
        let kv_width = (c.num_key_value_heads * c.head_dim) as i64;
        let head = c.head_dim as i64;
        let split = &self.split;
        let kv = |core| vec![split.kv_outputs(core)];
        Ok(Mixer::Full {
            q: self.projection(
                &format!("{p}.q_proj"),
                &[2 * q_width, h],
                Part::Outputs(&|core| vec![split.query_outputs(core)]),
            )?,
            k: self.projection(&format!("{p}.k_proj"), &[kv_width, h], Part::Outputs(&kv))?,
            v: self.projection(&format!("{p}.v_proj"), &[kv_width, h], Part::Outputs(&kv))?,
            o: self.projection(
                &format!("{p}.o_proj"),
                &[h, q_width],
                Part::Inputs(&|core| split.attention_inputs(core)),
            )?,
            q_norm: self.norm(&format!("{p}.q_norm.weight"), head)?,
            k_norm: self.norm(&format!("{p}.k_norm.weight"), head)?,
        })
    }
}

/// The int4 weights of a projection, read by [`Loader::int4`].
struct Int4Weights {
    /// `[in, out]`, each in `-8..8`.
    weights: Vec<i8>,
    /// `[in / group, out]`.
    scales: Vec<f32>,
    group: usize,
    /// The checkpoint's type of the scales.
    scales_dtype: DType,
}

/// `array` as `bf16` (checkpoints are `bf16` already; this converts others).
fn to_bf16(array: HostArray) -> Result<HostArray> {
    if array.spec().dtype == DType::BF16 {
        return Ok(array);
    }
    let values = array.to_f32().map_err(array_error)?;
    HostArray::bf16(array.spec().dims.clone(), &values).map_err(array_error)
}
