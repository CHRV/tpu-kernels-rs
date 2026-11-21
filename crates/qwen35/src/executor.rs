//! The device side of continuous batching, as a contract: what a scheduler
//! ([`crate::Server`], or another one) asks of the model. [`ModelExecutor`]
//! is the model on a TPU; tests implement [`Executor`] on the host.

use tpu_runtime::DeviceArray;

use crate::batch::SLOTS;
use crate::error::{Error, Result};
use crate::kernels::MEGA_SLOTS;
use crate::model::{BatchEngine, BatchKernels, BatchState, CHUNK, Model, Predicted, State};
use crate::sampling::Sampling;

/// Runs the passes of continuous batching: prompts read into memory of
/// their own, then copied into a slot of the batch, whose every slot steps
/// together.
pub trait Executor {
    /// A prompt being read, in memory of its own, before it takes a slot.
    type Prefill;
    /// What a step predicts after each slot, before tokens are chosen.
    type Predicted;

    /// Slots of the batch: rows of each step.
    fn slots(&self) -> usize;
    /// Positions of a slot.
    fn max_len(&self) -> usize;
    /// Tokens of the vocabulary.
    fn vocab_size(&self) -> usize;
    /// The end-of-text token.
    fn eos_token(&self) -> u32;
    /// Whether steps only give greedy choices.
    fn is_greedy_only(&self) -> bool;

    /// Empty memory for a prompt.
    fn new_prefill(&mut self) -> Result<Self::Prefill>;
    /// Reads `tokens`, 1 to [`CHUNK`] of them, at positions `start..` of
    /// `prefill` (one chunk pass).
    fn read(&mut self, prefill: &mut Self::Prefill, tokens: &[u32], start: usize) -> Result<()>;
    /// The token chosen after the last token `prefill` read (draw 0 of
    /// `sampling`).
    fn first_token(&mut self, prefill: &Self::Prefill, sampling: &Sampling) -> Result<u32>;
    /// Copies `prefill` into slot `slot`, replacing all of its memory.
    fn admit(&mut self, slot: usize, prefill: Self::Prefill) -> Result<()>;
    /// One step of every slot: slot `r` reads `tokens[r]` at `positions[r]`.
    /// A slot nobody uses reads token 0 at position 0. On an error the
    /// batch's memory is gone: [`Self::reset`] it.
    fn step(&mut self, tokens: &[u32], positions: &[usize]) -> Result<Self::Predicted>;
    /// The token of each slot from `predicted`: `choices[r]` is how and the
    /// draw number, `None` for an unused slot (token 0).
    fn choose(
        &mut self,
        predicted: &Self::Predicted,
        choices: &[Option<(Sampling, u64)>],
    ) -> Result<Vec<u32>>;
    /// New, zeroed memory for every slot, after a failed pass.
    fn reset(&mut self) -> Result<()>;
}

/// A prompt being read by [`ModelExecutor`]: its own [`State`] and the last
/// layer's output for the last chunk read.
pub struct ModelPrefill {
    state: State,
    last: Option<(DeviceArray, usize)>,
}

/// What a step of [`ModelExecutor`] predicts: the logits and greedy choices of
/// the batched pass, or the megakernel's greedy choices.
pub struct ModelPredicted(Predicted);

/// The model's batched passes on a TPU: the batched step of
/// [`ModelExecutor::passes`] or the megakernel of [`ModelExecutor::mega`],
/// the chunked pass for prompts and the copies into slots.
pub struct ModelExecutor<'m> {
    model: &'m Model,
    kernels: BatchKernels,
    batch: BatchState,
}

impl<'m> ModelExecutor<'m> {
    /// `slots` slots (1 to [`SLOTS`]) stepped by the batched pass (a program
    /// of one kernel per operation); compiles it.
    pub fn passes(model: &'m Model, slots: usize) -> Result<Self> {
        if slots == 0 || slots > SLOTS {
            return Err(Error::Request(format!(
                "{slots} slots: the batched pass has 1 to {SLOTS}"
            )));
        }
        Self::with_engine(model, BatchEngine::Passes { slots })
    }

    /// `slots` slots (1 to [`MEGA_SLOTS`]) stepped by the megakernel, one
    /// kernel per step; greedy only.
    pub fn mega(model: &'m Model, slots: usize) -> Result<Self> {
        if slots == 0 || slots > MEGA_SLOTS as usize {
            return Err(Error::Request(format!(
                "{slots} slots: the megakernel has 1 to {MEGA_SLOTS}"
            )));
        }
        Self::with_engine(model, BatchEngine::Mega { slots })
    }

    fn with_engine(model: &'m Model, engine: BatchEngine) -> Result<Self> {
        let kernels = model.compile_batch(engine)?;
        let batch = model.new_batch_state(kernels.slots())?;
        Ok(Self { model, kernels, batch })
    }

    /// The model.
    pub fn model(&self) -> &'m Model {
        self.model
    }
}

impl Executor for ModelExecutor<'_> {
    type Prefill = ModelPrefill;
    type Predicted = ModelPredicted;

    fn slots(&self) -> usize {
        self.kernels.slots()
    }

    fn max_len(&self) -> usize {
        self.model.max_len()
    }

    fn vocab_size(&self) -> usize {
        self.model.config().vocab_size
    }

    fn eos_token(&self) -> u32 {
        self.model.config().eos_token_id
    }

    fn is_greedy_only(&self) -> bool {
        self.kernels.is_greedy_only()
    }

    fn new_prefill(&mut self) -> Result<ModelPrefill> {
        Ok(ModelPrefill { state: self.model.new_state()?, last: None })
    }

    fn read(&mut self, prefill: &mut ModelPrefill, tokens: &[u32], start: usize) -> Result<()> {
        if tokens.is_empty() || tokens.len() > CHUNK {
            return Err(Error::Request(format!("a chunk of {} tokens", tokens.len())));
        }
        let chunks = self.model.read_chunks(&mut prefill.state, tokens, start, None)?;
        prefill.last = chunks.into_iter().last();
        Ok(())
    }

    fn first_token(&mut self, prefill: &ModelPrefill, sampling: &Sampling) -> Result<u32> {
        let (last, count) =
            prefill.last.as_ref().ok_or_else(|| Error::Request("nothing to read".into()))?;
        let hidden = self.model.head_of(last, count - 1)?;
        self.model.choose_from(&hidden, sampling, 0)
    }

    fn admit(&mut self, slot: usize, prefill: ModelPrefill) -> Result<()> {
        self.model.admit(&self.kernels, &mut self.batch, slot, prefill.state)
    }

    fn step(&mut self, tokens: &[u32], positions: &[usize]) -> Result<ModelPredicted> {
        // Text only: the rotary positions are the cache positions.
        let predicted =
            self.model.step_batch(&self.kernels, &mut self.batch, tokens, positions, positions)?;
        Ok(ModelPredicted(predicted))
    }

    fn choose(
        &mut self,
        predicted: &ModelPredicted,
        choices: &[Option<(Sampling, u64)>],
    ) -> Result<Vec<u32>> {
        self.model.choose_rows(&self.kernels, &predicted.0, choices)
    }

    fn reset(&mut self) -> Result<()> {
        self.batch = self.model.new_batch_state(self.kernels.slots())?;
        Ok(())
    }
}
