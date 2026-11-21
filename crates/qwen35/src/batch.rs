//! Continuous batching: requests decoded together, one row of the
//! activations each, new requests taking the slots of finished ones between
//! two steps. A step is either the batched pass of [`SLOTS`] rows (a program
//! of one kernel per operation) or, with [`Server::mega`], one kernel for
//! the whole step ([`crate::kernels::decode_step`], [`MEGA_SLOTS`] rows,
//! greedy). The passes run through an [`Executor`]: [`ModelExecutor`] on a
//! TPU.

use std::collections::VecDeque;
use std::marker::PhantomData;
use std::time::{Duration, Instant};

use crate::error::{Error, Result};
use crate::executor::{Executor, ModelExecutor};
use crate::kernels::{MEGA_SLOTS, ROWS};
use crate::model::{CHUNK, Model};
use crate::sampling::Sampling;

/// Requests decoded at once by [`Server::new`]: one per row of the
/// one-token kernels.
pub const SLOTS: usize = 2 * ROWS as usize;

/// Activation rows are padded independently of the per-sequence state tiles.
/// In particular, 32 activation rows still use 16 convolution rows per slot.
pub(crate) fn rows_for_slots(slots: usize) -> usize {
    slots.max(ROWS as usize).next_multiple_of(ROWS as usize)
}

/// A generation to run.
#[derive(Clone, Debug)]
pub struct Request {
    /// Identifies the request in its [`Completion`].
    pub id: u64,
    /// Token ids.
    pub prompt: Vec<u32>,
    /// Most tokens to produce.
    pub max_new: usize,
    /// How each token is chosen.
    pub sampling: Sampling,
    /// Tokens that end the request when produced (kept in its tokens), on
    /// top of the end-of-text token: `<|im_end|>` for a chat turn.
    pub stop: Vec<u32>,
}

impl Request {
    /// Checks that the request asks for something, that its prompt and new
    /// tokens fit `max_len` positions and that its tokens are in a
    /// vocabulary of `vocab` tokens.
    pub fn validate(&self, vocab: usize, max_len: usize) -> Result<()> {
        if self.prompt.is_empty() || self.max_new == 0 {
            return Err(Error::Request(format!("request {} asks for nothing", self.id)));
        }
        let needed = self.prompt.len().checked_add(self.max_new).ok_or_else(|| {
            Error::Request(format!("request {} context length overflows", self.id))
        })?;
        if needed > max_len {
            return Err(Error::Request(format!(
                "request {} needs {needed} positions, beyond the context of {max_len}",
                self.id
            )));
        }
        if self.prompt.iter().any(|&token| token as usize >= vocab) {
            return Err(Error::Request(format!(
                "request {} has a token outside the vocabulary",
                self.id
            )));
        }
        Ok(())
    }
}

/// A finished request.
#[derive(Clone, Debug)]
pub struct Completion {
    /// The request's id.
    pub id: u64,
    /// The new tokens, the end-of-text token included if it came.
    pub tokens: Vec<u32>,
    /// From submission to the first new token: waiting for a slot, then
    /// reading the prompt.
    pub first_token: Duration,
    /// From submission to the last token.
    pub total: Duration,
}

/// A request in a slot.
struct Active {
    id: u64,
    /// Tokens in the slot's cache: the next one goes at this position.
    position: usize,
    tokens: Vec<u32>,
    max_new: usize,
    sampling: Sampling,
    stop: Vec<u32>,
    submitted: Instant,
    first_token: Duration,
}

/// Serves requests with continuous batching: each [`Server::step`] gives
/// free slots to waiting requests (reading their prompts in chunks, one
/// request at a time), then decodes one token for every request in a slot,
/// all in one pass over the layers.
pub struct Server<'m, E: Executor = ModelExecutor<'m>> {
    executor: E,
    slots: Vec<Option<Active>>,
    waiting: VecDeque<(Request, Instant)>,
    completed: Vec<Completion>,
    _model: PhantomData<&'m Model>,
}

impl<'m> Server<'m> {
    /// An idle server of [`SLOTS`] slots for `model`; compiles the batched
    /// pass.
    pub fn new(model: &'m Model) -> Result<Self> {
        Self::with_slots(model, SLOTS)
    }

    /// [`Server::new`] with `slots` slots, at most [`SLOTS`]: fewer slots
    /// make each step cheaper (the recurrence and attention go slot by slot).
    pub fn with_slots(model: &'m Model, slots: usize) -> Result<Self> {
        Ok(Self::with_executor(ModelExecutor::passes(model, slots)?))
    }

    /// An idle server of [`MEGA_SLOTS`] slots whose steps are one kernel
    /// each; greedy requests only.
    pub fn mega(model: &'m Model) -> Result<Self> {
        Self::mega_with_slots(model, MEGA_SLOTS as usize)
    }

    /// A greedy megakernel server with 1 to 32 concurrent requests.
    pub fn mega_with_slots(model: &'m Model, slots: usize) -> Result<Self> {
        Ok(Self::with_executor(ModelExecutor::mega(model, slots)?))
    }
}

impl<E: Executor> Server<'_, E> {
    /// An idle server over `executor`'s slots.
    pub fn with_executor(executor: E) -> Self {
        let slots = executor.slots();
        Self {
            executor,
            slots: (0..slots).map(|_| None).collect(),
            waiting: VecDeque::new(),
            completed: Vec::new(),
            _model: PhantomData,
        }
    }

    /// The executor.
    pub fn executor(&self) -> &E {
        &self.executor
    }

    /// Requests decoded at once.
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Queues `request`.
    pub fn submit(&mut self, request: Request) -> Result<()> {
        request.validate(self.executor.vocab_size(), self.executor.max_len())?;
        if self.executor.is_greedy_only() && !request.sampling.is_greedy() {
            return Err(Error::Request(format!(
                "request {} samples, but this server decodes greedily",
                request.id
            )));
        }
        self.waiting.push_back((request, Instant::now()));
        Ok(())
    }

    /// Requests in a slot.
    pub fn active(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Requests waiting for a slot.
    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Whether every request is done.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.active() == 0
    }

    /// Admits waiting requests into free slots, then decodes one token for
    /// every request in a slot. Returns the requests that finished.
    pub fn step(&mut self) -> Result<Vec<Completion>> {
        let mut done = Vec::new();
        self.admit(&mut done)?;
        if !done.is_empty() || self.active() == 0 {
            return Ok(done);
        }
        let eos = self.executor.eos_token();
        let mut tokens = vec![0; self.slots.len()];
        let mut positions = vec![0; self.slots.len()];
        for (r, slot) in self.slots.iter().enumerate() {
            if let Some(active) = slot {
                tokens[r] = active.tokens.last().copied().unwrap_or(0);
                positions[r] = active.position;
            }
        }
        let predicted = match self.executor.step(&tokens, &positions) {
            Ok(predicted) => predicted,
            Err(error) => return Err(self.reset_batch(error, None)),
        };
        let choices: Vec<Option<(Sampling, u64)>> = self
            .slots
            .iter()
            .map(|slot| slot.as_ref().map(|a| (a.sampling, a.tokens.len() as u64)))
            .collect();
        let chosen = self.executor.choose(&predicted, &choices);
        done.extend(end_step(&mut self.slots, chosen, eos, self.executor.max_len())?);
        Ok(done)
    }

    /// Runs steps until every request is done; returns the completions in
    /// the order they finished.
    pub fn run(&mut self) -> Result<Vec<Completion>> {
        let mut all = self.take_completed();
        while !self.is_idle() {
            match self.step() {
                Ok(done) => all.extend(done),
                Err(error) => {
                    self.completed = all;
                    return Err(error);
                }
            }
        }
        Ok(all)
    }

    /// Retrieves completions retained when [`Self::run`] returned an error.
    pub fn take_completed(&mut self) -> Vec<Completion> {
        std::mem::take(&mut self.completed)
    }

    /// Starts over after a failed pass over the batch. The pass donated the
    /// slots' memory, so it is gone: the requests in slots (and `also`, the one
    /// being admitted) end with the returned error, the waiting ones stay, and
    /// the next step runs on a new, zeroed batch (or, if that cannot be made,
    /// tries again).
    fn reset_batch(&mut self, error: Error, also: Option<u64>) -> Error {
        let mut dropped: Vec<u64> = also.into_iter().collect();
        dropped.extend(empty_slots(&mut self.slots));
        match self.executor.reset() {
            Ok(()) => Error::Request(format!(
                "{error}; requests {dropped:?} are dropped and the batch was rebuilt"
            )),
            Err(rebuild) => Error::Request(format!(
                "{error}; the batch could not be rebuilt ({rebuild}), requests {dropped:?} are lost"
            )),
        }
    }

    /// Reads the prompts of waiting requests into free slots.
    fn admit(&mut self, done: &mut Vec<Completion>) -> Result<()> {
        let eos = self.executor.eos_token();
        while let Some(free) = self.slots.iter().position(Option::is_none) {
            if !done.is_empty() {
                break;
            }
            let Some((request, submitted)) = self.waiting.front().cloned() else { break };
            let mut prefill = self.executor.new_prefill()?;
            for (n, chunk) in request.prompt.chunks(CHUNK).enumerate() {
                self.executor.read(&mut prefill, chunk, n * CHUNK)?;
            }
            let first = self.executor.first_token(&prefill, &request.sampling)?;
            let active = Active {
                id: request.id,
                position: request.prompt.len(),
                tokens: vec![first],
                max_new: request.max_new,
                sampling: request.sampling,
                stop: request.stop,
                submitted,
                first_token: submitted.elapsed(),
            };
            if first == eos || active.stop.contains(&first) || active.max_new == 1 {
                self.waiting.pop_front();
                done.push(finish(active));
                continue;
            }
            if let Err(error) = self.executor.admit(free, prefill) {
                self.waiting.pop_front();
                return Err(self.reset_batch(error, Some(request.id)));
            }
            self.waiting.pop_front();
            self.slots[free] = Some(active);
        }
        Ok(())
    }
}

/// Gives each request in `slots` its token of a step, `chosen[slot]`, and
/// returns the requests that finished, their slots emptied.
///
/// If choosing failed, the batch's memory has already read each request's
/// last token: kept in its slot, a request would read it a second time at
/// the next step. Every request in a slot then ends with the error, and the
/// slots are free; admitting a request replaces all of its slot's memory.
fn end_step(
    slots: &mut [Option<Active>],
    chosen: Result<Vec<u32>>,
    eos: u32,
    max_len: usize,
) -> Result<Vec<Completion>> {
    let chosen = match chosen {
        Ok(chosen) => chosen,
        Err(error) => {
            let dropped = empty_slots(slots);
            return Err(Error::Request(format!(
                "{error}; requests {dropped:?} are dropped after their step"
            )));
        }
    };
    let mut done = Vec::new();
    for (slot, token) in slots.iter_mut().zip(chosen) {
        let Some(active) = slot else { continue };
        active.tokens.push(token);
        active.position += 1;
        let full = active.tokens.len() >= active.max_new || active.position >= max_len;
        if (token == eos || active.stop.contains(&token) || full)
            && let Some(active) = slot.take()
        {
            done.push(finish(active));
        }
    }
    Ok(done)
}

/// Empties every slot; returns the ids of the requests that were in them.
fn empty_slots(slots: &mut [Option<Active>]) -> Vec<u64> {
    slots.iter_mut().filter_map(Option::take).map(|active| active.id).collect()
}

fn finish(active: Active) -> Completion {
    Completion {
        id: active.id,
        tokens: active.tokens,
        first_token: active.first_token,
        total: active.submitted.elapsed(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host model: a sequence's memory is a hash of the tokens it read, in
    /// order, and the next token is a function of it (end of text included).
    #[derive(Clone, Debug, PartialEq)]
    struct Memory {
        hash: u64,
        len: usize,
    }

    impl Memory {
        fn empty() -> Self {
            Memory { hash: 7, len: 0 }
        }

        fn absorb(&mut self, token: u32, position: usize) {
            if position != self.len {
                // Read at the wrong place: the memory is garbage from now on.
                self.hash = 0xdead;
            }
            self.hash = self.hash.wrapping_mul(1_000_003).wrapping_add(u64::from(token) + 1);
            self.len = position + 1;
        }

        fn next(&self) -> u32 {
            (self.hash >> 7) as u32 % VOCAB
        }
    }

    const VOCAB: u32 = 61;
    const EOS: u32 = 3;
    const MAX_LEN: usize = 512;

    struct HostExecutor {
        slots: Vec<Memory>,
    }

    impl Executor for HostExecutor {
        type Prefill = Memory;
        type Predicted = Vec<u32>;

        fn slots(&self) -> usize {
            self.slots.len()
        }
        fn max_len(&self) -> usize {
            MAX_LEN
        }
        fn vocab_size(&self) -> usize {
            VOCAB as usize
        }
        fn eos_token(&self) -> u32 {
            EOS
        }
        fn is_greedy_only(&self) -> bool {
            false
        }
        fn new_prefill(&mut self) -> Result<Memory> {
            Ok(Memory::empty())
        }
        fn read(&mut self, prefill: &mut Memory, tokens: &[u32], start: usize) -> Result<()> {
            assert!(!tokens.is_empty() && tokens.len() <= CHUNK && start.is_multiple_of(CHUNK));
            for (i, &t) in tokens.iter().enumerate() {
                prefill.absorb(t, start + i);
            }
            Ok(())
        }
        fn first_token(&mut self, prefill: &Memory, _: &Sampling) -> Result<u32> {
            Ok(prefill.next())
        }
        fn admit(&mut self, slot: usize, prefill: Memory) -> Result<()> {
            self.slots[slot] = prefill;
            Ok(())
        }
        fn step(&mut self, tokens: &[u32], positions: &[usize]) -> Result<Vec<u32>> {
            for (r, memory) in self.slots.iter_mut().enumerate() {
                memory.absorb(tokens[r], positions[r]);
            }
            Ok(self.slots.iter().map(Memory::next).collect())
        }
        fn choose(
            &mut self,
            predicted: &Vec<u32>,
            choices: &[Option<(Sampling, u64)>],
        ) -> Result<Vec<u32>> {
            Ok(choices
                .iter()
                .zip(predicted)
                .map(|(c, &t)| if c.is_some() { t } else { 0 })
                .collect())
        }
        fn reset(&mut self) -> Result<()> {
            self.slots.fill(Memory::empty());
            Ok(())
        }
    }

    /// The tokens `request` gets alone (its prompt and new tokens fit
    /// `MAX_LEN`, as `submit` checks).
    fn alone(request: &Request) -> Vec<u32> {
        let mut memory = Memory::empty();
        for (i, &t) in request.prompt.iter().enumerate() {
            memory.absorb(t, i);
        }
        let mut tokens = vec![memory.next()];
        loop {
            let &last = tokens.last().unwrap();
            if last == EOS || request.stop.contains(&last) || tokens.len() >= request.max_new {
                return tokens;
            }
            memory.absorb(last, request.prompt.len() + tokens.len() - 1);
            tokens.push(memory.next());
        }
    }

    #[test]
    fn a_server_over_any_executor_gives_each_request_its_tokens_alone() {
        let mut seed = 5u64;
        let mut below = |n: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % n
        };
        let requests: Vec<Request> = (0..40)
            .map(|id| {
                let len = 1 + below(300) as usize;
                Request {
                    id,
                    prompt: (0..len).map(|_| 4 + below(57) as u32).collect(),
                    max_new: 1 + below(100) as usize,
                    sampling: Sampling::greedy(),
                    stop: if id % 3 == 0 { vec![10, 11] } else { vec![] },
                }
            })
            .collect();
        let mut server = Server::with_executor(HostExecutor { slots: vec![Memory::empty(); 4] });
        for request in &requests {
            server.submit(request.clone()).unwrap();
        }
        let completions = server.run().unwrap();
        assert_eq!(completions.len(), requests.len());
        for completion in completions {
            let request = &requests[completion.id as usize];
            assert_eq!(completion.tokens, alone(request), "request {}", request.id);
        }
    }

    #[test]
    fn rejects_invalid_token_and_context_overflow_before_admission() {
        let mut request = Request {
            id: 1,
            prompt: vec![1],
            max_new: 1,
            sampling: Sampling::greedy(),
            stop: vec![],
        };
        assert!(request.validate(2, 2).is_ok());
        request.prompt[0] = 2;
        assert!(request.validate(2, 2).is_err());
        request.prompt[0] = 1;
        request.max_new = usize::MAX;
        assert!(request.validate(2, 2).is_err());
    }

    #[test]
    fn activation_rows_cover_slots_without_widening_single_sequence_tiles() {
        for slots in [1, 4, 15, 16] {
            assert_eq!(rows_for_slots(slots), 16);
        }
        for slots in [17, 24, 31, 32] {
            assert_eq!(rows_for_slots(slots), 32);
        }
        assert_eq!(ROWS, 16);
        assert_eq!(SLOTS, 32);
    }

    fn active(id: u64, position: usize, max_new: usize) -> Active {
        Active {
            id,
            position,
            tokens: vec![7],
            max_new,
            sampling: Sampling::greedy(),
            stop: vec![],
            submitted: Instant::now(),
            first_token: Duration::ZERO,
        }
    }

    #[test]
    fn a_step_gives_each_request_its_token_and_ends_the_finished_ones() {
        let mut slots = vec![Some(active(1, 5, 10)), None, Some(active(2, 9, 2))];
        let done = end_step(&mut slots, Ok(vec![4, 0, 5]), 99, 100).unwrap();
        assert_eq!(done.len(), 1);
        assert_eq!((done[0].id, &done[0].tokens[..]), (2, &[7, 5][..]));
        let first = slots[0].as_ref().unwrap();
        assert_eq!((first.position, &first.tokens[..]), (6, &[7, 4][..]));
        assert!(slots[1].is_none() && slots[2].is_none());
    }

    #[test]
    fn a_failed_choice_ends_the_requests_whose_memory_moved_on() {
        // The batched pass has read each slot's last token: a request kept
        // in its slot would read it a second time at the next step.
        let mut slots = vec![Some(active(1, 5, 10)), None, Some(active(2, 9, 10))];
        let error = end_step(&mut slots, Err(Error::Request("no picks".into())), 99, 100);
        let error = error.err().unwrap().to_string();
        assert!(slots.iter().all(Option::is_none), "requests left one token behind: {error}");
        assert!(error.contains("no picks") && error.contains("[1, 2]"), "{error}");
    }
}
