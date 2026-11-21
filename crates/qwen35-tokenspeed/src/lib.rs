//! Continuous batching of Qwen3.5 scheduled by TokenSpeed's scheduler
//! (`tokenspeed-sys`) instead of [`qwen35::Server`]'s own policy, over the
//! same passes ([`qwen35::Executor`]).
//!
//! The scheduler decides each round which requests take a slot, which
//! prompt tokens are read and when the slots decode; [`TsServer`] runs the
//! round on the executor and reports back. The first version: decode and
//! chunked prompt reading only, one round's chunks or its decode step, never
//! both (no mixed rounds), one chunk pass of tokens per round, no overlap,
//! one KV region of `max_len` positions per slot; prefix caching, host tiers,
//! retraction, speculation and grammars are off.
//!
//! The scheduler grants prompt tokens by budget, at any offset; a chunk pass
//! costs the same whatever its count, and its rounding depends on where the
//! chunks start. So the granted tokens are buffered and read in aligned
//! chunks of [`CHUNK`], the rest when the prompt ends: a prompt is read
//! exactly as [`qwen35::Server`] and [`qwen35::Model::generate`] read it.
//!
//! This crate must not depend on the TPU stack beyond `qwen35`.

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::time::{Duration, Instant};

use qwen35::{CHUNK, Completion, Executor, Model, ModelExecutor, Request, SLOTS};
use tokenspeed_sys::{Config, Event, Scheduler, Work};

/// A failure of [`TsServer`].
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The model or its passes failed.
    #[error(transparent)]
    Model(#[from] qwen35::Error),
    /// The scheduler failed or planned what the executor cannot run.
    #[error(transparent)]
    Scheduler(#[from] tokenspeed_sys::Error),
    /// A request that cannot be served.
    #[error("{0}")]
    Request(String),
    /// A round failed: these requests ended with the error; the others go on.
    #[error("{message}; requests {dropped:?} are dropped")]
    Dropped {
        /// What failed.
        message: String,
        /// The requests that ended.
        dropped: Vec<u64>,
    },
}

/// A result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Tokens one round may schedule: one chunk pass.
pub const ROUND_TOKENS: usize = CHUNK;

/// Rounds in a row with nothing to run before [`TsServer::step`] gives up.
const STALLED_ROUNDS: usize = 10_000;

/// What a round ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Round {
    /// Chunk passes over prompts.
    pub chunk_passes: usize,
    /// Whether the batched step ran.
    pub stepped: bool,
    /// Requests that decoded a token.
    pub decoded: usize,
}

/// Where a request is.
enum Phase<P> {
    /// Submitted; no prompt token granted yet.
    Waiting,
    /// Its prompt is being read into memory of its own.
    Reading {
        prefill: P,
        /// Tokens read by chunk passes: a multiple of [`CHUNK`].
        read: usize,
        /// Tokens the scheduler granted, `read..granted` waiting for a whole chunk.
        granted: usize,
    },
    /// In its slot, decoding.
    Decoding {
        /// The cache position of the next token.
        position: usize,
        /// The new tokens.
        tokens: Vec<u32>,
        first_token: Duration,
    },
}

struct Tracked<P> {
    request: Request,
    submitted: Instant,
    /// The slot the scheduler gave it, with its first chunk.
    slot: Option<usize>,
    phase: Phase<P>,
}

/// Serves requests with continuous batching, rounds planned by TokenSpeed's
/// scheduler: each [`TsServer::step`] runs one round, either chunk passes
/// over prompts (each copied into its slot once read) or one step of every
/// slot.
pub struct TsServer<'m, E: Executor = ModelExecutor<'m>> {
    executor: E,
    scheduler: Scheduler,
    requests: HashMap<u64, Tracked<E::Prefill>>,
    /// The request decoding in each slot.
    slots: Vec<Option<u64>>,
    completed: Vec<Completion>,
    last_round: Round,
    stalled: usize,
    _model: PhantomData<&'m Model>,
}

impl<'m> TsServer<'m> {
    /// An idle server of [`SLOTS`] slots for `model`; compiles the batched
    /// pass.
    pub fn new(model: &'m Model) -> Result<Self> {
        Self::with_slots(model, SLOTS)
    }

    /// [`TsServer::new`] with `slots` slots (1 to [`SLOTS`]).
    pub fn with_slots(model: &'m Model, slots: usize) -> Result<Self> {
        Self::with_executor(ModelExecutor::passes(model, slots)?)
    }

    /// A greedy server of `slots` slots whose steps are the megakernel.
    pub fn mega_with_slots(model: &'m Model, slots: usize) -> Result<Self> {
        Self::with_executor(ModelExecutor::mega(model, slots)?)
    }
}

impl<E: Executor> TsServer<'_, E> {
    /// An idle server over `executor`'s slots.
    pub fn with_executor(executor: E) -> Result<Self> {
        let slots = executor.slots();
        let scheduler = Scheduler::new(Config {
            slots,
            max_len: executor.max_len(),
            max_scheduled_tokens: ROUND_TOKENS,
        })?;
        Ok(Self {
            executor,
            scheduler,
            requests: HashMap::new(),
            slots: vec![None; slots],
            completed: Vec::new(),
            last_round: Round::default(),
            stalled: 0,
            _model: PhantomData,
        })
    }

    /// The executor.
    pub fn executor(&self) -> &E {
        &self.executor
    }

    /// Requests decoded at once.
    pub fn slots(&self) -> usize {
        self.slots.len()
    }

    /// Requests holding a slot: reading their prompt or decoding.
    pub fn active(&self) -> usize {
        self.requests.values().filter(|t| !matches!(t.phase, Phase::Waiting)).count()
    }

    /// Requests waiting for a slot.
    pub fn waiting(&self) -> usize {
        self.requests.values().filter(|t| matches!(t.phase, Phase::Waiting)).count()
    }

    /// Whether every request is done.
    pub fn is_idle(&self) -> bool {
        self.requests.is_empty()
    }

    /// What the last [`TsServer::step`] ran.
    pub fn last_round(&self) -> Round {
        self.last_round
    }

    /// Queues `request`: its prompt and new tokens must fit `max_len`.
    pub fn submit(&mut self, request: Request) -> Result<()> {
        request.validate(self.executor.vocab_size(), self.executor.max_len())?;
        if self.executor.is_greedy_only() && !request.sampling.is_greedy() {
            return Err(Error::Request(format!(
                "request {} samples, but this server decodes greedily",
                request.id
            )));
        }
        if self.requests.contains_key(&request.id) {
            return Err(Error::Request(format!("request {} is already queued", request.id)));
        }
        self.scheduler.submit(&request.id.to_string(), &request.prompt, request.max_new)?;
        let tracked =
            Tracked { request, submitted: Instant::now(), slot: None, phase: Phase::Waiting };
        self.requests.insert(tracked.request.id, tracked);
        Ok(())
    }

    /// Runs rounds until every request is done; returns the completions in
    /// the order they finished.
    pub fn run(&mut self) -> Result<Vec<Completion>> {
        let mut all = self.take_completed();
        while !self.is_idle() {
            match self.step() {
                Ok(done) => all.extend(done),
                Err(error) => {
                    all.extend(self.take_completed());
                    self.completed = all;
                    return Err(error);
                }
            }
        }
        Ok(all)
    }

    /// Retrieves the completions kept when [`Self::run`] or
    /// [`Self::step`] returned an error.
    pub fn take_completed(&mut self) -> Vec<Completion> {
        std::mem::take(&mut self.completed)
    }

    /// Runs one round of the scheduler's plan; returns the requests that
    /// finished. On [`Error::Dropped`] the requests it names ended, the
    /// others go on, and the round's completions are kept for
    /// [`Self::take_completed`].
    pub fn step(&mut self) -> Result<Vec<Completion>> {
        let plan = self.scheduler.plan()?;
        let mut round = Round::default();
        let mut events = Vec::new();
        let mut done = Vec::new();
        let mut failures: Vec<(Option<u64>, String)> = Vec::new();
        let mut admits = Vec::new();
        let mut decode_rows = HashSet::new();
        if plan.rows.is_empty() {
            self.stalled += 1;
            if self.stalled >= STALLED_ROUNDS && !self.is_idle() {
                return Err(Error::Request(format!(
                    "the scheduler planned nothing for {STALLED_ROUNDS} rounds"
                )));
            }
        } else {
            self.stalled = 0;
        }
        for abort in &plan.aborts {
            if let Some(id) = self.known(&abort.id) {
                self.requests.remove(&id);
                failures.push((Some(id), abort.detail.clone()));
            }
        }
        for row in &plan.rows {
            let id = self.known(&row.id).ok_or_else(|| {
                Error::Request(format!("the scheduler planned unknown request {}", row.id))
            })?;
            match row.work {
                Work::Chunk { start, count, completes, .. } => {
                    let outcome = self.chunk(id, row.slot, (start, count), completes, &mut round);
                    match outcome {
                        Ok(None) => events.push(Event::Result { id: row.id.clone(), token: None }),
                        Ok(Some((first, prefill))) => {
                            events.push(Event::Result { id: row.id.clone(), token: Some(first) });
                            match self.first(id, first) {
                                Some(completion) => {
                                    events.push(Event::Finish { id: row.id.clone() });
                                    done.push(completion);
                                }
                                None => admits.push((id, row.slot, prefill)),
                            }
                        }
                        Err(error) => {
                            events.push(Event::Result { id: row.id.clone(), token: None });
                            events.push(Event::Abort { id: row.id.clone() });
                            self.requests.remove(&id);
                            failures.push((Some(id), error.to_string()));
                        }
                    }
                }
                Work::Decode => {
                    if self.slots.get(row.slot).copied().flatten() != Some(id) {
                        return Err(Error::Request(format!(
                            "the scheduler decodes request {id} in slot {}, which holds {:?}",
                            row.slot,
                            self.slots.get(row.slot)
                        )));
                    }
                    decode_rows.insert(id);
                }
            }
        }
        if !decode_rows.is_empty() {
            self.decode(&decode_rows, &mut round, &mut events, &mut done, &mut failures);
        }
        for (id, slot, prefill) in admits {
            if self.slots[slot].is_some() {
                failures.push((Some(id), format!("slot {slot} is taken")));
                self.requests.remove(&id);
                events.push(Event::Abort { id: id.to_string() });
                continue;
            }
            if let Err(error) = self.executor.admit(slot, prefill) {
                // The copy donated the batch's memory: every slot's is gone.
                events.push(Event::Abort { id: id.to_string() });
                self.requests.remove(&id);
                failures.push((Some(id), error.to_string()));
                self.reset(&error.to_string(), &mut events, &mut failures);
                continue;
            }
            self.slots[slot] = Some(id);
        }
        self.last_round = round;
        self.scheduler.advance(&events)?;
        if failures.is_empty() {
            return Ok(done);
        }
        self.completed.extend(done);
        let dropped = failures.iter().filter_map(|(id, _)| *id).collect();
        let message = failures.into_iter().map(|(_, m)| m).collect::<Vec<_>>().join("; ");
        Err(Error::Dropped { message, dropped })
    }

    /// The request named `name` by the scheduler, if this server holds it.
    fn known(&self, name: &str) -> Option<u64> {
        name.parse().ok().filter(|id| self.requests.contains_key(id))
    }

    /// Takes `count` more granted prompt tokens at `start` for request `id`
    /// in `slot`, and reads every whole chunk of them; when `completes`, reads
    /// the rest and returns the first token with the prompt's memory.
    fn chunk(
        &mut self,
        id: u64,
        slot: usize,
        (start, count): (usize, usize),
        completes: bool,
        round: &mut Round,
    ) -> Result<Option<(u32, E::Prefill)>> {
        let tracked = self.requests.get_mut(&id).ok_or_else(|| lost(id))?;
        if *tracked.slot.get_or_insert(slot) != slot {
            return Err(Error::Request(format!("request {id} moved to slot {slot}")));
        }
        let (mut prefill, mut read, granted) =
            match std::mem::replace(&mut tracked.phase, Phase::Waiting) {
                Phase::Waiting => (self.executor.new_prefill()?, 0, 0),
                Phase::Reading { prefill, read, granted } => (prefill, read, granted),
                Phase::Decoding { .. } => {
                    return Err(Error::Request(format!("request {id} is decoding")));
                }
            };
        let prompt = &tracked.request.prompt;
        if start != granted || start + count > prompt.len() {
            return Err(Error::Request(format!(
                "request {id}: tokens {start}..{} granted after {granted} of {}",
                start + count,
                prompt.len()
            )));
        }
        let granted = start + count;
        let end = if completes { granted } else { granted - (granted - read) % CHUNK };
        if completes && granted != prompt.len() {
            return Err(Error::Request(format!("request {id}: its prompt ends at {granted}")));
        }
        while read < end {
            let next = (read + CHUNK).min(end);
            self.executor.read(&mut prefill, &prompt[read..next], read)?;
            round.chunk_passes += 1;
            read = next;
        }
        if completes {
            let first = self.executor.first_token(&prefill, &tracked.request.sampling)?;
            return Ok(Some((first, prefill)));
        }
        tracked.phase = Phase::Reading { prefill, read, granted };
        Ok(None)
    }

    /// Request `id` read its prompt and chose `first`: returns its
    /// completion if that ends it, else makes it decode.
    fn first(&mut self, id: u64, first: u32) -> Option<Completion> {
        let eos = self.executor.eos_token();
        let tracked = self.requests.get_mut(&id)?;
        let first_token = tracked.submitted.elapsed();
        let request = &tracked.request;
        if first == eos || request.stop.contains(&first) || request.max_new == 1 {
            let tracked = self.requests.remove(&id)?;
            return Some(Completion {
                id,
                tokens: vec![first],
                first_token,
                total: tracked.submitted.elapsed(),
            });
        }
        tracked.phase =
            Phase::Decoding { position: request.prompt.len(), tokens: vec![first], first_token };
        None
    }

    /// One step of every slot, for the requests of `rows`, which must be
    /// every request in a slot: the step runs every slot, and one left out
    /// would read token 0 at position 0.
    fn decode(
        &mut self,
        rows: &HashSet<u64>,
        round: &mut Round,
        events: &mut Vec<Event>,
        done: &mut Vec<Completion>,
        failures: &mut Vec<(Option<u64>, String)>,
    ) {
        let live: HashSet<u64> = self.slots.iter().flatten().copied().collect();
        if &live != rows {
            let message = format!(
                "the scheduler decodes {} of the {} requests in a slot",
                rows.len(),
                live.len()
            );
            self.drop_slots(rows, &message, events, failures);
            return;
        }
        let slots = self.slots.len();
        let mut tokens = vec![0; slots];
        let mut positions = vec![0; slots];
        let mut choices = vec![None; slots];
        for (r, id) in self.slots.iter().enumerate() {
            if let Some(tracked) = id.and_then(|id| self.requests.get(&id))
                && let Phase::Decoding { position, tokens: generated, .. } = &tracked.phase
            {
                tokens[r] = generated.last().copied().unwrap_or(0);
                positions[r] = *position;
                choices[r] = Some((tracked.request.sampling, generated.len() as u64));
            }
        }
        round.stepped = true;
        let chosen = match self.executor.step(&tokens, &positions) {
            Ok(predicted) => self.executor.choose(&predicted, &choices),
            Err(error) => {
                // The step donated the batch's memory: it is gone.
                self.drop_slots(rows, &error.to_string(), events, failures);
                if let Err(reset) = self.executor.reset() {
                    failures.push((None, format!("the batch could not be rebuilt: {reset}")));
                }
                return;
            }
        };
        let chosen = match chosen {
            Ok(chosen) => chosen,
            Err(error) => {
                // Each slot's memory has read its last token: kept, a request
                // would read it a second time.
                self.drop_slots(rows, &error.to_string(), events, failures);
                return;
            }
        };
        let eos = self.executor.eos_token();
        let max_len = self.executor.max_len();
        for r in 0..slots {
            let Some(id) = self.slots[r] else { continue };
            let Some(tracked) = self.requests.get_mut(&id) else { continue };
            let Phase::Decoding { position, tokens: generated, .. } = &mut tracked.phase else {
                continue;
            };
            let token = chosen.get(r).copied().unwrap_or(0);
            generated.push(token);
            *position += 1;
            round.decoded += 1;
            events.push(Event::Result { id: id.to_string(), token: Some(token) });
            let full = generated.len() >= tracked.request.max_new || *position >= max_len;
            if token == eos || tracked.request.stop.contains(&token) || full {
                events.push(Event::Finish { id: id.to_string() });
                self.slots[r] = None;
                if let Some(tracked) = self.requests.remove(&id)
                    && let Phase::Decoding { tokens, first_token, .. } = tracked.phase
                {
                    done.push(Completion {
                        id,
                        tokens,
                        first_token,
                        total: tracked.submitted.elapsed(),
                    });
                }
            }
        }
    }

    /// Ends every request in a slot with `message`; those of `rows` had a
    /// row this round, whose (empty) result comes first.
    fn drop_slots(
        &mut self,
        rows: &HashSet<u64>,
        message: &str,
        events: &mut Vec<Event>,
        failures: &mut Vec<(Option<u64>, String)>,
    ) {
        for slot in &mut self.slots {
            let Some(id) = slot.take() else { continue };
            if rows.contains(&id) {
                events.push(Event::Result { id: id.to_string(), token: None });
            }
            events.push(Event::Abort { id: id.to_string() });
            self.requests.remove(&id);
            failures.push((Some(id), message.to_owned()));
        }
    }

    /// After a failed copy into a slot: ends every request in a slot and
    /// gives the batch new memory.
    fn reset(
        &mut self,
        message: &str,
        events: &mut Vec<Event>,
        failures: &mut Vec<(Option<u64>, String)>,
    ) {
        self.drop_slots(&HashSet::new(), message, events, failures);
        if let Err(reset) = self.executor.reset() {
            failures.push((None, format!("the batch could not be rebuilt: {reset}")));
        }
    }
}

fn lost(id: u64) -> Error {
    Error::Request(format!("request {id} is not queued"))
}
