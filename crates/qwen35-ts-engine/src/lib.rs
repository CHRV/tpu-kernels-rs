//! Qwen3.5 served by TokenSpeed's Rust engine: the event loop of
//! `ts-control` (vendored in `tokenspeed-sys`, RFC 0002 upstream) with its
//! scheduler, ingress and output processing, over qwen35's passes. Upstream
//! the device side is a Python data plane; here [`ExecutorPlane`] implements
//! the loop's `DataPlane` over a [`qwen35::Executor`], and [`TsEngine`] is a
//! frontend in the same process, with the API of [`qwen35::Server`].
//!
//! The engine runs as a single fused rank: one KV block of `max_len` per
//! request, a DeltaNet state group, 128 tokens per round, no mixed rounds, no
//! overlap; prefix caching, host tiers, retraction, speculation, grammars and
//! disaggregation off. As in `qwen35-tokenspeed`, granted prompt tokens are
//! read in aligned chunks of [`CHUNK`], so a prompt is read as `Server`
//! reads it and every request can get the tokens it gets alone.
//!
//! This crate must not depend on Python or on the TPU stack beyond `qwen35`.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use qwen35::{CHUNK, Completion, Executor, Model, ModelExecutor, Request, SLOTS, Sampling};
use ts_collective::{Group, Listener, Mesh};
use ts_control::batch_log::BatchLogConfig;
use ts_control::control::ControlConfig;
use ts_control::eplb::SlotMoves;
use ts_control::event_loop::{
    DataPlane, DataPlaneError, Dispatch, DpRound, EventLoop, Frontend, Load, LoopConfig, Ranks,
    Subsystems,
};
use ts_control::ingress::{Admission, IngressLimits, LogprobServability};
use ts_control::output::{FinishLog, ForwardResult, OutputProcessor, Role, StreamedOutput};
use ts_scheduler::{
    AttnKind, CacheEvent, CacheGroupConfig, ExecutionPlan, ForwardBatchView, Scheduler,
    SchedulerConfig,
};
use ts_wire::{
    ControlOutput, ControlRequest, EngineRequest, SamplingParams, TokenizedGenerateReqInput,
};

/// A failure of the engine.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The model or its passes failed.
    #[error(transparent)]
    Model(#[from] qwen35::Error),
    /// The scheduler rejected its configuration.
    #[error("scheduler: {0}")]
    Scheduler(String),
    /// The event loop failed (a failed pass included): serving cannot go on.
    #[error("event loop: {0}")]
    Loop(String),
    /// The one-rank collective mesh could not be set up.
    #[error("mesh: {0}")]
    Mesh(String),
    /// A request that cannot be served, or that the engine aborted.
    #[error("{0}")]
    Request(String),
}

/// A result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Tokens one round may schedule: one chunk pass.
pub const ROUND_TOKENS: usize = CHUNK;

/// What a round ran on the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Round {
    /// Chunk passes over prompts.
    pub chunk_passes: usize,
    /// Whether the batched step ran.
    pub stepped: bool,
}

/// Where a request is on the device side.
enum Phase<P> {
    /// Admitted; no prompt token granted yet.
    Waiting,
    /// Its prompt is being read into memory of its own.
    Reading {
        prefill: P,
        /// Tokens read by chunk passes: a multiple of [`CHUNK`].
        read: usize,
        /// Tokens the scheduler granted.
        granted: usize,
    },
    /// In its slot, decoding.
    Decoding {
        slot: usize,
        /// The cache position of the next token.
        position: usize,
        /// The token the next step reads.
        last: u32,
        /// Tokens generated so far (the next draw number).
        generated: u64,
    },
}

struct Live<P> {
    prompt: Vec<u32>,
    sampling: Sampling,
    phase: Phase<P>,
}

/// The engine's `DataPlane` over a [`qwen35::Executor`]: a round's chunk
/// rows are chunk passes into each request's own memory, its decode rows
/// one step of every slot, and a prompt's memory is copied into its slot
/// (the scheduler's request pool index minus one) after the round's step.
pub struct ExecutorPlane<E: Executor> {
    executor: E,
    requests: HashMap<String, Live<E::Prefill>>,
    /// The request decoding in each slot.
    slots: Vec<Option<String>>,
    round: Rc<Cell<Round>>,
}

fn unsupported(what: &str) -> DataPlaneError {
    DataPlaneError(format!("{what} is not supported by the qwen35 data plane"))
}

fn plane_error(error: impl std::fmt::Display) -> DataPlaneError {
    DataPlaneError(error.to_string())
}

/// The draws of `params` as qwen35 makes them (after the ingress resolved
/// them: greedy is `top_k == 1`).
fn sampling(params: &SamplingParams) -> Sampling {
    if params.top_k == 1 || params.temperature <= 0.0 {
        return Sampling::greedy();
    }
    let top_k = if params.top_k >= ts_control::sampling::TOP_K_DISABLED || params.top_k < 0 {
        0
    } else {
        params.top_k as usize
    };
    Sampling {
        temperature: params.temperature as f32,
        top_k,
        top_p: params.top_p as f32,
        seed: params.seed.unwrap_or(0) as u64,
    }
}

impl<E: Executor> ExecutorPlane<E> {
    fn new(executor: E, round: Rc<Cell<Round>>) -> Self {
        let slots = executor.slots();
        Self { executor, requests: HashMap::new(), slots: vec![None; slots], round }
    }

    /// Runs the forward batch `batch`; returns its sampled tokens.
    // `r` indexes every column of the batch, not only `tokens`.
    #[allow(clippy::needless_range_loop)]
    fn forward(&mut self, batch: &ForwardBatchView) -> std::result::Result<ForwardResult, Error> {
        let rows = batch.request_ids.len();
        let mut round = Round::default();
        // Every row keeps one token; a chunk that does not end its prompt
        // owes none, and its token is ignored.
        let mut tokens = vec![0i32; rows];
        let mut admits = Vec::new();
        let mut decode_rows = Vec::new();
        for r in 0..rows {
            let rid = &batch.request_ids[r];
            let slot = usize::try_from(batch.request_pool_indices[r] - 1)
                .ok()
                .filter(|&s| s < self.slots.len())
                .ok_or_else(|| {
                    Error::Request(format!(
                        "request {rid} in pool row {}",
                        batch.request_pool_indices[r]
                    ))
                })?;
            if r < batch.num_extends {
                let start = batch.extend_prefix_lens[r].max(0) as usize;
                let count = batch.input_lengths[r].max(0) as usize;
                if let Some(first) = self.chunk(rid, (start, count), &mut round)? {
                    tokens[r] = first.0 as i32;
                    admits.push((slot, rid.clone(), first.1));
                    if let Some(live) = self.requests.get_mut(rid) {
                        live.phase = Phase::Decoding {
                            slot,
                            position: live.prompt.len(),
                            last: first.0,
                            generated: 1,
                        };
                    }
                }
            } else {
                decode_rows.push((r, slot));
            }
        }
        if !decode_rows.is_empty() {
            self.step(batch, &decode_rows, &mut tokens)?;
            round.stepped = true;
        }
        for (slot, rid, prefill) in admits {
            if let Some(other) = &self.slots[slot] {
                return Err(Error::Request(format!("slot {slot} of {rid} holds {other}")));
            }
            self.executor.admit(slot, prefill)?;
            self.slots[slot] = Some(rid);
        }
        self.round.set(round);
        Ok(ForwardResult {
            output_tokens: tokens,
            output_lengths: vec![1; rows],
            ..Default::default()
        })
    }

    /// Takes `count` more granted prompt tokens at `start` for `rid` and
    /// reads every whole chunk of them; at the prompt's end reads the rest
    /// and returns the first token with the prompt's memory.
    fn chunk(
        &mut self,
        rid: &str,
        (start, count): (usize, usize),
        round: &mut Round,
    ) -> std::result::Result<Option<(u32, E::Prefill)>, Error> {
        let live = self
            .requests
            .get_mut(rid)
            .ok_or_else(|| Error::Request(format!("request {rid} was not admitted")))?;
        let (mut prefill, mut read, granted) =
            match std::mem::replace(&mut live.phase, Phase::Waiting) {
                Phase::Waiting => (self.executor.new_prefill()?, 0, 0),
                Phase::Reading { prefill, read, granted } => (prefill, read, granted),
                Phase::Decoding { .. } => {
                    return Err(Error::Request(format!("request {rid} is decoding")));
                }
            };
        let prompt = &live.prompt;
        if start != granted || start + count > prompt.len() {
            return Err(Error::Request(format!(
                "request {rid}: tokens {start}..{} granted after {granted} of {}",
                start + count,
                prompt.len()
            )));
        }
        let granted = start + count;
        let completes = granted == prompt.len();
        let end = if completes { granted } else { granted - (granted - read) % CHUNK };
        while read < end {
            let next = (read + CHUNK).min(end);
            self.executor.read(&mut prefill, &prompt[read..next], read)?;
            round.chunk_passes += 1;
            read = next;
        }
        if completes {
            let first = self.executor.first_token(&prefill, &live.sampling)?;
            return Ok(Some((first, prefill)));
        }
        live.phase = Phase::Reading { prefill, read, granted };
        Ok(None)
    }

    /// One step of every slot for the decode rows, which must name every
    /// request in a slot: the step runs every slot, and one left out would
    /// read token 0 at position 0.
    fn step(
        &mut self,
        batch: &ForwardBatchView,
        rows: &[(usize, usize)],
        out: &mut [i32],
    ) -> std::result::Result<(), Error> {
        let named: HashSet<&str> =
            rows.iter().map(|&(r, _)| batch.request_ids[r].as_str()).collect();
        let live: HashSet<&str> = self.slots.iter().flatten().map(String::as_str).collect();
        if named != live {
            return Err(Error::Request(format!(
                "the scheduler decodes {} of the {} requests in a slot",
                named.len(),
                live.len()
            )));
        }
        let slots = self.slots.len();
        let mut tokens = vec![0; slots];
        let mut positions = vec![0; slots];
        let mut choices = vec![None; slots];
        for (s, rid) in self.slots.iter().enumerate() {
            if let Some(live) = rid.as_ref().and_then(|rid| self.requests.get(rid))
                && let Phase::Decoding { position, last, generated, .. } = live.phase
            {
                tokens[s] = last;
                positions[s] = position;
                choices[s] = Some((live.sampling, generated));
            }
        }
        let predicted = self.executor.step(&tokens, &positions)?;
        let chosen = self.executor.choose(&predicted, &choices)?;
        for &(r, slot) in rows {
            let token = chosen.get(slot).copied().unwrap_or(0);
            out[r] = token as i32;
            if let Some(live) = self.requests.get_mut(&batch.request_ids[r])
                && let Phase::Decoding { position, last, generated, .. } = &mut live.phase
            {
                *position += 1;
                *last = token;
                *generated += 1;
            }
        }
        Ok(())
    }
}

impl<E: Executor> DataPlane for ExecutorPlane<E> {
    type Pending = ForwardResult;

    fn admit(&mut self, requests: &[Admission]) -> std::result::Result<(), DataPlaneError> {
        for admission in requests {
            let prompt = admission
                .spec
                .tokens
                .iter()
                .map(|&t| u32::try_from(t).map_err(plane_error))
                .collect::<std::result::Result<Vec<u32>, _>>()?;
            let live = Live {
                prompt,
                sampling: sampling(&admission.sampling_params),
                phase: Phase::Waiting,
            };
            self.requests.insert(admission.rid.clone(), live);
        }
        Ok(())
    }

    fn execute(
        &mut self,
        plan: ExecutionPlan,
        dispatch: &Dispatch<'_>,
    ) -> std::result::Result<Option<ForwardResult>, DataPlaneError> {
        // The scheduler's settings (`TsEngine::with_executor`) never plan
        // these; the data plane has no counterpart for them.
        if !plan.cache_ops().is_empty() || !plan.storage_ops().is_empty() {
            return Err(unsupported("a cache or storage operation"));
        }
        if plan.remote_decode().is_some()
            || plan.remote_prefill().is_some()
            || !plan.peer_fetches().is_empty()
        {
            return Err(unsupported("disaggregated or peer work"));
        }
        let Some(batch) = dispatch.forward else {
            self.round.set(Round::default());
            return Ok(None);
        };
        if dispatch.dp.is_some() || dispatch.ngram.is_some() || dispatch.history.is_some() {
            return Err(unsupported("attention DP, N-gram windows or token history"));
        }
        self.forward(batch).map(Some).map_err(plane_error)
    }

    fn complete(
        &mut self,
        pending: ForwardResult,
    ) -> std::result::Result<ForwardResult, DataPlaneError> {
        // Passes run when the plan is executed (`in_flight_depth` 0).
        Ok(pending)
    }

    fn poll_cache_events(&mut self) -> std::result::Result<Vec<CacheEvent>, DataPlaneError> {
        Ok(Vec::new())
    }

    fn release(&mut self, rids: &[String]) -> std::result::Result<(), DataPlaneError> {
        for rid in rids {
            if let Some(Live { phase: Phase::Decoding { slot, .. }, .. }) =
                self.requests.remove(rid)
                && self.slots[slot].as_deref() == Some(rid.as_str())
            {
                self.slots[slot] = None;
            }
        }
        Ok(())
    }

    fn land(
        &mut self,
        _: Option<(i32, Vec<i32>)>,
        _: Option<i32>,
    ) -> std::result::Result<(), DataPlaneError> {
        Err(unsupported("a PD landing"))
    }

    fn idle_forward(&mut self, _: &DpRound) -> std::result::Result<(), DataPlaneError> {
        Err(unsupported("attention DP"))
    }

    fn check_weight_update(
        &mut self,
        _: &ControlRequest,
    ) -> std::result::Result<(bool, String), DataPlaneError> {
        Ok((false, "weights are loaded once by qwen35".into()))
    }

    fn update_weights(
        &mut self,
        _: &ControlRequest,
    ) -> std::result::Result<(bool, String), DataPlaneError> {
        Ok((false, "weights are loaded once by qwen35".into()))
    }

    fn commit_weight_update(&mut self, _: bool) -> std::result::Result<(), DataPlaneError> {
        Ok(())
    }

    fn profile(
        &mut self,
        _: &ts_wire::control::ProfileReq,
    ) -> std::result::Result<(bool, String), DataPlaneError> {
        Ok((false, "use the examples' --profile options".into()))
    }

    fn release_memory(&mut self, _: &[String]) -> std::result::Result<(), DataPlaneError> {
        Err(unsupported("releasing memory regions"))
    }

    fn reload_forward(
        &mut self,
        _: &ControlRequest,
    ) -> std::result::Result<(bool, String), DataPlaneError> {
        Ok((false, "the forward is compiled once".into()))
    }

    fn resume_memory(&mut self, _: &[String]) -> std::result::Result<(), DataPlaneError> {
        Err(unsupported("resuming memory regions"))
    }

    #[allow(clippy::type_complexity)]
    fn snapshot_expert_load(
        &mut self,
    ) -> std::result::Result<(Vec<Vec<i64>>, Vec<Vec<i32>>), DataPlaneError> {
        Err(unsupported("expert rebalancing"))
    }

    fn attach_grammars(
        &mut self,
        grammars: &[(String, u64, Vec<i32>)],
    ) -> std::result::Result<(), DataPlaneError> {
        if grammars.is_empty() { Ok(()) } else { Err(unsupported("grammar-constrained decoding")) }
    }

    fn epd_publish(
        &mut self,
        _: &[ts_pd::LandedRequest],
    ) -> std::result::Result<(), DataPlaneError> {
        Err(unsupported("EPD embeddings"))
    }

    fn epd_released(&mut self) -> std::result::Result<Vec<usize>, DataPlaneError> {
        Ok(Vec::new())
    }

    fn apply_expert_placement(
        &mut self,
        _: &[usize],
        _: &[Vec<i32>],
        _: &[SlotMoves],
    ) -> std::result::Result<(), DataPlaneError> {
        Err(unsupported("expert placement"))
    }
}

/// What [`TsEngine`] and its frontend share.
#[derive(Default)]
struct Inbox {
    requests: Vec<EngineRequest>,
    outputs: Vec<StreamedOutput>,
}

/// The engine's frontend in this process: requests queued by
/// [`TsEngine::submit`], outputs kept for [`TsEngine::step`].
struct LocalFrontend {
    inbox: Arc<Mutex<Inbox>>,
}

impl Frontend for LocalFrontend {
    fn receive(&mut self, _: Option<Duration>) -> Vec<EngineRequest> {
        // Never waits: `TsEngine::step` runs one round at a time.
        std::mem::take(&mut self.inbox.lock().unwrap_or_else(PoisonError::into_inner).requests)
    }

    fn closed(&self) -> bool {
        false
    }

    fn send(&mut self, outputs: Vec<StreamedOutput>, _: Load) {
        self.inbox.lock().unwrap_or_else(PoisonError::into_inner).outputs.extend(outputs);
    }

    fn reply(&mut self, _: ControlOutput) {}
}

/// A submitted request's progress.
struct Pending {
    submitted: Instant,
    tokens: Vec<u32>,
    first_token: Option<Duration>,
}

/// Serves requests with TokenSpeed's event loop over qwen35's passes: each
/// [`TsEngine::step`] is one round of the loop (ingress, plan, forward,
/// output processing), the requests' stop tokens, end of text and token
/// budgets decided by the engine's output processor.
pub struct TsEngine<'m, E: Executor = ModelExecutor<'m>> {
    event_loop: EventLoop<ExecutorPlane<E>, LocalFrontend>,
    inbox: Arc<Mutex<Inbox>>,
    pending: HashMap<u64, Pending>,
    completed: Vec<Completion>,
    round: Rc<Cell<Round>>,
    slots: usize,
    vocab_size: usize,
    max_len: usize,
    greedy_only: bool,
    _model: PhantomData<&'m Model>,
}

impl<'m> TsEngine<'m> {
    /// An idle engine of [`SLOTS`] slots for `model`; compiles the batched
    /// pass.
    pub fn new(model: &'m Model) -> Result<Self> {
        Self::with_slots(model, SLOTS)
    }

    /// [`TsEngine::new`] with `slots` slots (1 to [`SLOTS`]).
    pub fn with_slots(model: &'m Model, slots: usize) -> Result<Self> {
        Self::with_executor(ModelExecutor::passes(model, slots)?)
    }

    /// A greedy engine of `slots` slots whose steps are the megakernel.
    pub fn mega_with_slots(model: &'m Model, slots: usize) -> Result<Self> {
        Self::with_executor(ModelExecutor::mega(model, slots)?)
    }
}

impl<E: Executor> TsEngine<'_, E> {
    /// An idle engine over `executor`'s slots: its scheduler, a one-rank
    /// mesh on the loopback interface, and the event loop.
    pub fn with_executor(executor: E) -> Result<Self> {
        let slots = executor.slots();
        let max_len = executor.max_len();
        let vocab_size = executor.vocab_size();
        let greedy_only = executor.is_greedy_only();
        let eos = executor.eos_token();
        let int = |value: usize| {
            i32::try_from(value).map_err(|_| Error::Request(format!("{value} exceeds i32")))
        };
        // One block per request (its whole history), the null page, and up to
        // three state blocks per request (input, live and the one a chunk
        // rotates in).
        let pages = 1 + 4 * int(slots)?;
        let block = int(max_len)?;
        let config = SchedulerConfig {
            prefix_granularity: block,
            num_device_pages: pages,
            num_host_pages: 0,
            num_snapshot_pages: 1,
            disable_l2_cache: true,
            disable_prefix_cache: true,
            max_scheduled_tokens: int(ROUND_TOKENS)?,
            max_batch_size: int(slots)?,
            max_resident_requests: int(slots)?,
            overlap_schedule_depth: 0,
            enable_mixed_prefill_decode: false,
            cache_groups: vec![
                CacheGroupConfig::new("full_attention", block, pages, AttnKind::Full),
                CacheGroupConfig::new("linear_attention", 0, pages, AttnKind::State),
            ],
            ..SchedulerConfig::default()
        };
        let scheduler =
            Scheduler::new(&config).map_err(|error| Error::Scheduler(error.what().to_owned()))?;
        let listener = Listener::bind("127.0.0.1").map_err(|e| Error::Mesh(e.to_string()))?;
        let address =
            format!("127.0.0.1:{}", listener.port().map_err(|e| Error::Mesh(e.to_string()))?);
        let ranks = Ranks {
            mesh: Mesh::connect(0, listener, &[address], Duration::from_secs(5))
                .map_err(|e| Error::Mesh(e.to_string()))?,
            replica: Group::new(1, vec![0], 0).map_err(|e| Error::Mesh(e.to_string()))?,
            pp: None,
            dp: None,
            ep: None,
        };
        let finish_log = FinishLog { enabled: false, request_stats: false, ttft_percentage: 0 };
        let outputs = OutputProcessor::new(
            None,
            1,
            Some(max_len as i64),
            Role::Plain,
            finish_log,
            false,
            None,
        );
        let config = LoopConfig {
            in_flight_depth: 0,
            prefill_delay: None,
            limits: IngressLimits {
                vocab_size: vocab_size as i64,
                eos_token_ids: vec![eos as i32],
                top_k_exclusive_max: None,
                max_model_len: max_len as i64,
                max_req_input_len: max_len as i64,
                enable_output_logprobs: false,
                requires_bootstrap: false,
                multimodal: false,
                grammar: false,
                reasoning: None,
                reasoning_usage: None,
                logprobs: LogprobServability {
                    supports_prompt_logprobs: false,
                    logprob_order: "torch".to_owned(),
                    pipeline_parallel: false,
                    disaggregated: false,
                    lm_head_tp_under_dp: false,
                    computes_prompt_logprobs: false,
                },
            },
            kv_total_pages: i64::from(pages),
            kv_token_capacity: (slots * max_len) as i64,
            ngram_context_len: 0,
            request_token_history: false,
            request_token_history_lookback: None,
            controls: ControlConfig {
                memory_saver: false,
                memory_regions: Vec::new(),
                shared_weight_version: None,
                allow_reload_forward: false,
            },
            batch_log: BatchLogConfig {
                enabled: false,
                decode_log_interval: 40,
                num_total_pages: i64::from(pages),
                spec_num_steps: 0,
                dp_rank: 0,
                disaggregated: false,
                cache_state_group_ids: Vec::new(),
                log_spec_accept_lengths: false,
            },
            kv_events: false,
            epd_receive_enabled: false,
            eager_grammar: false,
        };
        let inbox = Arc::new(Mutex::new(Inbox::default()));
        let round = Rc::new(Cell::new(Round::default()));
        let event_loop = EventLoop::new(
            Arc::new(parking_lot::Mutex::new(scheduler)),
            ExecutorPlane::new(executor, Rc::clone(&round)),
            LocalFrontend { inbox: Arc::clone(&inbox) },
            outputs,
            config,
            ranks,
            Subsystems::default(),
        );
        Ok(Self {
            event_loop,
            inbox,
            pending: HashMap::new(),
            completed: Vec::new(),
            round,
            slots,
            vocab_size,
            max_len,
            greedy_only,
            _model: PhantomData,
        })
    }

    /// Requests decoded at once.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Requests submitted and not finished (the engine's ingress decides
    /// which of them run).
    pub fn active(&self) -> usize {
        self.pending.len()
    }

    /// Always 0: [`TsEngine::active`] counts the waiting requests too.
    pub fn waiting(&self) -> usize {
        0
    }

    /// Whether every request is done.
    pub fn is_idle(&self) -> bool {
        self.pending.is_empty()
    }

    /// What the last [`TsEngine::step`] ran on the device.
    pub fn last_round(&self) -> Round {
        self.round.get()
    }

    /// Queues `request` for the next round: its prompt and new tokens must
    /// fit `max_len`.
    pub fn submit(&mut self, request: Request) -> Result<()> {
        request.validate(self.vocab_size, self.max_len)?;
        if self.greedy_only && !request.sampling.is_greedy() {
            return Err(Error::Request(format!(
                "request {} samples, but this engine decodes greedily",
                request.id
            )));
        }
        if self.pending.contains_key(&request.id) {
            return Err(Error::Request(format!("request {} is already queued", request.id)));
        }
        let s = request.sampling;
        let params = SamplingParams {
            max_new_tokens: Some(request.max_new as i64),
            stop_token_ids: Some(request.stop.iter().map(|&t| i64::from(t)).collect()),
            // A temperature of 0 is greedy for the engine's ingress.
            temperature: f64::from(s.temperature.max(0.0)),
            top_k: if s.top_k == 0 { -1 } else { s.top_k as i64 },
            top_p: f64::from(s.top_p),
            seed: Some(s.seed as i64),
            ..SamplingParams::default()
        };
        let mut input = TokenizedGenerateReqInput::new(request.id.to_string(), params);
        input.input_ids = Some(request.prompt.iter().map(|&t| t as i32).collect());
        input.stream = true;
        self.inbox
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .requests
            .push(EngineRequest::Add(Box::new(input)));
        self.pending.insert(
            request.id,
            Pending { submitted: Instant::now(), tokens: Vec::new(), first_token: None },
        );
        Ok(())
    }

    /// Runs one round of the event loop; returns the requests that
    /// finished.
    pub fn step(&mut self) -> Result<Vec<Completion>> {
        self.event_loop.round(false).map_err(|error| Error::Loop(error.to_string()))?;
        let outputs =
            std::mem::take(&mut self.inbox.lock().unwrap_or_else(PoisonError::into_inner).outputs);
        let mut done = Vec::new();
        let mut aborted = Vec::new();
        for output in outputs {
            let Some(id) = output.rid.parse::<u64>().ok() else { continue };
            let Some(pending) = self.pending.get_mut(&id) else { continue };
            if !output.output_ids.is_empty() && pending.first_token.is_none() {
                pending.first_token = Some(pending.submitted.elapsed());
            }
            pending.tokens.extend(output.output_ids.iter().map(|&t| t as u32));
            let Some(reason) = output.finish_reason else { continue };
            let Some(pending) = self.pending.remove(&id) else { continue };
            if reason == "abort" {
                aborted.push(format!("request {id}: {:?}", output.finish_details));
                continue;
            }
            done.push(Completion {
                id,
                tokens: pending.tokens,
                first_token: pending.first_token.unwrap_or_default(),
                total: pending.submitted.elapsed(),
            });
        }
        if aborted.is_empty() {
            return Ok(done);
        }
        self.completed.extend(done);
        Err(Error::Request(format!("aborted: {}", aborted.join("; "))))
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

    /// Retrieves the completions kept when [`Self::run`] or [`Self::step`]
    /// returned an error.
    pub fn take_completed(&mut self) -> Vec<Completion> {
        std::mem::take(&mut self.completed)
    }
}
