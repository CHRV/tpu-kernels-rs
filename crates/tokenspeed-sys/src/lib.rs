//! TokenSpeed's request scheduler, vendored from `lightseekorg/tokenspeed`
//! (MIT, `vendor/README.md` gives the commit), behind a small C interface.
//!
//! The scheduler decides, round by round, which requests take a slot, which
//! prompt tokens are read and which slots decode. It holds no model and
//! touches no device: an executor runs each [`Plan`] and reports back with
//! [`Scheduler::advance`]. This crate configures it for executors whose
//! memory is one fixed region per slot: one KV block of `max_len` tokens per
//! request, prefix caching, host tiers, retraction, speculation and overlap
//! off. Anything else in a plan is an [`Error::Unsupported`].
//!
//! The build needs only a C++20 compiler (`build.rs`); it must not depend on
//! Python, CMake, OpenSSL or any other crate of the workspace.

use std::collections::HashSet;
use std::ffi::{CStr, CString, c_char, c_void};

/// A scheduler failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The scheduler rejected a call (a C++ exception, caught at the boundary).
    #[error("scheduler: {0}")]
    Scheduler(String),
    /// The plan asks for something these settings never produce.
    #[error("{0}")]
    Unsupported(String),
    /// A call the scheduler must not see: checked here, before it.
    #[error("invalid request: {0}")]
    Invalid(String),
}

/// A result of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// The sizes the executor was compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Requests resident at once: rows of the batched step.
    pub slots: usize,
    /// Positions of a slot; a request's prompt and new tokens must fit.
    pub max_len: usize,
    /// Tokens one round may schedule (decode rows count one each).
    pub max_scheduled_tokens: usize,
}

/// What a row of a round asks for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Work {
    /// Read `count` prompt tokens at positions `start..start + count`.
    Chunk {
        /// Prompt tokens read before this chunk.
        start: usize,
        /// Tokens of this chunk.
        count: usize,
        /// The whole prompt's length.
        prompt_len: usize,
        /// This chunk ends the prompt: its result is the first new token.
        completes: bool,
    },
    /// Decode one token. The executor knows the input: the request's last
    /// token (the scheduler does not send it).
    Decode,
}

/// One row of a round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// The request.
    pub id: String,
    /// Its slot, `0..slots`, the same for its whole life.
    pub slot: usize,
    /// What to run.
    pub work: Work,
    /// The scheduler's KV block of the request (`None` before it has one).
    /// It never changes; the executor needs it only to check that.
    pub kv_block: Option<i32>,
    /// KV blocks the request holds: at most one.
    pub kv_blocks: usize,
}

/// A request the scheduler ended on its own while planning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Abort {
    /// The request.
    pub id: String,
    /// Why, for the client.
    pub detail: String,
}

/// One round's work: chunk rows first, then decode rows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// The forward batch.
    pub rows: Vec<Row>,
    /// Requests the scheduler aborted.
    pub aborts: Vec<Abort>,
}

/// What the executor reports for a round, in any order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// A row's forward landed: the token it produced, if any (a chunk that
    /// does not end its prompt produces none).
    Result {
        /// The request.
        id: String,
        /// The sampled token.
        token: Option<u32>,
    },
    /// The request is done (end of text, a stop token, its token budget).
    Finish {
        /// The request.
        id: String,
    },
    /// The request failed.
    Abort {
        /// The request.
        id: String,
    },
}

mod ffi {
    use std::ffi::{c_char, c_int, c_void};

    #[repr(C)]
    pub struct Config {
        pub slots: i32,
        pub max_len: i32,
        pub max_scheduled_tokens: i32,
    }

    #[repr(C)]
    pub struct Row {
        pub id: *const c_char,
        pub pool: i32,
        pub start: i32,
        pub count: i32,
        pub prompt_len: i32,
        pub kv_block: i32,
        pub kv_blocks: i32,
        pub extend: u8,
        pub completes: u8,
    }

    #[repr(C)]
    pub struct Abort {
        pub id: *const c_char,
        pub detail: *const c_char,
    }

    #[repr(C)]
    pub struct Event {
        pub id: *const c_char,
        pub kind: i32,
        pub token: i32,
    }

    unsafe extern "C" {
        pub fn ts_new(
            config: *const Config,
            scheduler: *mut *mut c_void,
            error: *mut c_char,
            len: usize,
        ) -> c_int;
        pub fn ts_free(scheduler: *mut c_void);
        pub fn ts_submit(
            scheduler: *mut c_void,
            id: *const c_char,
            tokens: *const i32,
            count: usize,
            max_new: i32,
            error: *mut c_char,
            len: usize,
        ) -> c_int;
        pub fn ts_plan(
            scheduler: *mut c_void,
            plan: *mut *mut c_void,
            error: *mut c_char,
            len: usize,
        ) -> c_int;
        pub fn ts_plan_rows(plan: *const c_void, rows: *mut *const Row) -> usize;
        pub fn ts_plan_aborts(plan: *const c_void, aborts: *mut *const Abort) -> usize;
        pub fn ts_plan_free(plan: *mut c_void);
        pub fn ts_advance(
            scheduler: *mut c_void,
            events: *const Event,
            count: usize,
            error: *mut c_char,
            len: usize,
        ) -> c_int;
        pub fn ts_sha256(data: *const c_void, size: usize, digest: *mut u8) -> c_int;
        pub fn ts_log_format_sample(out: *mut c_char, len: usize) -> usize;
    }
}

/// Room for a C++ exception's message.
const ERROR_LEN: usize = 1024;

/// The message the shim wrote into `buffer`.
fn message(buffer: &[u8]) -> String {
    CStr::from_bytes_until_nul(buffer)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unterminated error message".into())
}

fn int(value: usize, what: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::Invalid(format!("{what} {value} exceeds i32")))
}

fn c_string(value: &str) -> Result<CString> {
    CString::new(value).map_err(|_| Error::Invalid(format!("request id {value:?} contains NUL")))
}

/// # Safety
///
/// `pointer` must be a NUL-terminated string that lives for the call.
unsafe fn owned(pointer: *const c_char) -> String {
    // SAFETY: guaranteed by the caller.
    unsafe { CStr::from_ptr(pointer) }.to_string_lossy().into_owned()
}

/// TokenSpeed's scheduler.
pub struct Scheduler {
    raw: *mut c_void,
    config: Config,
    /// Submitted and not yet finished or aborted. Only these may appear in
    /// events: what the scheduler does with others is not part of its
    /// contract (some of its invariant checks abort the process).
    live: HashSet<String>,
}

// SAFETY: the scheduler is plain C++ data with no thread affinity; `&mut self`
// on every call keeps it to one thread at a time.
unsafe impl Send for Scheduler {}

impl Scheduler {
    /// A scheduler for `config` (validated by the scheduler itself).
    pub fn new(config: Config) -> Result<Self> {
        let raw_config = ffi::Config {
            slots: int(config.slots, "slots")?,
            max_len: int(config.max_len, "max_len")?,
            max_scheduled_tokens: int(config.max_scheduled_tokens, "max_scheduled_tokens")?,
        };
        let mut raw = std::ptr::null_mut();
        let mut error = [0u8; ERROR_LEN];
        // SAFETY: `raw_config` and `raw` are valid for the call; `error` is
        // writable for its length.
        let status =
            unsafe { ffi::ts_new(&raw_config, &mut raw, error.as_mut_ptr().cast(), error.len()) };
        if status != 0 || raw.is_null() {
            return Err(Error::Scheduler(message(&error)));
        }
        Ok(Self { raw, config, live: HashSet::new() })
    }

    /// The configuration.
    pub fn config(&self) -> Config {
        self.config
    }

    /// Requests submitted and not yet ended.
    pub fn live(&self) -> usize {
        self.live.len()
    }

    /// Queues request `id` with `prompt` and at most `max_new` new tokens.
    /// Its prompt and new tokens must fit `max_len`: the scheduler itself
    /// would give it a second KV block.
    pub fn submit(&mut self, id: &str, prompt: &[u32], max_new: usize) -> Result<()> {
        if prompt.is_empty() || max_new == 0 {
            return Err(Error::Invalid(format!("request {id} asks for nothing")));
        }
        if prompt.len().saturating_add(max_new) > self.config.max_len {
            return Err(Error::Invalid(format!(
                "request {id} needs {} positions, beyond {}",
                prompt.len().saturating_add(max_new),
                self.config.max_len
            )));
        }
        if self.live.contains(id) {
            return Err(Error::Invalid(format!("request {id} is already submitted")));
        }
        let c_id = c_string(id)?;
        let tokens = prompt
            .iter()
            .map(|&t| {
                i32::try_from(t).map_err(|_| Error::Invalid(format!("token {t} exceeds i32")))
            })
            .collect::<Result<Vec<i32>>>()?;
        let max_new = int(max_new, "max_new")?;
        let mut error = [0u8; ERROR_LEN];
        // SAFETY: `self.raw` is a live scheduler; the id and tokens are valid
        // for the call (the scheduler copies them); `error` is writable.
        let status = unsafe {
            ffi::ts_submit(
                self.raw,
                c_id.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                max_new,
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(Error::Scheduler(message(&error)));
        }
        self.live.insert(id.to_owned());
        Ok(())
    }

    /// The next round. Its rows must all be reported to [`Self::advance`]
    /// before the next call.
    pub fn plan(&mut self) -> Result<Plan> {
        let mut raw = std::ptr::null_mut();
        let mut error = [0u8; ERROR_LEN];
        // SAFETY: `self.raw` is a live scheduler; `raw` and `error` are writable.
        let status =
            unsafe { ffi::ts_plan(self.raw, &mut raw, error.as_mut_ptr().cast(), error.len()) };
        if status != 0 || raw.is_null() {
            let text = message(&error);
            return Err(if text.starts_with("unsupported plan") {
                Error::Unsupported(text)
            } else {
                Error::Scheduler(text)
            });
        }
        let plan = Self::read_plan(raw, self.config.slots);
        // SAFETY: `raw` came from `ts_plan` and is freed once, after the last read.
        unsafe { ffi::ts_plan_free(raw) };
        let plan = plan?;
        for abort in &plan.aborts {
            self.live.remove(&abort.id);
        }
        Ok(plan)
    }

    fn read_plan(raw: *mut c_void, slots: usize) -> Result<Plan> {
        let mut rows = std::ptr::null();
        let mut aborts = std::ptr::null();
        // SAFETY: `raw` is a live plan; the arrays it returns live as long.
        let (row_count, abort_count) =
            unsafe { (ffi::ts_plan_rows(raw, &mut rows), ffi::ts_plan_aborts(raw, &mut aborts)) };
        let mut plan = Plan::default();
        for r in 0..row_count {
            // SAFETY: `rows` has `row_count` elements while `raw` lives.
            let row = unsafe { &*rows.add(r) };
            // SAFETY: the id is NUL-terminated and owned by the plan.
            let id = unsafe { owned(row.id) };
            let slot =
                usize::try_from(row.pool - 1).ok().filter(|&s| s < slots).ok_or_else(|| {
                    Error::Unsupported(format!("request {id} in pool row {}", row.pool))
                })?;
            let work = if row.extend != 0 {
                Work::Chunk {
                    start: row.start.max(0) as usize,
                    count: row.count.max(0) as usize,
                    prompt_len: row.prompt_len.max(0) as usize,
                    completes: row.completes != 0,
                }
            } else {
                Work::Decode
            };
            let kv_blocks = row.kv_blocks.max(0) as usize;
            plan.rows.push(Row {
                id,
                slot,
                work,
                kv_block: (kv_blocks > 0).then_some(row.kv_block),
                kv_blocks,
            });
        }
        for a in 0..abort_count {
            // SAFETY: `aborts` has `abort_count` elements while `raw` lives,
            // and their strings are NUL-terminated.
            let (id, detail) = unsafe {
                let abort = &*aborts.add(a);
                (owned(abort.id), owned(abort.detail))
            };
            plan.aborts.push(Abort { id, detail });
        }
        Ok(plan)
    }

    /// Reports a round's results, finishes and aborts.
    pub fn advance(&mut self, events: &[Event]) -> Result<()> {
        let mut ids = Vec::with_capacity(events.len());
        for event in events {
            let (Event::Result { id, .. } | Event::Finish { id } | Event::Abort { id }) = event;
            if !self.live.contains(id) {
                return Err(Error::Invalid(format!(
                    "event for request {id}, which the scheduler does not hold"
                )));
            }
            ids.push(c_string(id)?);
        }
        let raw: Vec<ffi::Event> = events
            .iter()
            .zip(&ids)
            .map(|(event, id)| {
                let (kind, token) = match event {
                    Event::Result { token, .. } => (0, token.map_or(-1, |t| t as i32)),
                    Event::Finish { .. } => (1, -1),
                    Event::Abort { .. } => (2, -1),
                };
                ffi::Event { id: id.as_ptr(), kind, token }
            })
            .collect();
        let mut error = [0u8; ERROR_LEN];
        // SAFETY: `self.raw` is a live scheduler; `raw` and the ids it points
        // into live for the call; `error` is writable.
        let status = unsafe {
            ffi::ts_advance(
                self.raw,
                raw.as_ptr(),
                raw.len(),
                error.as_mut_ptr().cast(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(Error::Scheduler(message(&error)));
        }
        for event in events {
            if let Event::Finish { id } | Event::Abort { id } = event {
                self.live.remove(id);
            }
        }
        Ok(())
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        // SAFETY: `self.raw` came from `ts_new` and is freed once.
        unsafe { ffi::ts_free(self.raw) }
    }
}

/// The SHA-256 the scheduler's prefix hasher uses in place of OpenSSL's.
#[doc(hidden)]
pub fn sha256(bytes: &[u8]) -> [u8; 32] {
    let mut digest = [0u8; 32];
    // SAFETY: `bytes` is readable and `digest` writable for their lengths.
    unsafe { ffi::ts_sha256(bytes.as_ptr().cast(), bytes.len(), digest.as_mut_ptr()) };
    digest
}

/// A fixed sample through the scheduler's log formatter (its test).
#[doc(hidden)]
pub fn log_format_sample() -> String {
    let mut out = [0u8; 256];
    // SAFETY: `out` is writable for its length; the shim NUL-terminates it.
    unsafe { ffi::ts_log_format_sample(out.as_mut_ptr().cast(), out.len()) };
    message(&out)
}
