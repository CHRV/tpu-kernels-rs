//! Finds the `libtpu.so` to load and tells what it is.
//!
//! The repository's `libtpu.lock` lists the libtpu releases this workspace
//! knows (the sha256 and size of each one's `libtpu.so`, a wheel to fetch it
//! from, and what was checked with it on a TPU) and pins one. This crate
//! embeds it, finds a `libtpu.so` ([`resolve`]: `TPU_LIBRARY_PATH`, a
//! release in the cache, the pinned one, a host Python package), identifies
//! it by its sha256 without reading the whole file when a hash file or a
//! `RECORD` gives it ([`identify`]), and says whether to load it
//! ([`Policy`], [`check_api`]).
//!
//! It sits in the execution stack and must not depend on any crate of the
//! workspace, on pliron, or on the network: fetching is
//! `scripts/libtpu-fetch.sh`'s job, never a build script's or a library's.

mod error;
mod identify;
mod lock;
mod policy;
mod resolve;

pub use error::{Candidate, Error, Result, Tried};
pub use identify::{
    HASH_FILE, HashSource, Libtpu, Source, Verify, hash_file, identify, write_hash_file,
};
pub use lock::{LOCK_TEXT, Lock, Release, Status, hex};
pub use policy::{MIN_PJRT_MINOR, Policy, check_api};
pub use resolve::{
    Env, Probe, TPU_LIBRARY_PATH, TPU_LIBTPU_HOME, TPU_LIBTPU_POLICY, TPU_LIBTPU_VERIFY,
    TPU_LIBTPU_VERSION, resolve,
};
