//! A [Burn](https://burn.dev) backend for TPUs, compiled with this
//! repository's own tools.
//!
//! [`Tpu`] is Burn's router backend over [`TpuChannel`]: every tensor
//! operation arrives as Burn's IR (`burn_ir::OperationIr`) and waits. When a
//! tensor is read, or the device synced, the waiting operations become one
//! program (`tpu_hlo::Graph`): each computation is a Mosaic kernel written
//! with `tpu-kiln` (elementwise maps, reductions, matrix products), and the
//! moves of elements between them (reshapes, transposes, padding, slices,
//! broadcasts) are StableHLO operations of the graph. The program is compiled
//! once per text and run with one PJRT execution on the TPU core
//! (`tpu-runtime`), on a thread that owns the runtime.
//!
//! ```ignore
//! use burn_backend::ops::FloatTensorOps;
//! use burn_tpu::{Tpu, TpuDevice};
//!
//! let device = TpuDevice::Tpu(0);
//! let x = Tpu::float_from_data(burn_backend::TensorData::from([1.0f32, 2.0]), &device);
//! let y = Tpu::float_exp(x);
//! ```
//!
//! Integers are `I32` by default (`TpuDevice`'s settings): the kernels
//! compute in 32 bits at most. `I64` and `U64` tensors are stored, moved
//! and cast, but an operation that computes on them fails at the read
//! (`Backend::dtype_usage` reports them as storage only).
//!
//! [`TpuDevice::Check`] builds the same programs without a TPU and keeps them
//! ([`take_checked_programs`]), for tests.
//!
//! The crate depends on Burn's backend crates and on `tpu-runtime`,
//! `tpu-hlo`, `tpu-kiln`, `tpu-kernel` and `tpu-types`; nothing in the
//! repository depends on it.

mod cache;
mod client;
mod device;
mod dtype;
mod engine;
mod kernels;
mod lower;
mod lru;
mod operands;
mod schedule;
mod trace;

pub use client::{TpuBridge, TpuChannel, TpuClient};
pub use device::TpuDevice;
pub use engine::take_checked_programs;

/// Locks `mutex`, poisoned or not: a panic while holding it leaves the data
/// as the panicking operation left it, and later operations report their
/// own errors.
pub(crate) fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether the environment variable `name` is `1`.
pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// Whether `BURN_TPU_DIAGNOSTICS=1`, read once: the logs of compilations,
/// caches and buffers.
pub(crate) fn diagnostics() -> bool {
    static DIAGNOSTICS: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| env_flag("BURN_TPU_DIAGNOSTICS"));
    *DIAGNOSTICS
}

/// The backend: Burn's router over [`TpuChannel`].
pub type Tpu = burn_router::BackendRouter<TpuChannel>;

/// Errors of the backend. Burn sees them as `ExecutionError`s, when a tensor
/// is read or the device synced.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// An operation, or an element type, the backend does not have yet.
    #[error("burn-tpu does not support {0} yet")]
    Unsupported(String),
    /// An operation could not become part of a program.
    #[error("lowering: {0}")]
    Lowering(String),
    /// Data that does not match its tensor.
    #[error("data: {0}")]
    Data(String),
    /// The engine (the TPU, or its thread) failed.
    #[error("engine: {0}")]
    Engine(String),
    /// The tensor is the result of an earlier program that failed.
    #[error("an earlier program failed: {0}")]
    Failed(String),
    /// A kernel could not be built.
    #[error("kernel: {0}")]
    Kernel(#[from] tpu_kiln::KilnError),
    /// The graph refused an operation.
    #[error("graph: {0}")]
    Graph(#[from] tpu_hlo::GraphError),
    /// A kernel could not be lowered to Mosaic.
    #[error("runtime: {0}")]
    Runtime(#[from] tpu_runtime::Error),
}
