//! Errors of the crate.
use tpu_kernel::KernelError;
use tpu_types::HostArrayError;

/// Errors of building or running an op.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The kernel could not be built.
    #[error(transparent)]
    Kernel(#[from] KernelError),
    /// Host data does not match its type.
    #[error(transparent)]
    Array(#[from] HostArrayError),
    /// The kernel could not be lowered, compiled or run.
    #[error(transparent)]
    Runtime(#[from] tpu_runtime::Error),
    /// An op was given a shape its kernel does not take.
    #[error("{0}")]
    Shape(String),
}

/// Result type of the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;
