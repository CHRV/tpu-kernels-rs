//! Errors of the crate.

/// Errors of the crate.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Shared indexed checkpoint reader error.
    #[error(transparent)]
    CheckpointRead(#[from] tpu_checkpoint::Error),
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// File that failed.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// `config.json` is not what the model expects.
    #[error("bad config: {0}")]
    Config(String),
    /// A safetensors file is malformed.
    #[error("bad checkpoint: {0}")]
    Checkpoint(String),
    /// The tokenizer failed.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// A kernel could not be built.
    #[error(transparent)]
    Kernel(#[from] tpu_kernel::KernelError),
    /// Compiling or running on the TPU failed.
    #[error(transparent)]
    Runtime(#[from] tpu_runtime::Error),
    /// A host array is inconsistent.
    #[error("host array: {0}")]
    Array(String),
    /// The caller asked for something the model cannot do.
    #[error("{0}")]
    Request(String),
}

/// Result type of the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;
