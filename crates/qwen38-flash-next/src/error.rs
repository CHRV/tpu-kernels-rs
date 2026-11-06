//! Errors specific to Flash-Next construction and QSA selection.
/// Construction or selection error.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Kernel authoring failed.
    #[error(transparent)]
    Kernel(#[from] tpu_kernel::KernelError),
    /// TPU compilation, transfer or execution failed.
    #[error(transparent)]
    Runtime(#[from] tpu_runtime::Error),
    /// Hierarchical KV resolution failed.
    #[error(transparent)]
    Cache(#[from] tpu_kv_cache::Error),
    /// Tokenization failed.
    #[error("tokenizer: {0}")]
    Tokenizer(String),
    /// Configuration has unsupported or invalid dimensions.
    #[error("Flash config: {0}")]
    Config(String),
    /// Tensor metadata or N-gram payload is inconsistent.
    #[error("Flash checkpoint: {0}")]
    Checkpoint(String),
    /// Selection input is invalid.
    #[error("Flash selection: {0}")]
    Request(String),
    /// Reading a configuration file failed.
    #[error("{path}: {source}")]
    Io {
        /// File path.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Shared checkpoint reader error.
    #[error(transparent)]
    Read(#[from] tpu_checkpoint::Error),
}
/// Result of Flash-Next construction or selection.
pub type Result<T> = std::result::Result<T, Error>;
