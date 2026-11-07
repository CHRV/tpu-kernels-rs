//! Error type of the crate.

/// Errors returned by PJRT calls and by argument checks done before them.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The plugin library could not be opened or lacks `GetPjrtApi`.
    #[error("failed to load PJRT plugin: {0}")]
    Load(#[from] libloading::Error),
    /// `GetPjrtApi` returned a null function table.
    #[error("PJRT plugin returned a null API table")]
    NullApi,
    /// The plugin's table is truncated or uses an incompatible major ABI.
    #[error("incompatible PJRT API: {0}")]
    IncompatibleApi(String),
    /// Execution arguments do not satisfy the C API's buffer contracts.
    #[error("invalid execution arguments: {0}")]
    InvalidArguments(String),
    /// The plugin's function table has no entry for a function we need,
    /// usually because the plugin implements an older API version.
    #[error("PJRT plugin does not implement {0}")]
    MissingFunction(&'static str),
    /// A profiler extension call failed.
    #[error("{function} failed: {message}")]
    Profiler {
        /// The failing profiler call.
        function: &'static str,
        /// The message supplied by the plugin.
        message: String,
    },
    /// A PJRT call failed.
    #[error("{function} failed ({code}): {message}")]
    Pjrt {
        /// Name of the failing C function.
        function: &'static str,
        /// `PJRT_Error_Code`, matching `absl::StatusCode` values.
        code: u32,
        /// Message reported by the plugin.
        message: String,
    },
    /// A host buffer does not match the requested shape or element type.
    #[error("invalid host buffer: {0}")]
    InvalidHostBuffer(String),
}

/// Result type of the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;
