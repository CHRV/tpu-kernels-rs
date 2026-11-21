//! Error type of the crate.

use std::fmt;
use std::path::PathBuf;

/// A place the resolver looked for `libtpu.so`, and what it found there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    /// Which rule gave the path (`TPU_LIBRARY_PATH`, `pinned 0.0.50 in the
    /// cache`...).
    pub rule: String,
    /// The path, or the pattern for a host Python package.
    pub path: PathBuf,
    /// Why it was not taken.
    pub outcome: String,
}

impl fmt::Display for Candidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} ({})", self.rule, self.path.display(), self.outcome)
    }
}

/// The candidates tried, one per line, for [`Error::NotFound`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tried(pub Vec<Candidate>);

impl fmt::Display for Tried {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for candidate in &self.0 {
            write!(f, "\n  {candidate}")?;
        }
        Ok(())
    }
}

/// Errors of the resolver, of identification and of the policy.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// `libtpu.lock` is malformed.
    #[error("libtpu.lock, line {line}: {message}")]
    Lock {
        /// Line of the mistake (0: the whole file).
        line: usize,
        /// What is wrong.
        message: String,
    },
    /// No `libtpu.so` was found.
    #[error(
        "libtpu.so not found; tried:{tried}\nfetch a release with \
         `scripts/libtpu-fetch.sh {fetch}`, or set TPU_LIBRARY_PATH to a libtpu.so"
    )]
    NotFound {
        /// Every candidate, in the order tried.
        tried: Tried,
        /// The version (and cache directory) to give the fetch script.
        fetch: String,
    },
    /// A file could not be read.
    #[error("{path}: {source}")]
    Io {
        /// The file.
        path: PathBuf,
        /// The failure.
        source: std::io::Error,
    },
    /// An environment variable has a value the crate does not accept.
    #[error("{variable}={value}: {expected}")]
    BadVariable {
        /// The variable.
        variable: &'static str,
        /// Its value.
        value: String,
        /// What it may be.
        expected: &'static str,
    },
    /// The file is a release the lock marks `broken`.
    #[error("{path} is libtpu {version}, which libtpu.lock marks broken: {notes}")]
    Broken {
        /// The file.
        path: PathBuf,
        /// Its release.
        version: String,
        /// The lock's notes on it.
        notes: String,
    },
    /// `TPU_LIBTPU_POLICY=strict` and the file is not a validated release.
    #[error("TPU_LIBTPU_POLICY=strict refuses {0}")]
    NotValidated(String),
    /// The file's sha256 is not the one its release (or its `RECORD`)
    /// promises.
    #[error("{path}: {detail} (TPU_LIBTPU_POLICY=off loads it anyway)")]
    HashMismatch {
        /// The file.
        path: PathBuf,
        /// Which hashes differ.
        detail: String,
    },
    /// The plugin implements a PJRT C API this build cannot use.
    #[error("libtpu at {path} implements PJRT C API {major}.{minor}: {detail}")]
    IncompatibleApi {
        /// The file.
        path: PathBuf,
        /// Major version it reports.
        major: i32,
        /// Minor version it reports.
        minor: i32,
        /// Which rule it breaks.
        detail: String,
    },
}

/// Result type of the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;
