//! Which `libtpu.so` to load.
//!
//! First match wins:
//!
//! 1. an explicit path (`Runtime::new`; [`identify`](crate::identify) with
//!    [`Source::Explicit`]);
//! 2. `TPU_LIBRARY_PATH`, as JAX reads it;
//! 3. `TPU_LIBTPU_VERSION=X`: `<cache>/libtpu/X/libtpu.so`;
//! 4. the lock's pinned release, `<cache>/libtpu/<pinned>/libtpu.so`;
//! 5. a host Python package, `<site-packages>/libtpu/libtpu.so`, found by
//!    globbing the usual directories (Python is never run).
//!
//! `<cache>` is `$TPU_LIBTPU_HOME`, else `$XDG_CACHE_HOME/tpu-rs`, else
//! `~/.cache/tpu-rs`. A variable that names a file that is not there is an
//! error, not a reason to look further: only 4 falls through to 5.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

use crate::error::{Candidate, Error, Result, Tried};
use crate::identify::{Libtpu, Source, Verify, identify};
use crate::lock::Lock;

/// Path of `libtpu.so`, the variable JAX reads too.
pub const TPU_LIBRARY_PATH: &str = "TPU_LIBRARY_PATH";
/// A release to load from the cache instead of the pinned one.
pub const TPU_LIBTPU_VERSION: &str = "TPU_LIBTPU_VERSION";
/// The cache directory (`<cache>/libtpu/<version>/libtpu.so`).
pub const TPU_LIBTPU_HOME: &str = "TPU_LIBTPU_HOME";
/// `warn` (default), `strict` or `off`: see [`Policy`](crate::Policy).
pub const TPU_LIBTPU_POLICY: &str = "TPU_LIBTPU_POLICY";
/// `full` hashes the file even when a hash file or `RECORD` gives the hash.
pub const TPU_LIBTPU_VERIFY: &str = "TPU_LIBTPU_VERIFY";

/// Environment variables, taken from the process or given by a test.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Env(BTreeMap<String, OsString>);

impl Env {
    /// The variables of this process.
    pub fn from_process() -> Self {
        Self(std::env::vars_os().filter_map(|(k, v)| Some((k.into_string().ok()?, v))).collect())
    }

    /// The given variables only.
    pub fn from_pairs<K: Into<String>, V: Into<OsString>>(
        pairs: impl IntoIterator<Item = (K, V)>,
    ) -> Self {
        Self(pairs.into_iter().map(|(k, v)| (k.into(), v.into())).collect())
    }

    /// The value of `name`; an empty value counts as unset.
    pub fn get(&self, name: &str) -> Option<&OsStr> {
        self.0.get(name).map(OsString::as_os_str).filter(|v| !v.is_empty())
    }

    /// The value of `name` as text (lossily).
    pub fn text(&self, name: &str) -> Option<String> {
        self.get(name).map(|v| v.to_string_lossy().into_owned())
    }
}

impl Verify {
    /// Reads `TPU_LIBTPU_VERIFY`.
    pub fn from_env(env: &Env) -> Result<Self> {
        match env.text(TPU_LIBTPU_VERIFY).as_deref() {
            None => Ok(Self::Cheap),
            Some("full") => Ok(Self::Full),
            Some(other) => Err(Error::BadVariable {
                variable: TPU_LIBTPU_VERIFY,
                value: other.to_owned(),
                expected: "`full`, or unset",
            }),
        }
    }
}

/// Everything the resolver looks at, so that tests can give their own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Probe {
    /// The environment.
    pub env: Env,
    /// The cache directory, if one can be named.
    pub cache: Option<PathBuf>,
    /// Directories that may hold a `libtpu` package, in order; one `*` per
    /// component is a wildcard (`/usr/local/lib/python3*/dist-packages`).
    pub python_dirs: Vec<PathBuf>,
}

impl Probe {
    /// The probe of this process.
    pub fn from_env() -> Self {
        Self::new(Env::from_process())
    }

    /// The cache and Python directories `env` names.
    pub fn new(env: Env) -> Self {
        let home = env.get("HOME").map(PathBuf::from);
        let cache = env
            .get(TPU_LIBTPU_HOME)
            .map(PathBuf::from)
            .or_else(|| env.get("XDG_CACHE_HOME").map(|x| Path::new(x).join("tpu-rs")))
            .or_else(|| home.as_ref().map(|h| h.join(".cache/tpu-rs")));
        let mut python_dirs = Vec::new();
        if let Some(venv) = env.get("VIRTUAL_ENV") {
            python_dirs.push(Path::new(venv).join("lib/python3*/site-packages"));
        }
        python_dirs.extend(
            [
                "/usr/local/lib/python3*/dist-packages",
                "/usr/local/lib/python3*/site-packages",
                "/usr/lib/python3/dist-packages",
                "/opt/conda/lib/python3*/site-packages",
            ]
            .map(PathBuf::from),
        );
        if let Some(home) = &home {
            python_dirs.push(home.join(".local/lib/python3*/site-packages"));
        }
        Self { env, cache, python_dirs }
    }

    /// Where release `version` sits in the cache.
    pub fn cached(&self, version: &str) -> Option<PathBuf> {
        Some(self.cache.as_ref()?.join("libtpu").join(version).join("libtpu.so"))
    }

    /// What to pass to `scripts/libtpu-fetch.sh` for `version`.
    fn fetch_arguments(&self, version: &str) -> String {
        match &self.cache {
            Some(cache) => format!("{version} {}", cache.display()),
            None => version.to_owned(),
        }
    }
}

/// Finds the `libtpu.so` to load (see the module documentation) and
/// identifies it. The policy is not applied: see [`Policy`](crate::Policy).
pub fn resolve(probe: &Probe, lock: &Lock) -> Result<Libtpu> {
    let verify = Verify::from_env(&probe.env)?;
    let missing = |rule: String, path: PathBuf, outcome: &str, fetch: &str| Error::NotFound {
        tried: Tried(vec![Candidate { rule, path, outcome: outcome.to_owned() }]),
        fetch: probe.fetch_arguments(fetch),
    };
    if let Some(path) = probe.env.get(TPU_LIBRARY_PATH) {
        let path = Path::new(path);
        if !path.is_file() {
            let rule = TPU_LIBRARY_PATH.to_owned();
            return Err(missing(rule, path.to_owned(), "no such file", &lock.pinned));
        }
        return identify(path, Source::EnvPath, lock, verify);
    }
    if let Some(version) = probe.env.text(TPU_LIBTPU_VERSION) {
        check_version(&version)?;
        let rule = format!("{TPU_LIBTPU_VERSION}={version}");
        let Some(path) = probe.cached(&version) else {
            return Err(missing(rule, PathBuf::new(), NO_CACHE, &version));
        };
        if !path.is_file() {
            return Err(missing(rule, path, "not fetched", &version));
        }
        return identify(&path, Source::EnvVersion, lock, verify);
    }
    let mut tried = Vec::new();
    let rule = format!("pinned {} in the cache", lock.pinned);
    match probe.cached(&lock.pinned) {
        Some(path) if path.is_file() => return identify(&path, Source::Cache, lock, verify),
        Some(path) => tried.push(Candidate { rule, path, outcome: "not fetched".to_owned() }),
        None => tried.push(Candidate { rule, path: PathBuf::new(), outcome: NO_CACHE.to_owned() }),
    }
    for pattern in &probe.python_dirs {
        let found =
            expand(pattern).into_iter().map(|d| d.join("libtpu/libtpu.so")).find(|p| p.is_file());
        if let Some(path) = found {
            return identify(&path, Source::PythonPackage, lock, verify);
        }
        tried.push(Candidate {
            rule: "host Python package".to_owned(),
            path: pattern.join("libtpu/libtpu.so"),
            outcome: "none".to_owned(),
        });
    }
    Err(Error::NotFound { tried: Tried(tried), fetch: probe.fetch_arguments(&lock.pinned) })
}

const NO_CACHE: &str = "no cache directory: set TPU_LIBTPU_HOME or HOME";

/// A version becomes a directory name: keep it to what PyPI versions use.
fn check_version(version: &str) -> Result<()> {
    let ok = version.len() <= 64
        && version.starts_with(|c: char| c.is_ascii_alphanumeric())
        && version.chars().all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c))
        && !version.contains("..");
    if ok {
        Ok(())
    } else {
        Err(Error::BadVariable {
            variable: TPU_LIBTPU_VERSION,
            value: version.to_owned(),
            expected: "a release such as 0.0.50",
        })
    }
}

/// The existing directories matching `pattern`, where a component may hold
/// one `*`; sorted, so that the result does not depend on the file system.
fn expand(pattern: &Path) -> Vec<PathBuf> {
    let mut paths = vec![PathBuf::new()];
    for component in pattern.components() {
        let text = component.as_os_str().to_string_lossy();
        let Some((prefix, suffix)) = text.split_once('*') else {
            paths.iter_mut().for_each(|p| p.push(component));
            continue;
        };
        let mut next = Vec::new();
        for parent in &paths {
            let Ok(entries) = std::fs::read_dir(parent) else { continue };
            for entry in entries.flatten() {
                let name = entry.file_name();
                let name = name.to_string_lossy();
                if name.len() >= prefix.len() + suffix.len()
                    && name.starts_with(prefix)
                    && name.ends_with(suffix)
                {
                    next.push(entry.path());
                }
            }
        }
        next.sort();
        paths = next;
    }
    paths.retain(|p| p.is_dir());
    paths
}
