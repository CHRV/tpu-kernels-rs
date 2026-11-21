//! What a `libtpu.so` is: its sha256, found cheaply when possible, and the
//! lock's row for it.
//!
//! Hashing the 452 to 631 MB file takes about a second, so it is avoided on
//! every start: a copy fetched into the cache has a hash file next to it
//! (`libtpu.so.sha256`, written by `scripts/libtpu-fetch.sh`, valid while the
//! file keeps its size and modification time), and a Python package lists the
//! hash in its `RECORD`. Only a file with neither is hashed.

use std::fmt;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};

use crate::error::{Error, Result};
use crate::lock::{Lock, Release, hex, parse_hex};

/// Name of the hash file kept next to a cached `libtpu.so`.
pub const HASH_FILE: &str = "libtpu.so.sha256";

/// How the file was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// A path given by the program (`Runtime::new`).
    Explicit,
    /// `TPU_LIBRARY_PATH`.
    EnvPath,
    /// `TPU_LIBTPU_VERSION`, in the cache.
    EnvVersion,
    /// The lock's pinned release, in the cache.
    Cache,
    /// A `libtpu` package of a host Python, found without running Python.
    PythonPackage,
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Explicit => "explicit path",
            Self::EnvPath => "TPU_LIBRARY_PATH",
            Self::EnvVersion => "TPU_LIBTPU_VERSION",
            Self::Cache => "pinned release in the cache",
            Self::PythonPackage => "host Python package",
        })
    }
}

/// Where the sha256 came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashSource {
    /// The hash file next to the copy, for its size and modification time.
    HashFile,
    /// The `RECORD` of the package's `dist-info`, for the same size.
    Record,
    /// The whole file was read.
    Full,
}

/// How much to trust hash files and `RECORD`s (`TPU_LIBTPU_VERIFY`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Verify {
    /// Take the hash file or `RECORD` when size (and time) match.
    #[default]
    Cheap,
    /// Hash the file every time (`TPU_LIBTPU_VERIFY=full`).
    Full,
}

/// A `libtpu.so` and what it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Libtpu {
    /// The file.
    pub path: PathBuf,
    /// How it was found.
    pub source: Source,
    /// sha256 of the file.
    pub sha256: [u8; 32],
    /// Where the sha256 came from.
    pub hashed_by: HashSource,
    /// Size in bytes.
    pub size: u64,
    /// The version its location names: its cache directory or its
    /// `dist-info`.
    pub claimed: Option<String>,
    /// The lock's row with this sha256 (`None`: a build the lock does not
    /// know).
    pub release: Option<Release>,
    /// Set when the file is not what its location promises: a cached `0.0.50`
    /// or a package's `RECORD` with another hash.
    pub mismatch: Option<String>,
}

impl Libtpu {
    /// The release, if known, else the version its location names.
    pub fn version(&self) -> Option<&str> {
        self.release.as_ref().map(|r| r.version.as_str()).or(self.claimed.as_deref())
    }

    /// One line for messages: version, status, path and source.
    pub fn describe(&self) -> String {
        let what = match (&self.release, &self.claimed) {
            (Some(release), _) => {
                format!("libtpu {} ({})", release.version, release.status.as_str())
            }
            (None, Some(claimed)) => {
                format!("libtpu {claimed} (a build libtpu.lock does not know)")
            }
            (None, None) => "a libtpu build libtpu.lock does not know".to_owned(),
        };
        format!(
            "{what} at {}, from the {}, sha256 {}",
            self.path.display(),
            self.source,
            &hex(&self.sha256)[..16]
        )
    }
}

/// Identifies the file at `path` against `lock`.
pub fn identify(path: &Path, source: Source, lock: &Lock, verify: Verify) -> Result<Libtpu> {
    let io = |source| Error::Io { path: path.to_owned(), source };
    let meta = fs::metadata(path).map_err(io)?;
    if !meta.is_file() {
        return Err(io(std::io::Error::new(std::io::ErrorKind::InvalidInput, "not a file")));
    }
    let size = meta.len();
    let mtime = mtime(&meta);
    let record = read_record(path, size);
    let cheap = match verify {
        Verify::Full => None,
        Verify::Cheap => read_hash_file(path)
            .filter(|h| h.size == size && Some(h.mtime) == mtime)
            .map(|h| (h.sha256, HashSource::HashFile))
            .or_else(|| {
                record.as_ref().filter(|r| r.size == size).map(|r| (r.sha256, HashSource::Record))
            }),
    };
    let (sha256, hashed_by) = match cheap {
        Some(found) => found,
        None => {
            let sha256 = hash_file(path)?;
            // A cache is ours: remember the hash for the next start. A
            // failure only costs hashing again.
            if matches!(source, Source::Cache | Source::EnvVersion)
                && let Some(mtime) = mtime
            {
                let _ = write_hash_file(path, &sha256, size, mtime);
            }
            (sha256, HashSource::Full)
        }
    };
    let mut mismatch = record.as_ref().filter(|r| r.sha256 != sha256).map(|r| {
        format!("its sha256 {} is not the {} of its RECORD", hex(&sha256), hex(&r.sha256))
    });
    let claimed = record.and_then(|r| r.version).or_else(|| match source {
        Source::Cache | Source::EnvVersion => {
            path.parent().and_then(Path::file_name).map(|n| n.to_string_lossy().into_owned())
        }
        _ => None,
    });
    if mismatch.is_none()
        && let Some(claimed) = &claimed
        && let Some(row) = lock.release(claimed)
        && row.so_sha256 != sha256
    {
        mismatch = Some(format!(
            "it is named {claimed}, but its sha256 {} is not the lock's {}",
            hex(&sha256),
            hex(&row.so_sha256)
        ));
    }
    Ok(Libtpu {
        path: path.to_owned(),
        source,
        sha256,
        hashed_by,
        size,
        claimed,
        release: lock.by_sha256(&sha256).cloned(),
        mismatch,
    })
}

/// sha256 of a whole file.
pub fn hash_file(path: &Path) -> Result<[u8; 32]> {
    let io = |source| Error::Io { path: path.to_owned(), source };
    let mut file = fs::File::open(path).map_err(io)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let count = file.read(&mut buffer).map_err(io)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher.finalize().into())
}

fn mtime(meta: &fs::Metadata) -> Option<u64> {
    Some(meta.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_secs())
}

/// The contents of a hash file: `<sha256 hex> <size> <mtime seconds>`.
struct HashFileEntry {
    sha256: [u8; 32],
    size: u64,
    mtime: u64,
}

fn hash_file_path(path: &Path) -> PathBuf {
    path.with_file_name(HASH_FILE)
}

fn read_hash_file(path: &Path) -> Option<HashFileEntry> {
    let text = fs::read_to_string(hash_file_path(path)).ok()?;
    let mut words = text.split_whitespace();
    let entry = HashFileEntry {
        sha256: parse_hex(words.next()?)?,
        size: words.next()?.parse().ok()?,
        mtime: words.next()?.parse().ok()?,
    };
    words.next().is_none().then_some(entry)
}

/// Writes the hash file `scripts/libtpu-fetch.sh` writes.
pub fn write_hash_file(path: &Path, sha256: &[u8; 32], size: u64, mtime: u64) -> Result<()> {
    let target = hash_file_path(path);
    fs::write(&target, format!("{} {size} {mtime}\n", hex(sha256)))
        .map_err(|source| Error::Io { path: target, source })
}

/// What a package's `RECORD` says of `libtpu/libtpu.so`.
struct RecordEntry {
    version: Option<String>,
    sha256: [u8; 32],
    size: u64,
}

/// For `<site>/libtpu/libtpu.so`, the entry of `<site>/libtpu-*.dist-info/RECORD`
/// whose size is the file's, else the first one found.
fn read_record(path: &Path, size: u64) -> Option<RecordEntry> {
    let package = path.parent()?;
    if path.file_name()? != "libtpu.so" || package.file_name()? != "libtpu" {
        return None;
    }
    let mut infos: Vec<(String, PathBuf)> = fs::read_dir(package.parent()?)
        .ok()?
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            let version = name.strip_prefix("libtpu-")?.strip_suffix(".dist-info")?.to_owned();
            Some((version, entry.path().join("RECORD")))
        })
        .collect();
    infos.sort();
    let entries: Vec<RecordEntry> = infos
        .into_iter()
        .filter_map(|(version, record)| {
            let text = fs::read_to_string(record).ok()?;
            let line = text.lines().find_map(|l| l.strip_prefix("libtpu/libtpu.so,"))?;
            let (hash, size) = line.split_once(',')?;
            let sha256 = decode_base64url(hash.strip_prefix("sha256=")?)?;
            Some(RecordEntry { version: Some(version), sha256, size: size.trim().parse().ok()? })
        })
        .collect();
    let index = entries.iter().position(|e| e.size == size).unwrap_or(0);
    entries.into_iter().nth(index)
}

/// The unpadded URL-safe base64 of a 32-byte hash, as `RECORD` writes it.
fn decode_base64url(text: &str) -> Option<[u8; 32]> {
    let mut bits = 0u32;
    let mut count = 0;
    let mut out = Vec::with_capacity(32);
    for c in text.trim_end_matches('=').bytes() {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'-' => 62,
            b'_' => 63,
            _ => return None,
        };
        bits = (bits << 6) | u32::from(value);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push((bits >> count) as u8);
            bits &= (1 << count) - 1;
        }
    }
    out.try_into().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_hashes_decode() {
        // libtpu 0.0.50's RECORD line and the hex of the same hash.
        let decoded = decode_base64url("63y9K8fHKDyfbomo0j370rJ1oyFbEhyPm8P6zoQvx8c").unwrap();
        assert_eq!(
            hex(&decoded),
            "eb7cbd2bc7c7283c9f6e89a8d23dfbd2b275a3215b121c8f9bc3face842fc7c7"
        );
        assert_eq!(
            hex(&decode_base64url("-G3k0EoFjmtRAfc-CCS5XyfizsmW0rkZHZz_2nXAMHc").unwrap()),
            "f86de4d04a058e6b5101f73e0824b95f27e2cec996d2b9191d9cffda75c03077"
        );
        assert!(decode_base64url("short").is_none());
        assert!(decode_base64url("63y9K8fHKDyfbomo0j370rJ1oyFbEhyPm8P6zoQvx8c!").is_none());
    }
}
