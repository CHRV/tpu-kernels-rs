//! The resolver, identification and the policy on fake trees: small files
//! stand for `libtpu.so`, and a lock of their hashes for `libtpu.lock`. The
//! environment is a value given to the resolver, never the process's.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};
use tpu_libtpu::{
    Env, Error, HashSource, Lock, Policy, Probe, Source, Status, Verify, check_api, hex, identify,
    resolve, write_hash_file,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tpu-libtpu-test-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, relative: &str) -> PathBuf {
        self.0.join(relative)
    }

    /// Writes `contents` at `relative`, creating directories.
    fn write(&self, relative: &str, contents: &[u8]) -> PathBuf {
        let path = self.path(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, contents).unwrap();
        path
    }

    /// A `libtpu` package of `version` in `site`, whose `RECORD` gives
    /// `recorded` as the hash of `contents`.
    fn package(&self, site: &str, version: &str, contents: &[u8], recorded: &[u8]) -> PathBuf {
        let so = self.write(&format!("{site}/libtpu/libtpu.so"), contents);
        let record = format!(
            "libtpu/__init__.py,sha256=AAAA,10\nlibtpu/libtpu.so,sha256={},{}\n",
            base64url(&sha(recorded)),
            contents.len()
        );
        self.write(&format!("{site}/libtpu-{version}.dist-info/RECORD"), record.as_bytes());
        so
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sha(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn base64url(bytes: &[u8]) -> String {
    const DIGITS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let mut word = [0u8; 3];
        word[..chunk.len()].copy_from_slice(chunk);
        let n = (u32::from(word[0]) << 16) | (u32::from(word[1]) << 8) | u32::from(word[2]);
        for i in 0..=chunk.len() {
            out.push(DIGITS[(n >> (18 - 6 * i) & 63) as usize] as char);
        }
    }
    out
}

const PINNED: &[u8] = b"libtpu 1.0";
const NEWER: &[u8] = b"libtpu 2.0";
const BROKEN: &[u8] = b"libtpu 3.0";
const UNKNOWN: &[u8] = b"libtpu 5.0";

fn lock() -> Lock {
    let row = |version: &str, status: &str, contents: &[u8]| {
        format!(
            "[[release]]\nversion = \"{version}\"\nstatus = \"{status}\"\nso_sha256 = \"{}\"\n\
             so_size = {}\nnotes = [\"a note\"]\n",
            hex(&sha(contents)),
            contents.len()
        )
    };
    let text = format!(
        "pinned = \"1.0\"\njax = \"0.1\"\nmosaic_version = 17\n{}{}{}",
        row("1.0", "validated", PINNED),
        row("2.0", "unvalidated", NEWER),
        row("3.0", "broken", BROKEN)
    );
    Lock::parse(&text).unwrap()
}

/// A probe of `vars` only, with the cache in `dir/cache` and Python
/// packages looked for in `dir/python*/site-packages` and `dir/user`.
fn probe(dir: &Directory, vars: &[(&str, &Path)]) -> Probe {
    let mut probe = Probe::new(Env::from_pairs(
        vars.iter()
            .map(|(k, v)| (k.to_string(), v.as_os_str().to_owned()))
            .chain([("TPU_LIBTPU_HOME".to_owned(), dir.path("cache").into_os_string())]),
    ));
    probe.python_dirs = vec![dir.path("python3*/site-packages"), dir.path("user")];
    probe
}

fn env(vars: &[(&str, &str)]) -> Env {
    Env::from_pairs(vars.iter().copied())
}

#[test]
fn the_first_rule_that_applies_wins() {
    let dir = Directory::new();
    let lock = lock();
    let explicit = dir.write("explicit/libtpu.so", NEWER);
    dir.write("cache/libtpu/2.0/libtpu.so", NEWER);
    dir.write("cache/libtpu/1.0/libtpu.so", PINNED);
    dir.package("python3.12/site-packages", "2.0", NEWER, NEWER);
    let version = Path::new("2.0");

    let all = probe(&dir, &[("TPU_LIBRARY_PATH", &explicit), ("TPU_LIBTPU_VERSION", version)]);
    let found = resolve(&all, &lock).unwrap();
    assert_eq!((found.source, found.path.as_path()), (Source::EnvPath, explicit.as_path()));
    assert_eq!(found.release.unwrap().version, "2.0");

    let found = resolve(&probe(&dir, &[("TPU_LIBTPU_VERSION", version)]), &lock).unwrap();
    assert_eq!((found.source, found.claimed.as_deref()), (Source::EnvVersion, Some("2.0")));
    assert_eq!(found.path, dir.path("cache/libtpu/2.0/libtpu.so"));

    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!(found.source, Source::Cache);
    assert_eq!(found.release.as_ref().map(|r| r.status), Some(Status::Validated));
    assert_eq!(Policy::Strict.check(&found, &lock).unwrap(), None);

    std::fs::remove_dir_all(dir.path("cache")).unwrap();
    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!(found.source, Source::PythonPackage);
    assert_eq!(found.path, dir.path("python3.12/site-packages/libtpu/libtpu.so"));

    // An explicit path skips the resolver but is identified the same way.
    let found = identify(&explicit, Source::Explicit, &lock, Verify::Cheap).unwrap();
    assert_eq!((found.source, found.hashed_by), (Source::Explicit, HashSource::Full));
    assert_eq!(found.version(), Some("2.0"));
}

#[test]
fn variables_naming_nothing_are_errors_not_fall_throughs() {
    let dir = Directory::new();
    let lock = lock();
    dir.write("cache/libtpu/1.0/libtpu.so", PINNED);
    let missing = dir.path("nowhere/libtpu.so");
    let error = resolve(&probe(&dir, &[("TPU_LIBRARY_PATH", &missing)]), &lock).unwrap_err();
    let Error::NotFound { tried, .. } = &error else { panic!("{error}") };
    assert_eq!(tried.0.len(), 1);
    assert_eq!(tried.0[0].path, missing);

    let error =
        resolve(&probe(&dir, &[("TPU_LIBTPU_VERSION", Path::new("9.9"))]), &lock).unwrap_err();
    let message = error.to_string();
    assert!(message.contains("TPU_LIBTPU_VERSION=9.9"), "{message}");
    assert!(message.contains(&format!("libtpu-fetch.sh 9.9 {}", dir.path("cache").display())));

    for bad in ["../1.0", "", ".hidden", "1.0/x"] {
        let result = resolve(&probe(&dir, &[("TPU_LIBTPU_VERSION", Path::new(bad))]), &lock);
        // An empty variable counts as unset: the pinned copy is found.
        match bad {
            "" => assert_eq!(result.unwrap().source, Source::Cache),
            _ => assert!(matches!(result, Err(Error::BadVariable { .. })), "{bad}"),
        }
    }
}

#[test]
fn the_error_lists_every_candidate_and_the_fetch_command() {
    let dir = Directory::new();
    std::fs::create_dir_all(dir.path("python3.11/site-packages")).unwrap();
    let error = resolve(&probe(&dir, &[]), &lock()).unwrap_err();
    let message = error.to_string();
    let Error::NotFound { tried, .. } = &error else { panic!("{message}") };
    assert_eq!(tried.0.len(), 3, "{message}");
    for needle in [
        "pinned 1.0 in the cache".to_owned(),
        format!("{} (not fetched)", dir.path("cache/libtpu/1.0/libtpu.so").display()),
        format!("{}", dir.path("python3*/site-packages/libtpu/libtpu.so").display()),
        format!("{}", dir.path("user/libtpu/libtpu.so").display()),
        format!("scripts/libtpu-fetch.sh 1.0 {}", dir.path("cache").display()),
        "TPU_LIBRARY_PATH".to_owned(),
    ] {
        assert!(message.contains(&needle), "{needle} not in:\n{message}");
    }
    // One line per candidate.
    assert_eq!(message.lines().filter(|l| l.starts_with("  ")).count(), 3, "{message}");
}

#[test]
fn a_host_package_of_another_release_than_the_pin() {
    // Kaggle: the notebook's own libtpu is a newer release than the pin.
    let dir = Directory::new();
    let lock = lock();
    dir.package("python3.11/site-packages", "2.0", NEWER, NEWER);
    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!(found.source, Source::PythonPackage);
    // Its RECORD gives the hash: the file is not read.
    assert_eq!(found.hashed_by, HashSource::Record);
    assert_eq!(found.claimed.as_deref(), Some("2.0"));
    assert_eq!(found.release.as_ref().map(|r| r.status), Some(Status::Unvalidated));
    let warning = Policy::Warn.check(&found, &lock).unwrap().unwrap();
    assert!(
        warning.contains("libtpu 2.0 (unvalidated)")
            && warning.contains("the validated pin is 1.0")
    );
    assert!(matches!(Policy::Strict.check(&found, &lock), Err(Error::NotValidated(_))));
    assert_eq!(Policy::Off.check(&found, &lock).unwrap(), None);

    // Once the pin is fetched into the cache, it wins.
    dir.write("cache/libtpu/1.0/libtpu.so", PINNED);
    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!(found.source, Source::Cache);
    assert_eq!(Policy::Strict.check(&found, &lock).unwrap(), None);
}

#[test]
fn a_build_the_lock_does_not_know() {
    let dir = Directory::new();
    let lock = lock();
    dir.package("user", "5.0", UNKNOWN, UNKNOWN);
    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!((found.release.as_ref(), found.version()), (None, Some("5.0")));
    let warning = Policy::Warn.check(&found, &lock).unwrap().unwrap();
    assert!(warning.contains("libtpu 5.0 (a build libtpu.lock does not know)"), "{warning}");
    assert!(matches!(Policy::Strict.check(&found, &lock), Err(Error::NotValidated(_))));
}

#[test]
fn hash_mismatches_are_refused_unless_the_policy_is_off() {
    let dir = Directory::new();
    let lock = lock();
    // A cached "1.0" that is not 1.0.
    let path = dir.write("cache/libtpu/1.0/libtpu.so", b"tampered!!");
    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!(found.release, None);
    assert!(found.mismatch.as_deref().unwrap().contains("named 1.0"));
    for policy in [Policy::Warn, Policy::Strict] {
        assert!(matches!(policy.check(&found, &lock), Err(Error::HashMismatch { .. })));
    }
    assert_eq!(Policy::Off.check(&found, &lock).unwrap(), None);

    // The hash file is trusted for the size and time it records...
    let meta = std::fs::metadata(&path).unwrap();
    let mtime = meta.modified().unwrap().duration_since(UNIX_EPOCH).unwrap().as_secs();
    write_hash_file(&path, &sha(PINNED), meta.len(), mtime).unwrap();
    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!((found.hashed_by, found.version()), (HashSource::HashFile, Some("1.0")));
    // ...unless TPU_LIBTPU_VERIFY=full asks for the file to be read.
    let full = probe(&dir, &[("TPU_LIBTPU_VERIFY", Path::new("full"))]);
    let found = resolve(&full, &lock).unwrap();
    assert_eq!(found.hashed_by, HashSource::Full);
    assert!(found.mismatch.is_some());

    // A hash file for another size is stale: the file is hashed again.
    write_hash_file(&path, &sha(PINNED), meta.len() + 1, mtime).unwrap();
    assert_eq!(resolve(&probe(&dir, &[]), &lock).unwrap().hashed_by, HashSource::Full);
}

#[test]
fn a_package_that_differs_from_its_record() {
    let dir = Directory::new();
    let lock = lock();
    // Same size as 1.0's file, other bytes; RECORD promises 1.0.
    dir.package("user", "1.0", b"libtpu 1.X", PINNED);
    let found = resolve(&probe(&dir, &[]), &lock).unwrap();
    assert_eq!((found.hashed_by, found.version()), (HashSource::Record, Some("1.0")));
    let full = probe(&dir, &[("TPU_LIBTPU_VERIFY", Path::new("full"))]);
    let found = resolve(&full, &lock).unwrap();
    assert!(found.mismatch.as_deref().unwrap().contains("of its RECORD"), "{found:?}");
    assert!(matches!(Policy::Warn.check(&found, &lock), Err(Error::HashMismatch { .. })));
    let bad = probe(&dir, &[("TPU_LIBTPU_VERIFY", Path::new("sometimes"))]);
    assert!(matches!(resolve(&bad, &lock), Err(Error::BadVariable { .. })));
}

#[test]
fn a_cached_copy_gets_a_hash_file_once_hashed() {
    let dir = Directory::new();
    let lock = lock();
    dir.write("cache/libtpu/1.0/libtpu.so", PINNED);
    assert_eq!(resolve(&probe(&dir, &[]), &lock).unwrap().hashed_by, HashSource::Full);
    let text = std::fs::read_to_string(dir.path("cache/libtpu/1.0/libtpu.so.sha256")).unwrap();
    assert!(text.starts_with(&hex(&sha(PINNED))), "{text}");
    assert_eq!(resolve(&probe(&dir, &[]), &lock).unwrap().hashed_by, HashSource::HashFile);
}

#[test]
fn broken_releases_are_refused_whatever_the_policy() {
    let dir = Directory::new();
    let lock = lock();
    let path = dir.write("elsewhere/libtpu.so", BROKEN);
    let found = resolve(&probe(&dir, &[("TPU_LIBRARY_PATH", &path)]), &lock).unwrap();
    for policy in [Policy::Warn, Policy::Strict, Policy::Off] {
        let error = policy.check(&found, &lock).unwrap_err();
        assert!(matches!(&error, Error::Broken { version, .. } if version == "3.0"), "{error}");
        assert!(error.to_string().contains("a note"));
    }
}

#[test]
fn policies_and_cache_directories_come_from_the_environment() {
    assert_eq!(Policy::from_env(&env(&[])).unwrap(), Policy::Warn);
    assert_eq!(Policy::from_env(&env(&[("TPU_LIBTPU_POLICY", "strict")])).unwrap(), Policy::Strict);
    assert_eq!(Policy::from_env(&env(&[("TPU_LIBTPU_POLICY", "off")])).unwrap(), Policy::Off);
    assert!(Policy::from_env(&env(&[("TPU_LIBTPU_POLICY", "loose")])).is_err());

    let home = [("HOME", "/home/u")];
    assert_eq!(Probe::new(env(&home)).cache, Some("/home/u/.cache/tpu-rs".into()));
    let xdg = [("HOME", "/home/u"), ("XDG_CACHE_HOME", "/x")];
    assert_eq!(Probe::new(env(&xdg)).cache, Some("/x/tpu-rs".into()));
    let all = [("HOME", "/home/u"), ("XDG_CACHE_HOME", "/x"), ("TPU_LIBTPU_HOME", "/t")];
    let probe = Probe::new(env(&all));
    assert_eq!(probe.cache, Some("/t".into()));
    assert_eq!(probe.cached("0.0.50"), Some("/t/libtpu/0.0.50/libtpu.so".into()));
    assert_eq!(Probe::new(env(&[])).cache, None);
    let venv = Probe::new(env(&[("VIRTUAL_ENV", "/v"), ("HOME", "/h")]));
    assert_eq!(venv.python_dirs.first(), Some(&PathBuf::from("/v/lib/python3*/site-packages")));
    assert_eq!(
        venv.python_dirs.last(),
        Some(&PathBuf::from("/h/.local/lib/python3*/site-packages"))
    );
}

#[test]
fn the_pjrt_api_follows_xlas_rule() {
    let dir = Directory::new();
    let lock = lock();
    let path = dir.write("libtpu.so", PINNED);
    let found = identify(&path, Source::Explicit, &lock, Verify::Cheap).unwrap();
    let header = (0, 117);
    let default = env(&[]);
    // An older or newer minor of the same major works, as XLA accepts it.
    for minor in [29, 116, 117, 118] {
        check_api(&found, (0, minor), header, &default).unwrap();
    }
    for api in [(0, 28), (1, 117), (-1, 0)] {
        assert!(matches!(
            check_api(&found, api, header, &default),
            Err(Error::IncompatibleApi { .. })
        ));
    }
    for off in ["false", "0", "nonsense"] {
        let exact = env(&[("ENABLE_PJRT_COMPATIBILITY", off)]);
        assert!(check_api(&found, (0, 116), header, &exact).is_err(), "{off}");
        check_api(&found, (0, 117), header, &exact).unwrap();
    }
    check_api(&found, (0, 116), header, &env(&[("ENABLE_PJRT_COMPATIBILITY", "true")])).unwrap();
}
