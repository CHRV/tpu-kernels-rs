//! The lock agrees with the pins written elsewhere in the repository. This
//! test reads them and changes nothing: fix whichever side is out of date.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use tpu_libtpu::Lock;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read(relative: &str) -> String {
    std::fs::read_to_string(root().join(relative)).unwrap_or_else(|e| panic!("{relative}: {e}"))
}

/// Every text file under `relative`, recursively.
fn files(relative: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root().join(relative)];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push(path);
            }
        }
    }
    out
}

#[test]
fn the_exported_mosaic_version_is_the_locks() {
    // Read as text: a dependency on mosaic-export would pull pliron into a leaf.
    let source = read("crates/mosaic-export/src/lib.rs");
    let line = source.lines().find(|l| l.contains("pub const DEFAULT_VERSION: i64 =")).unwrap();
    let value: i64 = line.rsplit('=').next().unwrap().trim().trim_end_matches(';').parse().unwrap();
    assert_eq!(value, Lock::embedded().unwrap().mosaic_version, "{line}");
}

#[test]
fn the_jax_of_the_verifier_is_the_locks() {
    let requirements = read("tools/mosaic/requirements.txt");
    let pin = requirements.lines().find_map(|l| l.trim().strip_prefix("jax==")).unwrap();
    assert_eq!(pin, Lock::embedded().unwrap().jax);
}

#[test]
fn every_libtpu_pin_in_scripts_and_tools_is_the_locks() {
    let lock = Lock::embedded().unwrap();
    let mut seen = 0;
    for path in files("scripts").into_iter().chain(files("tools")) {
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        for (at, _) in text.match_indices("libtpu==") {
            let version: String = text[at + "libtpu==".len()..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '.')
                .collect();
            assert_eq!(version, lock.pinned, "{}", path.display());
            seen += 1;
        }
    }
    // None at all is fine: the scripts may fetch through the lock instead.
    eprintln!("{seen} libtpu== pins checked");
}

#[test]
fn the_evidence_names_examples_that_exist() {
    let examples: Vec<String> = std::fs::read_dir(root().join("crates"))
        .unwrap()
        .flatten()
        .filter_map(|krate| std::fs::read_dir(krate.path().join("examples")).ok())
        .flat_map(|dir| dir.flatten())
        .map(|e| e.path().file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    for release in &Lock::embedded().unwrap().releases {
        for name in &release.evidence {
            assert!(examples.contains(name), "{}: no example {name}", release.version);
        }
    }
}

#[test]
fn the_fetch_script_reads_the_embedded_lock() {
    // The script greps the lock at the root; the crate embeds the same file.
    assert_eq!(read("libtpu.lock"), tpu_libtpu::LOCK_TEXT);
}
