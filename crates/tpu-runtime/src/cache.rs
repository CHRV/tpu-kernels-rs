//! Compilation cache identity and concurrent, atomic publication.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;

fn extend(mut hash: u128, bytes: &[u8]) -> u128 {
    for &byte in bytes {
        hash ^= u128::from(byte);
        hash = hash.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013b);
    }
    hash
}

/// Length-delimited FNV-1a; cache keys are not a security boundary.
pub(super) fn key(parts: &[&[u8]]) -> u128 {
    parts
        .iter()
        .fold(OFFSET, |hash, part| extend(extend(hash, &(part.len() as u64).to_le_bytes()), part))
}

pub(super) fn identity(library: &OsStr, kinds: &[String], version: (i32, i32)) -> io::Result<u128> {
    if kinds.is_empty() || kinds.iter().any(String::is_empty) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "missing device kind"));
    }
    let mut file = File::open(library)?;
    let mut hash = OFFSET;
    let mut bytes = [0u8; 64 * 1024];
    loop {
        let count = file.read(&mut bytes)?;
        if count == 0 {
            break;
        }
        hash = extend(hash, &bytes[..count]);
    }
    let mut identity = key(&[
        b"tpu-runtime-cache-v2",
        &hash.to_le_bytes(),
        &version.0.to_le_bytes(),
        &version.1.to_le_bytes(),
    ]);
    for kind in kinds {
        identity = key(&[&identity.to_le_bytes(), kind.as_bytes()]);
    }
    Ok(identity)
}

/// Each writer owns a different inode in the destination directory. Only a
/// closed, complete file is renamed, so readers see either complete version.
pub(super) fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let (partial, mut file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let partial =
            path.with_extension(format!("{}-{timestamp}-{id}.partial", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&partial) {
            Ok(file) => break (partial, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    };
    let result = file.write_all(bytes);
    drop(file);
    let result = result.and_then(|()| std::fs::rename(&partial, path));
    if result.is_err() {
        let _ = std::fs::remove_file(partial);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Directory(std::path::PathBuf);
    impl Directory {
        fn new() -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let dir = std::env::temp_dir().join(format!(
                "tpu-cache-test-{}-{}-{}",
                std::process::id(),
                SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn identity_changes_with_plugin_contents_api_and_hardware() {
        let dir = Directory::new();
        let path = dir.0.join("libtpu.so");
        std::fs::write(&path, b"plugin one").unwrap();
        let original = identity(path.as_os_str(), &["v5e".into()], (0, 116)).unwrap();
        assert_eq!(original, identity(path.as_os_str(), &["v5e".into()], (0, 116)).unwrap());
        assert_ne!(original, identity(path.as_os_str(), &["v6e".into()], (0, 116)).unwrap());
        assert_ne!(original, identity(path.as_os_str(), &["v5e".into()], (0, 117)).unwrap());
        assert_ne!(
            original,
            identity(path.as_os_str(), &["v5e".into(), "v5e".into()], (0, 116)).unwrap()
        );
        std::fs::write(&path, b"plugin two").unwrap();
        assert_ne!(original, identity(path.as_os_str(), &["v5e".into()], (0, 116)).unwrap());
        assert!(identity(dir.0.join("missing").as_os_str(), &[], (0, 116)).is_err());
    }

    #[test]
    fn concurrent_writers_publish_only_complete_files() {
        let dir = Directory::new();
        let path = dir.0.join("program.pjrt");
        write_atomic(&path, &vec![0u8; 128 * 1024]).unwrap();
        let barrier = std::sync::Barrier::new(9);
        std::thread::scope(|scope| {
            for i in 1..=8u8 {
                let path = &path;
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    for _ in 0..8 {
                        write_atomic(path, &vec![i; 128 * 1024]).unwrap();
                    }
                });
            }
            barrier.wait();
            for _ in 0..128 {
                let bytes = std::fs::read(&path).unwrap();
                assert_eq!(bytes.len(), 128 * 1024);
                assert!(bytes.iter().all(|&b| b == bytes[0]));
            }
        });
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
    }

    #[test]
    fn failed_publication_cleans_up_partial_files() {
        let dir = Directory::new();
        let target = dir.0.join("directory");
        std::fs::create_dir(&target).unwrap();
        assert!(write_atomic(&target, b"data").is_err());
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
    }
}
