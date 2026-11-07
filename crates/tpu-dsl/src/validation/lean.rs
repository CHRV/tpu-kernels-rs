//! Invoke the pinned Lean checker on an internally generated certificate.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const CORE: &str = include_str!("../../../../formal/CompilerProof.lean");
const TOOLCHAIN: &str = include_str!("../../../../formal/lean-toolchain");
const VERSION: &str = "Lean (version 4.35.0,";
static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

/// Failure to generate or check a translation certificate. No proof is accepted.
#[derive(Debug, thiserror::Error)]
pub enum CheckError {
    /// Source or artifact outside the certificate subset.
    #[error(transparent)]
    Certificate(#[from] super::Error),
    /// The checker or its private workspace could not be used.
    #[error("Lean checker I/O: {0}")]
    Io(#[from] io::Error),
    /// The configured executable does not report the pinned Lean version.
    #[error("expected Lean 4.35.0, got: {0}")]
    Version(String),
    /// Lean rejected the core or the actual artifact's proof.
    #[error("Lean {stage} rejected: {diagnostic}")]
    Rejected {
        /// Which checking stage failed.
        stage: &'static str,
        /// Bounded diagnostic output from Lean.
        diagnostic: String,
    },
    /// A checker process exceeded its deadline and was killed and reaped.
    #[error("Lean {0} timed out")]
    Timeout(&'static str),
}

/// Checks actual Mosaic against extracted source using Lean 4.35.0.
///
/// The executable, embedded proof core and Rust extractor are trusted. This
/// invokes Lean on internally generated obligations, never on caller-supplied
/// proof scripts. It establishes the restricted model theorem documented in
/// `formal/compiler-validation.md`, not libtpu correctness or tenant isolation.
pub struct LeanChecker {
    executable: OsString,
    timeout: Duration,
    workspace: Mutex<Option<Workspace>>,
}

impl LeanChecker {
    /// Select a trusted Lean executable (often `lean` or an absolute path).
    /// Each process has a default deadline of 60 seconds.
    pub fn new(executable: impl AsRef<OsStr>) -> Self {
        Self {
            executable: executable.as_ref().to_owned(),
            timeout: Duration::from_secs(60),
            workspace: Mutex::new(None),
        }
    }

    /// Sets the deadline per Lean process, including core compilation.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Accept only if pinned Lean checks the core and this artifact's theorem.
    ///
    /// A fresh private directory contains the embedded proof library and the
    /// generated certificate. `LEAN_PATH` is replaced to avoid importing a
    /// same-named library from the ambient environment. The embedded core is
    /// compiled once per checker; each artifact's certificate is checked anew.
    /// No accepted-proof cache, user-supplied certificate or success fallback
    /// is used. Temporary files are removed when the checker is dropped.
    /// Concurrent calls on one checker are serialized.
    pub fn verify(&self, source: &str, entry: &str, mosaic: &str) -> Result<(), CheckError> {
        let candidate = super::generate_certificate(source, entry, mosaic)?;
        let mut guard = self
            .workspace
            .lock()
            .map_err(|_| io::Error::other("Lean checker workspace lock poisoned"))?;
        if guard.is_none() {
            let workspace = Workspace::new()?;
            fs::write(workspace.0.join("lean-toolchain"), TOOLCHAIN)?;
            let version = self.run(&workspace, "version", &["--version"])?;
            if !version.lines().any(|line| line.starts_with(VERSION)) {
                return Err(CheckError::Version(version));
            }
            fs::write(workspace.0.join("CompilerProof.lean"), CORE)?;
            self.run(
                &workspace,
                "core",
                &["-DwarningAsError=true", "-o", "CompilerProof.olean", "CompilerProof.lean"],
            )?;
            *guard = Some(workspace);
        }
        let workspace = guard.as_ref().ok_or_else(|| io::Error::other("no Lean workspace"))?;
        fs::write(workspace.0.join("Certificate.lean"), candidate)?;
        self.run(workspace, "certificate", &["-DwarningAsError=true", "Certificate.lean"])?;
        Ok(())
    }

    fn run(
        &self,
        workspace: &Workspace,
        stage: &'static str,
        arguments: &[&str],
    ) -> Result<String, CheckError> {
        let log_path = workspace.0.join(format!("{stage}.log"));
        let log = File::create(&log_path)?;
        let mut process = Command::new(&self.executable)
            .args(arguments)
            .current_dir(&workspace.0)
            .env("LEAN_PATH", &workspace.0)
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log)
            .spawn()?;
        let started = Instant::now();
        let status = loop {
            match process.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) if started.elapsed() < self.timeout => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                Ok(None) => {
                    let _ = process.kill();
                    let _ = process.wait();
                    return Err(CheckError::Timeout(stage));
                }
                Err(error) => {
                    let _ = process.kill();
                    let _ = process.wait();
                    return Err(error.into());
                }
            }
        };
        let mut output = Vec::new();
        File::open(log_path)?.take(65536).read_to_end(&mut output)?;
        let diagnostic = String::from_utf8_lossy(&output).into_owned();
        if !status.success()
            || diagnostic.contains("sorryAx")
            || diagnostic.contains("ofReduceBool")
        {
            return Err(CheckError::Rejected { stage, diagnostic });
        }
        Ok(diagnostic)
    }
}

/// Created atomically, with owner-only permissions on Unix; no existing path
/// is reused. Other processes with the same OS identity remain trusted.
struct Workspace(PathBuf);
impl Workspace {
    fn new() -> io::Result<Self> {
        let timestamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
        for _ in 0..32 {
            let sequence = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tpu-lean-{}-{timestamp}-{sequence}", std::process::id()));
            let mut builder = fs::DirBuilder::new();
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(io::ErrorKind::AlreadyExists, "no private Lean workspace available"))
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    const SOURCE: &str = "fn square(x: Input<16,128>, out: Output<16,128>) { \
        let v = load(x); store(out, v * v); }";

    fn artifact() -> Result<String, Box<dyn std::error::Error>> {
        // This exercises the process guard without a Lean installation. The
        // actual theorem checks live in tests/lean.rs and formal/check-compiler.sh.
        let kernel = tpu_kernel::Kernel::builder("square")
            .input(tpu_kernel::OperandSpec::vmem(tpu_types::spec::f32([16, 128])))
            .output(tpu_kernel::OperandSpec::vmem(tpu_types::spec::f32([16, 128])))
            .build(|k, args| {
                let value = k.load(&args.input(0)?)?;
                let product = k.mul(value, value)?;
                k.store(&args.output(0)?, product)
            })?;
        Ok(tpu_runtime::lower(&kernel, Default::default())?.mosaic)
    }

    fn script(workspace: &Workspace, body: &str) -> io::Result<PathBuf> {
        let path = workspace.0.join("checker");
        fs::write(&path, format!("#!/bin/sh\n{body}\n"))?;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o700))?;
        Ok(path)
    }

    #[test]
    fn missing_checker_fails_closed() -> Result<(), Box<dyn std::error::Error>> {
        let workspace = Workspace::new()?;
        let missing = workspace.0.join("not-installed");
        assert!(matches!(
            LeanChecker::new(missing).verify(SOURCE, "square", &artifact()?),
            Err(CheckError::Io(e)) if e.kind() == io::ErrorKind::NotFound
        ));
        Ok(())
    }

    #[test]
    fn successful_exit_without_a_pinned_version_is_rejected()
    -> Result<(), Box<dyn std::error::Error>> {
        let workspace = Workspace::new()?;
        let executable = script(&workspace, "exit 0")?;
        assert!(matches!(
            LeanChecker::new(executable).verify(SOURCE, "square", &artifact()?),
            Err(CheckError::Version(_))
        ));
        Ok(())
    }

    #[test]
    fn failed_core_cannot_accept_a_certificate() -> Result<(), Box<dyn std::error::Error>> {
        let workspace = Workspace::new()?;
        let executable = script(
            &workspace,
            "if [ \"$1\" = --version ]; then echo 'Lean (version 4.35.0, test)'; exit 0; fi\n\
             echo 'core failure' >&2\nexit 1",
        )?;
        assert!(matches!(
            LeanChecker::new(executable).verify(SOURCE, "square", &artifact()?),
            Err(CheckError::Rejected { stage: "core", diagnostic }) if diagnostic.contains("core failure")
        ));
        Ok(())
    }

    #[test]
    fn checker_deadline_kills_and_reaps_the_process() -> Result<(), Box<dyn std::error::Error>> {
        let workspace = Workspace::new()?;
        let executable = script(&workspace, "exec sleep 30")?;
        let started = Instant::now();
        assert!(matches!(
            LeanChecker::new(executable).with_timeout(Duration::from_millis(100)).run(
                &workspace,
                "timeout-test",
                &[]
            ),
            Err(CheckError::Timeout("timeout-test"))
        ));
        assert!(started.elapsed() < Duration::from_secs(5));
        Ok(())
    }

    #[test]
    fn private_workspace_is_removed_on_drop() -> io::Result<()> {
        let workspace = Workspace::new()?;
        let path = workspace.0.clone();
        assert_eq!(fs::metadata(&path)?.permissions().mode() & 0o777, 0o700);
        fs::write(path.join("proof"), b"test")?;
        drop(workspace);
        assert!(!path.exists());
        Ok(())
    }
}
