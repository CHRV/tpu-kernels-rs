//! What the tests share: running Burn's operations on two backends, reading
//! tensors, verifying the programs of the check device.

#![allow(dead_code)]
#![allow(clippy::expect_used)]

use std::future::Future;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use burn_backend::TensorData;

/// The output of a future that is ready at once, as every read of these
/// backends is.
pub fn ready<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("the backend's read is not ready"),
    }
}

/// The workspace's root.
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Verifies StableHLO programs and the Mosaic of each of their kernels with
/// `tools/mosaic/check_hlo.py` (jaxlib's verifiers, no TPU). Skipped, with a
/// note, when `.venv-jax` is missing (`scripts/setup-jax.sh` makes it).
pub fn verify(programs: &[String]) {
    assert!(!programs.is_empty(), "no program to verify");
    let python = root().join(".venv-jax/bin/python");
    if !python.exists() {
        eprintln!("note: {} is missing; programs not verified", python.display());
        return;
    }
    let mut child = Command::new(python)
        .arg("-I")
        .arg(root().join("tools/mosaic/check_hlo.py"))
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("cannot run check_hlo.py");
    let text = programs.join("\n");
    child.stdin.take().expect("stdin").write_all(text.as_bytes()).expect("write programs");
    let output = child.wait_with_output().expect("check_hlo.py");
    assert!(
        output.status.success(),
        "check_hlo.py refused the programs:\n{}\n{}\n{text}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

/// `data` as `f32` values.
pub fn floats(data: &TensorData) -> Vec<f32> {
    data.try_to_vec::<f32>().expect("f32 data")
}
