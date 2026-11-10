//! Burn's operations on a TPU against `burn-flex`, Burn's CPU backend.
//!
//! Usage: `burn_check [--check] [NAME...]`. Each case is a function generic
//! over the backend; it runs on `Tpu` (core 0, `TPU_LIBRARY_PATH`) and on
//! `Flex`, and the results must agree (floats within `1e-5` relative and
//! absolute, integers and booleans exactly). With `--check`, the cases run
//! on `TpuDevice::Check` instead: the programs are built and verified
//! (`tools/mosaic/check_hlo.py`), without a TPU and without comparing
//! values. Names select cases by substring.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::io::Write;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use burn_backend::{Backend, BoolStore, TensorData};
use burn_flex::{Flex, FlexDevice};
use burn_tpu::{Tpu, TpuDevice, take_checked_programs};

/// The output of a future that is ready at once.
fn ready<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("the backend's read is not ready"),
    }
}

fn float<B: Backend>(t: B::FloatTensorPrimitive) -> TensorData {
    ready(B::float_into_data(t)).expect("float read")
}

fn int<B: Backend>(t: B::IntTensorPrimitive) -> TensorData {
    ready(B::int_into_data(t)).expect("int read")
}

fn boolean<B: Backend>(t: B::BoolTensorPrimitive) -> TensorData {
    ready(B::bool_into_data(t)).expect("bool read")
}

/// A `[rows, columns]` float matrix of values in about `[-2, 2]`, the same
/// on every backend.
fn matrix(rows: usize, columns: usize, seed: u32) -> TensorData {
    let values: Vec<f32> = (0..rows * columns)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40_503));
            (h % 4001) as f32 / 1000.0 - 2.0
        })
        .collect();
    TensorData::new(values, [rows, columns])
}

/// The cases: a name and a function of the backend giving its results.
macro_rules! cases {
    ($($name:ident),* $(,)?) => {
        fn cases() -> Vec<(&'static str, fn() -> Vec<TensorData>, fn() -> Vec<TensorData>)> {
            vec![$((stringify!($name), || $name::<Tpu>(&device()), || $name::<Flex>(&FlexDevice))),*]
        }
    };
}

cases!(exp, add_broadcast, add_scalar, sums, max_min_dim, lower, matmul, matmul_batched, int_add);

fn exp<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    vec![float::<B>(B::float_exp(B::float_from_data(matrix(5, 300, 1), d)))]
}

fn add_broadcast<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(4, 7, 2), d);
    let row = B::float_from_data(matrix(1, 7, 3), d);
    vec![float::<B>(B::float_add(x, row))]
}

fn add_scalar<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    vec![float::<B>(B::float_add_scalar(B::float_from_data(matrix(3, 3, 4), d), 0.75.into()))]
}

fn sums<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(33, 1000, 5), d);
    vec![
        float::<B>(B::float_sum_dim(x.clone(), 1)),
        float::<B>(B::float_sum_dim(x.clone(), 0)),
        float::<B>(B::float_sum(x)),
    ]
}

fn max_min_dim<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(9, 130, 6), d);
    vec![float::<B>(B::float_max_dim(x.clone(), 1)), float::<B>(B::float_min_dim(x, 0))]
}

fn lower<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(6, 6, 7), d);
    let y = B::float_from_data(matrix(6, 6, 8), d);
    vec![boolean::<B>(B::float_lower(x, y, BoolStore::Native))]
}

fn matmul<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(37, 300, 9), d);
    let w = B::float_from_data(matrix(300, 129, 10), d);
    vec![float::<B>(B::float_matmul(x, w))]
}

fn matmul_batched<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_reshape(B::float_from_data(matrix(6, 20, 11), d), [3, 2, 20].into());
    let w = B::float_reshape(B::float_from_data(matrix(20, 5, 12), d), [1, 20, 5].into());
    vec![float::<B>(B::float_matmul(x, w))]
}

fn int_add<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let n = B::int_from_data(TensorData::from([[3i32, -4, 5], [7, 0, -9]]), d);
    let m = B::int_from_data(TensorData::from([[10i32, 20, 30]]), d);
    vec![int::<B>(B::int_add(n, m))]
}

/// The device the `Tpu` side of the cases runs on.
fn device() -> TpuDevice {
    if std::env::args().any(|a| a == "--check") { TpuDevice::Check } else { TpuDevice::Tpu(0) }
}

/// Whether `a` and `b` hold the same values, floats within `1e-5`.
fn agree(a: &TensorData, b: &TensorData) -> Result<(), String> {
    if a.shape() != b.shape() {
        return Err(format!("shapes {:?} and {:?}", a.shape(), b.shape()));
    }
    let (x, y): (Vec<f64>, Vec<f64>) = (a.iter::<f64>().collect(), b.iter::<f64>().collect());
    let exact = !a.dtype().is_float();
    for (i, (p, q)) in x.iter().zip(&y).enumerate() {
        let close = if exact { p == q } else { (p - q).abs() <= 1e-5 + 1e-5 * q.abs() };
        if !close {
            return Err(format!("element {i}: {p} against {q}"));
        }
    }
    Ok(())
}

fn main() {
    let check = std::env::args().any(|a| a == "--check");
    let wanted: Vec<String> = std::env::args().skip(1).filter(|a| !a.starts_with("--")).collect();
    let mut failures = 0;
    for (name, tpu, flex) in cases() {
        if !wanted.is_empty() && !wanted.iter().any(|w| name.contains(w.as_str())) {
            continue;
        }
        let results = tpu();
        if check {
            println!("{name}: built");
            continue;
        }
        let expected = flex();
        let verdict = results
            .iter()
            .zip(&expected)
            .enumerate()
            .try_for_each(|(k, (r, e))| agree(r, e).map_err(|m| format!("result {k}: {m}")));
        match verdict {
            Ok(()) => println!("{name}: ok"),
            Err(message) => {
                failures += 1;
                println!("{name}: FAILED, {message}");
            }
        }
    }
    if check {
        verify(&take_checked_programs());
    }
    if failures > 0 {
        println!("{failures} failed");
        std::process::exit(1);
    }
}

/// Verifies programs with `tools/mosaic/check_hlo.py` (`.venv-jax`).
fn verify(programs: &[String]) {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut child = Command::new(root.join(".venv-jax/bin/python"))
        .arg("-I")
        .arg(root.join("tools/mosaic/check_hlo.py"))
        .arg("-")
        .stdin(Stdio::piped())
        .spawn()
        .expect("cannot run check_hlo.py (scripts/setup-jax.sh makes .venv-jax)");
    child.stdin.take().unwrap().write_all(programs.join("\n").as_bytes()).unwrap();
    assert!(child.wait().unwrap().success(), "check_hlo.py refused a program");
    println!("{} programs verified", programs.len());
}
