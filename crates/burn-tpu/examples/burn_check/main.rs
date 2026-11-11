//! Burn's operations on a TPU against `burn-flex`, Burn's CPU backend.
//!
//! Usage: `burn_check [--check] [NAME...]`. Each case is a function generic
//! over the backend; it runs on `Tpu` (core 0, `TPU_LIBRARY_PATH`) and on
//! `Flex`, and the results must agree (floats within `1e-5` relative and
//! absolute, integers and booleans exactly). With `--check`, the cases run
//! on `TpuDevice::Check` instead: the programs are built and verified
//! (`tools/mosaic/check_hlo.py`), without a TPU and without comparing
//! values. Arguments name the cases to run (all by default).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::io::Write;
use std::process::{Command, Stdio};
use std::task::{Context, Poll, Waker};

use burn_backend::{Backend, TensorData};
use burn_tpu::{TpuDevice, take_checked_programs};

/// The output of a future that is ready at once.
pub(crate) fn ready<T>(future: impl Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    match future.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("the backend's read is not ready"),
    }
}

pub(crate) fn float<B: Backend>(t: B::FloatTensorPrimitive) -> TensorData {
    ready(B::float_into_data(t)).expect("float read")
}

pub(crate) fn int<B: Backend>(t: B::IntTensorPrimitive) -> TensorData {
    ready(B::int_into_data(t)).expect("int read")
}

pub(crate) fn boolean<B: Backend>(t: B::BoolTensorPrimitive) -> TensorData {
    ready(B::bool_into_data(t)).expect("bool read")
}

/// A `[rows, columns]` float matrix of values in about `[-2, 2]`, the same
/// on every backend.
pub(crate) fn matrix(rows: usize, columns: usize, seed: u32) -> TensorData {
    let values: Vec<f32> = (0..rows * columns)
        .map(|i| {
            let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40_503));
            (h % 4001) as f32 / 1000.0 - 2.0
        })
        .collect();
    TensorData::new(values, [rows, columns])
}

/// A case: its name, and its results on `Tpu` and on `Flex`.
pub(crate) type Case = (&'static str, f64, fn() -> Vec<TensorData>, fn() -> Vec<TensorData>);

/// Tolerance of float results, relative and absolute, unless a case says
/// otherwise.
pub(crate) const EXACT: f64 = 1e-5;

/// Tolerance of results of the TPU's transcendental functions, which
/// approximate: on a v5e, log is within 6.9e-5, tanh 4.4e-5, erf 1.8e-7
/// (`examples/unary_math`, `examples/more_math` of tpu-runtime).
pub(crate) const TRANSCENDENTAL: f64 = 2e-4;

/// Tolerance of powers computed as `exp(p ln x)`, whose error grows with `p`.
pub(crate) const POWER: f64 = 1e-3;

/// The cases of the functions named, each generic over the backend:
/// `fn name<B: Backend>(device: &B::Device) -> Vec<TensorData>`, with
/// `name = tolerance` for float results less exact than [`EXACT`].
macro_rules! case_list {
    ($($name:ident $(= $tolerance:expr)?),* $(,)?) => {
        pub(crate) fn cases() -> Vec<$crate::Case> {
            vec![$((
                stringify!($name),
                {
                    #[allow(unused_variables)]
                    let tolerance = $crate::EXACT;
                    $(let tolerance = $tolerance;)?
                    tolerance
                },
                || $name::<burn_tpu::Tpu>(&$crate::device()),
                || $name::<burn_flex::Flex>(&burn_flex::FlexDevice),
            )),*]
        }
    };
}
pub(crate) use case_list;

// One file of cases per file of `src/lower`.
mod activation;
mod base;
mod float;
mod int;
mod logic;
mod module;
mod numeric;

fn cases() -> Vec<Case> {
    [
        numeric::cases(),
        base::cases(),
        float::cases(),
        int::cases(),
        logic::cases(),
        activation::cases(),
        module::cases(),
    ]
    .concat()
}

/// The device the `Tpu` side of the cases runs on.
pub(crate) fn device() -> TpuDevice {
    if std::env::args().any(|a| a == "--check") { TpuDevice::Check } else { TpuDevice::Tpu(0) }
}

/// Whether `a` and `b` hold the same values, floats within `tolerance`
/// (relative and absolute).
fn agree(a: &TensorData, b: &TensorData, tolerance: f64) -> Result<(), String> {
    if a.shape() != b.shape() {
        return Err(format!("shapes {:?} and {:?}", a.shape(), b.shape()));
    }
    let (x, y): (Vec<f64>, Vec<f64>) = (a.iter::<f64>().collect(), b.iter::<f64>().collect());
    let exact = !a.dtype().is_float();
    for (i, (p, q)) in x.iter().zip(&y).enumerate() {
        let close = if exact { p == q } else { (p - q).abs() <= tolerance * (1.0 + q.abs()) };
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
    for (name, tolerance, tpu, flex) in cases() {
        if !wanted.is_empty() && !wanted.iter().any(|w| w == name) {
            continue;
        }
        let results = tpu();
        if check {
            println!("{name}: built");
            continue;
        }
        let expected = flex();
        let verdict = results.iter().zip(&expected).enumerate().try_for_each(|(k, (r, e))| {
            agree(r, e, tolerance).map_err(|m| format!("result {k}: {m}"))
        });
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
