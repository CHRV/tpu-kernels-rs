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

use burn_backend::{Backend, DType, TensorData};
use burn_tpu::{TpuDevice, take_checked_programs};

// `ready` and `verify` are the tests' own.
#[path = "../../tests/common/mod.rs"]
mod common;

pub(crate) use common::ready;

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
    let values: Vec<f32> =
        hashed(rows * columns, seed).map(|h| (h % 4001) as f32 / 1000.0 - 2.0).collect();
    TensorData::new(values, [rows, columns])
}

/// `data` stored as `bf16`, as Burn keeps a `bf16` tensor.
pub(crate) fn bf16(data: TensorData) -> TensorData {
    data.convert_dtype(DType::BF16)
}

/// `count` pseudo-random `u32`s of `seed` (a multiplicative hash of the
/// index), the same on every run and backend.
pub(crate) fn hashed(count: usize, seed: u32) -> impl Iterator<Item = u32> {
    (0..count as u32)
        .map(move |i| i.wrapping_mul(2_654_435_761).wrapping_add(seed.wrapping_mul(40_503)))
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

/// Tolerance of powers (`math.powf`, measured within 4.3e-6 on a v5e, and
/// products of many factors), whose error grows with the exponent.
pub(crate) const POWER: f64 = 1e-3;

/// Tolerance of statistics of random draws (`random.rs`): the two backends
/// draw different numbers, so their means and variances over 4096 draws
/// differ by a few standard errors (0.02 to 0.1 in these cases), and the
/// tolerance is `0.1` relative to the magnitude plus `0.1` absolute.
pub(crate) const RANDOM: f64 = 0.1;

/// The cases of the functions named, each generic over the backend:
/// `fn name<B: Backend>(device: &B::Device) -> Vec<TensorData>`, with
/// `name = tolerance` for float results less exact than [`EXACT`].
macro_rules! case_list {
    ($($name:ident $(= $tolerance:expr)?),* $(,)?) => {
        pub(crate) fn cases() -> Vec<$crate::Case> {
            vec![$((
                stringify!($name),
                None$(.or(Some($tolerance)))?.unwrap_or($crate::EXACT),
                || $name::<burn_tpu::Tpu>(&$crate::device()),
                || $name::<burn_flex::Flex>(&burn_flex::FlexDevice),
            )),*]
        }
    };
}

// One file of cases per file of `src/lower`.
mod activation;
mod base;
mod float;
mod int;
mod logic;
mod module;
mod numeric;
mod random;

fn cases() -> Vec<Case> {
    [
        numeric::cases(),
        base::cases(),
        float::cases(),
        int::cases(),
        logic::cases(),
        activation::cases(),
        module::cases(),
        random::cases(),
    ]
    .concat()
}

/// The device the `Tpu` side of the cases runs on.
pub(crate) fn device() -> TpuDevice {
    if std::env::args().any(|a| a == "--check") { TpuDevice::Check(0) } else { TpuDevice::Tpu(0) }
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
        let programs = take_checked_programs();
        common::verify(&programs);
        println!("{} programs verified", programs.len());
    }
    if failures > 0 {
        println!("{failures} failed");
        std::process::exit(1);
    }
}
