//! More elementwise math on `f32[8, 128]`, one output per function (the
//! operations of `reference/mosaic/more_math.*`): sin, cos, tan, floor, ceil,
//! round (halves to even), erf, log1p, pow and atan2.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec, Tile};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

type HostFn = fn(f32, f32) -> f32;

/// `erf` on the host (Rust's standard library has none): Abramowitz and
/// Stegun 7.1.26, within 1.5e-7, in `f64`.
fn erf(x: f32) -> f32 {
    let x = f64::from(x);
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736
                + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let value = 1.0 - poly * (-x * x).exp();
    (if x < 0.0 { -value } else { value }) as f32
}

/// Host versions of the kernel's functions of `(x, y)`, in output order, with
/// the tolerance of each. Rounding is exact; the transcendentals are
/// approximated by the TPU: on a v5e, sin, cos and atan2 are within 1.2e-7,
/// tan 2.4e-7, erf 1.8e-7, pow 4.3e-6 and log1p 6.9e-5 (as log).
const FUNCTIONS: [(HostFn, f32); 10] = [
    (|x, _| x.sin(), 1e-5),
    (|x, _| x.cos(), 1e-5),
    (|x, _| x.tan(), 1e-4),
    (|x, _| x.floor(), 0.0),
    (|x, _| x.ceil(), 0.0),
    (|x, _| (2.5 * x).round_ties_even(), 0.0),
    (|x, _| erf(x), 1e-5),
    (|_, y| y.ln_1p(), 1e-4),
    (|x, y| y.powf(x), 1e-4),
    (|x, y| x.atan2(y), 1e-5),
];

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    let mut kernel = Kernel::builder("more_math")
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(t.clone()));
    for _ in 0..FUNCTIONS.len() {
        kernel = kernel.output(OperandSpec::vmem(t.clone()));
    }
    kernel.build(|k, args| {
        let x = k.load(&args.input(0)?)?;
        let y = k.load(&args.input(1)?)?;
        let scale = k.splat(2.5, x)?;
        let scaled = k.mul(x, scale)?;
        let results: [Tile; 10] = [
            k.sin(x)?,
            k.cos(x)?,
            k.tan(x)?,
            k.floor(x)?,
            k.ceil(x)?,
            k.round_even(scaled)?,
            k.erf(x)?,
            k.log1p(y)?,
            k.powf(y, x)?,
            k.atan2(x, y)?,
        ];
        for (i, result) in results.into_iter().enumerate() {
            k.store(&args.output(i)?, result)?;
        }
        Ok(())
    })
}

fn main() -> ExitCode {
    let kernel = match build_kernel() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    // `x` in [-1.2, 1.2] (away from the poles of tan), in steps of 1/40 so
    // that `2.5 x` hits halves exactly; `y` in [0.5, 2.0], positive for log1p
    // and as the base of pow.
    let count = (ROWS * COLS) as usize;
    let x: Vec<f32> = (0..count).map(|i| -1.2 + (i % 97) as f32 * 0.025).collect();
    let y: Vec<f32> = (0..count).map(|i| 0.5 + (i % 61) as f32 * 0.025).collect();
    let expected: Vec<(Vec<f32>, f32)> = FUNCTIONS
        .iter()
        .map(|&(f, tolerance)| (x.iter().zip(&y).map(|(&a, &b)| f(a, b)).collect(), tolerance))
        .collect();
    let expected: Vec<(&[f32], f32)> = expected.iter().map(|(v, t)| (v.as_slice(), *t)).collect();
    match (HostArray::f32([ROWS, COLS], &x), HostArray::f32([ROWS, COLS], &y)) {
        (Ok(x), Ok(y)) => common::drive(&kernel, &[x, y], &expected),
        _ => ExitCode::FAILURE,
    }
}
