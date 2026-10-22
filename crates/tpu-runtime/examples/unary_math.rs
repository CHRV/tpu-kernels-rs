//! Elementwise math on `f32[8, 128]`, one output per function (as in
//! `reference/mosaic/unary_math.*`): exp, log, sqrt, rsqrt, tanh, abs,
//! negation and `where(x > 1, x, 0)`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Comparison, Kernel, KernelError, OperandSpec, Tile};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

type HostFn = fn(f32) -> f32;

/// Host versions of the kernel's functions, in output order, with the
/// tolerance of each. The TPU approximates transcendentals: on a v5e, Pallas
/// itself is off by 3.5e-6 for exp, 6.9e-5 for log and 4.4e-5 for tanh on
/// these inputs, and this kernel matches it.
const FUNCTIONS: [(HostFn, f32); 8] = [
    (f32::exp, 1e-5),
    (f32::ln, 1e-4),
    (f32::sqrt, 1e-6),
    (|x| 1.0 / x.sqrt(), 1e-6),
    (f32::tanh, 1e-4),
    (f32::abs, 0.0),
    (|x| -x, 0.0),
    (|x| if x > 1.0 { x } else { 0.0 }, 0.0),
];

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    let mut kernel = Kernel::builder("unary_math").input(OperandSpec::vmem(t.clone()));
    for _ in 0..FUNCTIONS.len() {
        kernel = kernel.output(OperandSpec::vmem(t.clone()));
    }
    kernel.build(|k, args| {
        let x = k.load(&args.input(0)?)?;
        let one = k.splat(1.0, x)?;
        let zero = k.splat(0.0, x)?;
        let above_one = k.compare_tiles(x, Comparison::Gt, one)?;
        let results: [Tile; 8] = [
            k.exp(x)?,
            k.log(x)?,
            k.sqrt(x)?,
            k.rsqrt(x)?,
            k.tanh(x)?,
            k.abs(x)?,
            k.neg(x)?,
            k.select_tiles(above_one, x, zero)?,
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
    // Positive, so that log, sqrt and rsqrt are defined; around 1 for the
    // select.
    let x: Vec<f32> = (0..(ROWS * COLS) as usize).map(|i| 0.25 + (i % 97) as f32 * 0.04).collect();
    let expected: Vec<(Vec<f32>, f32)> = FUNCTIONS
        .iter()
        .map(|&(f, tolerance)| (x.iter().map(|&v| f(v)).collect(), tolerance))
        .collect();
    let expected: Vec<(&[f32], f32)> = expected.iter().map(|(v, t)| (v.as_slice(), *t)).collect();
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &expected),
        Err(_) => ExitCode::FAILURE,
    }
}
