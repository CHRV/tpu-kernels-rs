//! Matrix products with transposed operands, as in
//! `reference/mosaic/dot_options.*`: `a @ b.T` at full `f32` precision and
//! `a.T @ b` at the default precision, and `a @ b` in three `bf16` passes
//! (`Precision.HIGH`, `reference/mosaic/dot_high.*`).

mod common;

use std::process::ExitCode;

use tpu_kernel::{ContractPrecision, DotOptions, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const N: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([N, N]);
    Kernel::builder("dot_options")
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (a, b) = (k.load(&args.input(0)?)?, k.load(&args.input(1)?)?);
            let a_bt = DotOptions {
                transpose_rhs: true,
                precision: Some(ContractPrecision::Fp32),
                ..DotOptions::default()
            };
            let product = k.dot_with(a, b, a_bt)?;
            k.store(&args.output(0)?, product)?;
            let at_b = DotOptions { transpose_lhs: true, ..DotOptions::default() };
            let product = k.dot_with(a, b, at_b)?;
            k.store(&args.output(1)?, product)?;
            let high =
                DotOptions { precision: Some(ContractPrecision::Bf16x3), ..DotOptions::default() };
            let product = k.dot_with(a, b, high)?;
            k.store(&args.output(2)?, product)
        })
}

/// Deterministic values in `[-1, 1)`.
fn pseudo_random(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

/// `[i, j] = sum_k a(i, k) * b(k, j)` in `f64`; the closures read the
/// operands in whichever layout the product needs.
fn product(a: impl Fn(usize, usize) -> f32, b: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let n = N as usize;
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let sum: f64 = (0..n).map(|k| f64::from(a(i, k)) * f64::from(b(k, j))).sum();
            out[i * n + j] = sum as f32;
        }
    }
    out
}

fn main() -> ExitCode {
    let kernel = match build_kernel() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let n = N as usize;
    let (a, b) = (pseudo_random(n * n, 7), pseudo_random(n * n, 8));
    let a_bt = product(|i, k| a[i * n + k], |k, j| b[j * n + k]);
    let at_b = product(|i, k| a[k * n + i], |k, j| b[k * n + j]);
    let high = product(|i, k| a[i * n + k], |k, j| b[k * n + j]);
    match (HostArray::f32([N, N], &a), HostArray::f32([N, N], &b)) {
        // The default precision rounds f32 operands to bf16 for one MXU pass:
        // on these inputs Pallas is off by 2.7e-2 on a v5e, like this kernel,
        // against 7e-7 at fp32 precision.
        (Ok(a), Ok(b)) => {
            common::drive(&kernel, &[a, b], &[(&a_bt, 1e-5), (&at_b, 5e-2), (&high, 1e-3)])
        }
        _ => ExitCode::FAILURE,
    }
}
