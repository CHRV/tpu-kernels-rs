//! `bf16[128, 128] x bf16[128, 128] -> f32[128, 128]` on the MXU, with
//! inputs and output of different element types.
//!
//! Inputs are small integers, exact in bfloat16, so the f32 result is exact.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const N: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let input = spec::bf16([N, N]);
    Kernel::builder("bf16_matmul")
        .input(OperandSpec::vmem(input.clone()))
        .input(OperandSpec::vmem(input))
        .output(OperandSpec::vmem(spec::f32([N, N])))
        .build(|k, args| {
            let (a, b, out) = (args.input(0)?, args.input(1)?, args.output(0)?);
            let (a, b) = (k.load(&a)?, k.load(&b)?);
            let product = k.dot(a, b)?;
            k.store(&out, product)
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
    let n = N as usize;
    let a: Vec<f32> = (0..n * n).map(|i| ((i * 5 + 2) % 7) as f32 - 3.0).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i * 3 + 1) % 5) as f32 - 2.0).collect();
    let mut expected = vec![0.0f32; n * n];
    for row in 0..n {
        for inner in 0..n {
            let lhs = a[row * n + inner];
            for col in 0..n {
                expected[row * n + col] += lhs * b[inner * n + col];
            }
        }
    }
    match (HostArray::bf16([N, N], &a), HostArray::bf16([N, N], &b)) {
        (Ok(a), Ok(b)) => common::drive(&kernel, &[a, b], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
