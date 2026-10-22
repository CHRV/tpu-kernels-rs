//! `int8[128, 128] x int8[128, 128] -> int32[128, 128]` on the MXU, as in
//! `reference/mosaic/int8_dot.*`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{DType, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, TensorSpec, spec};

const N: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("int8_dot")
        .input(OperandSpec::vmem(spec::s8([N, N])))
        .input(OperandSpec::vmem(spec::s8([N, N])))
        .output(OperandSpec::vmem(TensorSpec::new(DType::S32, [N, N])))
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
    let a: Vec<i8> = (0..n * n).map(|i| (((i * 5 + 2) % 255) as i32 - 127) as i8).collect();
    let b: Vec<i8> = (0..n * n).map(|i| (((i * 3 + 1) % 200) as i32 - 100) as i8).collect();
    let mut expected = vec![0.0f32; n * n];
    for row in 0..n {
        for col in 0..n {
            let sum: i32 =
                (0..n).map(|k| i32::from(a[row * n + k]) * i32::from(b[k * n + col])).sum();
            expected[row * n + col] = sum as f32;
        }
    }
    match (HostArray::s8([N, N], &a), HostArray::s8([N, N], &b)) {
        (Ok(a), Ok(b)) => common::drive(&kernel, &[a, b], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
