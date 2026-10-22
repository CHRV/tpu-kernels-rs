//! `out = x * y + 2` on `f32[8, 128]`, whole arrays in VMEM.
//!
//! ```text
//! cargo run -p tpu-runtime --example elementwise -- --emit
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example elementwise
//! ```

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("mul_add")
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x, y, out) = (args.input(0)?, args.input(1)?, args.output(0)?);
            let (x, y) = (k.load(&x)?, k.load(&y)?);
            let xy = k.mul(x, y)?;
            let two = k.splat(2.0, xy)?;
            let result = k.add(xy, two)?;
            k.store(&out, result)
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
    let n = (ROWS * COLS) as usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let y: Vec<f32> = (0..n).map(|i| (i % 7) as f32 - 3.0).collect();
    let expected: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a * b + 2.0).collect();
    let dims = [ROWS, COLS];
    match (HostArray::f32(dims, &x), HostArray::f32(dims, &y)) {
        (Ok(x), Ok(y)) => common::drive(&kernel, &[x, y], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
