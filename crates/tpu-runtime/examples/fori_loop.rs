//! A loop carrying a tile and a scalar: `out = sum(x * i for i in 0..4) + 4`,
//! that is `6 * x + 4`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("loop_sum")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.output(0)?);
            let zeros = k.zeros_like(&x_ref)?;
            let count = k.constant(0);
            let (sum, count) = k.fori_loop(0, 4, (zeros, count), |k, i, (sum, count)| {
                let x = k.load(&x_ref)?;
                let scale = k.broadcast(i, x)?;
                let term = k.mul(x, scale)?;
                Ok((k.add(sum, term)?, k.iadd(count, 1)))
            })?;
            let count = k.broadcast(count, sum)?;
            let result = k.add(sum, count)?;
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
    let x: Vec<f32> = (0..n).map(|i| (i % 13) as f32 - 6.0).collect();
    let expected: Vec<f32> = x.iter().map(|v| 6.0 * v + 4.0).collect();
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
