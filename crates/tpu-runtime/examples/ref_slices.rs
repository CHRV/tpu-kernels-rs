//! Loads and stores of part of a ref, as in `reference/mosaic/ref_slices.*`:
//! rows `56..64` copied to rows `0..8`, then rows `8i..8i + 8` doubled for
//! `i` in `1..8`, at an offset only known in the loop.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 64;
const COLS: i64 = 128;
const CHUNK: i64 = 8;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("ref_slices")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x, out) = (args.input(0)?, args.output(0)?);
            let last = k.load(&x.at([Ix::ds(56, CHUNK)]))?;
            k.store(&out.at([Ix::ds(0, CHUNK)]), last)?;

            k.fori_loop(1, (ROWS / CHUNK) as i32, (), |k, i, ()| {
                let start = k.imul(i, CHUNK as i32);
                let start = k.multiple_of(start, CHUNK as i32);
                let rows = [Ix::ds(start, CHUNK), Ix::All];
                let value = k.load(&x.at(rows))?;
                let two = k.splat(2.0, value)?;
                let doubled = k.mul(value, two)?;
                k.store(&out.at(rows), doubled)
            })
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
    let (n, chunk) = ((ROWS * COLS) as usize, (CHUNK * COLS) as usize);
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 - 100.0).collect();
    let mut expected: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
    expected[..chunk].copy_from_slice(&x[n - chunk..]);
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
