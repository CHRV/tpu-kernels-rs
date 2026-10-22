//! Column reductions of `[8, 128]` tiles (as in
//! `reference/mosaic/reductions.*`): float minimum, integer sum and maximum.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("reductions")
        .input(OperandSpec::vmem(spec::f32([ROWS, COLS])))
        .input(OperandSpec::vmem(spec::s32([ROWS, COLS])))
        .output(OperandSpec::vmem(spec::f32([1, COLS])))
        .output(OperandSpec::vmem(spec::s32([1, COLS])))
        .output(OperandSpec::vmem(spec::s32([1, COLS])))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let min = k.reduce_min(x, 0)?;
            k.store(&args.output(0)?, min)?;
            let i = k.load(&args.input(1)?)?;
            let sum = k.reduce_sum(i, 0)?;
            k.store(&args.output(1)?, sum)?;
            let max = k.reduce_max(i, 0)?;
            k.store(&args.output(2)?, max)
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
    let (rows, cols) = (ROWS as usize, COLS as usize);
    let x: Vec<f32> = (0..rows * cols).map(|i| ((i * 13) % 31) as f32 * 0.5 - 7.0).collect();
    let ints: Vec<i32> = (0..rows * cols).map(|i| ((i * 7919) % 2001) as i32 - 1000).collect();
    let column = |c: usize| (0..rows).map(move |r| r * cols + c);
    let min: Vec<f32> =
        (0..cols).map(|c| column(c).map(|i| x[i]).fold(f32::INFINITY, f32::min)).collect();
    let sum: Vec<f32> = (0..cols).map(|c| column(c).map(|i| ints[i]).sum::<i32>() as f32).collect();
    let max: Vec<f32> =
        (0..cols).map(|c| column(c).map(|i| ints[i]).max().unwrap_or(i32::MIN) as f32).collect();
    match (HostArray::f32([ROWS, COLS], &x), HostArray::s32([ROWS, COLS], &ints)) {
        (Ok(x), Ok(i)) => common::drive(&kernel, &[x, i], &[(&min, 0.0), (&sum, 0.0), (&max, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
