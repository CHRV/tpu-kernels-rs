//! Moving elements around a tile, as in `reference/mosaic/tile_shapes.*`:
//! transpose, reshape, a static window, `roll` and a reciprocal, on
//! `f32[128, 256]`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: usize = 128;
const COLS: usize = 256;
const SHIFT: usize = 3;

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("tile_shapes")
        .input(OperandSpec::vmem(spec::f32([ROWS as i64, COLS as i64])))
        .output(OperandSpec::vmem(spec::f32([COLS as i64, ROWS as i64])))
        .output(OperandSpec::vmem(spec::f32([2, 4, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([ROWS as i64, COLS as i64])))
        .output(OperandSpec::vmem(spec::f32([ROWS as i64, COLS as i64])))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let transposed = k.transpose(x)?;
            k.store(&args.output(0)?, transposed)?;

            let top = k.slice(x, &[0, 0], &[8, 128])?;
            let cube = k.reshape(top, &[2, 4, 128])?;
            k.store(&args.output(1)?, cube)?;

            let other = k.slice(x, &[8, 128], &[8, 128])?;
            let sum = k.add(top, other)?;
            k.store(&args.output(2)?, sum)?;

            let rolled = k.roll(x, SHIFT as i32, 1)?;
            k.store(&args.output(3)?, rolled)?;

            let one = k.splat(1.0, x)?;
            let inverse = k.div(one, x)?;
            k.store(&args.output(4)?, inverse)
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
    let at = |r: usize, c: usize| r * COLS + c;
    // Nonzero, so that the reciprocal is finite.
    let x: Vec<f32> = (0..ROWS * COLS).map(|i| 1.0 + (i % 251) as f32 * 0.5).collect();
    let transposed: Vec<f32> =
        (0..COLS).flat_map(|c| (0..ROWS).map(move |r| (r, c))).map(|(r, c)| x[at(r, c)]).collect();
    let cube: Vec<f32> =
        (0..8).flat_map(|r| (0..128).map(move |c| (r, c))).map(|(r, c)| x[at(r, c)]).collect();
    let sum: Vec<f32> = (0..8)
        .flat_map(|r| (0..128).map(move |c| (r, c)))
        .map(|(r, c)| x[at(r, c)] + x[at(r + 8, c + 128)])
        .collect();
    let rolled: Vec<f32> = (0..ROWS)
        .flat_map(|r| (0..COLS).map(move |c| (r, c)))
        .map(|(r, c)| x[at(r, (c + COLS - SHIFT) % COLS)])
        .collect();
    let inverse: Vec<f32> = x.iter().map(|v| 1.0 / v).collect();
    match HostArray::f32([ROWS as i64, COLS as i64], &x) {
        Ok(x) => common::drive(
            &kernel,
            &[x],
            &[(&transposed, 0.0), (&cube, 0.0), (&sum, 0.0), (&rolled, 0.0), (&inverse, 1e-6)],
        ),
        Err(_) => ExitCode::FAILURE,
    }
}
