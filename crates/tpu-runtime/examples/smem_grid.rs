//! A whole-array SMEM operand in a kernel with a grid, as in
//! `reference/mosaic/smem_grid.*`: grid step `i` scales block `i` by `s[i]`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Grid, IndexMap, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 16;
const COLS: i64 = 128;
const BLOCK: i64 = 8;

fn build_kernel() -> Result<Kernel, KernelError> {
    let array = spec::f32([ROWS, COLS]);
    let rows = || IndexMap::new(|b, grid| Ok(vec![grid[0], b.constant(0)]));
    Kernel::builder("smem_grid_kernel")
        .grid(Grid::new([ROWS / BLOCK]))
        .input(OperandSpec::smem(spec::s32([2])))
        .input(OperandSpec::blocked(array.clone(), [BLOCK, COLS], rows()))
        .output(OperandSpec::blocked(array, [BLOCK, COLS], rows()))
        .build(|k, args| {
            let s = args.smem_input(0)?;
            let i = k.program_id(0)?;
            let scale = k.smem_load(&s, &[i.into()])?;
            let scale = k.to_float(scale);
            let x = k.load(&args.input(1)?)?;
            let scale = k.broadcast_float(scale, x)?;
            let y = k.mul(x, scale)?;
            k.store(&args.output(0)?, y)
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
    let scales = [3, -2];
    let x: Vec<f32> = (0..ROWS * COLS).map(|i| (i % 97) as f32 * 0.25).collect();
    let block = (BLOCK * COLS) as usize;
    let expected: Vec<f32> =
        x.iter().enumerate().map(|(n, v)| v * scales[n / block] as f32).collect();
    match (HostArray::s32([2], &scales), HostArray::f32([ROWS, COLS], &x)) {
        (Ok(s), Ok(x)) => common::drive(&kernel, &[s, x], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
