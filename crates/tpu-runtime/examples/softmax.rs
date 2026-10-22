//! Row softmax of `f32[64, 256]`, 16 rows per grid step (as in
//! `reference/mosaic/softmax.*`): max and sum reductions, `exp`, and
//! broadcasts of per-row statistics.

mod common;

use std::process::ExitCode;

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{Grid, IndexMap, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 64;
const COLS: i64 = 256;
const BLOCK_ROWS: i64 = 16;

fn build_kernel() -> Result<Kernel, KernelError> {
    let rows = || IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]));
    let array = spec::f32([ROWS, COLS]);
    Kernel::builder("softmax")
        .grid(Grid::new([ROWS / BLOCK_ROWS]).semantics([Parallel]))
        .input(OperandSpec::blocked(array.clone(), [BLOCK_ROWS, COLS], rows()))
        .output(OperandSpec::blocked(array, [BLOCK_ROWS, COLS], rows()))
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.output(0)?);
            let x = k.load(&x_ref)?;
            let dims = k.dims(x);
            let max = k.reduce_max(x, 1)?;
            let max = k.broadcast_to(max, &dims)?;
            let shifted = k.sub(x, max)?;
            let exp = k.exp(shifted)?;
            let sum = k.reduce_sum(exp, 1)?;
            let sum = k.broadcast_to(sum, &dims)?;
            let result = k.div(exp, sum)?;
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
    let (rows, cols) = (ROWS as usize, COLS as usize);
    let x: Vec<f32> = (0..rows * cols).map(|i| ((i * 37) % 101) as f32 / 10.0 - 5.0).collect();
    let mut expected = Vec::with_capacity(x.len());
    for row in x.chunks(cols) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f64> = row.iter().map(|&v| f64::from(v - max).exp()).collect();
        let sum: f64 = exp.iter().sum();
        expected.extend(exp.iter().map(|e| (e / sum) as f32));
    }
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 1e-5)]),
        Err(_) => ExitCode::FAILURE,
    }
}
