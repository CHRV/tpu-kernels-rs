//! Index maps doing arithmetic: output block `i` is input block
//! `(2 * i + 1) % 8`, plus one (as in `reference/mosaic/index_map_arith.*`).

mod common;

use std::process::ExitCode;

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{Grid, IndexMap, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const BLOCK_ROWS: i64 = 8;
const COLS: i64 = 128;
const IN_BLOCKS: i64 = 8;
const OUT_BLOCKS: i64 = 4;

fn build_kernel() -> Result<Kernel, KernelError> {
    let block = [BLOCK_ROWS, COLS];
    let source = IndexMap::new(|ib, grid| {
        let row = ib.imul(grid[0], 2);
        let row = ib.iadd(row, 1);
        let row = ib.imod(row, IN_BLOCKS as i32);
        Ok(vec![row, ib.constant(0)])
    });
    let target = IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]));
    Kernel::builder("shifted_blocks")
        .grid(Grid::new([OUT_BLOCKS]).semantics([Parallel]))
        .input(OperandSpec::blocked(spec::f32([IN_BLOCKS * BLOCK_ROWS, COLS]), block, source))
        .output(OperandSpec::blocked(spec::f32([OUT_BLOCKS * BLOCK_ROWS, COLS]), block, target))
        .build(|k, args| {
            let (x, out) = (args.input(0)?, args.output(0)?);
            let value = k.load(&x)?;
            let one = k.splat(1.0, value)?;
            let result = k.add(value, one)?;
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
    let (rows, cols) = ((IN_BLOCKS * BLOCK_ROWS) as usize, COLS as usize);
    // Element value encodes (row, col) so a wrong block is easy to spot.
    let x: Vec<f32> = (0..rows * cols).map(|i| ((i / cols) * 1000 + i % cols) as f32).collect();
    let block_len = BLOCK_ROWS as usize * cols;
    let mut expected = Vec::with_capacity(OUT_BLOCKS as usize * block_len);
    for i in 0..OUT_BLOCKS as usize {
        let source = (2 * i + 1) % IN_BLOCKS as usize;
        expected.extend(x[source * block_len..][..block_len].iter().map(|v| v + 1.0));
    }
    match HostArray::f32([IN_BLOCKS * BLOCK_ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
