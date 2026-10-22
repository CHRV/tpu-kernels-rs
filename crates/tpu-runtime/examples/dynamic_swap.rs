//! Both dimensions dynamic: swaps the top and bottom halves of an HBM array,
//! one 8x128 tile at a time through two VMEM buffers, with loops over
//! `memref.dim` (`half = multiple_of(rows / 2, 8)`). Tiles have static
//! sizes: libtpu 0.0.50 halts ("Dynamic shape mismatch") on DMAs whose view
//! of a dynamic array has a run-time size and a non-zero offset.

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Ix, Kernel, KernelError, OperandSpec, Scalar, ScratchSpec};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const TILE_ROWS: i64 = 8;
const TILE_COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let array = TensorSpec::new(DType::F32, [DYNAMIC, DYNAMIC]);
    let tile = TensorSpec::new(DType::F32, [TILE_ROWS, TILE_COLS]);
    Kernel::builder("dynamic_swap")
        .input(OperandSpec::hbm(array.clone()))
        .output(OperandSpec::hbm(array))
        .scratch(ScratchSpec::Vmem(tile.clone()))
        .scratch(ScratchSpec::Vmem(tile))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (first, second) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let semaphore = args.take_semaphore(2)?;
            let rows = k.dim(&src.at([]), 0)?;
            let cols = k.dim(&src.at([]), 1)?;
            let half = k.idiv(rows, 2);
            let half = k.multiple_of(half, TILE_ROWS as i32);
            k.fori_loop_dynamic(0, half, TILE_ROWS as i32, (), move |k, row, ()| {
                k.fori_loop_dynamic(0, cols, TILE_COLS as i32, (), move |k, col, ()| {
                    let row = k.multiple_of(row, TILE_ROWS as i32);
                    let col = k.multiple_of(col, TILE_COLS as i32);
                    let lower = k.iadd(row, half);
                    let tile = |r: Scalar| [Ix::ds(r, TILE_ROWS), Ix::ds(col, TILE_COLS)];
                    let copy = k.copy_in(src.at(tile(row)), first, semaphore)?;
                    let (first, semaphore) = k.wait(copy);
                    let copy = k.copy_in(src.at(tile(lower)), second, semaphore)?;
                    let (second, semaphore) = k.wait(copy);
                    let copy = k.copy_out(first, dst.at(tile(lower)), semaphore)?;
                    let (_, semaphore) = k.wait(copy);
                    let copy = k.copy_out(second, dst.at(tile(row)), semaphore)?;
                    let _ = k.wait(copy);
                    Ok(())
                })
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
    let mut cases = Vec::new();
    for (rows, cols) in [(16i64, 128i64), (32, 256)] {
        let x: Vec<f32> = (0..rows * cols).map(|i| (i / cols * 1000 + i % cols) as f32).collect();
        let expected: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let (r, c) = (i / cols, i % cols);
                x[(((r + rows / 2) % rows) * cols + c) as usize]
            })
            .collect();
        let Ok(input) = HostArray::f32([rows, cols], &x) else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![input],
            outputs: vec![TensorSpec::new(DType::F32, [rows, cols])],
            expected: vec![(expected, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
