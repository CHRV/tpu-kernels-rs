//! DMA priorities and a two-dimensional grid of DMA semaphores, as in
//! Kiln's `GridKernelWithHbmAndDma`: each grid step adds a VMEM bias to one
//! 8-row block of an HBM array, with the semaphore picked by
//! `(step % 2, 1)` and the copy-in on priority 1.

mod common;

use std::process::ExitCode;

use tpu_kernel::{DmaOptions, Grid, Ix, Kernel, KernelError, OperandSpec, ScalarArg, ScratchSpec};
use tpu_types::{HostArray, spec};

const STEPS: i64 = 4;
const TILE: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let all = spec::f32([STEPS * TILE, COLS]);
    let tile = spec::f32([TILE, COLS]);
    Kernel::builder("dma_options")
        .grid(Grid::new([STEPS]))
        .input(OperandSpec::hbm(all.clone()))
        .input(OperandSpec::vmem(tile.clone()))
        .output(OperandSpec::hbm(all))
        .scratch(ScratchSpec::Vmem(tile))
        .scratch(ScratchSpec::DmaSemaphoreGrid(vec![2, 2]))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let bias = args.input(1)?;
            let (buffer, grid) = (args.take_vmem(0)?, args.take_dma_semaphore_grid(1)?);
            let step = k.program_id(0)?;
            let slot = k.irem(step, 2);
            let semaphore =
                k.dma_semaphore_grid_at(&grid, &[ScalarArg::Value(slot), ScalarArg::Const(1)])?;
            let row = k.imul(step, TILE as i32);
            let row = k.multiple_of(row, TILE as i32);
            let rows = [Ix::ds(row, TILE), Ix::All];

            let incoming =
                k.copy_in_with(src.at(rows), buffer, semaphore, DmaOptions { priority: 1 })?;
            let (buffer, semaphore) = k.wait(incoming);
            let value = k.load(&buffer)?;
            let offset = k.load(&bias)?;
            let sum = k.add(value, offset)?;
            k.store(&buffer, sum)?;
            let outgoing = k.copy_out(buffer, dst.at(rows), semaphore)?;
            let _ = k.wait(outgoing);
            Ok(())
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
    let x: Vec<f32> = (0..STEPS * TILE * COLS).map(|i| i as f32).collect();
    let bias: Vec<f32> = (0..TILE * COLS).map(|i| i as f32 * 0.25).collect();
    let expected: Vec<f32> =
        x.iter().enumerate().map(|(i, v)| v + bias[i % (TILE * COLS) as usize]).collect();
    match (HostArray::f32([STEPS * TILE, COLS], &x), HostArray::f32([TILE, COLS], &bias)) {
        (Ok(x), Ok(bias)) => common::drive(&kernel, &[x, bias], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
