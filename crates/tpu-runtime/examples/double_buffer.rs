//! Double buffering, as in `reference/mosaic/double_buffer.*`: an HBM array
//! streamed through two VMEM slots in chunks of 8 rows, the DMA of chunk
//! `i + 1` overlapping the work on chunk `i`.
//!
//! Outputs: every chunk doubled, in place; and the sum of the chunks,
//! carried from one chunk to the next.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 64;
const COLS: i64 = 128;
const CHUNK: i64 = 8;

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("double_buffer")
        .checked_memory()
        .input(OperandSpec::hbm(spec::f32([ROWS, COLS])))
        .output(OperandSpec::vmem(spec::f32([ROWS, COLS])))
        .output(OperandSpec::vmem(spec::f32([CHUNK, COLS])))
        .scratch(ScratchSpec::Vmem(spec::f32([2, CHUNK, COLS])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .build(|k, args| {
            let (x, doubled, total) = (args.hbm_input(0)?, args.output(0)?, args.output(1)?);
            let (slots, semaphores) = (args.take_vmem(0)?, args.take_semaphores(1)?);
            let zeros = k.zeros_like(&total)?;
            let (sum, _, _) = k.stream_in(x, slots, semaphores, zeros, |k, i, chunk, sum| {
                let value = k.load(chunk)?;
                let two = k.splat(2.0, value)?;
                let twice = k.mul(value, two)?;
                let start = k.imul(i, CHUNK as i32);
                let start = k.multiple_of(start, CHUNK as i32);
                k.store(&doubled.at([Ix::ds(start, CHUNK)]), twice)?;
                k.add(sum, value)
            })?;
            k.store(&total, sum)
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
    // Small integers: the sum is exact whatever the order.
    let x: Vec<f32> = (0..n).map(|i| (i % 97) as f32 - 48.0).collect();
    let doubled: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
    let sum: Vec<f32> = (0..chunk).map(|j| x.iter().skip(j).step_by(chunk).sum()).collect();
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&doubled, 0.0), (&sum, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
