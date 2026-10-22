//! DMAs of parts of HBM arrays: chunk `i` of the input (8 rows) goes
//! through one VMEM buffer to chunk `7 - i` of the output, one chunk per
//! loop iteration. Each DMA is waited for in the iteration that starts it.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 64;
const COLS: i64 = 128;
const CHUNK: i64 = 8;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    let chunks = (ROWS / CHUNK) as i32;
    Kernel::builder("reverse_chunks")
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t))
        .scratch(ScratchSpec::Vmem(spec::f32([CHUNK, COLS])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (buffer, semaphore) = (args.take_vmem(0)?, args.take_semaphore(1)?);
            // The body is recorded once, so it can own the buffer and the
            // semaphore.
            k.fori_loop(0, chunks, (), move |k, i, ()| {
                let from = k.imul(i, CHUNK as i32);
                let mirrored = k.isub(chunks - 1, i);
                let to = k.imul(mirrored, CHUNK as i32);
                let incoming = k.copy_in(src.at([Ix::ds(from, CHUNK)]), buffer, semaphore)?;
                let (buffer, semaphore) = k.wait(incoming);
                let outgoing = k.copy_out(buffer, dst.at([Ix::ds(to, CHUNK)]), semaphore)?;
                let _ = k.wait(outgoing);
                Ok(())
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
    let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let expected: Vec<f32> = x.chunks(chunk).rev().flatten().copied().collect();
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
