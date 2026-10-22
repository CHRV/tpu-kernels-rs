//! Writing to HBM in double-buffered chunks, as in
//! `reference/mosaic/stream_out.*`: `out = x + 1`, 4 chunks of 8 rows
//! through two VMEM slots.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const CHUNK: i64 = 8;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([32, 128]);
    Kernel::builder("stream_out")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::hbm(t))
        .scratch(ScratchSpec::Vmem(spec::f32([2, CHUNK, 128])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.hbm_output(0)?);
            let (slots, semaphores) = (args.take_vmem(0)?, args.take_semaphores(1)?);
            k.stream_out(out, slots, semaphores, |k, i, chunk| {
                let start = k.imul(i, CHUNK as i32);
                let start = k.multiple_of(start, CHUNK as i32);
                let rows = k.load(&x_ref.at([Ix::ds(start, CHUNK)]))?;
                let one = k.splat(1.0, rows)?;
                let sum = k.add(rows, one)?;
                k.store(chunk, sum)
            })?;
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
    let x: Vec<f32> = (0..32 * 128).map(|i| i as f32 * 0.5 - 7.0).collect();
    let expected: Vec<f32> = x.iter().map(|v| v + 1.0).collect();
    match HostArray::f32([32, 128], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
