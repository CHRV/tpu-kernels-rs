//! Manual DMAs with typed handles: HBM -> VMEM, `* 2` in VMEM, VMEM -> HBM,
//! as in `reference/mosaic/dma.*`.
//!
//! The buffer and the semaphore move into each `Dma` and come back from
//! `wait`: reading `buffer` between `copy_in` and `wait` would not compile.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("double_via_dma")
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .scratch(ScratchSpec::Vmem(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (buffer, semaphore) = (args.take_vmem(0)?, args.take_semaphore(1)?);

            let incoming = k.copy_in(src, buffer, semaphore)?;
            let (buffer, semaphore) = k.wait(incoming);

            let value = k.load(&buffer)?;
            let two = k.splat(2.0, value)?;
            let doubled = k.mul(value, two)?;
            k.store(&buffer, doubled)?;

            let outgoing = k.copy_out(buffer, dst, semaphore)?;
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
    let n = (ROWS * COLS) as usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 10.0).collect();
    let expected: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
