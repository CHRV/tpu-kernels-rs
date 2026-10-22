//! DMAs that stay on the chip: HBM to VMEM, VMEM to VMEM (`copy_vmem`), VMEM
//! to SMEM (`copy_to_smem`) where a few scalars are read back, and SMEM to
//! VMEM (`copy_from_smem`), written out through a second VMEM buffer.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let array = spec::s32([ROWS, COLS]);
    Kernel::builder("local_dma")
        .input(OperandSpec::hbm(array.clone()))
        .output(OperandSpec::hbm(array.clone()))
        .output(OperandSpec::smem(spec::s32([3])))
        .output(OperandSpec::hbm(array.clone()))
        .scratch(ScratchSpec::Vmem(array.clone()))
        .scratch(ScratchSpec::Vmem(array.clone()))
        .scratch(ScratchSpec::Smem(array))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, copied, picked, round_trip) = (
                args.hbm_input(0)?,
                args.hbm_output(0)?,
                args.smem_output(1)?,
                args.hbm_output(2)?,
            );
            let (a, b) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let smem = args.take_smem(2)?;
            let semaphore = args.take_semaphore(3)?;

            let dma = k.copy_in(src, a, semaphore)?;
            let (a, semaphore) = k.wait(dma);

            // VMEM -> VMEM, then out to HBM.
            let dma = k.copy_vmem(a, b, semaphore)?;
            let (a, b, semaphore) = k.wait_vmem(dma);
            let dma = k.copy_out(b, copied, semaphore)?;
            let (b, semaphore) = k.wait(dma);

            // VMEM -> SMEM, then three scalars.
            let dma = k.copy_to_smem(a, &smem, semaphore)?;
            let (_a, semaphore) = k.wait_smem(dma);
            for (n, (row, col)) in [(0, 0), (3, 5), (7, 127)].into_iter().enumerate() {
                let v = k.smem_load(&smem, &[row.into(), col.into()])?;
                k.smem_store(&picked, &[(n as i32).into()], v)?;
            }

            // SMEM -> VMEM (over `b`, which was already copied out), then out.
            let dma = k.copy_from_smem(&smem, b, semaphore)?;
            let (b, semaphore) = k.wait_smem(dma);
            let dma = k.copy_out(b, round_trip, semaphore)?;
            let _ = k.wait(dma);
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
    let x: Vec<i32> = (0..ROWS * COLS).map(|i| i as i32 * 3 - 100).collect();
    let all: Vec<f32> = x.iter().map(|&v| v as f32).collect();
    let at = |row: usize, col: usize| x[row * COLS as usize + col] as f32;
    let picked = [at(0, 0), at(3, 5), at(7, 127)];
    match HostArray::s32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&all, 0.0), (&picked, 0.0), (&all, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
