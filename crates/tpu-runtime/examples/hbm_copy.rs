//! HBM-to-HBM DMAs (`copy_hbm`): rows 0..8 of the input go to rows 8..16 of
//! the output and rows 8..16 to rows 0..8, without passing through VMEM.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 16;
const COLS: i64 = 128;
const HALF: i64 = 8;

fn build_kernel() -> Result<Kernel, KernelError> {
    let array = spec::f32([ROWS, COLS]);
    Kernel::builder("hbm_copy")
        .input(OperandSpec::hbm(array.clone()))
        .output(OperandSpec::hbm(array))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let semaphore = args.take_semaphore(0)?;
            let copy = k.copy_hbm(
                src.at([Ix::ds(0, HALF)]),
                dst.at([Ix::ds(HALF as i32, HALF)]),
                semaphore,
            )?;
            let semaphore = k.wait_hbm(copy);
            let copy = k.copy_hbm(
                src.at([Ix::ds(HALF as i32, HALF)]),
                dst.at([Ix::ds(0, HALF)]),
                semaphore,
            )?;
            let _ = k.wait_hbm(copy);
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
    let x: Vec<f32> = (0..ROWS * COLS).map(|i| i as f32).collect();
    let half = (HALF * COLS) as usize;
    let expected: Vec<f32> = x[half..].iter().chain(&x[..half]).copied().collect();
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
