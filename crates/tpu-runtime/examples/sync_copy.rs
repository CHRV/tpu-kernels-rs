//! A grid-free kernel (Kiln's `GridFreeKernelOmitsGridAttributes` and
//! `SyncCopyScopesItsSemaphore`): an HBM input copied synchronously into a
//! VMEM output, whose semaphore lives in a `tpu.region` around the copy,
//! then doubled in place. Without a grid, the kernel has no iteration bounds
//! or windows, and XLA copies the VMEM output out whole.
//!
//! ```text
//! cargo run -p tpu-runtime --example sync_copy -- --emit
//! ```

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("sync_copy")
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.output(0)?);
            k.sync_copy_in(src, &dst)?;
            let x = k.load(&dst)?;
            let two = k.splat(2.0, x)?;
            let doubled = k.mul(x, two)?;
            k.store(&dst, doubled)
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
    let expected: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
    match HostArray::f32([ROWS, COLS], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
