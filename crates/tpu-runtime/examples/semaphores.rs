//! A signalling semaphore, as in `reference/mosaic/semaphores.*`: signal 2,
//! wait 1, read the value left, add it to `x`, then wait for the rest.
//!
//! `out = x + 1`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    Kernel::builder("semaphores")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .scratch(ScratchSpec::Semaphore)
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.output(0)?);
            let semaphore = args.take_signal_semaphore(0)?;
            k.signal(semaphore, 2);
            k.wait_signal(semaphore, 1);
            let left = k.read_semaphore(semaphore);
            let x = k.load(&x_ref)?;
            let left = k.to_float(left);
            let left = k.broadcast_float(left, x)?;
            let sum = k.add(x, left)?;
            k.store(&out, sum)?;
            // Semaphores must be back to zero when the kernel ends.
            k.wait_signal(semaphore, 1);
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
    let x: Vec<f32> = (0..8 * 128).map(|i| i as f32 * 0.5).collect();
    let expected: Vec<f32> = x.iter().map(|v| v + 1.0).collect();
    match HostArray::f32([8, 128], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
