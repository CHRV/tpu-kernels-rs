//! `pl.run_scoped`: a VMEM buffer and a DMA semaphore that live only inside
//! the scope, as in `reference/mosaic/run_scoped.*`. Copies HBM in, doubles,
//! writes the output.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    Kernel::builder("run_scoped")
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::vmem(t.clone()))
        .build(|k, args| {
            let (src, out) = (args.hbm_input(0)?, args.output(0)?);
            k.run_scoped(&[ScratchSpec::Vmem(t), ScratchSpec::DmaSemaphore], |k, scope| {
                let (buffer, semaphore) = (scope.take_vmem(0)?, scope.take_semaphore(1)?);
                let copy = k.copy_in(src, buffer, semaphore)?;
                let (buffer, _) = k.wait(copy);
                let value = k.load(&buffer)?;
                let two = k.splat(2.0, value)?;
                let doubled = k.mul(value, two)?;
                k.store(&out, doubled)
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
    let x: Vec<f32> = (0..8 * 128).map(|i| i as f32 * 0.25 - 10.0).collect();
    let expected: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
    match HostArray::f32([8, 128], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
