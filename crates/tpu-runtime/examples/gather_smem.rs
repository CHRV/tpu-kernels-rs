//! `take_along_axis` on lanes and a scalar read of `x[0, 0]` stored to SMEM,
//! as in `reference/mosaic/gather_extract.*`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    Kernel::builder("gather_smem")
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(spec::s32([8, 128])))
        .output(OperandSpec::vmem(t))
        .output(OperandSpec::smem(spec::f32([1, 1])))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let indices = k.load(&args.input(1)?)?;
            let gathered = k.take_along_axis(x, indices, 1)?;
            k.store(&args.output(0)?, gathered)?;

            let corner = k.extract_scalar(x, &[0, 0])?;
            k.smem_store_f32(&args.smem_output(1)?, &[0.into(), 0.into()], corner)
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
    let x: Vec<f32> = (0..8 * 128).map(|i| i as f32 * 0.5 - 100.0).collect();
    // In [-128, 128): negative positions count from the end.
    let indices: Vec<i32> =
        (0..8 * 128).map(|i| ((i % 128) * 5 + (i / 128) * 3) % 256 - 128).collect();
    let gathered: Vec<f32> = indices
        .iter()
        .enumerate()
        .map(|(i, &p)| x[i / 128 * 128 + p.rem_euclid(128) as usize])
        .collect();
    match (HostArray::f32([8, 128], &x), HostArray::s32([8, 128], &indices)) {
        (Ok(x), Ok(indices)) => {
            common::drive(&kernel, &[x, indices], &[(&gathered, 0.0), (&[-100.0], 0.0)])
        }
        _ => ExitCode::FAILURE,
    }
}
