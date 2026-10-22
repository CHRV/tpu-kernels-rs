//! A masked store, as in `reference/mosaic/masked_store.*`
//! (`pltpu.store(o_ref, x * 2, mask=lane < 100)`): lanes from 100 on keep
//! what the output held, here zeros.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Comparison, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    Kernel::builder("masked_store")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.output(0)?);
            let zeros = k.zeros_like(&out)?;
            k.store(&out, zeros)?;
            let x = k.load(&x_ref)?;
            let two = k.splat(2.0, x)?;
            let doubled = k.mul(x, two)?;
            let lane = k.iota(&k.dims(x), 1)?;
            let limit = k.full(&k.dims(x), tpu_kernel::DType::S32, 100.0)?;
            let inside = k.compare_tiles(lane, Comparison::Lt, limit)?;
            k.store_masked(&out, doubled, inside)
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
    let expected: Vec<f32> =
        x.iter().enumerate().map(|(i, v)| if i % 128 < 100 { v * 2.0 } else { 0.0 }).collect();
    match HostArray::f32([8, 128], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
