//! Tile conversions (as in `reference/mosaic/casts.*`): `f32 -> bf16`
//! rounds to nearest even, `f32 -> s32` rounds toward zero, `s32 -> f32`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{DType, Kernel, KernelError, OperandSpec};
use tpu_types::{Bf16, HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let dims = [ROWS, COLS];
    Kernel::builder("casts")
        .input(OperandSpec::vmem(spec::f32(dims)))
        .input(OperandSpec::vmem(spec::s32(dims)))
        .output(OperandSpec::vmem(spec::bf16(dims)))
        .output(OperandSpec::vmem(spec::s32(dims)))
        .output(OperandSpec::vmem(spec::f32(dims)))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let narrow = k.cast(x, DType::BF16)?;
            k.store(&args.output(0)?, narrow)?;
            let truncated = k.cast(x, DType::S32)?;
            k.store(&args.output(1)?, truncated)?;
            let i = k.load(&args.input(1)?)?;
            let widened = k.cast(i, DType::F32)?;
            k.store(&args.output(2)?, widened)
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
    let len = (ROWS * COLS) as usize;
    // Fractions of both signs, with more significant bits than bf16 keeps.
    let x: Vec<f32> = (0..len).map(|i| (i as f32 - 500.0) * 1.0078125 + 0.3).collect();
    let ints: Vec<i32> = (0..len as i32).map(|i| (i - 512) * 4099).collect();
    let as_bf16: Vec<f32> = x.iter().map(|&v| Bf16::from_f32(v).to_f32()).collect();
    let as_s32: Vec<f32> = x.iter().map(|&v| v.trunc()).collect();
    let as_f32: Vec<f32> = ints.iter().map(|&v| v as f32).collect();
    match (HostArray::f32([ROWS, COLS], &x), HostArray::s32([ROWS, COLS], &ints)) {
        (Ok(x), Ok(i)) => {
            common::drive(&kernel, &[x, i], &[(&as_bf16, 0.0), (&as_s32, 0.0), (&as_f32, 0.0)])
        }
        _ => ExitCode::FAILURE,
    }
}
