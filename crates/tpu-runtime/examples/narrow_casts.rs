//! Conversions between 8- and 16-bit integers, `bf16`, `f32` and `s32`, as
//! in `reference/mosaic/narrow_casts.*`, without the two `f16` ones:
//! libtpu 0.0.50 on a v5e cannot even load an `f16` vector.

mod common;

use std::process::ExitCode;

use tpu_kernel::{DType, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 32;
const COLS: i64 = 128;
const N: usize = (ROWS * COLS) as usize;

/// Element type of each result, in order.
const OUTPUTS: [DType; 13] = [
    DType::F32,
    DType::F32,
    DType::S32,
    DType::S32,
    DType::S8,
    DType::U8,
    DType::S8,
    DType::F32,
    DType::S32,
    DType::U8,
    DType::BF16,
    DType::S16,
    DType::U16,
];

fn build_kernel() -> Result<Kernel, KernelError> {
    let dims = [ROWS, COLS];
    let mut builder = Kernel::builder("narrow_casts")
        .input(OperandSpec::vmem(spec::s8(dims)))
        .input(OperandSpec::vmem(spec::u8(dims)))
        .input(OperandSpec::vmem(spec::s16(dims)))
        .input(OperandSpec::vmem(spec::u16(dims)))
        .input(OperandSpec::vmem(spec::f32(dims)));
    for dtype in OUTPUTS {
        builder = builder.output(OperandSpec::vmem(tpu_types::TensorSpec::new(dtype, dims)));
    }
    builder.build(|k, args| {
        let s8 = k.load(&args.input(0)?)?;
        let u8 = k.load(&args.input(1)?)?;
        let s16 = k.load(&args.input(2)?)?;
        let u16 = k.load(&args.input(3)?)?;
        let x = k.load(&args.input(4)?)?;

        let mut results = vec![
            k.cast(s8, DType::F32)?,
            k.cast(u8, DType::F32)?,
            k.cast(s8, DType::S32)?,
            k.cast(u8, DType::S32)?,
            k.cast(x, DType::S8)?,
            k.cast(x, DType::U8)?,
        ];
        let wide = k.cast(s8, DType::S32)?;
        let three = k.splat(3.0, wide)?;
        let product = k.mul(wide, three)?;
        results.push(k.cast(product, DType::S8)?);
        results.push(k.cast(s16, DType::F32)?);
        results.push(k.cast(u16, DType::S32)?);
        results.push(k.cast(s8, DType::U8)?);
        results.push(k.cast(s8, DType::BF16)?);
        results.push(k.cast(x, DType::S16)?);
        results.push(k.cast(x, DType::U16)?);
        for (index, result) in results.into_iter().enumerate() {
            k.store(&args.output(index)?, result)?;
        }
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
    let s8: Vec<i8> = (0..N).map(|n| (n % 256) as u8 as i8).collect();
    let u8s: Vec<u8> = (0..N).map(|n| (n * 7 % 256) as u8).collect();
    let s16: Vec<i16> = (0..N).map(|n| (n * 37 % 65536) as u16 as i16).collect();
    let u16s: Vec<u16> = (0..N).map(|n| (n * 101 % 65536) as u16).collect();
    // Positive and below 100, so that both 8-bit conversions are defined.
    let x: Vec<f32> = (0..N).map(|n| (n % 97) as f32 + 0.75).collect();
    let all = |f: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..N).map(f).collect() };
    let expected: Vec<Vec<f32>> = vec![
        all(&|n| f32::from(s8[n])),
        all(&|n| f32::from(u8s[n])),
        all(&|n| f32::from(s8[n])),
        all(&|n| f32::from(u8s[n])),
        all(&|n| x[n].trunc()),
        all(&|n| x[n].trunc()),
        all(&|n| f32::from(s8[n].wrapping_mul(3))),
        all(&|n| f32::from(s16[n])),
        all(&|n| f32::from(u16s[n])),
        all(&|n| f32::from(s8[n] as u8)),
        all(&|n| f32::from(s8[n])),
        all(&|n| x[n].trunc()),
        all(&|n| x[n].trunc()),
    ];
    let expected: Vec<(&[f32], f32)> = expected.iter().map(|v| (v.as_slice(), 0.0)).collect();
    let dims = [ROWS, COLS];
    let inputs = (
        HostArray::s8(dims, &s8),
        HostArray::u8(dims, &u8s),
        HostArray::s16(dims, &s16),
        HostArray::u16(dims, &u16s),
        HostArray::f32(dims, &x),
    );
    match inputs {
        (Ok(a), Ok(b), Ok(c), Ok(d), Ok(e)) => common::drive(&kernel, &[a, b, c, d, e], &expected),
        _ => ExitCode::FAILURE,
    }
}
