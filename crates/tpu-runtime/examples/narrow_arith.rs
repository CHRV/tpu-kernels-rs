//! Arithmetic, bit operations, comparisons and selects on `s16` / `u16`
//! tiles, and `s8` data widened to `s32` to add, as in
//! `reference/mosaic/narrow_arith.*`. libtpu 0.0.50 on a v5e computes on 16-
//! and 32-bit vectors only ("Only vector<i16> and vector<i32> are
//! supported, but got 'i8'"), and cannot legalize `arith.maxsi` / `minsi` on
//! packed `i16` vectors, so the example leaves out `max` and `min`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Comparison, DType, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, TensorSpec, spec};

const ROWS: i64 = 32;
const COLS: i64 = 128;
const N: usize = (ROWS * COLS) as usize;

const OUTPUTS: [DType; 5] = [DType::S16, DType::S16, DType::S16, DType::S16, DType::S8];

fn build_kernel() -> Result<Kernel, KernelError> {
    let dims = [ROWS, COLS];
    let mut builder = Kernel::builder("narrow_arith")
        .input(OperandSpec::vmem(spec::s16(dims)))
        .input(OperandSpec::vmem(spec::s16(dims)))
        .input(OperandSpec::vmem(spec::u16(dims)))
        .input(OperandSpec::vmem(spec::s8(dims)))
        .input(OperandSpec::vmem(spec::s8(dims)));
    for dtype in OUTPUTS {
        builder = builder.output(OperandSpec::vmem(TensorSpec::new(dtype, dims)));
    }
    builder.build(|k, args| {
        let a = k.load(&args.input(0)?)?;
        let b = k.load(&args.input(1)?)?;
        let u = k.load(&args.input(2)?)?;
        let c = k.load(&args.input(3)?)?;
        let d = k.load(&args.input(4)?)?;
        let hundred = k.splat(100.0, u)?;
        let large = k.compare_tiles(u, Comparison::Gt, hundred)?;
        let (c, d) = (k.cast(c, DType::S32)?, k.cast(d, DType::S32)?);
        let sum = k.add(c, d)?;
        let results = vec![
            k.add(a, b)?,
            k.mul(a, b)?,
            k.select_tiles(large, a, b)?,
            k.bit_and(a, b)?,
            k.cast(sum, DType::S8)?,
        ];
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
    let a: Vec<i16> = (0..N).map(|n| (n * 1013 % 65536) as u16 as i16).collect();
    let b: Vec<i16> = (0..N).map(|n| ((n * 2999 + 7) % 65536) as u16 as i16).collect();
    // Values on both sides of 100, and with the top bit set.
    let u: Vec<u16> = (0..N).map(|n| (n * 611 % 65536) as u16).collect();
    let c: Vec<i8> = (0..N).map(|n| (n * 13 % 256) as u8 as i8).collect();
    let d: Vec<i8> = (0..N).map(|n| ((n * 29 + 7) % 256) as u8 as i8).collect();
    let all = |f: &dyn Fn(usize) -> f32| -> Vec<f32> { (0..N).map(f).collect() };
    let expected: Vec<Vec<f32>> = vec![
        all(&|n| f32::from(a[n].wrapping_add(b[n]))),
        all(&|n| f32::from(a[n].wrapping_mul(b[n]))),
        all(&|n| f32::from(if u[n] > 100 { a[n] } else { b[n] })),
        all(&|n| f32::from(a[n] & b[n])),
        all(&|n| f32::from(c[n].wrapping_add(d[n]))),
    ];
    let expected: Vec<(&[f32], f32)> = expected.iter().map(|v| (v.as_slice(), 0.0)).collect();
    let dims = [ROWS, COLS];
    let inputs = (
        HostArray::s16(dims, &a),
        HostArray::s16(dims, &b),
        HostArray::u16(dims, &u),
        HostArray::s8(dims, &c),
        HostArray::s8(dims, &d),
    );
    match inputs {
        (Ok(a), Ok(b), Ok(u), Ok(c), Ok(d)) => common::drive(&kernel, &[a, b, u, c, d], &expected),
        _ => ExitCode::FAILURE,
    }
}
