//! Integer and bit operations, as in `reference/mosaic/bitwise.*`: floor
//! remainder, `& | ^ << >>`, logical not, `exp2`, `log2`, a bitcast, both
//! reciprocals, and unsigned shifts, division, maximum, minimum and comparison.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Comparison, DType, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const N: usize = 8 * 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let mut builder = Kernel::builder("bitwise")
        .input(OperandSpec::vmem(spec::s32([8, 128])))
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .input(OperandSpec::vmem(spec::s32([8, 128])));
    for float in [
        false, false, false, false, false, false, false, true, true, false, true, true, false,
        false, false, false, false, false,
    ] {
        let array = if float { spec::f32([8, 128]) } else { spec::s32([8, 128]) };
        builder = builder.output(OperandSpec::vmem(array));
    }
    builder.build(|k, args| {
        let i = k.load(&args.input(0)?)?;
        let x = k.load(&args.input(1)?)?;
        let u = k.load(&args.input(2)?)?;
        let mut outputs = Vec::new();

        outputs.push(k.floor_mod(i, 7)?);
        let (mask, three, five) = (k.splat(255.0, i)?, k.splat(3.0, i)?, k.splat(5.0, i)?);
        outputs.push(k.bit_and(i, mask)?);
        outputs.push(k.bit_or(i, three)?);
        outputs.push(k.bit_xor(i, five)?);
        let (two, one) = (k.splat(2.0, i)?, k.splat(1.0, i)?);
        outputs.push(k.shift_left(i, two)?);
        outputs.push(k.shift_right(i, one)?);
        let four = k.splat(4.0, i)?;
        let greater = k.compare_tiles(i, Comparison::Gt, four)?;
        let not_greater = k.mask_not(greater);
        let zero = k.splat(0.0, i)?;
        outputs.push(k.select_tiles(not_greater, one, zero)?);

        outputs.push(k.exp2(x)?);
        outputs.push(k.log2(x)?);
        outputs.push(k.bitcast(x, DType::S32)?);
        outputs.push(k.reciprocal(x, false)?);
        outputs.push(k.reciprocal(x, true)?);

        // The same bits, read as unsigned.
        let u = k.bitcast(u, DType::U32)?;
        let (one, three, five, nine) =
            (k.splat(1.0, u)?, k.splat(3.0, u)?, k.splat(5.0, u)?, k.splat(9.0, u)?);
        let shifted = k.shift_right(u, one)?;
        outputs.push(k.bitcast(shifted, DType::S32)?);
        let modulo = k.floor_mod(u, 7)?;
        outputs.push(k.bitcast(modulo, DType::S32)?);
        let quotient = k.div(u, three)?;
        outputs.push(k.bitcast(quotient, DType::S32)?);
        let larger = k.max(u, five)?;
        outputs.push(k.bitcast(larger, DType::S32)?);
        let smaller = k.min(u, nine)?;
        outputs.push(k.bitcast(smaller, DType::S32)?);
        let below = k.compare_tiles(u, Comparison::Lt, nine)?;
        outputs.push(k.mask_to_tile(below, DType::S32)?);

        for (index, tile) in outputs.into_iter().enumerate() {
            k.store(&args.output(index)?, tile)?;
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
    let i: Vec<i32> = (0..N).map(|n| (n % 41) as i32 - 20).collect();
    let x: Vec<f32> = (0..N).map(|n| 0.5 + (n % 37) as f32 * 0.125).collect();
    // Every third value has the sign bit set, so that the unsigned order
    // differs from the signed one.
    let u: Vec<i32> =
        (0..N).map(|n| ((n % 50) as u32 | if n % 3 == 0 { 1 << 31 } else { 0 }) as i32).collect();
    let ints = |f: &dyn Fn(i32) -> i32| -> Vec<f32> { i.iter().map(|&v| f(v) as f32).collect() };
    let uints = |f: &dyn Fn(u32) -> u32| -> Vec<f32> {
        u.iter().map(|&v| f(v as u32) as i32 as f32).collect()
    };
    let floats = |f: &dyn Fn(f32) -> f32| -> Vec<f32> { x.iter().map(|&v| f(v)).collect() };
    let expected: Vec<(Vec<f32>, f32)> = vec![
        (ints(&|v| v.rem_euclid(7)), 0.0),
        (ints(&|v| v & 255), 0.0),
        (ints(&|v| v | 3), 0.0),
        (ints(&|v| v ^ 5), 0.0),
        (ints(&|v| v << 2), 0.0),
        (ints(&|v| v >> 1), 0.0),
        (ints(&|v| i32::from(v <= 4)), 0.0),
        (floats(&|v| v.exp2()), 1e-5),
        (floats(&|v| v.log2()), 2e-4),
        (floats(&|v| (v.to_bits() as i32) as f32), 0.0),
        (floats(&|v| 1.0 / v), 1e-6),
        (floats(&|v| 1.0 / v), 1e-3),
        (uints(&|v| v >> 1), 0.0),
        (uints(&|v| v % 7), 0.0),
        (uints(&|v| v / 3), 0.0),
        (uints(&|v| v.max(5)), 0.0),
        (uints(&|v| v.min(9)), 0.0),
        (uints(&|v| u32::from(v < 9)), 0.0),
    ];
    let expected: Vec<(&[f32], f32)> = expected.iter().map(|(v, t)| (v.as_slice(), *t)).collect();
    let inputs =
        (HostArray::s32([8, 128], &i), HostArray::f32([8, 128], &x), HostArray::s32([8, 128], &u));
    match inputs {
        (Ok(i), Ok(x), Ok(u)) => common::drive(&kernel, &[i, x, u], &expected),
        _ => ExitCode::FAILURE,
    }
}
