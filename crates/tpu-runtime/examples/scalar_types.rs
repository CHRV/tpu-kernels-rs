//! Scalars of every type on the scalar core, as in Kiln's
//! `ScalarFloatOperations`, `BitwiseOperations` and `Unsigned*` tests:
//! `f32` arithmetic and math functions, `u32` division, remainder, shifts,
//! comparison, minimum and maximum, bit operations on `i32`, a loop with
//! run-time bounds and step, and a 0-d SMEM scratch.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Comparison, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const F: f32 = 2.5;
const G: f32 = 1.5;
const INTS: [i32; 4] = [-37, 5, 3, 10];
const UINTS: [u32; 3] = [0x8000_0007, 100, 7];

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("scalar_types")
        .input(OperandSpec::smem(spec::f32([2])))
        .input(OperandSpec::smem(spec::s32([4])))
        .input(OperandSpec::smem(spec::u32([3])))
        .output(OperandSpec::smem(spec::f32([12])))
        .output(OperandSpec::smem(spec::s32([10])))
        .output(OperandSpec::smem(spec::u32([8])))
        .build(|k, args| {
            let (floats, ints, uints) =
                (args.smem_input(0)?, args.smem_input(1)?, args.smem_input(2)?);
            let (out_f, out_i, out_u) =
                (args.smem_output(0)?, args.smem_output(1)?, args.smem_output(2)?);

            let f = k.smem_load_f32(&floats, &[0.into()])?;
            let g = k.smem_load_f32(&floats, &[1.into()])?;
            let neg_f = k.fneg(f);
            let bigger = k.fcompare(f, Comparison::Gt, g);
            let results = [
                k.fadd(f, g),
                k.fsub(f, g),
                k.fmul(f, g),
                k.fdiv(f, g),
                k.fexp(f),
                k.flog(f),
                k.fsqrt(f),
                k.frsqrt(f),
                k.fabs(neg_f),
                k.fselect(bigger, f, g),
                k.fmin(f, g),
                k.fmax(f, g),
            ];
            for (i, value) in results.into_iter().enumerate() {
                k.smem_store_f32(&out_f, &[(i as i32).into()], value)?;
            }

            let int =
                |k: &mut tpu_kernel::KernelBuilder<'_>, i: i32| k.smem_load(&ints, &[i.into()]);
            let (a, b, c, d) = (int(k, 0)?, int(k, 1)?, int(k, 2)?, int(k, 3)?);
            let product = k.fmul(f, g);
            let truncated = k.to_int(product);
            // Sum of 0, 3, 6, 9: bounds and step come from SMEM.
            let total = k.run_scoped(&[ScratchSpec::Smem(spec::s32([]))], |k, scratch| {
                let sum = scratch.take_smem(0)?;
                k.smem_store(&sum, &[], 0)?;
                k.fori_loop_dynamic(0, d, c, (), |k, i, ()| {
                    let so_far = k.smem_load(&sum, &[])?;
                    let next = k.iadd(so_far, i);
                    k.smem_store(&sum, &[], next)
                })?;
                let total = k.smem_load(&sum, &[])?;
                k.smem_store(&out_i, &[6.into()], total)
            });
            total?;
            let results = [
                (0, truncated),
                (1, k.iand(a, 255)),
                (2, k.ior(a, c)),
                (3, k.ixor(a, b)),
                (4, k.ishl(b, c)),
                (5, k.ishr(a, 2)),
                (7, k.imod(a, b)),
                (8, k.imin(a, b)),
                (9, k.imax(a, b)),
            ];
            for (i, value) in results {
                k.smem_store(&out_i, &[i.into()], value)?;
            }

            let uint = |k: &mut tpu_kernel::KernelBuilder<'_>, i: i32| {
                k.smem_load_u32(&uints, &[i.into()])
            };
            let (x, y, z) = (uint(k, 0)?, uint(k, 1)?, uint(k, 2)?);
            let three = k.unsigned_constant(3);
            let larger = k.ucompare(x, Comparison::Gt, y);
            let results = [
                k.udiv(x, z),
                k.urem(x, z),
                k.ushr(x, three),
                k.umax(x, y),
                k.umin(x, y),
                k.uselect(larger, x, y),
                k.uadd(x, x),
                k.umul(y, z),
            ];
            for (i, value) in results.into_iter().enumerate() {
                k.smem_store_u32(&out_u, &[(i as i32).into()], value)?;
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
    let (f, g) = (F, G);
    let floats =
        [f + g, f - g, f * g, f / g, f.exp(), f.ln(), f.sqrt(), 1.0 / f.sqrt(), f, f, g, f];
    let [a, b, c, d] = INTS;
    let ints = [
        (f * g) as i32,
        a & 255,
        a | c,
        a ^ b,
        b << c,
        a >> 2,
        (0..d).step_by(c as usize).sum(),
        a.rem_euclid(b),
        a.min(b),
        a.max(b),
    ];
    let [x, y, z] = UINTS;
    let uints = [
        x / z,
        x % z,
        x >> 3,
        x.max(y),
        x.min(y),
        if x > y { x } else { y },
        x.wrapping_add(x),
        y * z,
    ];
    let to_f32 = |v: &[i32]| -> Vec<f32> { v.iter().map(|&v| v as f32).collect() };
    let ints = to_f32(&ints);
    let uints: Vec<f32> = uints.iter().map(|&v| v as f32).collect();
    let inputs =
        (HostArray::f32([2], &[F, G]), HostArray::s32([4], &INTS), HostArray::u32([3], &UINTS));
    // `exp`, `log` and `rsqrt` are approximate on the TPU.
    let expected: Vec<(&[f32], f32)> = vec![(&floats, 2e-4), (&ints, 0.0), (&uints, 0.0)];
    match inputs {
        (Ok(f), Ok(i), Ok(u)) => common::drive(&kernel, &[f, i, u], &expected),
        _ => ExitCode::FAILURE,
    }
}
