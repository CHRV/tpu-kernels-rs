//! What the tests of `tpu_dsl::kiln` checked, on `tpu-kiln`: ordinary Rust helpers, conversions,
//! integer operators, the MXU and a transpose. (The initialization tracking of scratch buffers
//! and outputs that `tpu_dsl::kiln` did itself is not ported: `checked_memory` of `tpu-kernel`
//! checks DMA windows, not reads of scratch.)

use tpu_kernel::{Kernel, OperandSpec};
use tpu_kiln::{Float, FloatDType, Int, IntDType, Tile, build};
use tpu_types::spec;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mosaic(kernel: &Kernel) -> Result<String> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

fn affine<'c>(x: Tile<'c, 2, Float>, gain: f32) -> Tile<'c, 2, Float> {
    let mut y = x;
    y *= gain;
    y += 1.0;
    y
}

#[test]
fn ordinary_functions_generics_assignments_and_host_loops_record_ir() -> Result {
    let def = Kernel::builder("functions")
        .input(OperandSpec::vmem(spec::f32([16, 128])))
        .output(OperandSpec::vmem(spec::f32([16, 128])));
    let kernel = build(def, |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        let (mut a, mut b) = (x, x + 1.0);
        (a, b) = (b, a);
        let mut y = a + b;
        for gain in [2.0, 3.0] {
            y = affine(y, gain);
        }
        kx.output::<2, Float>(args, 0)?.store(y);
        Ok(())
    })?;
    let ir = mosaic(&kernel)?;
    assert_eq!(ir.matches("arith.mulf").count(), 2);
    assert_eq!(ir.matches("arith.addf").count(), 4);
    assert!(!ir.contains("scf.for"));
    Ok(())
}

#[test]
fn conversions_and_integer_assignments_record_their_operations() -> Result {
    let def = Kernel::builder("convert")
        .input(OperandSpec::vmem(spec::bf16([16, 128])))
        .output(OperandSpec::vmem(spec::s32([16, 128])));
    let kernel = build(def, |kx, args| {
        let wide = kx.input::<2, Float>(args, 0)?.load().cast(FloatDType::F32);
        let narrow = wide.cast(IntDType::S8);
        let mut x: Tile<'_, 2, Int> = narrow.cast(IntDType::S32);
        x += 10;
        x -= 1;
        x *= 2;
        x /= 3;
        x += 1;
        kx.output::<2, Int>(args, 0)?.store(x);
        Ok(())
    })?;
    let ir = mosaic(&kernel)?;
    for op in ["arith.extf", "arith.fptosi", "arith.extsi", "arith.divsi"] {
        assert!(ir.contains(op), "missing {op}");
    }
    Ok(())
}

#[test]
fn remainder_shifts_and_bit_operators_take_tiles_and_literals() -> Result {
    let def = Kernel::builder("bits")
        .input(OperandSpec::vmem(spec::s32([16, 128])))
        .output(OperandSpec::vmem(spec::s32([16, 128])));
    let kernel = build(def, |kx, args| {
        let x = kx.input::<2, Int>(args, 0)?.load();
        let mut y = x % 7;
        y %= x + 1;
        y <<= 1;
        y |= 3;
        y ^= 1;
        y &= x;
        y >>= 1;
        kx.output::<2, Int>(args, 0)?.store(y);
        Ok(())
    })?;
    let ir = mosaic(&kernel)?;
    for op in ["remsi", "shli", "ori", "xori", "andi", "shrsi"] {
        assert!(ir.contains(&format!("arith.{op}")), "missing {op}");
    }
    assert_eq!(ir.matches("arith.remsi").count(), 2);
    Ok(())
}

#[test]
fn the_mxu_and_the_transpose_keep_their_types() -> Result {
    let def = Kernel::builder("mxu")
        .input(OperandSpec::vmem(spec::bf16([128, 128])))
        .input(OperandSpec::vmem(spec::bf16([128, 128])))
        .output(OperandSpec::vmem(spec::f32([128, 128])));
    let kernel = build(def, |kx, args| {
        let a = kx.input::<2, Float>(args, 0)?.load();
        let b = kx.input::<2, Float>(args, 1)?.load();
        let mut x = a.dot(b);
        x += kx.full([128, 128], FloatDType::F32, 1.0);
        kx.output::<2, Float>(args, 0)?.store(x.transpose());
        Ok(())
    })?;
    let ir = mosaic(&kernel)?;
    assert!(ir.contains("tpu.matmul") && ir.contains("tpu.transpose"));
    let def = Kernel::builder("int8")
        .input(OperandSpec::vmem(spec::s8([128, 128])))
        .input(OperandSpec::vmem(spec::s8([128, 128])))
        .output(OperandSpec::vmem(spec::s32([128, 128])));
    let ints = build(def, |kx, args| {
        let a = kx.input::<2, Int>(args, 0)?.load();
        let b = kx.input::<2, Int>(args, 1)?.load();
        kx.output::<2, Int>(args, 0)?.store(a.dot(b));
        Ok(())
    })?;
    assert!(mosaic(&ints)?.contains("vector<128x128xi32>"));
    Ok(())
}
