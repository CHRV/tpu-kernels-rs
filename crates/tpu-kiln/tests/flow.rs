//! `#[tpu_kiln::flow]`: Rust loops and branches that record device regions, run on uniform
//! arrays by a small interpreter of the emitted Mosaic (no TPU), as the tests of the former `tpu_dsl::kiln` did.

mod uniform;

use tpu_kernel::{Kernel, KernelDef, OperandSpec};
use tpu_kiln::{Float, FloatDType, Int, KilnError, Kx, Scalar, Tile, build, flow};
use tpu_types::spec;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mosaic(kernel: &Kernel) -> Result<String> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

/// The uniform value of the one output of `kernel` for the input `x`.
fn output(kernel: &Kernel, x: f64) -> Result<f64> {
    let values = uniform::run(&mosaic(kernel)?, &[x]);
    values[1].ok_or_else(|| "the output was not written".into())
}

fn count(text: &str, op: &str) -> usize {
    text.matches(&format!("{op}\"")).count()
}

fn def(name: &str) -> KernelDef {
    Kernel::builder(name)
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])))
}

/// A kernel `out = body(x)` over `f32[8, 128]`.
fn float_kernel(
    name: &str,
    body: impl for<'c> FnOnce(Kx<'c>, Tile<'c, 2, Float>) -> Tile<'c, 2, Float>,
) -> std::result::Result<Kernel, KilnError> {
    build(def(name), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        kx.output::<2, Float>(args, 0)?.store(body(kx, x));
        Ok(())
    })
}

#[flow]
fn loops<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let mut acc = x * 0.0;
    #[device]
    for i in 0..4 {
        #[device]
        for j in 0..i {
            acc += x * (i * 10 + j).to_float();
        }
    }
    // A Rust loop repeats its body while the kernel is built.
    for k in 0..3 {
        acc += x * k as f32;
    }
    let mut count = kx.int(0);
    #[device]
    for i in (1..10).step_by(3) {
        count += i;
    }
    #[device]
    for i in 2..=3 {
        count += i;
    }
    acc * count.to_float()
}

#[test]
fn device_loops_carry_tiles_and_scalars_and_rust_loops_repeat() -> Result {
    let kernel = float_kernel("loops", loops)?;
    let ir = mosaic(&kernel)?;
    assert_eq!(count(&ir, "scf.for"), 4);
    // 0+10+11+20+21+22+30+31+32+33 = 210? The inner loop runs `0..i`: 10 + 20 + 21 + 30 + 31 + 32
    // = 144, plus 0 + 1 + 2 from the unrolled loop; the counter adds 1 + 4 + 7 + 2 + 3 = 17.
    assert_eq!(output(&kernel, 2.0)?, (144.0 + 3.0) * 17.0 * 2.0);
    Ok(())
}

#[flow]
fn branches<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>, double: bool) -> Tile<'c, 2, Float> {
    let mut acc = x;
    let mut odd = kx.int(0);
    #[device]
    for i in 0..6 {
        if i % 2 == 0 {
            acc += x;
        } else if i == 3 {
            acc -= x * 2.0;
        } else {
            acc += x * 0.5;
            odd += 1;
        }
    }
    let scaled = if odd > 1 && odd < 10 { acc * 2.0 } else { acc };
    if double { scaled * 2.0 } else { scaled }
}

#[test]
fn device_conditions_record_both_arms_and_bools_pick_one() -> Result {
    for (double, factor) in [(true, 12.0), (false, 6.0)] {
        let kernel = float_kernel("branches", |kx, x| branches(kx, x, double))?;
        assert_eq!(count(&mosaic(&kernel)?, "scf.if"), 3);
        for x in [-1.0, 3.0] {
            assert_eq!(output(&kernel, x)?, factor * x);
        }
    }
    Ok(())
}

#[flow]
fn known<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let three = kx.int(3);
    // Known scalars are folded: no device comparison, no `scf.if`.
    if three * 2 > 5 || x.dims()[0] == 0 { x * three.to_float() } else { x }
}

#[test]
fn known_scalars_fold_and_pick_a_branch_while_building() -> Result {
    let kernel = float_kernel("known", known)?;
    let ir = mosaic(&kernel)?;
    assert!(!ir.contains("scf.if") && !ir.contains("arith.cmpi"), "{ir}");
    assert_eq!(output(&kernel, 2.0)?, 6.0);
    Ok(())
}

#[flow]
fn halving<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>, limit: i32) -> Tile<'c, 2, Float> {
    let mut acc = x * 0.0;
    let mut i = kx.int(0);
    #[device]
    while i * i < limit {
        acc += x;
        i += 1;
    }
    let mut scale = 1.0;
    while scale < 10.0 {
        scale *= 2.0;
    }
    acc * scale
}

#[test]
fn while_loops_test_their_carry_on_the_device() -> Result {
    let kernel = float_kernel("while_loop", |kx, x| halving(kx, x, 50))?;
    assert_eq!(count(&mosaic(&kernel)?, "scf.while"), 1);
    assert_eq!(output(&kernel, 1.5)?, 8.0 * 16.0 * 1.5);
    let none = float_kernel("while_loop", |kx, x| halving(kx, x, 0))?;
    assert_eq!(output(&none, 1.5)?, 0.0);
    Ok(())
}

#[flow]
fn matching<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let _ = kx;
    let mut acc = x * 0.0;
    #[device]
    for i in 0..=7 {
        let step = match i {
            0 => x,
            1 | 2 => x * 2.0,
            3..=5 => x * 3.0,
            n if n > 6 => x * n.to_float(),
            _ => -x,
        };
        acc += step;
    }
    let flag = acc.dims()[0] == 8;
    match flag {
        true => acc,
        false => acc * 0.0,
    }
}

#[test]
fn match_arms_test_literals_alternatives_ranges_and_guards() -> Result {
    let kernel = float_kernel("matching", matching)?;
    for x in [-1.0, 2.0] {
        assert_eq!(output(&kernel, x)?, 20.0 * x);
    }
    Ok(())
}

#[flow]
fn integers<'c>(kx: Kx<'c>, x: Tile<'c, 2, Int>) -> Tile<'c, 2, Int> {
    let mut acc = x;
    let mut shift = kx.int(1);
    #[device]
    for i in 0..4 {
        acc += x * shift;
        shift <<= 1;
        if i == 3 {
            acc -= 1;
        }
    }
    acc + shift.min(4).max(-2)
}

#[test]
fn integer_tiles_take_device_scalars() -> Result {
    let def = Kernel::builder("integers")
        .input(OperandSpec::vmem(spec::s32([8, 128])))
        .output(OperandSpec::vmem(spec::s32([8, 128])));
    let kernel = build(def, |kx, args| {
        let x = kx.input::<2, Int>(args, 0)?.load();
        kx.output::<2, Int>(args, 0)?.store(integers(kx, x));
        Ok(())
    })?;
    for x in [-3.0, 5.0] {
        assert_eq!(output(&kernel, x)?, 16.0 * x - 1.0 + 4.0);
    }
    Ok(())
}

#[flow]
fn endless<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let mut y = x;
    #[device]
    while true {
        y += 1.0;
    }
    let _ = kx;
    y
}

#[test]
fn a_device_while_that_never_ends_is_refused() -> Result {
    let error = float_kernel("endless", endless).err().ok_or("expected an error")?;
    assert!(error.to_string().contains("never ends"), "{error}");
    Ok(())
}

#[flow]
fn leaking<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let _ = kx;
    let mut inside = Vec::new();
    #[device]
    for i in 0..2 {
        inside.push(x * i.to_float());
    }
    inside[0]
}

#[test]
fn a_value_of_a_device_loop_cannot_be_used_after_it() -> Result {
    let error = float_kernel("leaking", leaking).err().ok_or("expected an error")?;
    assert!(matches!(error, KilnError::Escaped { .. }), "{error}");
    Ok(())
}

/// `x^n`, with a device loop and a device branch when `n` is computed.
#[flow]
fn powers<'c>(x: Tile<'c, 2, Float>, n: Scalar<'c, Int>) -> Tile<'c, 2, Float> {
    let mut y = x;
    #[device]
    for _ in 1..n {
        y *= x;
    }
    if n == 0 { x * 0.0 + 1.0 } else { y }
}

#[flow]
fn helpers<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let mut acc = x * 0.0;
    #[device]
    for i in 0..4 {
        acc += powers(x, i);
    }
    acc += powers(x, kx.int(2));
    acc
}

#[test]
fn functions_record_their_loops_and_branches_where_they_are_called() -> Result {
    let kernel = float_kernel("helpers", helpers)?;
    let ir = mosaic(&kernel)?;
    // The kernel's loop, the loop of each call; `n == 0` is known in the second call.
    assert_eq!(count(&ir, "scf.for"), 3);
    assert_eq!(count(&ir, "scf.if"), 1);
    assert_eq!(output(&kernel, 2.0)?, 1.0 + 2.0 + 4.0 + 8.0 + 4.0);
    Ok(())
}

/// No tile parameter: a loop takes its context from a computed bound.
#[flow]
fn triangle<'c>(n: Scalar<'c, Int>) -> Scalar<'c, Int> {
    let mut total = n.kx().int(0);
    #[device]
    for i in 0..n {
        total += i;
    }
    total
}

#[test]
fn functions_find_their_context_in_tiles_scalars_or_bounds() -> Result {
    let kernel = float_kernel("triangles", |kx, x| {
        let mut total = kx.int(0);
        #[allow(clippy::needless_range_loop)]
        for i in 0..4 {
            total += triangle(kx.int(i));
        }
        let _ = FloatDType::F32;
        x * total.to_float()
    })?;
    assert_eq!(output(&kernel, 1.5)?, 4.0 * 1.5);
    Ok(())
}

struct Gain(f32);

impl Gain {
    #[flow]
    fn repeat<'c>(&self, x: Tile<'c, 2, Float>, times: i32) -> Tile<'c, 2, Float> {
        let mut y = x;
        #[device]
        for _ in 0..times {
            y *= self.0;
        }
        y
    }
}

#[test]
fn methods_are_flow_functions_too() -> Result {
    let kernel = float_kernel("method", |_, x| Gain(2.0).repeat(x, 3))?;
    assert_eq!(count(&mosaic(&kernel)?, "scf.for"), 1);
    assert_eq!(output(&kernel, 1.5)?, 8.0 * 1.5);
    Ok(())
}
