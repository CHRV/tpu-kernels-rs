//! `#[kiln::kernel]` loops, branches and `match`, run on uniform arrays by a
//! small interpreter of the emitted Mosaic, and the errors of device regions.

#[cfg(test)]
mod uniform;

use tpu_dsl::kiln::{self, Scalar, Tile};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

fn mosaic(kernel: &kiln::Kernel) -> std::result::Result<String, Box<dyn std::error::Error>> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

/// The uniform value of the one output of `kernel` for the input `x`.
fn output(kernel: &kiln::Kernel, x: f64) -> std::result::Result<f64, Box<dyn std::error::Error>> {
    let values = uniform::run(&mosaic(kernel)?, &[x]);
    values[kernel.inputs().len()].ok_or_else(|| "the output was not written".into())
}

fn count(text: &str, op: &str) -> usize {
    text.matches(&format!("{op}\"")).count()
}

#[kiln::kernel]
fn loops(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let mut acc = x * 0.0;
    for i in 0..4 {
        for j in 0..i {
            acc += x * (i * 10 + j).to_f32();
        }
    }
    #[unroll]
    for k in 0..3 {
        acc += x * k as f32;
    }
    let mut count = Scalar::from(0);
    for i in (1..10).step_by(3) {
        count += i;
    }
    for i in 2..=3 {
        count += i;
    }
    out.store(acc * count.to_f32())?;
}

#[test]
fn device_loops_carry_tiles_and_scalars_and_unrolled_loops_repeat() -> Result {
    let kernel = loops()?;
    let ir = mosaic(&kernel)?;
    assert_eq!(count(&ir, "scf.for"), 4);
    // The unrolled loop adds three products by constants.
    assert_eq!(output(&kernel, 2.0)?, 147.0 * 17.0 * 2.0);
    Ok(())
}

#[kiln::kernel]
fn branches(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>, double: bool) {
    let x = x.load();
    let mut acc = x;
    let mut odd = Scalar::from(0);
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
    let y = if double { scaled * 2.0 } else { scaled };
    out.store(y)?;
}

#[test]
fn device_conditions_record_both_arms_and_bools_pick_one() -> Result {
    for (double, factor) in [(true, 12.0), (false, 6.0)] {
        let kernel = branches(double)?;
        assert_eq!(count(&mosaic(&kernel)?, "scf.if"), 3);
        for x in [-1.0, 3.0] {
            assert_eq!(output(&kernel, x)?, factor * x);
        }
    }
    Ok(())
}

#[kiln::kernel]
fn known(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let three = Scalar::from(3);
    // Known scalars are folded: no device comparison, no `scf.if`.
    let y = if three * 2 > 5 || x.shape()[0] == 0 { x * three.to_f32() } else { x };
    out.store(y)?;
}

#[test]
fn known_scalars_fold_and_pick_a_branch_while_building() -> Result {
    let kernel = known()?;
    let ir = mosaic(&kernel)?;
    assert!(!ir.contains("scf.if") && !ir.contains("arith.cmpi"));
    assert_eq!(output(&kernel, 2.0)?, 6.0);
    Ok(())
}

#[kiln::kernel(name = "while_loop")]
fn halving(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>, limit: i32) {
    let x = x.load();
    let mut acc = x * 0.0;
    let mut i = Scalar::from(0);
    while i * i < limit {
        acc += x;
        i += 1;
    }
    let mut scale = 1.0;
    #[unroll]
    while scale < 10.0 {
        scale *= 2.0;
    }
    out.store(acc * scale)?;
}

#[test]
fn while_loops_test_their_carry_on_the_device() -> Result {
    let kernel = halving(50)?;
    let ir = mosaic(&kernel)?;
    assert_eq!(count(&ir, "scf.while"), 1);
    assert!(ir.contains("sym_name = \"while_loop\""));
    assert_eq!(output(&kernel, 1.5)?, 8.0 * 16.0 * 1.5);
    assert_eq!(output(&halving(0)?, 1.5)?, 0.0);
    Ok(())
}

#[kiln::kernel]
fn matching(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let mut acc = x * 0.0;
    for i in 0..=7 {
        let step = match i {
            0 => x,
            1 | 2 => x * 2.0,
            3..=5 => x * 3.0,
            n if n > 6 => x * n.to_f32(),
            _ => -x,
        };
        acc += step;
    }
    let flag = acc.shape()[0] == 8;
    let acc = match flag {
        true => acc,
        false => acc * 0.0,
    };
    out.store(acc)?;
}

#[test]
fn match_arms_test_literals_alternatives_ranges_and_guards() -> Result {
    let kernel = matching()?;
    for x in [-1.0, 2.0] {
        assert_eq!(output(&kernel, x)?, 20.0 * x);
    }
    Ok(())
}

#[kiln::kernel]
fn chunks(x: &HbmInput<f32, 8, 128>, out: &mut HbmOutput<f32, 8, 128>, s: &Scope) {
    for i in 0..3 {
        let (mut buffer, semaphore) = kiln::copy_in(x, s.vmem()?, s.semaphore())?.wait()?;
        let scaled = buffer.load()? * (i + 1).to_f32();
        buffer.store(scaled)?;
        let _ = kiln::copy_out(buffer, out, semaphore)?.wait()?;
    }
}

#[test]
fn dmas_inside_device_loops() -> Result {
    let kernel = chunks()?;
    assert_eq!(mosaic(&kernel)?.matches("tpu.enqueue_dma").count(), 2);
    assert_eq!(output(&kernel, 3.0)?, 9.0);
    Ok(())
}

fn halve<'k>(x: Tile<'k, f32, 8, 128>) -> Tile<'k, f32, 8, 128> {
    x * 0.5
}

#[kiln::kernel]
fn integers(x: &Input<i32, 8, 128>, out: &mut Output<i32, 8, 128>) {
    let x = x.load();
    let mut acc = x;
    let mut shift = Scalar::from(1);
    for i in 0..4 {
        acc += x * shift;
        shift <<= 1;
        if i == 3 {
            acc -= 1;
        }
    }
    out.store(acc + shift.min(4).max(-2))?;
}

#[test]
fn integer_tiles_take_device_scalars() -> Result {
    let kernel = integers()?;
    for x in [-3.0, 5.0] {
        assert_eq!(output(&kernel, x)?, 16.0 * x - 1.0 + 4.0);
    }
    Ok(())
}

#[kiln::kernel]
fn one_branch_writes(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    for i in 0..2 {
        if i == 0 {
            out.store(halve(x))?;
        }
    }
}

#[kiln::kernel]
fn both_branches_write(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    for i in 0..2 {
        if i == 0 {
            out.store(x)?;
        } else {
            out.store(halve(x))?;
        }
    }
}

#[kiln::kernel]
fn maybe_never(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>, n: i32) {
    let x = x.load();
    // Known bounds: the loop surely runs when `n > 0`.
    for _ in 0..n {
        out.store(x)?;
    }
}

#[kiln::kernel]
fn device_bound(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    for i in 0..2 {
        // `i` is computed on the TPU: this loop may not run.
        for _ in 0..i {
            out.store(x)?;
        }
    }
}

#[test]
fn writes_count_when_every_path_makes_them() -> Result {
    let error = one_branch_writes().err().ok_or("expected an error")?;
    assert!(error.to_string().contains("every output must be initialized"), "{error}");
    assert_eq!(output(&both_branches_write()?, 4.0)?, 2.0);
    assert!(maybe_never(1).is_ok());
    for error in [maybe_never(0).err(), device_bound().err()] {
        let error = error.ok_or("expected an error")?;
        assert!(error.to_string().contains("every output must be initialized"), "{error}");
    }
    Ok(())
}

#[kiln::kernel]
fn endless(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let mut y = x.load();
    while true {
        y += 1.0;
    }
    out.store(y)?;
}

#[kiln::kernel]
fn crossing(x: &HbmInput<f32, 8, 128>, out: &mut HbmOutput<f32, 8, 128>, s: &Scope) {
    let incoming = kiln::copy_in(x, s.vmem()?, s.semaphore())?;
    for _ in 0..1 {
        // Started outside the loop, waited for inside: rejected.
        let (buffer, semaphore) = incoming.wait()?;
        let _ = kiln::copy_out(buffer, out, semaphore)?.wait()?;
    }
}

#[kiln::kernel]
fn leaking(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let mut inside = Vec::new();
    for i in 0..2 {
        inside.push(x * i.to_f32());
    }
    out.store(inside[0])?;
}

#[test]
fn device_regions_reject_what_they_cannot_represent() -> Result {
    let error = endless().err().ok_or("expected an error")?;
    assert!(error.to_string().contains("never ends"), "{error}");
    let error = crossing().err().ok_or("expected an error")?;
    assert!(error.to_string().contains("must be waited for inside it"), "{error}");
    let error = leaking().err().ok_or("expected an error")?;
    assert!(error.to_string().contains("outside the device loop"), "{error}");
    Ok(())
}

/// `x^n`, with a device loop and a device branch when `n` is computed.
#[kiln::function]
fn powers<'k>(x: Tile<'k, f32, 8, 128>, n: Scalar<'k, i32>) -> kiln::Result<Tile<'k, f32, 8, 128>> {
    let mut y = x;
    for _ in 1..n {
        y *= x;
    }
    Ok(if n == 0 { x * 0.0 + 1.0 } else { y })
}

#[kiln::kernel]
fn helpers(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let mut acc = x * 0.0;
    for i in 0..4 {
        acc += powers(x, i)?;
    }
    acc += powers(x, Scalar::from(2))?;
    out.store(acc)?;
}

#[test]
fn functions_record_their_loops_and_branches_where_they_are_called() -> Result {
    let kernel = helpers()?;
    let ir = mosaic(&kernel)?;
    // The kernel's loop, the loop of each call; `n == 0` is known in the
    // second call.
    assert_eq!(count(&ir, "scf.for"), 3);
    assert_eq!(count(&ir, "scf.if"), 1);
    assert_eq!(output(&kernel, 2.0)?, 1.0 + 2.0 + 4.0 + 8.0 + 4.0);
    Ok(())
}

/// No tile parameter: a loop takes its scope from a computed bound.
#[kiln::function]
fn triangle<'k>(n: Scalar<'k, i32>) -> kiln::Result<Scalar<'k, i32>> {
    let mut total = Scalar::from(0);
    for i in 0..n {
        total += i;
    }
    Ok(total)
}

#[kiln::kernel]
fn triangles(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let mut total = Scalar::from(0);
    for i in 0..4 {
        total += triangle(i)?;
    }
    out.store(x.load() * total.to_f32())?;
}

#[kiln::kernel]
fn known_triangle(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    out.store(x.load() * triangle(Scalar::from(3))?.to_f32())?;
}

struct Gain(f32);

impl Gain {
    #[kiln::function]
    fn repeat<'k>(
        &self,
        x: Tile<'k, f32, 8, 128>,
        times: i32,
    ) -> kiln::Result<Tile<'k, f32, 8, 128>> {
        let mut y = x;
        for _ in 0..times {
            y *= self.0;
        }
        Ok(y)
    }
}

#[kiln::kernel]
fn method(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    out.store(Gain(2.0).repeat(x.load(), 3)?)?;
}

#[test]
fn functions_find_their_scope_in_tiles_scalars_or_bounds() -> Result {
    assert_eq!(output(&triangles()?, 1.5)?, 4.0 * 1.5);
    let error = known_triangle().err().ok_or("expected an error")?;
    assert!(error.to_string().contains("needs a build scope"), "{error}");
    let kernel = method()?;
    assert_eq!(count(&mosaic(&kernel)?, "scf.for"), 1);
    assert_eq!(output(&kernel, 1.5)?, 8.0 * 1.5);
    Ok(())
}
