//! M3: regions. Each typed region records the Mosaic of the same kernel written with raw
//! `tpu-kernel` closures, byte for byte; the refused programs are those of
//! `formal/KilnRegions.lean` (`escapeLoop`, `escapeArm`, `carryDType`, ...), each with the line of
//! the kernel that wrote the mistake.

use tpu_kernel::{CmpIPredicate, DType, Grid, Kernel, KernelDef, OperandSpec};
use tpu_kiln::{Float, FloatDType, KilnError, Kx, build};
use tpu_types::spec;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mosaic(kernel: &Kernel) -> Result<String> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

/// A kernel of two grid steps over one `f32[8, 128]` operand and one output.
fn def(name: &str) -> KernelDef {
    Kernel::builder(name)
        .grid(Grid::new([2]))
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])))
}

fn same(raw: Kernel, typed: Kernel) -> Result {
    assert_eq!(mosaic(&raw)?, mosaic(&typed)?);
    Ok(())
}

#[test]
fn a_when_records_what_the_raw_when_records() -> Result {
    let raw = def("when").build(|b, args| {
        let step = b.program_id(0)?;
        let first = b.compare(step, CmpIPredicate::Eq, 0);
        let (input, output) = (args.input(0)?, args.output(0)?);
        b.when(first, |b| {
            let x = b.load(&input)?;
            let y = b.exp(x)?;
            b.store(&output, y)
        })
    })?;
    let typed = build(def("when"), |kx, args| {
        let step = kx.program_id(0);
        let first = step.eq_scalar(kx.int(0));
        let (input, output) = (kx.input::<2, Float>(args, 0)?, kx.output::<2, Float>(args, 0)?);
        kx.when(first, || output.store(input.load().exp()));
        Ok(())
    })?;
    same(raw, typed)
}

#[test]
fn a_when_else_records_what_the_raw_when_else_records() -> Result {
    let raw = def("when_else").build(|b, args| {
        let step = b.program_id(0)?;
        let first = b.compare(step, CmpIPredicate::Eq, 0);
        let (input, output) = (args.input(0)?, args.output(0)?);
        b.when_else(
            first,
            |b| {
                let x = b.load(&input)?;
                let y = b.exp(x)?;
                b.store(&output, y)
            },
            |b| {
                let x = b.load(&input)?;
                let y = b.tanh(x)?;
                b.store(&output, y)
            },
        )
    })?;
    let typed = build(def("when_else"), |kx, args| {
        let step = kx.program_id(0);
        let first = step.eq_scalar(kx.int(0));
        let (input, output) = (kx.input::<2, Float>(args, 0)?, kx.output::<2, Float>(args, 0)?);
        kx.when_else(
            first,
            || output.store(input.load().exp()),
            || output.store(input.load().tanh()),
        );
        Ok(())
    })?;
    same(raw, typed)
}

#[test]
fn a_cond_records_what_the_raw_cond_records() -> Result {
    let raw = def("cond").build(|b, args| {
        let step = b.program_id(0)?;
        let first = b.compare(step, CmpIPredicate::Eq, 0);
        let x = b.load(&args.input(0)?)?;
        let y = b.cond_inferred(first, |b| b.exp(x), |b| b.tanh(x))?;
        b.store(&args.output(0)?, y)
    })?;
    let typed = build(def("cond"), |kx, args| {
        let step = kx.program_id(0);
        let first = step.eq_scalar(kx.int(0));
        let x = kx.input::<2, Float>(args, 0)?.load();
        let y = kx.cond(first, || x.exp(), || x.tanh());
        kx.output::<2, Float>(args, 0)?.store(y);
        Ok(())
    })?;
    same(raw, typed)
}

#[test]
fn a_for_range_carries_a_tile_and_a_scalar_like_the_raw_fori_loop() -> Result {
    let raw = def("for_range").build(|b, args| {
        let x = b.load(&args.input(0)?)?;
        let zero = b.full(&[8, 128], DType::F32, 0.0)?;
        let start = b.constant(0);
        let (acc, count) = b.fori_loop(0, 4, (zero, start), |b, _, (acc, count)| {
            let count = b.iadd(count, 1);
            let square = b.mul(x, x)?;
            Ok((b.add(acc, square)?, count))
        })?;
        let count = b.to_float(count);
        let count = b.broadcast_float(count, acc)?;
        let y = b.add(acc, count)?;
        b.store(&args.output(0)?, y)
    })?;
    let typed = build(def("for_range"), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        let zero = kx.full([8, 128], FloatDType::F32, 0.0);
        let start = kx.constant(0);
        let (acc, count) = kx.for_range(0, 4, (zero, start), |_, (acc, count)| {
            let count = count + 1;
            (acc + x * x, count)
        });
        let y = acc + count.to_float().broadcast_like(acc);
        kx.output::<2, Float>(args, 0)?.store(y);
        Ok(())
    })?;
    same(raw, typed)
}

#[test]
fn a_while_loop_records_what_the_raw_while_loop_records() -> Result {
    let raw = def("while_loop").build(|b, args| {
        let x = b.load(&args.input(0)?)?;
        let start = b.constant(0);
        let (acc, _) = b.while_loop(
            (x, start),
            |b, (_, i)| Ok(b.compare(i, CmpIPredicate::Slt, 5)),
            |b, (acc, i)| {
                let acc = b.exp(acc)?;
                Ok((acc, b.iadd(i, 1)))
            },
        )?;
        b.store(&args.output(0)?, acc)
    })?;
    let typed = build(def("while_loop"), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        let start = kx.constant(0);
        let (acc, _) =
            kx.while_loop((x, start), |(_, i)| i.lt(kx.int(5)), |(acc, i)| (acc.exp(), i + 1));
        kx.output::<2, Float>(args, 0)?.store(acc);
        Ok(())
    })?;
    same(raw, typed)
}

#[test]
fn regions_nest_and_read_the_tiles_around_them() -> Result {
    let raw = def("nested").build(|b, args| {
        let step = b.program_id(0)?;
        let first = b.compare(step, CmpIPredicate::Eq, 0);
        let x = b.load(&args.input(0)?)?;
        let output = args.output(0)?;
        let y = b.fori_loop(0, 3, x, |b, i, acc| {
            let odd = b.compare(i, CmpIPredicate::Eq, 1);
            b.cond_inferred(odd, |b| b.add(acc, x), |b| b.exp(acc))
        })?;
        b.when(first, |b| b.store(&output, y))
    })?;
    let typed = build(def("nested"), |kx, args| {
        let step = kx.program_id(0);
        let first = step.eq_scalar(kx.int(0));
        let x = kx.input::<2, Float>(args, 0)?.load();
        let output = kx.output::<2, Float>(args, 0)?;
        let y = kx.for_range(0, 3, x, |i, acc| {
            let odd = i.eq_scalar(kx.int(1));
            kx.cond(odd, || acc + x, || acc.exp())
        });
        kx.when(first, || output.store(y));
        Ok(())
    })?;
    same(raw, typed)
}

#[test]
fn a_known_condition_chooses_in_rust_and_records_no_region() -> Result {
    let typed = build(def("known"), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        let y = kx.cond(kx.bool(true), || x.exp(), || x.tanh());
        kx.when(kx.bool(false), || unreachable!("a false condition runs nothing"));
        kx.output::<2, Float>(args, 0)?.store(y);
        Ok(())
    })?;
    let ir = mosaic(&typed)?;
    assert!(!ir.contains("scf.if"), "{ir}");
    Ok(())
}

/// The line of the statement marked `here`, with `line!()` taken just after it.
fn error_of(
    def: KernelDef,
    body: impl FnOnce(Kx<'_>, &mut tpu_kernel::Args) -> std::result::Result<(), KilnError>,
) -> Result<KilnError> {
    Ok(build(def, body).err().ok_or("the kernel should not build")?)
}

#[test]
fn the_value_of_a_loop_body_used_after_it_is_refused() -> Result {
    let opened = std::cell::Cell::new(0);
    let used = std::cell::Cell::new(0);
    let error = error_of(def("escape_loop"), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        let mut y = x;
        opened.set(line!() + 1);
        kx.for_range(0, 4, (), |_, ()| {
            y = x.exp();
        });
        let output = kx.output::<2, Float>(args, 0)?;
        used.set(line!() + 1);
        output.store(y);
        Ok(())
    })?;
    let KilnError::Escaped { opened: from, used: at } = &error else {
        return Err(format!("{error}").into());
    };
    assert_eq!((from.line(), at.line()), (opened.get(), used.get()), "{error}");
    Ok(())
}

#[test]
fn the_value_of_the_then_arm_used_in_the_else_arm_is_refused() -> Result {
    let error = error_of(def("escape_arm"), |kx, args| {
        let step = kx.program_id(0);
        let first = step.eq_scalar(kx.int(0));
        let x = kx.input::<2, Float>(args, 0)?.load();
        let output = kx.output::<2, Float>(args, 0)?;
        let then_value = std::cell::Cell::new(x);
        kx.when_else(first, || then_value.set(x.exp()), || output.store(then_value.get().tanh()));
        Ok(())
    })?;
    assert!(matches!(error, KilnError::Escaped { .. }), "{error}");
    Ok(())
}

#[test]
fn a_loop_whose_body_changes_the_dtype_of_a_carry_is_refused_with_the_loop_line() -> Result {
    let line = std::cell::Cell::new(0);
    let error = error_of(def("carry_dtype"), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        line.set(line!() + 1);
        let _ = kx.for_range(0, 4, x, |_, acc| acc.cast(FloatDType::BF16));
        Ok(())
    })?;
    let KilnError::Carry { index: 0, location, .. } = &error else {
        return Err(format!("{error}").into());
    };
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}

#[test]
fn an_outer_tile_used_inside_a_raw_region_is_reported() -> Result {
    let error = error_of(def("reentrant"), |kx, args| {
        let step = kx.program_id(0);
        let first = step.eq_scalar(kx.int(0));
        let x = kx.input::<2, Float>(args, 0)?.load();
        kx.when(first, || {
            // `raw` borrows the builder: the typed operations of the region cannot run in it.
            kx.raw(|_| {
                let _ = x.exp();
                Ok(())
            });
        });
        Ok(())
    })?;
    assert!(matches!(error, KilnError::Reentrant { .. }), "{error}");
    Ok(())
}

#[test]
fn the_first_error_of_a_region_is_the_one_reported() -> Result {
    let line = std::cell::Cell::new(0);
    let error = error_of(def("first_error"), |kx, args| {
        let step = kx.program_id(0);
        let first = step.eq_scalar(kx.int(0));
        let x = kx.input::<2, Float>(args, 0)?.load();
        kx.when(first, || {
            line.set(line!() + 1);
            let bad = x.broadcast_to([4, 128]); // refused: 8 rows do not become 4
            let _ = bad.exp(); // recorded nowhere: the kernel is poisoned
        });
        Ok(())
    })?;
    let KilnError::Op { location, .. } = &error else { return Err(format!("{error}").into()) };
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}
