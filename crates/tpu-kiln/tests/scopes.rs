//! Regression tests for the holes found in review: values that a region's handles carried out
//! of it, DMA tokens waited for in another region, the order of errors, `#[flow]` on plain
//! Rust values, and `#[flow]` arms that move values.

use std::cell::Cell;

use tpu_kernel::{Args, Kernel, KernelDef, OperandSpec, ScratchSpec};
use tpu_kiln::{Dim, Float, FloatDType, Int, KilnError, Kx, Tile, build, flow};
use tpu_types::spec;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn dma_def(name: &str) -> KernelDef {
    Kernel::builder(name)
        .input(OperandSpec::hbm(spec::f32([32, 128])))
        .output(OperandSpec::hbm(spec::f32([32, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
}

fn error_of(
    def: KernelDef,
    body: impl FnOnce(Kx<'_>, &mut Args) -> std::result::Result<(), KilnError>,
) -> Result<KilnError> {
    Ok(build(def, body).err().ok_or("the kernel should not build")?)
}

#[test]
fn a_view_built_from_the_loop_index_cannot_be_used_after_the_loop() -> Result {
    let used = Cell::new(0);
    let error = error_of(dma_def("view"), |kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 2)?;
        let kept = Cell::new(None);
        kx.for_range(0, 4, (), |i, ()| {
            let start = (i * 8).multiple_of(8);
            kept.set(Some(input.view::<2, _>([Dim::ds(start, 8), Dim::All])));
        });
        let Some(view) = kept.take() else { return Ok(()) };
        used.set(line!() + 1);
        let _ = buffer.copy_in(&view, &mut semaphore);
        Ok(())
    })?;
    let KilnError::Escaped { used: at, .. } = &error else { return Err(format!("{error}").into()) };
    assert_eq!(at.line(), used.get(), "{error}");
    Ok(())
}

#[test]
fn a_scoped_buffer_cannot_be_used_after_its_scope() -> Result {
    let error = error_of(dma_def("scoped"), |kx, args| {
        let escaped = Cell::new(None);
        kx.run_scoped(&[ScratchSpec::Vmem(spec::f32([8, 128]))], |scratch| {
            if let Ok(buffer) = scratch.take_vmem(0) {
                escaped.set(Some(kx.wrap_buffer::<2, Float>(buffer)));
            }
        });
        let Some(buffer) = escaped.take() else { return Ok(()) };
        let _ = buffer.load();
        let _ = args;
        Ok(())
    })?;
    assert!(matches!(error, KilnError::Escaped { .. }), "{error}");
    Ok(())
}

#[test]
fn a_dma_waited_for_in_another_region_is_refused_with_the_line_of_the_wait() -> Result {
    let waited = Cell::new(0);
    let error = error_of(dma_def("tokens"), |kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut first = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut second = kx.scratch_vmem::<2, Float>(args, 1)?;
        let (mut s1, mut s2) = (kx.dma_semaphore(args, 2)?, kx.dma_semaphore(args, 3)?);
        let source = input.view::<2, _>([Dim::ds(0, 8), Dim::All]);
        let d1 = first.copy_in(&source, &mut s1);
        let waited = &waited;
        kx.for_range(0, 4, (), move |_, ()| {
            waited.set(line!() + 1);
            d1.wait();
            let pending = second.copy_in(&source, &mut s2);
            pending.wait();
        });
        Ok(())
    })?;
    let KilnError::DmaScope { waited: at, .. } = &error else {
        return Err(format!("{error}").into());
    };
    assert_eq!(at.line(), waited.get(), "{error}");
    Ok(())
}

#[test]
fn an_error_after_a_started_dma_is_the_one_reported_not_the_dropped_dma() -> Result {
    let line = Cell::new(0);
    let error = error_of(dma_def("order"), |kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 2)?;
        let source = input.view::<2, _>([Dim::ds(0, 8), Dim::All]);
        let _dma = buffer.copy_in(&source, &mut semaphore);
        line.set(line!() + 1);
        kx.hbm_output::<2, Int>(args, 0)?; // the output holds floats
        Ok(())
    })?;
    let KilnError::Declared { location, .. } = &error else {
        return Err(format!("{error}").into());
    };
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}

fn plain_def(name: &str) -> KernelDef {
    Kernel::builder(name)
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])))
}

#[flow]
fn on_plain_values<'c>(x: Tile<'c, 2, Float>, wide: bool, rows: &[i32]) -> Tile<'c, 2, Float> {
    // Ordinary Rust values keep their Rust types and short-circuit.
    let factor = if wide { 2.0 } else { 1.0 };
    let mut count = 0;
    if wide {
        count = 3;
    }
    let size = match count {
        0 => 8,
        _ => 16,
    };
    let first_is_big = !rows.is_empty() && rows[0] > 3;
    if first_is_big { x * factor * size as f32 } else { x * factor }
}

#[test]
fn flow_leaves_ordinary_rust_values_alone() -> Result {
    for (wide, rows) in [(true, vec![5]), (false, vec![]), (true, vec![])] {
        let kernel = build(plain_def("plain"), |kx, args| {
            let x = kx.input::<2, Float>(args, 0)?.load();
            kx.output::<2, Float>(args, 0)?.store(on_plain_values(x, wide, &rows));
            Ok(())
        })?;
        let _ = kernel;
    }
    Ok(())
}

#[flow]
fn dma_in_a_branch<'c>(
    kx: Kx<'c>,
    flag: tpu_kiln::Scalar<'c, Int>,
    buffer: &mut tpu_kiln::VmemBuf<'c, 2, Float>,
    semaphore: &mut tpu_kiln::DmaSem<'c>,
    input: &tpu_kiln::Hbm<'c, 2, Float>,
) {
    if flag > 0 {
        buffer.copy_in(&input.all(), semaphore).wait();
    } else {
        buffer.store(buffer.zeros());
    }
}

#[test]
fn a_dma_can_be_written_in_a_branch() -> Result {
    let def = Kernel::builder("branch_dma")
        .input(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore);
    let kernel = build(def, |kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 1)?;
        let flag = kx.constant(1);
        dma_in_a_branch(kx, flag, &mut buffer, &mut semaphore, &input);
        let output = kx.hbm_output::<2, Float>(args, 0)?;
        buffer.copy_out(&output.all(), &mut semaphore).wait();
        Ok(())
    })?;
    let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
    assert!(ir.contains("scf.if") && ir.matches("tpu.enqueue_dma").count() == 2, "{ir}");
    let _ = (FloatDType::F32, 0);
    Ok(())
}

/// The arms of a `bool` `if` move values as Rust's do: one value or another, the same value in
/// both arms, a variable assigned in one arm, and the arms of a `match` on literals.
#[flow]
fn moves_in_arms<'c>(
    x: Tile<'c, 2, Float>,
    wide: bool,
    names: Vec<String>,
    other: Vec<String>,
) -> (Tile<'c, 2, Float>, Vec<String>, String) {
    let picked = if wide { names } else { other };
    let label = String::from("rows");
    let mut kept = Vec::new();
    let mut title = String::new();
    let joined = if picked.is_empty() {
        kept.push(label);
        String::new()
    } else {
        title = picked[0].clone();
        kept.push(label);
        picked.join(",")
    };
    let size = match picked.len() {
        0 => joined,
        1 | 2 => joined + " (few)",
        _ => joined + " (many)",
    };
    kept.push(title);
    (x * picked.len() as f32, kept, size)
}

#[test]
fn arms_on_a_bool_move_rust_values() -> Result {
    let names = || vec!["a".to_string(), "b".to_string()];
    let other = || vec!["c".to_string(), "d".to_string(), "e".to_string()];
    for (wide, names, kept, size) in [
        (true, names(), ["rows", "a"], "a,b (few)"),
        (false, names(), ["rows", "c"], "c,d,e (many)"),
        (true, Vec::new(), ["rows", ""], ""),
    ] {
        let mut seen = None;
        build(plain_def("moves"), |kx, args| {
            let x = kx.input::<2, Float>(args, 0)?.load();
            let (y, kept, size) = moves_in_arms(x, wide, names, other());
            seen = Some((kept, size));
            kx.output::<2, Float>(args, 0)?.store(y);
            Ok(())
        })?;
        let (seen_kept, seen_size) = seen.ok_or("the kernel body did not run")?;
        assert_eq!(seen_kept, kept);
        assert_eq!(seen_size, size);
    }
    Ok(())
}

/// Owned buffers, semaphores and DMAs move into the arm of a `bool` `if` that runs: the buffers
/// and semaphores chosen by `swap`, and both DMAs waited for in both arms, in another order.
#[flow]
fn moves_dmas_in_arms<'c>(
    kx: Kx<'c>,
    swap: bool,
    first: tpu_kiln::VmemBuf<'c, 2, Float>,
    second: tpu_kiln::VmemBuf<'c, 2, Float>,
    (s1, s2): (tpu_kiln::DmaSem<'c>, tpu_kiln::DmaSem<'c>),
    (input, output): (&tpu_kiln::Hbm<'c, 2, Float>, &tpu_kiln::Hbm<'c, 2, Float>),
) {
    let (mut a, mut b) = if swap { (second, first) } else { (first, second) };
    let (mut sa, mut sb) = if swap { (s2, s1) } else { (s1, s2) };
    let (top, low) = (Dim::ds(kx.int(0), 8), Dim::ds(kx.int(8), 8));
    let top_in = a.copy_in(&input.view::<2, _>([top, Dim::All]), &mut sa);
    let low_in = b.copy_in(&input.view::<2, _>([low, Dim::All]), &mut sb);
    if swap {
        low_in.wait();
        top_in.wait();
    } else {
        top_in.wait();
        low_in.wait();
    }
    a.copy_out(&output.view::<2, _>([top, Dim::All]), &mut sa).wait();
    b.copy_out(&output.view::<2, _>([low, Dim::All]), &mut sb).wait();
}

#[test]
fn arms_on_a_bool_move_buffers_semaphores_and_dmas() -> Result {
    let mut texts = Vec::new();
    for swap in [false, true] {
        let def = Kernel::builder("moved_dmas")
            .input(OperandSpec::hbm(spec::f32([16, 128])))
            .output(OperandSpec::hbm(spec::f32([16, 128])))
            .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
            .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
            .scratch(ScratchSpec::DmaSemaphore)
            .scratch(ScratchSpec::DmaSemaphore);
        let kernel = build(def, |kx, args| {
            let input = kx.hbm_input::<2, Float>(args, 0)?;
            let output = kx.hbm_output::<2, Float>(args, 0)?;
            let first = kx.scratch_vmem::<2, Float>(args, 0)?;
            let second = kx.scratch_vmem::<2, Float>(args, 1)?;
            let semaphores = (kx.dma_semaphore(args, 2)?, kx.dma_semaphore(args, 3)?);
            moves_dmas_in_arms(kx, swap, first, second, semaphores, (&input, &output));
            Ok(())
        })?;
        let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
        assert!(!ir.contains("scf.if"), "{ir}");
        assert_eq!(ir.matches("tpu.enqueue_dma").count(), 4, "{ir}");
        assert_eq!(ir.matches("tpu.wait_dma").count(), 4, "{ir}");
        texts.push(ir);
    }
    // The swapped kernel waits in another order, on the other buffers.
    assert_ne!(texts.first(), texts.last());
    Ok(())
}
