//! M4: DMAs in loops. Each typed kernel records the Mosaic of the same kernel written with raw
//! `tpu-kernel` DMAs, byte for byte; the refused programs carry the line that wrote them.

mod uniform;

use tpu_kernel::{DType, Kernel, KernelDef, OperandSpec, ScratchSpec};
use tpu_kiln::{Dim, Float, FloatDType, KilnError, Signature, Spec, build, flow};
use tpu_types::spec;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mosaic(kernel: &Kernel) -> Result<String> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

fn raw_def(name: &str) -> KernelDef {
    Kernel::builder(name)
        .input(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
}

/// Copies the input three times through VMEM, scaling the buffer by `i + 1` each time.
fn raw_chunks() -> Result<Kernel> {
    Ok(raw_def("chunks").build(|b, args| {
        let (input, output) = (args.hbm_input(0)?, args.hbm_output(0)?);
        let (buffer, semaphore) = (args.take_vmem(0)?, args.take_semaphore(1)?);
        b.fori_loop(0, 3, (), move |b, i, ()| {
            let dma = b.copy_in(input, buffer, semaphore)?;
            let (buffer, semaphore) = b.wait(dma);
            let scaled = {
                let x = b.load(&buffer)?;
                let factor = b.iadd(i, 1);
                let factor = b.to_float(factor);
                let factor = b.broadcast_float(factor, x)?;
                b.mul(x, factor)?
            };
            b.store(&buffer, scaled)?;
            let dma = b.copy_out(buffer, output, semaphore)?;
            let _ = b.wait(dma);
            Ok(())
        })?;
        Ok(())
    })?)
}

#[flow]
fn scale_chunks<'c>(
    kx: tpu_kiln::Kx<'c>,
    input: &tpu_kiln::Hbm<'c, 2, Float>,
    output: &tpu_kiln::Hbm<'c, 2, Float>,
    buffer: &mut tpu_kiln::VmemBuf<'c, 2, Float>,
    semaphore: &mut tpu_kiln::DmaSem<'c>,
) {
    #[device]
    for i in 0..3 {
        buffer.copy_in(&input.all(), semaphore).wait();
        let scaled = buffer.load() * (i + 1).to_float();
        buffer.store(scaled);
        buffer.copy_out(&output.all(), semaphore).wait();
    }
}

fn typed_chunks() -> Result<Kernel> {
    let mut signature = Signature::new("chunks");
    let input = signature.input_hbm(Spec::new(FloatDType::F32, [8, 128]));
    let output = signature.output_hbm(Spec::new(FloatDType::F32, [8, 128]));
    let buffer = signature.scratch_vmem(Spec::new(FloatDType::F32, [8, 128]));
    let semaphore = signature.scratch_dma_semaphore();
    Ok(signature.build(|kx, args| {
        let (input, output) = (kx.open_hbm_in(args, input)?, kx.open_hbm_out(args, output)?);
        let mut buffer = kx.open_scratch_vmem(args, buffer)?;
        let mut semaphore = kx.open_scratch_semaphore(args, semaphore)?;
        scale_chunks(kx, &input, &output, &mut buffer, &mut semaphore);
        Ok(())
    })?)
}

#[test]
fn dmas_in_a_device_loop_record_what_the_raw_dmas_record() -> Result {
    let (raw, typed) = (mosaic(&raw_chunks()?)?, mosaic(&typed_chunks()?)?);
    assert_eq!(raw.matches("tpu.enqueue_dma").count(), 2);
    assert_eq!(raw, typed);
    // The interpreter reads a DMA as a copy of the uniform value: 1 * 2 * 3 times the input.
    let values = uniform::run(&typed, &[3.0]);
    assert_eq!(values[1], Some(9.0));
    Ok(())
}

#[test]
fn a_semaphore_is_reused_by_two_hbm_copies() -> Result {
    let raw = Kernel::builder("hbm_copy")
        .input(OperandSpec::hbm(spec::f32([16, 128])))
        .output(OperandSpec::hbm(spec::f32([16, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|b, args| {
            let (input, output) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let semaphore = args.take_semaphore(0)?;
            let first = [tpu_kernel::Ix::ds(0, 8), tpu_kernel::Ix::All];
            let second = [tpu_kernel::Ix::ds(8, 8), tpu_kernel::Ix::All];
            let dma = b.copy_hbm(input.at(first), output.at(second), semaphore)?;
            let semaphore = b.wait_hbm(dma);
            let dma = b.copy_hbm(input.at(second), output.at(first), semaphore)?;
            let _ = b.wait_hbm(dma);
            Ok(())
        })?;
    let mut signature = Signature::new("hbm_copy");
    let input = signature.input_hbm(Spec::new(FloatDType::F32, [16, 128]));
    let output = signature.output_hbm(Spec::new(FloatDType::F32, [16, 128]));
    let semaphore = signature.scratch_dma_semaphore();
    let typed = signature.build(|kx, args| {
        let (input, output) = (kx.open_hbm_in(args, input)?, kx.open_hbm_out(args, output)?);
        let mut semaphore = kx.open_scratch_semaphore(args, semaphore)?;
        let first = [Dim::ds(0, 8), Dim::All];
        let second = [Dim::ds(8, 8), Dim::All];
        input.view::<2, _>(first).copy_to(&output.view::<2, _>(second), &mut semaphore).wait();
        input.view::<2, _>(second).copy_to(&output.view::<2, _>(first), &mut semaphore).wait();
        Ok(())
    })?;
    assert_eq!(mosaic(&raw)?, mosaic(&typed)?);
    Ok(())
}

fn error_of(
    body: impl FnOnce(tpu_kiln::Kx<'_>, &mut tpu_kernel::Args) -> std::result::Result<(), KilnError>,
) -> Result<KilnError> {
    let def = raw_def("refused");
    Ok(build(def, body).err().ok_or("the kernel should not build")?)
}

#[test]
fn a_dma_that_is_dropped_without_a_wait_is_reported_with_its_line() -> Result {
    let line = std::cell::Cell::new(0);
    let error = error_of(|kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 1)?;
        line.set(line!() + 1);
        let _ = buffer.copy_in(&input.all(), &mut semaphore); // never waited for
        Ok(())
    })?;
    let KilnError::Unawaited { location } = &error else { return Err(format!("{error}").into()) };
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}

#[test]
fn a_buffer_still_owned_by_a_dropped_dma_reports_the_use_not_the_drop() -> Result {
    let line = std::cell::Cell::new(0);
    let error = error_of(|kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 1)?;
        let _ = buffer.copy_in(&input.all(), &mut semaphore);
        line.set(line!() + 1);
        let _ = buffer.load(); // the buffer still belongs to the DMA
        Ok(())
    })?;
    let KilnError::InFlight { location } = &error else { return Err(format!("{error}").into()) };
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}

#[test]
fn a_dma_started_outside_a_loop_and_waited_inside_it_is_refused() -> Result {
    let error = error_of(|kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 1)?;
        let dma = buffer.copy_in(&input.all(), &mut semaphore);
        kx.for_range(0, 1, (), move |_, ()| dma.wait());
        Ok(())
    })?;
    assert!(error.to_string().contains("DMA"), "{error}");
    Ok(())
}

#[test]
fn an_operand_of_another_kind_is_refused_when_declared() -> Result {
    let def = Kernel::builder("bad")
        .input(OperandSpec::hbm(spec::s32([8, 128])))
        .output(OperandSpec::hbm(spec::s32([8, 128])));
    let error = build(def, |kx, args| {
        kx.hbm_input::<2, Float>(args, 0)?;
        Ok(())
    })
    .err()
    .ok_or("the kernel should not build")?;
    assert!(matches!(error, KilnError::Declared { index: 0, .. }), "{error}");
    let _ = DType::F32;
    Ok(())
}

#[test]
fn a_forgotten_dma_is_still_caught_by_the_builder() -> Result {
    // `forget` skips the `Drop` that reports the line; `tpu-kernel` still refuses a DMA that is
    // never waited for, without the line.
    let error = error_of(|kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 1)?;
        std::mem::forget(buffer.copy_in(&input.all(), &mut semaphore));
        Ok(())
    })?;
    assert!(!matches!(error, KilnError::Unawaited { .. }), "{error}");
    assert!(error.to_string().to_lowercase().contains("dma"), "{error}");
    Ok(())
}

#[test]
fn two_copies_out_to_one_hbm_view_conflict_only_in_checked_mode() -> Result {
    // `copy_out` takes the destination by shared reference, so the types do not see the
    // overlap: the memory checker of `tpu-kernel` does (`Signature::checked_memory`).
    let two_copies = |checked: bool| -> std::result::Result<Kernel, KilnError> {
        let def = Kernel::builder("two_copies")
            .input(OperandSpec::hbm(spec::f32([8, 128])))
            .output(OperandSpec::hbm(spec::f32([8, 128])))
            .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
            .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
            .scratch(ScratchSpec::DmaSemaphore)
            .scratch(ScratchSpec::DmaSemaphore);
        let def = if checked { def.checked_memory() } else { def };
        build(def, |kx, args| {
            let out = kx.hbm_output::<2, Float>(args, 0)?;
            let (mut first, mut second) =
                (kx.scratch_vmem::<2, Float>(args, 0)?, kx.scratch_vmem::<2, Float>(args, 1)?);
            let (mut s, mut t) = (kx.dma_semaphore(args, 2)?, kx.dma_semaphore(args, 3)?);
            first.store(first.zeros());
            second.store(second.zeros());
            let one = first.copy_out(&out.all(), &mut s);
            let two = second.copy_out(&out.all(), &mut t);
            one.wait();
            two.wait();
            Ok(())
        })
    };
    assert!(two_copies(false).is_ok());
    let error = two_copies(true).err().ok_or("the checked kernel should not build")?;
    assert!(error.to_string().contains("conflicts"), "{error}");
    Ok(())
}
