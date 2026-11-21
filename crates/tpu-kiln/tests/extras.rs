//! The rest of the DMA surface: queues, VMEM and SMEM copies, semaphore grids, signalling
//! semaphores and remote copies, each against the same kernel written with raw calls.

use tpu_kernel::{DmaOptions, Ix, Kernel, OperandSpec, ScratchSpec};
use tpu_kiln::{Dim, DmaSem, Float, FloatDType, Hbm, Kx, Peer, Signature, Spec, build};
use tpu_types::spec;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mosaic(kernel: &Kernel) -> Result<String> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

fn same(raw: &Kernel, typed: &Kernel) -> Result {
    let (raw, typed) = (mosaic(raw)?, mosaic(typed)?);
    for (n, (a, b)) in raw.lines().zip(typed.lines()).enumerate() {
        assert_eq!(a, b, "line {n}");
    }
    assert_eq!(raw.lines().count(), typed.lines().count());
    Ok(())
}

#[test]
fn a_copy_on_the_second_queue_records_what_the_raw_copy_records() -> Result {
    let t = spec::f32([16, 128]);
    let raw = Kernel::builder("queues")
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|b, args| {
            let (x, out) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (buffer, sem) = (args.take_vmem(0)?, args.take_semaphore(1)?);
            let rows = [Ix::ds(8, 8), Ix::All];
            let dma = b.copy_in_with(x.at(rows), buffer, sem, DmaOptions { priority: 1 })?;
            let (buffer, sem) = b.wait(dma);
            let dma = b.copy_out_with(buffer, out.at(rows), sem, DmaOptions { priority: 1 })?;
            let _ = b.wait(dma);
            Ok(())
        })?;
    let f32s = FloatDType::F32;
    let mut signature = Signature::new("queues");
    let x = signature.input_hbm(Spec::new(f32s, [16, 128]));
    let out = signature.output_hbm(Spec::new(f32s, [16, 128]));
    let buffer = signature.scratch_vmem(Spec::new(f32s, [8, 128]));
    let semaphore = signature.scratch_dma_semaphore();
    let typed = signature.build(|kx, args| {
        let (x, out) = (kx.open_hbm_in(args, x)?, kx.open_hbm_out(args, out)?);
        let mut buffer = kx.open_scratch_vmem(args, buffer)?;
        let mut sem = kx.open_scratch_semaphore(args, semaphore)?;
        let rows = [Dim::ds(8, 8), Dim::All];
        let options = DmaOptions { priority: 1 };
        buffer.copy_in_with(&x.view::<2, _>(rows), &mut sem, options).wait();
        buffer.copy_out_with(&out.view::<2, _>(rows), &mut sem, options).wait();
        Ok(())
    })?;
    same(&raw, &typed)
}

#[test]
fn a_vmem_to_vmem_copy_records_what_the_raw_copy_records() -> Result {
    let raw = Kernel::builder("vmem_copy")
        .output(OperandSpec::vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|b, args| {
            let (from, to) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let sem = args.take_semaphore(2)?;
            let ones = b.full(&[8, 128], tpu_kernel::DType::F32, 1.0)?;
            b.store(&from, ones)?;
            let dma = b.copy_vmem(from, to, sem)?;
            let (_, to, _) = b.wait_vmem(dma);
            let y = b.load(&to)?;
            b.store(&args.output(0)?, y)
        })?;
    let f32s = FloatDType::F32;
    let mut signature = Signature::new("vmem_copy");
    let out = signature.output(Spec::new(f32s, [8, 128]));
    let from = signature.scratch_vmem(Spec::new(f32s, [8, 128]));
    let to = signature.scratch_vmem(Spec::new(f32s, [8, 128]));
    let semaphore = signature.scratch_dma_semaphore();
    let typed = signature.build(|kx, args| {
        let mut from = kx.open_scratch_vmem(args, from)?;
        let mut to = kx.open_scratch_vmem(args, to)?;
        let mut sem = kx.open_scratch_semaphore(args, semaphore)?;
        from.store(kx.full([8, 128], f32s, 1.0));
        from.copy_to(&mut to, &mut sem).wait();
        kx.open_out(args, out)?.store(to.load());
        Ok(())
    })?;
    same(&raw, &typed)
}

#[test]
fn a_remote_copy_records_what_the_raw_remote_copy_records() -> Result {
    let t = spec::f32([8, 128]);
    let raw = Kernel::builder("remote_copy")
        .collective_id(0)
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (x, out) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (send, receive) = (args.take_semaphore(0)?, args.take_semaphore(1)?);
            let barrier = k.barrier_semaphore()?;
            k.signal_remote(barrier, 1, 3);
            k.wait_signal(barrier, 1);
            let copy = k.copy_remote(x, out, send, receive, 3)?;
            let _ = k.wait_remote(copy);
            Ok(())
        })?;
    let f32s = FloatDType::F32;
    let mut signature = Signature::new("remote_copy");
    signature.configure(|def| def.collective_id(0));
    let x = signature.input_hbm(Spec::new(f32s, [8, 128]));
    let out = signature.output_hbm(Spec::new(f32s, [8, 128]));
    let (send, receive) = (signature.scratch_dma_semaphore(), signature.scratch_dma_semaphore());
    let typed = signature.build(|kx, args| {
        let (x, out) = (kx.open_hbm_in(args, x)?, kx.open_hbm_out(args, out)?);
        let mut send = kx.open_scratch_semaphore(args, send)?;
        let mut receive = kx.open_scratch_semaphore(args, receive)?;
        let barrier = kx.barrier_semaphore();
        barrier.signal_remote(1, Peer::from(3));
        barrier.wait(1);
        kx.copy_remote(&x.all(), &out.all(), &mut send, &mut receive, 3).wait();
        Ok(())
    })?;
    same(&raw, &typed)?;

    // The same with `#[tpu_kiln::kernel]`: the two semaphores are scratch parameters.
    #[tpu_kiln::kernel(configure = |s| s.configure(|def| def.collective_id(0)))]
    fn remote_copy(
        kx: Kx,
        #[hbm(FloatDType::F32, [8, 128])] x: &Hbm<2, Float>,
        #[hbm(FloatDType::F32, [8, 128])] out: &mut Hbm<2, Float>,
        #[scratch] mut send: DmaSem,
        #[scratch] mut receive: DmaSem,
    ) {
        let barrier = kx.barrier_semaphore();
        barrier.signal_remote(1, Peer::from(3));
        barrier.wait(1);
        kx.copy_remote(&x.all(), &out.all(), &mut send, &mut receive, 3).wait();
    }
    same(&raw, &remote_copy()?)
}

fn vmem_remote_def(name: &str) -> tpu_kernel::KernelDef {
    let t = spec::f32([8, 128]);
    Kernel::builder(name)
        .collective_id(0)
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .scratch(ScratchSpec::Vmem(t.clone()))
        .scratch(ScratchSpec::Vmem(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
}

#[test]
fn a_remote_copy_between_vmem_buffers_records_what_the_raw_remote_copy_records() -> Result {
    let raw = vmem_remote_def("vmem_remote").build(|k, args| {
        let (x, out) = (args.hbm_input(0)?, args.hbm_output(0)?);
        let (source, target) = (args.take_vmem(0)?, args.take_vmem(1)?);
        let (local, send, receive) =
            (args.take_semaphore(2)?, args.take_semaphore(3)?, args.take_semaphore(4)?);
        let dma = k.copy_in(x, source, local)?;
        let (source, local) = k.wait(dma);
        let copy = k.copy_remote(&source, &target, send, receive, 1)?;
        let _ = k.wait_remote(copy);
        let tile = k.load(&target)?;
        k.store(&source, tile)?;
        let dma = k.copy_out(source, out, local)?;
        let _ = k.wait(dma);
        Ok(())
    })?;
    let typed = build(vmem_remote_def("vmem_remote"), |kx, args| {
        let x = kx.hbm_input::<2, Float>(args, 0)?;
        let out = kx.hbm_output::<2, Float>(args, 0)?;
        let mut source = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut target = kx.scratch_vmem::<2, Float>(args, 1)?;
        let mut local = kx.dma_semaphore(args, 2)?;
        let (mut send, mut receive) = (kx.dma_semaphore(args, 3)?, kx.dma_semaphore(args, 4)?);
        let _ = source.fetch(&x.all(), &mut local);
        kx.copy_remote(&mut source, &mut target, &mut send, &mut receive, 1).wait();
        // Both buffers come back with the wait.
        source.store(target.load());
        let _ = source.write_back(&out.all(), &mut local);
        Ok(())
    })?;
    same(&raw, &typed)
}

#[test]
fn a_remote_copy_on_a_buffer_still_owned_by_a_dropped_dma_reports_the_copy() -> Result {
    let line = std::cell::Cell::new(0);
    let error = build(vmem_remote_def("in_flight"), |kx, args| {
        let x = kx.hbm_input::<2, Float>(args, 0)?;
        let mut source = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut target = kx.scratch_vmem::<2, Float>(args, 1)?;
        let mut local = kx.dma_semaphore(args, 2)?;
        let (mut send, mut receive) = (kx.dma_semaphore(args, 3)?, kx.dma_semaphore(args, 4)?);
        let _ = source.copy_in(&x.all(), &mut local); // never waited for
        line.set(line!() + 1);
        kx.copy_remote(&mut source, &mut target, &mut send, &mut receive, 1).wait();
        Ok(())
    })
    .err()
    .ok_or("the kernel should not build")?;
    let tpu_kiln::KilnError::InFlight { location } = &error else {
        return Err(format!("{error}").into());
    };
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}

#[test]
fn a_remote_copy_with_a_semaphore_left_taken_reports_the_copy() -> Result {
    let line = std::cell::Cell::new(0);
    let error = build(vmem_remote_def("in_flight"), |kx, args| {
        let x = kx.hbm_input::<2, Float>(args, 0)?;
        let out = kx.hbm_output::<2, Float>(args, 0)?;
        let mut source = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut send = kx.dma_semaphore(args, 3)?;
        let mut receive = kx.dma_semaphore(args, 4)?;
        let _ = source.copy_in(&x.all(), &mut send); // never waited for: `send` stays taken
        line.set(line!() + 1);
        kx.copy_remote(&x.all(), &out.all(), &mut send, &mut receive, 1).wait();
        Ok(())
    })
    .err()
    .ok_or("the kernel should not build")?;
    let tpu_kiln::KilnError::InFlight { location } = &error else {
        return Err(format!("{error}").into());
    };
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}

#[test]
fn a_float_kind_is_still_checked_on_hbm_operands() {
    let def = Kernel::builder("bad").input(OperandSpec::hbm(spec::s32([8, 128])));
    let result = build(def, |kx, args| {
        kx.hbm_input::<2, Float>(args, 0)?;
        Ok(())
    });
    assert!(result.is_err());
}
