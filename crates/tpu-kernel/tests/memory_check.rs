//! Checked memory policy exercised through real authoring and DMA operations.
use tpu_kernel::{Grid, Ix, Kernel, KernelDef, KernelError, OperandSpec, ScratchSpec};
use tpu_types::spec;

fn kernel() -> KernelDef {
    Kernel::builder("checked")
        .checked_memory()
        .input(OperandSpec::hbm(spec::f32([16, 128])))
        .output(OperandSpec::hbm(spec::f32([16, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
}
fn rejected(result: Result<Kernel, KernelError>, text: &str) {
    assert!(
        matches!(&result, Err(KernelError::Memory(message)) if message.contains(text)),
        "{:?}",
        result.err()
    );
}

#[test]
fn overlapping_writes_rejected_but_disjoint_rows_allowed() {
    for (second_row, success) in [(0, false), (4, false), (8, true)] {
        let result = kernel().build(|k, a| {
            let dst = a.hbm_output(0)?;
            let x = a.take_vmem(0)?;
            let y = a.take_vmem(1)?;
            let zero = k.zeros_like(&x)?;
            k.store(&x, zero)?;
            k.store(&y, zero)?;
            let s = a.take_semaphore(2)?;
            let t = a.take_semaphore(3)?;
            let first = k.copy_out(x, dst.at([Ix::ds(0, 8)]), s)?;
            let second = k.copy_out(y, dst.at([Ix::ds(second_row, 8)]), t)?;
            let _ = k.wait(first);
            let _ = k.wait(second);
            Ok(())
        });
        if success {
            assert!(result.is_ok(), "{:?}", result.err());
        } else {
            rejected(result, "conflicts");
        }
    }
}

#[test]
fn shared_reads_and_wait_release() {
    let result = kernel().alias(0, 0).build(|k, a| {
        let src = a.hbm_input(0)?.at([Ix::ds(0, 8)]);
        let dst = a.hbm_output(0)?.at([Ix::ds(0, 8)]);
        let x = a.take_vmem(0)?;
        let y = a.take_vmem(1)?;
        let s = a.take_semaphore(2)?;
        let t = a.take_semaphore(3)?;
        let first = k.copy_in(src.clone(), x, s)?;
        let second = k.copy_in(src, y, t)?;
        let (x, s) = k.wait(first);
        let _ = k.wait(second);
        let write = k.copy_out(x, dst, s)?;
        let _ = k.wait(write);
        Ok(())
    });
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn declared_alias_cannot_write_during_read() {
    rejected(
        kernel().alias(0, 0).build(|k, a| {
            let src = a.hbm_input(0)?.at([Ix::ds(0, 8)]);
            let dst = a.hbm_output(0)?.at([Ix::ds(0, 8)]);
            let x = a.take_vmem(0)?;
            let y = a.take_vmem(1)?;
            let zero = k.zeros_like(&y)?;
            k.store(&y, zero)?;
            let s = a.take_semaphore(2)?;
            let t = a.take_semaphore(3)?;
            let read = k.copy_in(src, x, s)?;
            let write = k.copy_out(y, dst, t)?;
            let _ = k.wait(read);
            let _ = k.wait(write);
            Ok(())
        }),
        "conflicts",
    );
}

#[test]
fn self_copy_and_alias_copy_rejected() {
    for alias in [false, true] {
        let def = if alias { kernel().alias(0, 0) } else { kernel() };
        rejected(
            def.build(|k, a| {
                let src = a.hbm_input(0)?;
                let dst = if alias { a.hbm_output(0)? } else { src };
                let s = a.take_semaphore(2)?;
                let dma = k.copy_hbm(src, dst, s)?;
                let _ = k.wait_hbm(dma);
                Ok(())
            }),
            "overlaps",
        );
    }
}

#[test]
fn dynamic_bounds_are_rejected() {
    rejected(
        kernel().build(|k, a| {
            let offset = k.iadd(0, 0);
            let src = a.hbm_input(0)?.at([Ix::ds(offset, 8)]);
            let x = a.take_vmem(0)?;
            let s = a.take_semaphore(2)?;
            let dma = k.copy_in(src, x, s)?;
            let _ = k.wait(dma);
            Ok(())
        }),
        "dynamic index",
    );
}

#[test]
fn alignment_promises_are_checked_even_if_unused() {
    for (n, m, success) in [(128, 128, true), (1, 128, false), (0, 0, false)] {
        let result = Kernel::builder("alignment").checked_memory().build(|k, _| {
            let value = k.constant(n);
            let _ = k.multiple_of(value, m);
            Ok(())
        });
        if success {
            assert!(result.is_ok());
        } else {
            rejected(result, "divisibility");
        }
    }
}

#[test]
fn nested_regions_and_grids_require_separate_proofs() {
    rejected(kernel().grid(Grid::new([2])).build(|_, _| Ok(())), "empty grid");
    rejected(
        kernel().build(|k, _| {
            k.fori_loop(0, 2, (), |_, _, ()| Ok(()))?;
            Ok(())
        }),
        "control-flow",
    );
}

#[test]
fn static_out_of_bounds_still_fails() {
    let result = kernel().build(|k, a| {
        let src = a.hbm_input(0)?.at([Ix::ds(12, 8)]);
        let x = a.take_vmem(0)?;
        let s = a.take_semaphore(2)?;
        let dma = k.copy_in(src, x, s)?;
        let _ = k.wait(dma);
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::Index(_))));
}

#[test]
fn copied_smem_handle_cannot_access_dma_destination() {
    let result = Kernel::builder("smem_lease")
        .checked_memory()
        .output(OperandSpec::smem(spec::s32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::s32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, a| {
            let dst = a.smem_output(0)?;
            let buf = a.take_vmem(0)?;
            let s = a.take_semaphore(1)?;
            let dma = k.copy_to_smem(buf, &dst, s)?;
            let _ = k.smem_load(&dst, &[0.into(), 0.into()])?;
            let _ = k.wait_smem(dma);
            Ok(())
        });
    rejected(result, "conflicts");
}

#[test]
fn remote_dma_requires_authorization() {
    rejected(
        Kernel::builder("remote")
            .checked_memory()
            .input(OperandSpec::hbm(spec::f32([8, 128])))
            .output(OperandSpec::hbm(spec::f32([8, 128])))
            .scratch(ScratchSpec::DmaSemaphore)
            .scratch(ScratchSpec::DmaSemaphore)
            .build(|k, a| {
                let src = a.hbm_input(0)?;
                let dst = a.hbm_output(0)?;
                let send = a.take_semaphore(0)?;
                let recv = a.take_semaphore(1)?;
                let dma = k.copy_remote(src, dst, send, recv, 1)?;
                let _ = k.wait_remote(dma);
                Ok(())
            }),
        "authorization",
    );
}

#[test]
fn squeezed_aliases_retain_allocation_coordinates() {
    rejected(
        Kernel::builder("squeeze")
            .checked_memory()
            .input(OperandSpec::hbm(spec::f32([2, 8, 128])))
            .output(OperandSpec::hbm(spec::f32([2, 8, 128])))
            .alias(0, 0)
            .scratch(ScratchSpec::DmaSemaphore)
            .build(|k, a| {
                let src = a.hbm_input(0)?.at([Ix::at(1)]);
                let dst = a.hbm_output(0)?.at([Ix::at(1)]);
                let sem = a.take_semaphore(0)?;
                let dma = k.copy_hbm(src, dst, sem)?;
                let _ = k.wait_hbm(dma);
                Ok(())
            }),
        "overlaps",
    );
}
