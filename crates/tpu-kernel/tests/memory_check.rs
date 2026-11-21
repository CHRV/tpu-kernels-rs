//! Checked memory policy exercised through real authoring and DMA operations.
use tpu_kernel::{
    CmpIPredicate, Grid, Ix, Kernel, KernelDef, KernelError, OperandSpec, PipelineOperand,
    ScratchSpec,
};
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
            let x = a.take_vmem(1)?;
            let tile = k.zeros_like(&x)?;
            let tile = k.cast(tile, tpu_kernel::DType::S32)?;
            let offset = k.extract_int(tile, &[0, 0])?;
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
    // A scope (`tpu.region`) is followed: what it allocates dies with it.
    kernel()
        .build(|k, _| {
            k.run_scoped(&[], |_, _| Ok(()))?;
            Ok(())
        })
        .unwrap();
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

#[test]
fn loop_offsets_alignment_and_last_iteration_bounds() {
    for (steps, success) in [(2, true), (3, false)] {
        let result = kernel().build(|k, a| {
            let src = a.hbm_input(0)?;
            let mut buf = Some(a.take_vmem(0)?);
            let mut sem = Some(a.take_semaphore(2)?);
            k.fori_loop(0, steps, (), |k, i, ()| {
                let start = k.imul(i, 8);
                let start = k.multiple_of(start, 8);
                let dma = k.copy_in(
                    src.at([Ix::ds(start, 8)]),
                    buf.take().unwrap(),
                    sem.take().unwrap(),
                )?;
                let (b, s) = k.wait(dma);
                buf = Some(b);
                sem = Some(s);
                Ok(())
            })?;
            Ok(())
        });
        if success {
            assert!(result.is_ok(), "{:?}", result.err());
        } else {
            rejected(result, "outside");
        }
    }
}

#[test]
fn while_loops_are_checked_iteration_by_iteration() {
    for (limit, success) in [(16, true), (24, false)] {
        let result = kernel().build(|k, a| {
            let src = a.hbm_input(0)?;
            let mut buf = Some(a.take_vmem(0)?);
            let mut sem = Some(a.take_semaphore(2)?);
            let start = k.constant(0);
            k.while_loop(
                start,
                |k, row| Ok(k.compare(row, CmpIPredicate::Slt, limit)),
                |k, row| {
                    let at = k.multiple_of(row, 8);
                    let dma = k.copy_in(
                        src.at([Ix::ds(at, 8)]),
                        buf.take().unwrap(),
                        sem.take().unwrap(),
                    )?;
                    let (b, s) = k.wait(dma);
                    buf = Some(b);
                    sem = Some(s);
                    Ok(k.iadd(row, 8))
                },
            )?;
            Ok(())
        });
        if success {
            assert!(result.is_ok(), "{:?}", result.err());
        } else {
            rejected(result, "outside");
        }
    }
}

#[test]
fn scalar_carries_follow_every_iteration_and_overflow_is_not_a_proof() {
    for overflow in [false, true] {
        rejected(
            kernel().build(|k, a| {
                let start = k.constant(if overflow { i32::MAX } else { 0 });
                let start = k.fori_loop(0, 3, start, |k, _, offset| Ok(k.iadd(offset, 8)))?;
                let x = a.take_vmem(0)?;
                let sem = a.take_semaphore(2)?;
                let dma = k.copy_in(a.hbm_input(0)?.at([Ix::ds(start, 8)]), x, sem)?;
                let _ = k.wait(dma);
                Ok(())
            }),
            if overflow { "dynamic index" } else { "outside" },
        );
    }
}

#[test]
fn budget_limits_large_loops() {
    rejected(
        kernel().build(|k, _| {
            k.fori_loop(0, i32::MAX, (), |_, _, ()| Ok(()))?;
            Ok(())
        }),
        "budget exhausted",
    );
}

#[test]
fn unknown_condition_checks_both_branches() {
    for bad in [false, true] {
        let result = Kernel::builder("branches")
            .checked_memory()
            .input(OperandSpec::smem(spec::s32([1])))
            .output(OperandSpec::vmem(spec::f32([8, 128])))
            .build(|k, a| {
                let flag = k.smem_load(&a.smem_input(0)?, &[0.into()])?;
                let cond = k.eq(flag, 0);
                let out = a.output(0)?;
                let zero = k.zeros_like(&out)?;
                k.when_else(
                    cond,
                    |k| k.store(&out, zero),
                    |k| {
                        let offset = k.constant(if bad { 1 } else { 0 });
                        k.store(&out.at([Ix::ds(offset, 8)]), zero)
                    },
                )
            });
        if bad {
            rejected(result, "outside");
        } else {
            assert!(result.is_ok(), "{:?}", result.err());
        }
    }
}

#[test]
fn semaphore_aliases_are_canonicalized() {
    rejected(
        Kernel::builder("semaphore_alias")
            .checked_memory()
            .input(OperandSpec::hbm(spec::f32([8, 128])))
            .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
            .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
            .scratch(ScratchSpec::DmaSemaphoreGrid(vec![2]))
            .build(|k, a| {
                let grid = a.take_dma_semaphore_grid(2)?;
                let s = k.dma_semaphore_grid_at(&grid, &[0.into()])?;
                let t = k.dma_semaphore_grid_at(&grid, &[0.into()])?;
                let x = a.take_vmem(0)?;
                let y = a.take_vmem(1)?;
                let src = a.hbm_input(0)?;
                let first = k.copy_in(src, x, s)?;
                let second = k.copy_in(src, y, t)?;
                let _ = k.wait(first);
                let _ = k.wait(second);
                Ok(())
            }),
        "semaphore reused",
    );
}

#[test]
fn stream_prefetch_retains_source_lease() {
    rejected(
        Kernel::builder("stream_conflict")
            .checked_memory()
            .input(OperandSpec::hbm(spec::f32([32, 128])))
            .output(OperandSpec::hbm(spec::f32([32, 128])))
            .alias(0, 0)
            .scratch(ScratchSpec::Vmem(spec::f32([2, 8, 128])))
            .scratch(ScratchSpec::DmaSemaphores(2))
            .scratch(ScratchSpec::DmaSemaphore)
            .build(|k, a| {
                let src = a.hbm_input(0)?;
                let dst = a.hbm_output(0)?;
                let slots = a.take_vmem(0)?;
                let sems = a.take_semaphores(1)?;
                let mut extra = Some(a.take_semaphore(2)?);
                let _ = k.stream_in(src, slots, sems, (), |k, _, _, ()| {
                    let dma = k.copy_hbm(
                        src.at([Ix::ds(0, 8)]),
                        dst.at([Ix::ds(8, 8)]),
                        extra.take().unwrap(),
                    )?;
                    extra = Some(k.wait_hbm(dma));
                    Ok(())
                })?;
                Ok(())
            }),
        "conflicts",
    );
}

#[test]
fn scoped_scratch_and_pipelines_are_followed() {
    // `run_scoped` (a `tpu.region` with its own allocations), through the
    // copies of `sync_copy_in` / `sync_copy_out` and of `emit_pipeline`.
    let t = spec::f32([8, 128]);
    Kernel::builder("scoped")
        .checked_initialization()
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .scratch(ScratchSpec::Vmem(t))
        .build(|k, a| {
            let (src, dst, buffer) = (a.hbm_input(0)?, a.hbm_output(0)?, a.take_vmem(0)?);
            k.sync_copy_in(src, &buffer)?;
            k.sync_copy_out(&buffer, dst)
        })
        .unwrap();
    for (begin, end) in [(0, 1), (0, 2), (0, 5), (3, 5)] {
        let rows = i64::from(end) * 8;
        Kernel::builder("pipelined")
            .checked_initialization()
            .input(OperandSpec::hbm(spec::f32([rows, 128])))
            .output(OperandSpec::hbm(spec::f32([rows, 128])))
            .build(|k, a| {
                let (src, dst) = (a.hbm_input(0)?, a.hbm_output(0)?);
                let input = PipelineOperand::rows(src, [8, 128]);
                let output = PipelineOperand::rows(dst, [8, 128]);
                if begin > 0 {
                    // The rows before `begin` are copied first.
                    let head = Ix::ds(0, i64::from(begin) * 8);
                    let tile = k.full(&[i64::from(begin) * 8, 128], tpu_kernel::DType::F32, 0.0)?;
                    k.run_scoped(
                        &[ScratchSpec::Vmem(spec::f32([i64::from(begin) * 8, 128]))],
                        |k, s| {
                            let buffer = s.take_vmem(0)?;
                            k.store(&buffer, tile)?;
                            k.sync_copy_out(&buffer, dst.at([head]))
                        },
                    )?;
                }
                k.emit_pipeline(begin, end, &[input], &[output], |k, step| {
                    let x = k.load(&step.inputs[0])?;
                    k.store(&step.outputs[0], x)
                })
            })
            .unwrap();
    }
}
