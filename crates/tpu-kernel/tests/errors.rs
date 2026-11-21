//! Build-time errors of the kernel API.

use tpu_kernel::{
    CmpIPredicate, Grid, IndexMap, Ix, Kernel, KernelError, OperandSpec, ScratchSpec,
};
use tpu_types::{DType, TensorSpec, spec};

fn dma_kernel() -> tpu_kernel::KernelDef {
    let t = spec::f32([8, 128]);
    Kernel::builder("dma")
        .grid(Grid::new([2]))
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .scratch(ScratchSpec::Vmem(t))
        .scratch(ScratchSpec::DmaSemaphore)
}

#[test]
fn unawaited_dma_is_rejected() {
    let result = dma_kernel().build(|k, args| {
        let (src, buf, sem) = (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphore(1)?);
        let _forgotten = k.copy_in(src, buf, sem)?;
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::UnawaitedDma(1))));
}

#[test]
fn dma_must_not_cross_a_when_region() {
    let result = dma_kernel().build(|k, args| {
        let (src, buf, sem) = (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphore(1)?);
        let step = k.program_id(0)?;
        let first = k.eq(step, 0);
        let mut started = None;
        k.when(first, |k| {
            started = Some(k.copy_in(src, buf, sem)?);
            Ok(())
        })?;
        if let Some(dma) = started {
            let _ = k.wait(dma);
        }
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)));
}

#[test]
fn awaited_dma_builds() {
    let result = dma_kernel().build(|k, args| {
        let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
        let (buf, sem) = (args.take_vmem(0)?, args.take_semaphore(1)?);
        let dma = k.copy_in(src, buf, sem)?;
        let (buf, sem) = k.wait(dma);
        let dma = k.copy_out(buf, dst, sem)?;
        let _ = k.wait(dma);
        Ok(())
    });
    assert!(result.is_ok(), "{:?}", result.err());
}

/// The error of a handle taken twice, distinct from the one under test.
fn taken() -> KernelError {
    KernelError::Operand("handle already taken".to_owned())
}

/// Two buffers and two semaphores, for DMAs swapped one for another.
fn swap_kernel() -> tpu_kernel::KernelDef {
    let t = spec::f32([8, 128]);
    Kernel::builder("swap")
        .grid(Grid::new([2]))
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .scratch(ScratchSpec::Vmem(t.clone()))
        .scratch(ScratchSpec::Vmem(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
}

#[test]
fn dma_swapped_inside_when_crosses_its_region() {
    // The count of DMAs in flight is the same before and after the `when`,
    // but the second copy is started only when the condition holds, and
    // waited for whether or not it does.
    let result = swap_kernel().build(|k, args| {
        let src = args.hbm_input(0)?;
        let (a, b) = (args.take_vmem(0)?, args.take_vmem(1)?);
        let (sa, sb) = (args.take_semaphore(2)?, args.take_semaphore(3)?);
        let mut pending = Some(k.copy_in(src, a, sa)?);
        let mut spare = Some((b, sb));
        let step = k.program_id(0)?;
        let first = k.eq(step, 0);
        k.when(first, |k| {
            let dma = pending.take().ok_or_else(taken)?;
            let _ = k.wait(dma);
            let (b, sb) = spare.take().ok_or_else(taken)?;
            pending = Some(k.copy_in(src, b, sb)?);
            Ok(())
        })?;
        if let Some(dma) = pending {
            let _ = k.wait(dma);
        }
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)), "{:?}", result.err());
}

#[test]
fn dma_swapped_inside_fori_loop_crosses_its_region() {
    // Hand-written double buffering: each iteration would wait for the copy
    // of the previous one, but the body is recorded once, so every iteration
    // waits for the same start and restarts a copy still in flight.
    let result = swap_kernel().build(|k, args| {
        let src = args.hbm_input(0)?;
        let (a, b) = (args.take_vmem(0)?, args.take_vmem(1)?);
        let (sa, sb) = (args.take_semaphore(2)?, args.take_semaphore(3)?);
        let mut pending = Some(k.copy_in(src, a, sa)?);
        let mut spare = Some((b, sb));
        k.fori_loop(0, 4, (), |k, _, ()| {
            let dma = pending.take().ok_or_else(taken)?;
            let (a, sa) = k.wait(dma);
            let (b, sb) = spare.replace((a, sa)).ok_or_else(taken)?;
            pending = Some(k.copy_in(src, b, sb)?);
            Ok(())
        })?;
        if let Some(dma) = pending {
            let _ = k.wait(dma);
        }
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)), "{:?}", result.err());
}

#[test]
fn dma_swapped_inside_run_scoped_crosses_its_region() {
    // `run_scoped` runs its body once, but it is a region like the others: a
    // DMA is waited for in the block that started it.
    let result = swap_kernel().build(|k, args| {
        let src = args.hbm_input(0)?;
        let (a, b) = (args.take_vmem(0)?, args.take_vmem(1)?);
        let (sa, sb) = (args.take_semaphore(2)?, args.take_semaphore(3)?);
        let mut pending = Some(k.copy_in(src, a, sa)?);
        let mut spare = Some((b, sb));
        k.run_scoped(&[], |k, _| {
            let dma = pending.take().ok_or_else(taken)?;
            let _ = k.wait(dma);
            let (b, sb) = spare.take().ok_or_else(taken)?;
            pending = Some(k.copy_in(src, b, sb)?);
            Ok(())
        })?;
        if let Some(dma) = pending {
            let _ = k.wait(dma);
        }
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)), "{:?}", result.err());
}

#[test]
fn dma_crossing_fails_the_kernel_even_if_the_region_error_is_dropped() {
    let result = swap_kernel().build(|k, args| {
        let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
        let (a, b) = (args.take_vmem(0)?, args.take_vmem(1)?);
        let (sa, sb) = (args.take_semaphore(2)?, args.take_semaphore(3)?);
        let mut pending = Some(k.copy_in(src, a, sa)?);
        let mut spare = Some((b, sb));
        let step = k.program_id(0)?;
        let first = k.eq(step, 0);
        let dropped = k.when(first, |k| {
            let dma = pending.take().ok_or_else(taken)?;
            let _ = k.wait(dma);
            let (b, sb) = spare.take().ok_or_else(taken)?;
            pending = Some(k.copy_out(b, dst, sb)?);
            Ok(())
        });
        assert!(matches!(dropped, Err(KernelError::DmaCrossesRegion)));
        if let Some(dma) = pending {
            let _ = k.wait(dma);
        }
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)), "{:?}", result.err());
}

#[test]
fn dmas_started_and_waited_in_one_region_build() {
    let result = swap_kernel().build(|k, args| {
        let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
        let (a, b) = (args.take_vmem(0)?, args.take_vmem(1)?);
        let (sa, sb) = (args.take_semaphore(2)?, args.take_semaphore(3)?);
        let step = k.program_id(0)?;
        let first = k.eq(step, 0);
        let mut a = Some((a, sa));
        k.when(first, |k| {
            let (a, sa) = a.take().ok_or_else(taken)?;
            let dma = k.copy_in(src, a, sa)?;
            let _ = k.wait(dma);
            Ok(())
        })?;
        let mut b = Some((b, sb));
        k.fori_loop(0, 4, (), |k, _, ()| {
            let (b, sb) = b.take().ok_or_else(taken)?;
            let dma = k.copy_in(src, b, sb)?;
            let (b, sb) = k.wait(dma);
            let dma = k.copy_out(b, dst, sb)?;
            let _ = k.wait(dma);
            Ok(())
        })?;
        Ok(())
    });
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn scratch_can_be_taken_once() {
    let result = dma_kernel().build(|_, args| {
        let _first = args.take_semaphore(1)?;
        let _second = args.take_semaphore(1)?;
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::Operand(_))));
}

#[test]
fn hbm_operands_cannot_be_loaded_as_vmem() {
    let result = dma_kernel().build(|_, args| {
        args.input(0)?;
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::Operand(_))));
}

#[test]
fn dma_shapes_must_match() {
    let result = Kernel::builder("bad_dma")
        .input(OperandSpec::hbm(spec::f32([16, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, buf, sem) = (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphore(1)?);
            let dma = k.copy_in(src, buf, sem)?;
            let _ = k.wait(dma);
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn mismatched_tiles_are_rejected() {
    let a = OperandSpec::vmem(spec::f32([8, 128]));
    let b = OperandSpec::vmem(spec::f32([16, 128]));
    let result = Kernel::builder("bad").input(a.clone()).input(b).output(a).build(|k, args| {
        let x = k.load(&args.input(0)?)?;
        let y = k.load(&args.input(1)?)?;
        k.add(x, y)?;
        Ok(())
    });
    match result {
        Err(KernelError::TileMismatch { op: "add", lhs, rhs }) => {
            assert_eq!(lhs, "8x128xf32");
            assert_eq!(rhs, "16x128xf32");
        }
        other => panic!("expected a tile mismatch, got {:?}", other.err()),
    }
}

#[test]
fn unsigned_division_is_supported() {
    let u = OperandSpec::vmem(TensorSpec::new(DType::U32, [8, 128]));
    let result = Kernel::builder("udiv").input(u.clone()).output(u).build(|k, args| {
        let (x_ref, out) = (args.input(0)?, args.output(0)?);
        let x = k.load(&x_ref)?;
        let q = k.div(x, x)?;
        k.store(&out, q)
    });
    assert!(result.is_ok());
}

#[test]
fn bit_operations_need_integers() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let result = Kernel::builder("bad_and").input(t.clone()).output(t).build(|k, args| {
        let x = k.load(&args.input(0)?)?;
        k.bit_and(x, x)?;
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::UnsupportedDType { op: "bit_and", .. })));
}

#[test]
fn transpose_and_reshape_check_shapes() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let result = Kernel::builder("bad_shapes").input(t.clone()).output(t).build(|k, args| {
        let x = k.load(&args.input(0)?)?;
        assert!(k.permute(x, &[0, 0]).is_err());
        assert!(k.reshape(x, &[3, 128]).is_err());
        assert!(k.slice(x, &[4, 0], &[8, 128]).is_err());
        let wide = k.reshape(x, &[2, 4, 128])?;
        assert_eq!(k.dims(wide), [2, 4, 128]);
        Ok(())
    });
    assert!(result.is_ok());
}

#[test]
fn cond_branches_must_agree_with_like() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let wide = OperandSpec::vmem(spec::f32([16, 128]));
    let result =
        Kernel::builder("bad_cond").input(t.clone()).input(wide).output(t).build(|k, args| {
            let (x, y) = (k.load(&args.input(0)?)?, k.load(&args.input(1)?)?);
            let always = k.eq(0, 0);
            k.cond(always, x, |_| Ok(x), |_| Ok(y))?;
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn inferred_cond_branches_must_agree() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let wide = OperandSpec::vmem(spec::f32([16, 128]));
    let result =
        Kernel::builder("bad_cond").input(t.clone()).input(wide).output(t).build(|k, args| {
            let (x, y) = (k.load(&args.input(0)?)?, k.load(&args.input(1)?)?);
            let always = k.eq(0, 0);
            k.cond_inferred(always, |_| Ok(x), |_| Ok(y))?;
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn inferred_cond_yields_the_types_of_its_branches() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let result = Kernel::builder("cond").input(t.clone()).output(t).build(|k, args| {
        let (x, out) = (k.load(&args.input(0)?)?, args.output(0)?);
        let first = k.eq(0, 1);
        let (tile, (count, ())) = k.cond_inferred(
            first,
            |k| Ok((k.add(x, x)?, (k.constant(1), ()))),
            |k| Ok((k.mul(x, x)?, (k.constant(2), ()))),
        )?;
        let count = k.broadcast(count, tile)?;
        let total = k.add(tile, count)?;
        k.store(&out, total)
    });
    assert!(result.is_ok());
}

#[test]
fn while_loop_body_keeps_the_carry_types() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let result = Kernel::builder("while").input(t.clone()).output(t).build(|k, args| {
        let (x, out) = (k.load(&args.input(0)?)?, args.output(0)?);
        let start = k.constant(0);
        let (_, tile) = k.while_loop(
            (start, x),
            |k, (i, _)| Ok(k.compare(i, CmpIPredicate::Slt, 4)),
            |k, (i, tile)| Ok((k.iadd(i, 1), k.cast(tile, DType::BF16)?)),
        )?;
        k.store(&out, tile)
    });
    assert!(matches!(result, Err(KernelError::Shape(_))), "{:?}", result.err());
}

#[test]
fn loop_step_must_be_positive() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let result = Kernel::builder("bad_step").input(t.clone()).output(t).build(|k, _| {
        k.fori_loop_step(0, 4, 0, (), |_, _, ()| Ok(()))?;
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::Grid(_))));
}

#[test]
fn smem_operands_are_allowed_with_a_grid() {
    let result = Kernel::builder("smem_with_grid")
        .grid(Grid::new([2]))
        .output(OperandSpec::smem(spec::s32([4])))
        .build(|_, _| Ok(()));
    assert!(result.is_ok());
}

#[test]
fn scalar_prefetch_must_be_integer() {
    let result = Kernel::builder("bad_prefetch")
        .grid(Grid::new([2]))
        .scalar_prefetch(spec::f32([4]))
        .build(|_, _| Ok(()));
    assert!(matches!(result, Err(KernelError::Operand(_))));
}

#[test]
fn masked_store_mask_must_match() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let wide = OperandSpec::vmem(spec::f32([16, 128]));
    let result =
        Kernel::builder("bad_mask").input(t.clone()).input(wide).output(t).build(|k, args| {
            let (x, y) = (k.load(&args.input(0)?)?, k.load(&args.input(1)?)?);
            let mask = k.compare_tiles(y, tpu_kernel::Comparison::Gt, y)?;
            k.store_masked(&args.output(0)?, x, mask)
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn run_scoped_must_wait_for_its_dmas() {
    let result = dma_kernel().build(|k, args| {
        let src = args.hbm_input(0)?;
        k.run_scoped(
            &[ScratchSpec::Vmem(spec::f32([8, 128])), ScratchSpec::DmaSemaphore],
            |k, scope| {
                let (buf, sem) = (scope.take_vmem(0)?, scope.take_semaphore(1)?);
                let _forgotten = k.copy_in(src, buf, sem)?;
                Ok(())
            },
        )
    });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)));
}

#[test]
fn loop_carry_types_must_not_change() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let wide = OperandSpec::vmem(spec::f32([16, 128]));
    let result =
        Kernel::builder("bad_loop").input(t.clone()).input(wide).output(t).build(|k, args| {
            let (x, y) = (k.load(&args.input(0)?)?, k.load(&args.input(1)?)?);
            k.fori_loop(0, 4, x, |_, _, _| Ok(y))?;
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn blocked_operands_need_a_grid() {
    let t = spec::f32([256, 128]);
    let result = Kernel::builder("no_grid")
        .input(OperandSpec::blocked(t.clone(), [128, 128], IndexMap::axes([0, 0])))
        .output(OperandSpec::vmem(t))
        .build(|_, _| Ok(()));
    assert!(matches!(result, Err(KernelError::Grid(_))));
}

#[test]
fn index_map_rank_must_match_the_block() {
    let t = spec::f32([256, 128]);
    let result = Kernel::builder("bad_map")
        .grid(Grid::new([2]))
        .input(OperandSpec::blocked(t.clone(), [128, 128], IndexMap::axes([0])))
        .output(OperandSpec::vmem(t))
        .build(|_, _| Ok(()));
    assert!(matches!(result, Err(KernelError::IndexMap(_))));
}

/// Builds a kernel over one `f32[8, 128]` input and output whose body is
/// `body`, given the loaded input.
fn with_tile(
    body: impl FnOnce(&mut tpu_kernel::KernelBuilder<'_>, tpu_kernel::Tile) -> Result<(), KernelError>,
) -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    Kernel::builder("tile").input(OperandSpec::vmem(t.clone())).output(OperandSpec::vmem(t)).build(
        |k, args| {
            let x = k.load(&args.input(0)?)?;
            body(k, x)
        },
    )
}

#[test]
fn select_needs_a_mask_of_the_tile_shape() {
    let result = with_tile(|k, x| {
        let row = k.iota(&[8, 1], 0)?;
        let zero = k.full(&[8, 1], DType::S32, 0.0)?;
        let mask = k.compare_tiles(row, tpu_kernel::Comparison::Eq, zero)?;
        let ones = k.splat(1.0, x)?;
        k.select_tiles(mask, x, ones).map(|_| ())
    });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn reductions_need_rank_two() {
    let result = with_tile(|k, x| k.reduce_sum(x, 2).map(|_| ()));
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn bf16_reductions_need_a_cast_first() {
    let result = with_tile(|k, x| {
        let narrow = k.cast(x, DType::BF16)?;
        k.reduce_max(narrow, 1).map(|_| ())
    });
    assert!(matches!(result, Err(KernelError::UnsupportedDType { op: "reduce", .. })));
}

#[test]
fn broadcast_only_stretches_size_one_dimensions() {
    let result = with_tile(|k, x| k.broadcast_to(x, &[16, 128]).map(|_| ()));
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn transcendentals_need_floats() {
    let result = with_tile(|k, x| {
        let ints = k.cast(x, DType::S32)?;
        k.exp(ints).map(|_| ())
    });
    assert!(matches!(result, Err(KernelError::UnsupportedDType { op: "exp", .. })));
}

#[test]
fn casts_to_64_bit_types_are_rejected() {
    let result = with_tile(|k, x| k.cast(x, DType::S64).map(|_| ()));
    assert!(matches!(
        result,
        Err(KernelError::UnsupportedDType { op: "cast (no 64-bit types)", .. })
    ));
}

#[test]
fn casts_between_16_bit_floats_are_rejected() {
    // Pallas has no lowering for them either.
    let result = with_tile(|k, x| {
        let half = k.cast(x, DType::BF16)?;
        k.cast(half, DType::F16).map(|_| ())
    });
    assert!(matches!(result, Err(KernelError::UnsupportedDType { op: "cast", .. })));
}

#[test]
fn narrow_integer_casts_are_accepted() {
    let result = with_tile(|k, x| {
        let bytes = k.cast(x, DType::U8)?;
        let wide = k.cast(bytes, DType::S32)?;
        k.cast(wide, DType::S16).map(|_| ())
    });
    assert!(result.is_ok());
}

#[test]
fn integer_constants_must_fit_their_type() {
    let result = with_tile(|k, _| k.full(&[32, 128], DType::U8, 256.0).map(|_| ()));
    assert!(matches!(result, Err(KernelError::Shape(_))));
    let result = with_tile(|k, _| k.full(&[32, 128], DType::S8, -128.0).map(|_| ()));
    assert!(result.is_ok());
}

#[test]
fn integer_constants_must_be_integral() {
    let result = with_tile(|k, _| k.full(&[8, 128], DType::S32, 0.5).map(|_| ()));
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

/// Builds a kernel over one `f32[64, 128]` VMEM input and output whose body
/// is `body`.
fn with_refs(
    body: impl FnOnce(
        &mut tpu_kernel::KernelBuilder<'_>,
        tpu_kernel::Ref,
        tpu_kernel::Ref,
    ) -> Result<(), KernelError>,
) -> Result<Kernel, KernelError> {
    let t = spec::f32([64, 128]);
    Kernel::builder("refs")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| body(k, args.input(0)?, args.output(0)?))
}

#[test]
fn static_slices_must_stay_in_bounds() {
    let result = with_refs(|k, x, _| k.load(&x.at([Ix::ds(60, 8)])).map(|_| ()));
    assert!(matches!(result, Err(KernelError::Index(_))));
}

#[test]
fn indices_must_not_outnumber_dimensions() {
    let result = with_refs(|k, x, _| k.load(&x.at([Ix::at(0), Ix::at(0), Ix::at(0)])).map(|_| ()));
    assert!(matches!(result, Err(KernelError::Index(_))));
}

#[test]
fn stores_into_a_slice_need_its_shape() {
    let result = with_refs(|k, x, out| {
        let rows = k.load(&x.at([Ix::ds(0, 8)]))?;
        k.store(&out.at([Ix::ds(8, 16)]), rows)
    });
    assert!(matches!(result, Err(KernelError::StoreMismatch { .. })));
}

#[test]
fn a_single_position_drops_its_dimension() {
    let result = with_refs(|k, x, out| {
        let row = k.load(&x.at([Ix::at(3)]))?;
        assert_eq!(k.dims(row), [128]);
        k.store(&out.at([Ix::at(5)]), row)
    });
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn dma_of_a_slice_needs_the_buffer_shape() {
    let result = Kernel::builder("bad_slice_dma")
        .input(OperandSpec::hbm(spec::f32([64, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, buf, sem) = (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphore(1)?);
            let dma = k.copy_in(src.at([Ix::ds(0, 16)]), buf, sem)?;
            let _ = k.wait(dma);
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

fn stream_kernel(slots: [i64; 3], semaphores: i64) -> Result<Kernel, KernelError> {
    Kernel::builder("stream")
        .input(OperandSpec::hbm(spec::f32([64, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32(slots)))
        .scratch(ScratchSpec::DmaSemaphores(semaphores))
        .build(|k, args| {
            let (src, slots, sems) =
                (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphores(1)?);
            let (_, slots, _) = k.stream_in(src, slots, sems, (), |_, _, _, ()| Ok(()))?;
            // Idle again: the slots can be read.
            k.load(&slots).map(|_| ())
        })
}

#[test]
fn stream_in_builds_with_two_slots() {
    let result = stream_kernel([2, 8, 128], 2);
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn stream_in_needs_chunks_that_divide_the_source() {
    assert!(matches!(stream_kernel([2, 24, 128], 2), Err(KernelError::Shape(_))));
    assert!(matches!(stream_kernel([3, 8, 128], 2), Err(KernelError::Shape(_))));
    assert!(matches!(stream_kernel([2, 8, 128], 3), Err(KernelError::Shape(_))));
}

/// Builds a kernel loading an `f32[8, 128]` and an `s32[8, 128]` tile.
fn tile_kernel(
    body: impl FnOnce(
        &mut tpu_kernel::KernelBuilder<'_>,
        tpu_kernel::Tile,
        tpu_kernel::Tile,
    ) -> Result<(), KernelError>,
) -> Result<Kernel, KernelError> {
    Kernel::builder("tiles")
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .input(OperandSpec::vmem(spec::s32([8, 128])))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let indices = k.load(&args.input(1)?)?;
            body(k, x, indices)
        })
}

#[test]
fn tile_shape_helpers_accept_valid_shapes() {
    let result = tile_kernel(|k, x, indices| {
        let wide = k.lanes(x, 384)?;
        let narrow = k.lanes(wide, 128)?;
        let rows = k.concatenate(&[narrow, x], 0)?;
        let cube = k.reshape(rows, &[1, 16, 128])?;
        k.squeeze(cube)?;
        k.gather(x, indices, &[0, 1])?;
        k.neg_inf(&[8, 128], DType::BF16)?;
        Ok(())
    });
    assert!(result.is_ok(), "{:?}", result.err());
}

/// A body for [`tile_kernel`].
type TileCase = fn(
    &mut tpu_kernel::KernelBuilder<'_>,
    tpu_kernel::Tile,
    tpu_kernel::Tile,
) -> Result<(), KernelError>;

#[test]
fn tile_shape_helpers_reject_invalid_shapes() {
    let cases: [TileCase; 6] = [
        // 128 lanes do not repeat to 200.
        |k, x, _| k.lanes(x, 200).map(|_| ()),
        // The other dimension differs.
        |k, x, _| {
            let narrow = k.slice(x, &[0, 0], &[8, 64])?;
            k.concatenate(&[x, narrow], 0).map(|_| ())
        },
        |k, _, _| k.concatenate(&[], 0).map(|_| ()),
        // Floating-point indices.
        |k, x, _| k.gather(x, x, &[1]).map(|_| ()),
        // Unsorted dimensions.
        |k, x, indices| k.gather(x, indices, &[1, 0]).map(|_| ()),
        |k, _, _| k.neg_inf(&[8, 128], DType::S32).map(|_| ()),
    ];
    for (index, case) in cases.into_iter().enumerate() {
        let result = tile_kernel(case);
        assert!(
            matches!(result, Err(KernelError::Shape(_) | KernelError::UnsupportedDType { .. })),
            "case {index}: {:?}",
            result.err()
        );
    }
}

#[test]
fn dynamic_windows_cannot_be_loaded_from_vmem() {
    let result = Kernel::builder("dynamic_load")
        .input(OperandSpec::smem(spec::s32([1])))
        .input(OperandSpec::vmem(spec::f32([64, 128])))
        .build(|k, args| {
            let rows = k.smem_load(&args.smem_input(0)?, &[0.into()])?;
            let x = args.input(1)?;
            k.load(&x.at([Ix::ds_dynamic(0, rows), Ix::All])).map(|_| ())
        });
    assert!(matches!(result, Err(KernelError::Index(_))), "{:?}", result.err());
}

#[test]
fn dynamic_views_report_their_sizes() {
    let result = Kernel::builder("dynamic_dims")
        .input(OperandSpec::smem(spec::s32([1])))
        .input(OperandSpec::hbm(spec::f32([64, 128])))
        .build(|k, args| {
            let rows = k.smem_load(&args.smem_input(0)?, &[0.into()])?;
            let x = args.hbm_input(1)?;
            let fixed = x.at([Ix::ds(0, 8), Ix::All]);
            assert!(k.has_static_shape(&fixed)?);
            assert!(!k.is_dynamic_dim(&fixed, 0)?);
            let view = x.at([Ix::ds_dynamic(0, rows), Ix::All]);
            assert!(!k.has_static_shape(&view)?);
            assert!(k.is_dynamic_dim(&view, 0)?);
            assert!(!k.is_dynamic_dim(&view, 1)?);
            assert!(matches!(k.dim(&view, 2), Err(KernelError::Index(_))));
            k.dim(&view, 1).map(|_| ())
        });
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn dma_priority_must_be_zero_or_one() {
    for (priority, valid) in [(0, true), (1, true), (2, false), (-1, false)] {
        let result = dma_kernel().build(|k, args| {
            let (src, buf, sem) = (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphore(1)?);
            let dma = k.copy_in_with(src, buf, sem, tpu_kernel::DmaOptions { priority })?;
            let _ = k.wait(dma);
            Ok(())
        });
        assert_eq!(result.is_ok(), valid, "priority {priority}: {:?}", result.err());
    }
}

#[test]
fn semaphore_grids_check_their_rank() {
    let build = |indices: Vec<tpu_kernel::ScalarArg>| {
        Kernel::builder("grid").scratch(ScratchSpec::DmaSemaphoreGrid(vec![2, 3])).build(
            move |k, args| {
                let grid = args.take_dma_semaphore_grid(0)?;
                k.dma_semaphore_grid_at(&grid, &indices).map(|_| ())
            },
        )
    };
    assert!(build(vec![0.into(), 2.into()]).is_ok());
    assert!(matches!(build(vec![0.into()]), Err(KernelError::Index(_))));
    assert!(matches!(build(vec![0.into(), 3.into()]), Err(KernelError::Index(_))));
}

#[test]
fn dynamic_dimensions_need_hbm_or_whole_vmem_operands() {
    let dynamic = TensorSpec::new(DType::F32, [tpu_types::DYNAMIC, 128]);
    let ok = Kernel::builder("dyn")
        .input(OperandSpec::hbm(dynamic.clone()))
        .output(OperandSpec::hbm(dynamic.clone()))
        .build(|k, args| {
            let x = args.hbm_input(0)?;
            let rows = k.dim(&x.at([]), 0)?;
            assert!(k.is_dynamic_dim(&x.at([]), 0)?);
            assert!(!k.is_dynamic_dim(&x.at([]), 1)?);
            k.fori_loop_dynamic(0, rows, 8, (), |_, _, ()| Ok(()))
        });
    assert!(ok.is_ok(), "{:?}", ok.err());
    let smem = Kernel::builder("dyn_smem").input(OperandSpec::smem(dynamic)).build(|_, _| Ok(()));
    assert!(matches!(smem, Err(KernelError::Operand(_))));
}

#[test]
fn loop_steps_must_be_positive() {
    let result = with_refs(|k, _, _| k.fori_loop_dynamic(0, 8, 0, (), |_, _, ()| Ok(())));
    assert!(matches!(result, Err(KernelError::Grid(_))));
}

#[test]
fn local_dmas_need_matching_shapes() {
    let result = Kernel::builder("bad_local_dma")
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([16, 128])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (a, b) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let semaphore = args.take_semaphore(2)?;
            let _ = k.copy_vmem(a, b, semaphore)?;
            Ok(())
        });
    assert!(matches!(result, Err(KernelError::Shape(_))));
}

#[test]
fn aliases_need_matching_operands() {
    let mismatched = Kernel::builder("bad_alias")
        .input(OperandSpec::hbm(spec::f32([16, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .alias(0, 0)
        .build(|_, _| Ok(()));
    assert!(matches!(mismatched, Err(KernelError::Operand(_))));
    let missing = Kernel::builder("bad_alias")
        .input(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .alias(1, 0)
        .build(|_, _| Ok(()));
    assert!(matches!(missing, Err(KernelError::Operand(_))));
    let twice = Kernel::builder("bad_alias")
        .input(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .alias(0, 0)
        .alias(0, 1)
        .build(|_, _| Ok(()));
    assert!(matches!(twice, Err(KernelError::Operand(_))));
}

#[test]
fn aliases_count_scalar_prefetch_operands() {
    let kernel = Kernel::builder("alias")
        .scalar_prefetch(spec::s32([1]))
        .input(OperandSpec::hbm(spec::f32([8, 128])))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .alias(0, 0)
        .build(|_, _| Ok(()))
        .unwrap();
    assert_eq!(kernel.aliases(), &[(1, 0)]);
}

/// Two `f32[64, 128]` HBM inputs streamed through one pair of
/// `f32[2, 32, 128]` slots by `chunk_stream`; `body` drives the stream.
fn chunk_stream_kernel(
    rows: i64,
    body: impl FnOnce(
        &mut tpu_kernel::KernelBuilder<'_>,
        tpu_kernel::ChunkStream,
    ) -> Result<(), KernelError>,
) -> Result<Kernel, KernelError> {
    Kernel::builder("chunks")
        .input(OperandSpec::hbm(spec::f32([64, 128])))
        .input(OperandSpec::hbm(spec::f32([64, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([2, 32, 128])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .build(|k, args| {
            let pairs = vec![(args.take_vmem(0)?, args.take_semaphores(1)?)];
            let sources = vec![
                tpu_kernel::StreamSource::new(args.hbm_input(0)?, 0, rows),
                tpu_kernel::StreamSource::new(args.hbm_input(1)?, 0, 16),
            ];
            let stream = k.chunk_stream(pairs, sources)?;
            body(k, stream)
        })
}

#[test]
fn chunk_stream_builds_when_every_source_is_streamed() {
    let result = chunk_stream_kernel(32, |k, mut stream| {
        for _ in 0..2 {
            k.stream_next(&mut stream, |k, _, chunk| k.load(chunk).map(|_| ()))?;
        }
        k.finish_stream(stream).map(|_| ())
    });
    assert!(result.is_ok(), "{:?}", result.err());
}

#[test]
fn chunk_stream_checks_chunks_and_regions() {
    // Chunks taller than the slots, or that do not divide the source.
    for rows in [64, 24] {
        let result = chunk_stream_kernel(rows, |_, _| Ok(()));
        assert!(matches!(result, Err(KernelError::Shape(_))), "{rows}");
    }
    // A source left unstreamed leaves its first chunk in flight.
    let result = chunk_stream_kernel(32, |k, mut stream| {
        k.stream_next(&mut stream, |_, _, _| Ok(()))?;
        assert!(matches!(k.finish_stream(stream), Err(KernelError::Shape(_))));
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::UnawaitedDma(1))), "{:?}", result.err());
    // The stream advances only where it was started.
    let result = chunk_stream_kernel(32, |k, mut stream| {
        let always = k.constant(1);
        let always = k.compare(always, CmpIPredicate::Eq, 1);
        k.when(always, |k| k.stream_next(&mut stream, |_, _, _| Ok(())))
    });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)), "{:?}", result.err());
}
