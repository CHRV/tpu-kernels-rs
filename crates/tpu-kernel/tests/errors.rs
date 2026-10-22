//! Build-time errors of the kernel API.

use tpu_kernel::{Grid, IndexMap, Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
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
fn unsigned_division_is_rejected() {
    let u = OperandSpec::vmem(TensorSpec::new(DType::U32, [8, 128]));
    let result = Kernel::builder("udiv").input(u.clone()).output(u).build(|k, args| {
        let x = k.load(&args.input(0)?)?;
        k.add(x, x)?;
        k.div(x, x)?;
        Ok(())
    });
    assert!(matches!(result, Err(KernelError::UnsupportedDType { op: "div", .. })));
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
fn unsupported_casts_are_rejected() {
    let result = with_tile(|k, x| k.cast(x, DType::U8).map(|_| ()));
    assert!(matches!(result, Err(KernelError::UnsupportedDType { op: "cast", .. })));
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
