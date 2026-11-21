//! Kiln tests added since the first port (`kiln_test.cc` of 2026-11): the
//! pipeline emitter, grid-free kernels, synchronous copies, ref indexing,
//! loops without state and spliced StableHLO. Kiln checks the IR with
//! FileCheck; these check the same ops, in the same order, on the module.

mod common;

use common::{
    alloca_shapes, assert_in_order, count, kernel_attributes, op_names, ops_named, store_targets,
};
use tpu_kernel::{
    BlockRegion, DType, Grid, HbmRef, Ix, Kernel, KernelError, OperandSpec, PipelineOperand,
    ScalarArg, ScratchSpec, Tile,
};
use tpu_types::{DYNAMIC, TensorSpec, spec};

const BLOCK: i64 = 128;

/// Kiln's `EmitPipeline` / e2e `PipelinedSum`: the 128-element chunks of a
/// vector summed into a VMEM accumulator, then copied out.
fn pipelined_sum() -> Result<Kernel, KernelError> {
    Kernel::builder("emit_pipeline_inputs")
        .input(OperandSpec::hbm(spec::f32([DYNAMIC])))
        .output(OperandSpec::hbm(spec::f32([BLOCK])))
        .scratch(ScratchSpec::Vmem(spec::f32([BLOCK])))
        .build(|k, args| {
            let (src, dst, acc) = (args.hbm_input(0)?, args.hbm_output(0)?, args.take_vmem(0)?);
            let zeros = k.zeros_like(&acc)?;
            k.store(&acc, zeros)?;
            let n = k.dim(&src.at([]), 0)?;
            let steps = k.idiv(n, BLOCK as i32);
            k.emit_pipeline(0, steps, &[PipelineOperand::rows(src, [BLOCK])], &[], |k, step| {
                let (sum, block) = (k.load(&acc)?, k.load(&step.inputs[0])?);
                let sum = k.add(sum, block)?;
                k.store(&acc, sum)
            })?;
            k.sync_copy_out(&acc, dst)
        })
}

#[test]
fn emit_pipeline_streams_one_input() {
    let kernel = pipelined_sum().unwrap();
    let names = op_names(&kernel);
    // Each copy goes from a chunk of the input into a slot of the two-slot
    // buffer, and the copy of step s + 1 starts before the wait for step s.
    assert_in_order(
        &names,
        &[
            "tpu.region",
            "memref.alloca",
            "tpu.sem_alloc",
            "scf.if",
            "tpu.memref_slice",
            "tpu.enqueue_dma",
            "scf.for",
            "scf.if",
            "tpu.enqueue_dma",
            "tpu.wait_dma2",
            "vector.load",
            "arith.addf",
            "tpu.vector_store",
            "tpu.yield",
            // The accumulator, copied out synchronously.
            "tpu.region",
            "tpu.sem_alloc",
            "tpu.enqueue_dma",
            "tpu.wait_dma2",
        ],
    );
    // A 1-D block gets a flat buffer of two slots side by side.
    assert_eq!(alloca_shapes(&kernel), [vec![2 * BLOCK]]);
    assert_eq!(count(&names, "tpu.enqueue_dma"), 3);
    assert_eq!(count(&names, "tpu.wait_dma2"), 2);
}

#[test]
fn emit_pipeline_with_two_2d_inputs() {
    let band = spec::f32([DYNAMIC, 128]);
    let kernel = Kernel::builder("emit_pipeline_2d")
        .input(OperandSpec::hbm(band.clone()))
        .input(OperandSpec::hbm(band))
        .output(OperandSpec::hbm(spec::f32([8, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
        .build(|k, args| {
            let (a, b, dst) = (args.hbm_input(0)?, args.hbm_input(1)?, args.hbm_output(0)?);
            let acc = args.take_vmem(0)?;
            let zeros = k.zeros_like(&acc)?;
            k.store(&acc, zeros)?;
            let rows = k.dim(&a.at([]), 0)?;
            let steps = k.idiv(rows, 8);
            let inputs = [PipelineOperand::rows(a, [8, 128]), PipelineOperand::rows(b, [8, 128])];
            k.emit_pipeline(0, steps, &inputs, &[], |k, step| {
                let (x, y) = (k.load(&step.inputs[0])?, k.load(&step.inputs[1])?);
                let product = k.mul(x, y)?;
                let sum = k.load(&acc)?;
                let sum = k.add(sum, product)?;
                k.store(&acc, sum)
            })?;
            k.sync_copy_out(&acc, dst)
        })
        .unwrap();
    // Each input has its own `[2, 8, 128]` buffer and semaphores; the copies
    // of both are started together and both are waited for before the body.
    assert_eq!(alloca_shapes(&kernel), [vec![2, 8, 128], vec![2, 8, 128]]);
    assert_in_order(
        &op_names(&kernel),
        &[
            "tpu.region",
            "memref.alloca",
            "tpu.sem_alloc",
            "memref.alloca",
            "tpu.sem_alloc",
            "scf.if",
            "tpu.enqueue_dma",
            "tpu.enqueue_dma",
            "scf.for",
            "scf.if",
            "tpu.enqueue_dma",
            "tpu.enqueue_dma",
            "tpu.wait_dma2",
            "tpu.wait_dma2",
            "arith.mulf",
            "arith.addf",
            "tpu.yield",
        ],
    );
}

#[test]
fn emit_pipeline_with_outputs() {
    let vector = spec::f32([DYNAMIC]);
    let kernel = Kernel::builder("emit_pipeline_io")
        .input(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let n = k.dim(&src.at([]), 0)?;
            let steps = k.idiv(n, BLOCK as i32);
            let input = PipelineOperand::rows(src, [BLOCK]);
            let output = PipelineOperand::rows(dst, [BLOCK]);
            k.emit_pipeline(0, steps, &[input], &[output], |k, step| {
                let x = k.load(&step.inputs[0])?;
                let two = k.splat(2.0, x)?;
                let y = k.mul(x, two)?;
                k.store(&step.outputs[0], y)
            })
        })
        .unwrap();
    // Step s starts the input copy of step s + 1, waits for its own, waits
    // for the output copy of step s - 2 whose slot it reuses, runs, and
    // starts its output copy; the last two are waited for after the loop.
    assert_in_order(
        &op_names(&kernel),
        &[
            "tpu.region",
            "memref.alloca",
            "tpu.sem_alloc",
            "memref.alloca",
            "tpu.sem_alloc",
            "scf.if",
            "tpu.enqueue_dma",
            "scf.for",
            "scf.if",
            "tpu.enqueue_dma",
            "}",
            "tpu.wait_dma2",
            "scf.if",
            "tpu.wait_dma2",
            "}",
            "vector.load",
            "arith.mulf",
            "tpu.vector_store",
            "tpu.enqueue_dma",
            "scf.yield",
            "}",
            "scf.if",
            "tpu.wait_dma2",
            "}",
            "tpu.wait_dma2",
            "tpu.yield",
        ],
    );
    let names = op_names(&kernel);
    assert_eq!(count(&names, "tpu.enqueue_dma"), 3);
    assert_eq!(count(&names, "tpu.wait_dma2"), 4);
    assert_eq!(alloca_shapes(&kernel), [vec![2 * BLOCK], vec![2 * BLOCK]]);
}

/// A kernel pipelining a `dtype` vector through a shift right of each block
/// by itself, with the dtypes of the blocks and of the loaded tile.
fn pipelined_shift(dtype: DType) -> Result<(Kernel, Vec<DType>), KernelError> {
    let vector = TensorSpec::new(dtype, [4 * BLOCK]);
    let mut seen = Vec::new();
    let kernel = Kernel::builder("emit_pipeline_shift")
        .input(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let input = PipelineOperand::rows(src, [BLOCK]);
            let output = PipelineOperand::rows(dst, [BLOCK]);
            k.emit_pipeline(0, 4, &[input], &[output], |k, step| {
                seen.extend([step.inputs[0].dtype(), step.outputs[0].dtype()]);
                let x = k.load(&step.inputs[0])?;
                seen.push(x.dtype());
                let y = k.shift_right(x, x)?;
                k.store(&step.outputs[0], y)
            })
        })?;
    Ok((kernel, seen))
}

#[test]
fn emit_pipeline_keeps_unsigned_arrays_unsigned() {
    // Mosaic's `i32` is signless: the blocks take the array's dtype, so the
    // shift of a u32 block is logical and that of an s32 block arithmetic.
    let (kernel, seen) = pipelined_shift(DType::U32).unwrap();
    assert_eq!(seen, [DType::U32; 3]);
    let names = op_names(&kernel);
    assert_eq!(count(&names, "arith.shrui"), 1);
    assert_eq!(count(&names, "arith.shrsi"), 0);

    let (kernel, seen) = pipelined_shift(DType::S32).unwrap();
    assert_eq!(seen, [DType::S32; 3]);
    let names = op_names(&kernel);
    assert_eq!(count(&names, "arith.shrsi"), 1);
    assert_eq!(count(&names, "arith.shrui"), 0);
}

#[test]
fn emit_pipeline_takes_pred_but_not_64_bit_arrays() {
    let pipeline = |dtype| {
        Kernel::builder("pipeline")
            .input(OperandSpec::hbm(TensorSpec::new(dtype, [4 * BLOCK])))
            .build(|k, args| {
                let src = args.hbm_input(0)?;
                k.emit_pipeline(0, 4, &[PipelineOperand::rows(src, [BLOCK])], &[], |_, _| Ok(()))
            })
    };
    assert!(pipeline(DType::Pred).is_ok());
    for dtype in [DType::S64, DType::U64] {
        assert!(matches!(pipeline(dtype), Err(KernelError::Operand(_))), "{dtype:?}");
    }
}

/// A kernel pipelining `operand(input)` from step `begin`.
fn one_input(
    operand: impl FnOnce(HbmRef) -> PipelineOperand,
    begin: i32,
) -> Result<Kernel, KernelError> {
    Kernel::builder("bad_pipeline").input(OperandSpec::hbm(spec::f32([DYNAMIC]))).build(
        |k, args| {
            let src = args.hbm_input(0)?;
            k.emit_pipeline(begin, 4, &[operand(src)], &[], |_, _| Ok(()))
        },
    )
}

#[test]
fn emit_pipeline_checks_its_blocks() {
    let wrong_rank = one_input(|src| PipelineOperand::rows(src, [8, 128]), 0);
    assert!(matches!(wrong_rank, Err(KernelError::Shape(_))));

    let too_large = one_input(
        |src| {
            PipelineOperand::new(src, [BLOCK], |k, step| {
                let first = k.imul(step, BLOCK as i32);
                let size = ScalarArg::Const(2 * BLOCK as i32);
                Ok(BlockRegion::new(vec![ScalarArg::from(first)], vec![size]))
            })
        },
        0,
    );
    assert!(matches!(too_large, Err(KernelError::Index(_))));

    let two_offsets = one_input(
        |src| {
            PipelineOperand::new(src, [BLOCK], |_, step| {
                let offsets = vec![ScalarArg::from(step), ScalarArg::Const(0)];
                Ok(BlockRegion::new(offsets, vec![ScalarArg::Const(128)]))
            })
        },
        0,
    );
    assert!(matches!(two_offsets, Err(KernelError::Index(_))));

    let negative = one_input(|src| PipelineOperand::rows(src, [BLOCK]), -1);
    assert!(matches!(negative, Err(KernelError::Grid(_))));

    assert!(one_input(|src| PipelineOperand::rows(src, [BLOCK]), 1).is_ok());
}

#[test]
fn emit_pipeline_body_waits_for_its_dmas() {
    let result = Kernel::builder("leaky_pipeline")
        .input(OperandSpec::hbm(spec::f32([DYNAMIC])))
        .scratch(ScratchSpec::Vmem(spec::f32([BLOCK])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let src = args.hbm_input(0)?;
            let (buffer, semaphore) = (args.take_vmem(0)?, args.take_semaphore(1)?);
            let input = PipelineOperand::rows(src, [BLOCK]);
            k.emit_pipeline(0, 4, &[input], &[], move |k, _| {
                let _forgotten = k.copy_in(src.at([Ix::ds(0, BLOCK)]), buffer, semaphore)?;
                Ok(())
            })
        });
    assert!(matches!(result, Err(KernelError::DmaCrossesRegion)));
}

/// Kiln's `GridFreeKernelOmitsGridAttributes` and `SyncCopyScopesItsSemaphore`:
/// an HBM input copied into a VMEM output.
fn sync_copy(grid: Option<Grid>) -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    let mut def = Kernel::builder("sync_copy");
    if let Some(grid) = grid {
        def = def.grid(grid);
    }
    def.input(OperandSpec::hbm(t.clone())).output(OperandSpec::vmem(t)).build(|k, args| {
        let (src, dst) = (args.hbm_input(0)?, args.output(0)?);
        k.sync_copy_in(src, &dst)
    })
}

#[test]
fn grid_free_kernel_omits_grid_attributes() {
    let attributes = kernel_attributes(&sync_copy(None).unwrap());
    assert!(!attributes.iter().any(|a| a == "iteration_bounds" || a == "window_params"));
    // As Pallas does (`reference/mosaic/dma.body.generic.mlir`), the
    // semantics are an empty list rather than absent.
    assert!(attributes.iter().any(|a| a == "dimension_semantics"));

    let attributes = kernel_attributes(&sync_copy(Some(Grid::new([1]))).unwrap());
    assert!(attributes.iter().any(|a| a == "iteration_bounds"));
    assert!(attributes.iter().any(|a| a == "window_params"));
}

#[test]
fn sync_copy_scopes_its_semaphore() {
    let names = op_names(&sync_copy(None).unwrap());
    let region = names.iter().position(|n| n == "tpu.region").unwrap();
    assert_eq!(
        names[region..region + 5],
        ["tpu.region", "tpu.sem_alloc", "tpu.enqueue_dma", "tpu.wait_dma2", "tpu.yield"]
    );
}

#[test]
fn ref_at_slices_with_a_list_of_indexers() {
    let kernel = Kernel::builder("ref_at")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(spec::f32([4, 32, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])))
        .build(|k, args| {
            let (src, dst) = (args.input(0)?, args.output(0)?);
            // The same view as `src.at([Ix::at(1), Ix::ds(8, 8)])`.
            let indexers: Vec<Ix> = vec![Ix::at(1), Ix::ds(8, 8), Ix::All];
            let tile = k.load(&src.at(indexers))?;
            assert_eq!(k.dims(tile), [8, 128]);
            k.store(&dst, tile)
        })
        .unwrap();
    assert_in_order(&op_names(&kernel), &["vector.load", "vector.shape_cast", "tpu.vector_store"]);
}

#[test]
fn ref_copy_assignment_rebinds() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let build = |rebind: bool| {
        Kernel::builder("ref_rebind")
            .grid(Grid::new([1]))
            .input(t.clone())
            .output(t.clone())
            .output(t.clone())
            .build(|k, args| {
                let mut dst = args.output(usize::from(rebind))?;
                assert_eq!(k.vmem_dtype(&dst), DType::F32);
                if rebind {
                    dst = args.output(0)?;
                }
                let x = k.load(&args.input(0)?)?;
                k.store(&dst, x)
            })
            .unwrap()
    };
    let (rebound, direct) = (build(true), build(false));
    // Rebinding a `Ref` records nothing, and the store goes to the ref bound
    // last: argument 2, after the grid index and the input.
    assert_eq!(op_names(&rebound), op_names(&direct));
    assert_eq!(store_targets(&rebound), [Some(2)]);
}

#[test]
fn for_loop_with_empty_state() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let kernel = Kernel::builder("for_empty_carry")
        .grid(Grid::new([1]))
        .input(t.clone())
        .output(t)
        .build(|k, args| {
            let (src, dst) = (args.input(0)?, args.output(0)?);
            k.fori_loop(0, 4, (), |k, _, ()| {
                let x = k.load(&src)?;
                k.store(&dst, x)
            })
        })
        .unwrap();
    assert_in_order(
        &op_names(&kernel),
        &["scf.for", "vector.load", "tpu.vector_store", "scf.yield", "}"],
    );
    let ctx = kernel.context();
    let for_op = ops_named(&kernel, "scf.for")[0];
    assert_eq!(for_op.deref(ctx).get_num_results(), 0);
}

const SPLICE_F64: &str = r#"
    module {
      func.func @main(%a: tensor<8x128xf32>, %b: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %a64 = stablehlo.convert %a : (tensor<8x128xf32>) -> tensor<8x128xf64>
        %b64 = stablehlo.convert %b : (tensor<8x128xf32>) -> tensor<8x128xf64>
        %sum64 = stablehlo.add %a64, %b64 : tensor<8x128xf64>
        %sum = stablehlo.convert %sum64 : (tensor<8x128xf64>) -> tensor<8x128xf32>
        %out = stablehlo.multiply %sum, %a : tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    }"#;

const SPLICE_CHLO: &str = r#"
    module {
      func.func @main(%a: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %two = stablehlo.constant dense<2.0> : tensor<f32>
        %out = chlo.broadcast_multiply %a, %two : (tensor<8x128xf32>, tensor<f32>) -> tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    }"#;

/// A grid-of-one kernel over `inputs` whole `f32[8, 128]` arrays storing
/// `module` applied to them (Kiln's e2e splice tests).
fn splice_kernel(module: &'static str, inputs: usize) -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    let mut def = Kernel::builder("splice").grid(Grid::new([1]));
    for _ in 0..inputs {
        def = def.input(OperandSpec::vmem(t.clone()));
    }
    def.output(OperandSpec::vmem(t)).build(move |k, args| {
        let mut tiles: Vec<Tile> = Vec::with_capacity(inputs);
        for i in 0..inputs {
            tiles.push(k.load(&args.input(i)?)?);
        }
        let result = k.splice_stablehlo(module, &tiles)?;
        k.store(&args.output(0)?, result)
    })
}

#[test]
fn splice_stablehlo_into_kernel_body() {
    let kernel = splice_kernel(SPLICE_F64, 2).unwrap();
    let names = op_names(&kernel);
    assert_in_order(
        &names,
        &[
            "tensor.empty",
            "vector.transfer_write",
            "tensor.empty",
            "vector.transfer_write",
            "stablehlo.add",
            "stablehlo.multiply",
            "vector.transfer_read",
            "tpu.vector_store",
        ],
    );
    // `f64` is demoted, so every conversion becomes an identity.
    assert_eq!(count(&names, "stablehlo.convert"), 0);
    assert!(kernel.needs_hlo_passes());
}

#[test]
fn splice_stablehlo_legalizes_chlo() {
    let kernel = splice_kernel(SPLICE_CHLO, 1).unwrap();
    let names = op_names(&kernel);
    assert_in_order(&names, &["stablehlo.constant", "stablehlo.multiply", "vector.transfer_read"]);
    // The scalar broadcast folds into one constant of the tile's shape.
    assert_eq!(count(&names, "stablehlo.constant"), 1);
    assert!(!names.iter().any(|n| n.starts_with("chlo.")));
}

#[test]
fn splice_checks_tiles_and_leaves_the_kernel_untouched() {
    let t = spec::f32([8, 128]);
    let kernel = Kernel::builder("splice_mismatch")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            // `@main` takes two tensors; one tile is given.
            let rejected = k.splice_stablehlo(SPLICE_F64, &[x]);
            assert!(matches!(rejected, Err(KernelError::Stablehlo(_))));
            k.store(&args.output(0)?, x)
        })
        .unwrap();
    assert!(!op_names(&kernel).iter().any(|n| n.starts_with("tensor.") || n.contains("transfer")));
    assert!(!kernel.needs_hlo_passes());
}

#[test]
fn hlo_passes_can_be_requested() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let build = |needed| {
        Kernel::builder("copy")
            .input(t.clone())
            .output(t.clone())
            .needs_hlo_passes(needed)
            .build(|k, args| {
                let x = k.load(&args.input(0)?)?;
                k.store(&args.output(0)?, x)
            })
            .unwrap()
    };
    assert!(build(true).needs_hlo_passes());
    assert!(!build(false).needs_hlo_passes());
}
