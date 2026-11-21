//! Kiln tests added since the first port (`kiln_test.cc` of 2026-11): the
//! pipeline emitter, grid-free kernels, synchronous copies, ref indexing,
//! loops without state and spliced StableHLO. Kiln checks the IR with
//! FileCheck; these check the same ops, in the same order, on the module.

mod common;

use common::{
    alloca_shapes, argument_types, assert_in_order, count, kernel_attribute, kernel_attributes,
    op_names, ops_named, result_types, store_targets,
};
use tpu_kernel::{
    BlockRegion, Comparison, DType, Grid, HbmRef, IndexMap, Ix, Kernel, KernelError, OperandSpec,
    PipelineOperand, ScalarArg, ScratchSpec, Tile,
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

// Kiln tests added between 4b2709094 (2026-10-30) and 2026-11-21.

/// Kiln's `OnlyPresentSpecsBecomeOperands` (every combination of an input,
/// an output and a scratch buffer): only the operands declared become
/// arguments of the kernel, and `scratch_operands` counts the scratch ones.
#[test]
fn only_declared_operands_become_arguments() {
    for mask in 0..8 {
        let (has_in, has_out, has_scratch) = (mask & 1 != 0, mask & 2 != 0, mask & 4 != 0);
        let mut def = Kernel::builder("optional_operands");
        let mut expected = Vec::new();
        if has_in {
            def = def.input(OperandSpec::vmem(spec::f32([8, 128])));
            expected.push("memref<8x128xf32, #tpu.memory_space<vmem>>");
        }
        if has_out {
            def = def.output(OperandSpec::vmem(spec::f32([16, 128])));
            expected.push("memref<16x128xf32, #tpu.memory_space<vmem>>");
        }
        if has_scratch {
            def = def.scratch(ScratchSpec::Vmem(spec::f32([32, 128])));
            expected.push("memref<32x128xf32, #tpu.memory_space<vmem>>");
        }
        let kernel = def
            .build(|_, args| {
                assert_eq!(args.input(0).is_ok(), has_in);
                assert_eq!(args.output(0).is_ok(), has_out);
                assert_eq!(args.take_vmem(0).is_ok(), has_scratch);
                Ok(())
            })
            .unwrap();
        assert_eq!(argument_types(&kernel), expected, "{has_in} {has_out} {has_scratch}");
        let scratch = kernel_attribute(&kernel, "scratch_operands").unwrap();
        assert!(scratch.starts_with(if has_scratch { "1 " } else { "0 " }), "{scratch}");
    }
}

/// Kiln's `IfReturnsValues`: a conditional without results, one with an
/// `f32` result, and one with an `f32` and a tile.
#[test]
fn if_returns_values() {
    let t = OperandSpec::vmem(spec::f32([8, 128]));
    let kernel = Kernel::builder("if_returns_values")
        .grid(Grid::new([2]))
        .input(t.clone())
        .output(t)
        .build(|k, args| {
            let (src, dst) = (args.input(0)?, args.output(0)?);
            let pid = k.program_id(0)?;
            let cond = k.eq(pid, 0);
            k.when_else(cond, |_| Ok(()), |_| Ok(()))?;
            let scale = k.cond_inferred(
                cond,
                |k| Ok(k.float_constant(2.0)),
                |k| Ok(k.float_constant(0.5)),
            )?;
            let (offset, value) = k.cond_inferred(
                cond,
                |k| {
                    let x = k.load(&src)?;
                    let scale = k.broadcast_float(scale, x)?;
                    let y = k.mul(x, scale)?;
                    Ok((k.float_constant(1.0), y))
                },
                |k| Ok((k.float_constant(-1.0), k.full(&[8, 128], DType::F32, 0.0)?)),
            )?;
            let offset = k.broadcast_float(offset, value)?;
            let out = k.add(value, offset)?;
            k.store(&dst, out)
        })
        .unwrap();
    assert_eq!(
        result_types(&kernel, "scf.if"),
        [vec![], vec!["f32".to_owned()], vec!["f32".to_owned(), "vector<8x128xf32>".to_owned()]]
    );
    assert_in_order(
        &op_names(&kernel),
        &[
            "scf.if",
            "}",
            "}",
            "scf.if",
            "scf.yield",
            "}",
            "scf.yield",
            "}",
            "scf.if",
            "vector.load",
            "arith.mulf",
            "scf.yield",
            "}",
            "scf.yield",
            "}",
            "vector.broadcast",
            "arith.addf",
            "tpu.vector_store",
        ],
    );
}

/// Kiln's `Concat`: concatenating one tile records nothing; two tiles along
/// the rows, then along the lanes, give one `tpu.concatenate` each.
#[test]
fn concat_along_rows_and_lanes() {
    let kernel = Kernel::builder("concat")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(spec::bf16([16, 128])))
        .output(OperandSpec::vmem(spec::bf16([32, 256])))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let single = k.concatenate(&[x], 0)?;
            let zeros = k.full(&[16, 128], DType::BF16, 0.0)?;
            let rows = k.concatenate(&[single, zeros], 0)?;
            let zeros = k.full(&[32, 128], DType::BF16, 0.0)?;
            let full = k.concatenate(&[rows, zeros], 1)?;
            k.store(&args.output(0)?, full)
        })
        .unwrap();
    assert_eq!(
        result_types(&kernel, "tpu.concatenate"),
        [vec!["vector<32x128xbf16>".to_owned()], vec!["vector<32x256xbf16>".to_owned()]]
    );
    assert_in_order(
        &op_names(&kernel),
        &["vector.load", "tpu.concatenate", "tpu.concatenate", "tpu.vector_store"],
    );
}

/// Kiln's `WindowedLoad`: a window at tile-aligned offsets whose sizes are
/// not multiples of the `(16, 128)` tiling of `bf16` is one `vector.load`.
#[test]
fn windowed_load() {
    let kernel = Kernel::builder("windowed_load")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(spec::bf16([128, 256])))
        .output(OperandSpec::vmem(spec::bf16([19, 100])))
        .build(|k, args| {
            let window = k.load(&args.input(0)?.at([Ix::ds(16, 19), Ix::ds(128, 100)]))?;
            k.store(&args.output(0)?, window)
        })
        .unwrap();
    let names = op_names(&kernel);
    assert_in_order(
        &names,
        &["arith.constant", "arith.constant", "vector.load", "tpu.vector_store"],
    );
    assert_eq!(count(&names, "vector.shape_cast"), 0);
    assert_eq!(result_types(&kernel, "vector.load"), [vec!["vector<19x100xbf16>".to_owned()]]);

    // Past the end of the array is refused (Kiln's `InvalidRefAccessesFail`).
    let past_end = Kernel::builder("windowed_load")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(spec::bf16([128, 256])))
        .build(|k, args| k.load(&args.input(0)?.at([Ix::ds(120, 16)])).map(drop));
    assert!(matches!(past_end, Err(KernelError::Index(_))));
}

/// Kiln's `WindowedLoadDynamicOffset`: the row of the window is a run-time
/// value, cast to an index.
#[test]
fn windowed_load_at_a_dynamic_offset() {
    let kernel = Kernel::builder("windowed_load_dynamic")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(spec::bf16([128, 256])))
        .output(OperandSpec::vmem(spec::bf16([16, 128])))
        .build(|k, args| {
            let pid = k.program_id(0)?;
            let row = k.imul(pid, 16);
            let window = k.load(&args.input(0)?.at([Ix::ds(row, 16), Ix::ds(0, 128)]))?;
            k.store(&args.output(0)?, window)
        })
        .unwrap();
    assert_in_order(&op_names(&kernel), &["arith.index_cast", "vector.load", "tpu.vector_store"]);
    assert_eq!(result_types(&kernel, "vector.load"), [vec!["vector<16x128xbf16>".to_owned()]]);
}

/// Kiln's e2e `WindowedLoadConcatAndValueIf`, built here (no TPU run): a
/// ragged `bf16` window padded back to a block by a concatenation, inside a
/// conditional that returns a scalar and a tile, and a bias row padded along
/// the lanes.
#[test]
fn windowed_load_concat_and_value_if() {
    const ROWS: i64 = 128;
    const COLS: i64 = 256;
    const VALID_ROWS: i64 = 19;
    const VALID_COLS: i64 = 144;
    let row_block = || IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]));
    let kernel = Kernel::builder("clamped_load")
        .grid(Grid::new([2]))
        .input(OperandSpec::blocked(spec::bf16([2 * ROWS, COLS]), [ROWS, COLS], row_block()))
        .input(OperandSpec::blocked(
            spec::bf16([1, COLS]),
            [1, COLS],
            IndexMap::new(|ib, _| Ok(vec![ib.constant(0), ib.constant(0)])),
        ))
        .output(OperandSpec::blocked(spec::f32([2 * ROWS, COLS]), [ROWS, COLS], row_block()))
        .build(|k, args| {
            let (x, bias, out) = (args.input(0)?, args.input(1)?, args.output(0)?);
            let pid = k.program_id(0)?;
            let second = k.eq(pid, 1);
            let (scale, x) = k.cond_inferred(
                second,
                |k| {
                    let head = k.load(&x.at([Ix::ds(0, VALID_ROWS)]))?;
                    let zeros = k.full(&[ROWS - VALID_ROWS, COLS], DType::BF16, 0.0)?;
                    Ok((k.float_constant(2.0), k.concatenate(&[head, zeros], 0)?))
                },
                |k| Ok((k.float_constant(1.0), k.load(&x)?)),
            )?;
            let b = k.load(&bias.at([Ix::ds(0, 1), Ix::ds(0, VALID_COLS)]))?;
            let b = k.cast(b, DType::F32)?;
            let b = k.broadcast_to(b, &[ROWS, VALID_COLS])?;
            let zeros = k.full(&[ROWS, COLS - VALID_COLS], DType::F32, 0.0)?;
            let b = k.concatenate(&[b, zeros], 1)?;
            let x = k.cast(x, DType::F32)?;
            let scale = k.broadcast_float(scale, x)?;
            let y = k.mul(x, scale)?;
            let y = k.add(y, b)?;
            k.store(&out, y)
        })
        .unwrap();
    assert_eq!(
        result_types(&kernel, "vector.load"),
        [
            vec!["vector<19x256xbf16>".to_owned()],
            vec!["vector<128x256xbf16>".to_owned()],
            vec!["vector<1x144xbf16>".to_owned()]
        ]
    );
    assert_in_order(
        &op_names(&kernel),
        &[
            "scf.if",
            "vector.load",
            "tpu.concatenate",
            "scf.yield",
            "}",
            "vector.load",
            "scf.yield",
            "}",
            "vector.load",
            "arith.extf",
            "vector.broadcast",
            "tpu.concatenate",
            "arith.extf",
            "arith.mulf",
            "arith.addf",
            "tpu.vector_store",
        ],
    );
}

/// Kiln's `InvalidRefAccessesFail` and `TileMismatchedTypesFail`, where the
/// Rust types do not already rule the mistake out: each misuse is a
/// `KernelError`.
#[test]
fn invalid_accesses_and_mismatched_tiles_are_errors() {
    let kernel = Kernel::builder("mismatched")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(spec::f32([32, 128])))
        .input(OperandSpec::vmem(TensorSpec::new(DType::S32, [32, 128])))
        .input(OperandSpec::vmem(TensorSpec::new(DType::U32, [32, 128])))
        .output(OperandSpec::vmem(spec::f32([32, 128])))
        .build(|k, args| {
            let (f, i, u) = (args.input(0)?, args.input(1)?, args.input(2)?);
            let index = |r: Result<Tile, KernelError>| matches!(r, Err(KernelError::Index(_)));
            assert!(index(k.load(&f.at([Ix::at(0), Ix::at(0), Ix::at(0)]))));
            assert!(index(k.load(&f.at([Ix::at(0), Ix::ds(0, 0)]))));
            assert!(index(k.load(&f.at([Ix::ds(24, 16)]))));
            let (tf, ti, tu) = (k.load(&f)?, k.load(&i)?, k.load(&u)?);
            assert!(k.add(tf, ti).is_err());
            // Unlike Kiln, tpu-kernel takes an s32 and a u32 tile together
            // (both are `i32` vectors); tpu-kiln's `Int` and `UInt` tiles
            // keep them apart.
            assert!(k.add(ti, tu).is_ok());
            assert!(k.compare_tiles(ti, Comparison::Eq, tu).is_ok());
            assert!(k.bit_and(tf, tf).is_err());
            assert!(k.reciprocal(ti, false).is_err());
            assert!(k.concatenate(&[], 0).is_err());
            assert!(k.concatenate(&[tf, tf], 2).is_err());
            assert!(k.concatenate(&[tf, ti], 0).is_err());
            let wide = k.full(&[8, 256], DType::F32, 0.0)?;
            assert!(k.concatenate(&[tf, wide], 0).is_err());
            k.store(&args.output(0)?, tf)
        });
    assert!(kernel.is_ok());
}

/// Kiln's `SemaphoreArrayIndexingIsValidated` and
/// `SmemLoadAndStoreRequire0dRefs` (here: one index per dimension of an SMEM
/// array).
#[test]
fn semaphore_and_smem_indices_are_checked() {
    let kernel = Kernel::builder("sem_index_errors")
        .grid(Grid::new([1]))
        .input(OperandSpec::smem(TensorSpec::new(DType::S32, [32, 128])))
        .scratch(ScratchSpec::DmaSemaphoreGrid(vec![2]))
        .scratch(ScratchSpec::SemaphoreGrid(vec![2, 3]))
        .build(|k, args| {
            let smem = args.smem_input(0)?;
            let dma = args.take_dma_semaphore_grid(0)?;
            let signals = args.take_semaphore_grid(1)?;
            let index = |e: KernelError| matches!(e, KernelError::Index(_));
            assert!(k.semaphore_grid_at(&signals, &[ScalarArg::Const(0)]).is_err_and(index));
            let two = [ScalarArg::Const(0), ScalarArg::Const(0)];
            assert!(k.dma_semaphore_grid_at(&dma, &two).is_err_and(index));
            assert!(k.dma_semaphore_grid_at(&dma, &[ScalarArg::Const(2)]).is_err_and(index));
            assert!(k.smem_load(&smem, &[ScalarArg::Const(0)]).is_err_and(index));
            k.smem_load(&smem, &two).map(drop)
        });
    assert!(kernel.is_ok());
}
