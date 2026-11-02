# Kiln test cases vs this port

Source: `torch_tpu/csrc/internal/mosaic/kiln/kiln_test.cc` (44 tests, IR checked
with FileCheck) and `kiln_e2e_test.cc` (13 tests, run on a TPU). Status as of
2026-11-02 (first port 2026-10-22, with 35 and 6 tests); the tests added since
are ported in `crates/tpu-kernel/tests/kiln_ports.rs`, which checks the same
ops in the same order on the built module. "Covered" means an example or test here exercises the same
feature, not that the IR text is identical. Many Kiln checks are C++-only
(`EXPECT_DEATH` on API misuse, `DType`/`Shape` accessors).

| Kiln test | Status | Here |
|---|---|---|
| BlockwiseMatmul / e2e BlockwiseMatmulWithScratchAccumulator | covered | `matmul`, `bf16_matmul`, `dot_options` |
| ScalarPrefetchAndLoop / e2e ScalarPrefetchGatherAndReduce | covered | `scalar_prefetch`, `gather_smem` |
| RefSliceRankCollapsing | covered | `ref_slices`, `errors.rs` |
| LiteralOverloads, TileScalar* | covered | `splat`, `broadcast_float`, `select_or_literal`, `select_scalars`; operator overloads are a C++ API choice |
| ScalarFloatOperations | covered | `scalar_types` (`f32` scalars, SMEM load/store) |
| BitwiseOperations, Unsigned*, compound assignment (4) | covered | `bitwise`, `scalar_types` (`iand`.., `UScalar`) |
| RotateGatherExtractBitcastAndMaskedStore | covered | `tile_shapes`, `gather_extract`, `masked_store` |
| ForLoopWithInductionVarAndBounds, ForLoopWithCarriedState, SteppedFor... | covered | `fori_loop`, `fori_loop_dynamic` (`scalar_types`, `dynamic_scale`) |
| ForLoopWithEmptyState | covered | `fori_loop` with a `()` carry: an `scf.for` without results (`kiln_ports.rs`) |
| ForLoopRejectsChangedStateDtype | covered by the types | a carry keeps its Rust type, so an `i32` `Scalar` cannot come back as a `UScalar`; a change of MLIR type is a `KernelError` (`errors.rs`) |
| TileReciprocal | covered, Pallas form | `reciprocal(tile, approx)`; we emit `full_range = true` like `pltpu.reciprocal` (`tile_shapes` golden), Kiln `false` |
| RefAtSlicesWithAListOfIndexers | covered, Pallas form | `Ref::at` takes any `Into<Vec<Ix>>` (`kiln_ports.rs`); a load lowers to `vector.load` at offsets plus `vector.shape_cast` as in Pallas, where Kiln slices with `tpu.memref_slice` + `memref_squeeze` |
| RefCopyAssignmentRebinds | covered | `Ref` is `Copy`: rebinding records nothing and the store goes to the last ref bound (`kiln_ports.rs`) |
| EmitPipeline / e2e PipelinedSum | covered, TPU run pending | `KernelBuilder::emit_pipeline` (`tpu-kernel/src/pipeline.rs`), `kiln_ports.rs`, `examples/pipelined_sum` (1 and 5 chunks) |
| EmitPipelineWithTwo2dInputs / e2e PipelinedSumOfProducts | covered, TPU run pending | `examples/pipelined_sum_of_products`: one `[2, 8, 128]` buffer and 2 semaphores per input |
| EmitPipelineWithOutputs / e2e PipelinedInputOutputStreaming | covered, TPU run pending | `examples/pipelined_streaming`: an output slot waited for two steps later, the last two after the loop |
| e2e PipelinedTwo2dOutputs | covered, TPU run pending | `examples/pipelined_two_outputs` |
| GridFreeKernelOmitsGridAttributes | covered, Pallas form | no `iteration_bounds` / `window_params` without a grid; `dimension_semantics = []` stays, as Pallas emits it (`dma` golden), where Kiln omits it (`kiln_ports.rs`, `examples/sync_copy`) |
| e2e GridFreeKernelWithVmemOperands | covered | `elementwise` (whole VMEM operands, no grid; `add` golden) |
| SyncCopyScopesItsSemaphore | covered, TPU run pending | `sync_copy_in` / `sync_copy_out` (`pltpu.sync_copy`): `tpu.region { sem_alloc, enqueue_dma, wait_dma2 }`, `examples/sync_copy` (into a VMEM output) |
| e2e SpliceStablehloIntoKernelBody, SpliceStablehloLegalizesChlo | covered, TPU run pending | `KernelBuilder::splice_stablehlo` (`tpu-kernel/src/splice.rs`), `examples/splice`: `f64` demoted, `chlo.broadcast_*` legalized and the scalar broadcast folded, `"needs_hlo_passes": true` in the custom call |
| ScalarMismatchedTypes, DType*, TypeHelpers, ConstructsShapes | n/a | C++ API surface; type checks are in `tests/errors.rs` |
| DTypeInTileAndScalarOps, UnsignedAndSignedCasts | covered | `casts`, `narrow_casts`, `neg_inf` |
| DynamicMemrefSliceSizesAndAll / e2e DynamicMemrefSliceSizesAndScopedDma | covered, with a libtpu limit | `dynamic_dma`, `dynamic_swap` (see AGENTS.md: static tiles at dynamic offsets) |
| DynamicShapeSliceAndAlloca... / HbmAndSemaphore... / DmaValidation... | covered where meaningful | `errors.rs` (priority, grid rank, bounds, dynamic operands, steps) |
| SemaphoreAndBarrierOperations | covered | `semaphores`, `remote_copy`, `DmaSemaphoreGrid` / `SemaphoreGrid` |
| DmaOperations | covered | local, remote, priority (`dma_options`); remote by `core_id` not applicable (one core) |
| UnboundedDynamicDma / e2e DynamicHbmTiledLoopWithDma | covered | `dynamic_scale` (3 row counts) |
| CanonicalizeFoldsMemRefSliceAndEliminatesDeadOps | n/a | no slice/squeeze chains on SMEM scalars are ever emitted |
| e2e TileAndScalarControlFlowOperations | covered | `control_flow`, `fori_loop` |
| e2e GridKernelWithHbmAndDma | covered | `dma_options`, `double_buffer` |

Left out on purpose: Kiln's operator
overloads, and the `EXPECT_DEATH` messages (our errors are `KernelError`
values, tested in `tests/errors.rs`).

Differences in the newer features:

- `emit_pipeline` follows Kiln's `lib/pipeline.cc` step for step (a
  `tpu.region` with two slots and two DMA semaphores per operand, a flat
  `[2 B]` buffer for 1-D blocks, as Pallas' `BufferedRef` does; the copy of
  step `s + 1` started before the wait for step `s`; output slots waited for
  two steps later). Pallas' `pltpu.emit_pipeline` schedules differently
  (per-step predicates, slot indices carried through the loop), so there is
  no golden file; its 1-D lowering (jax 0.11.2, checked locally) uses the
  same views (`memref_slice` of the flat buffer at `slot * B` for the DMAs,
  `vector.load` at that offset for the body, `memref_slice` +
  `memref_squeeze` of a `[2]` semaphore array). `pltpu.sync_copy` lowers to
  the same `tpu.region` as `sync_copy_in`. We add
  `tpu.assume_multiple` to the slot and row offsets, which are multiples by
  construction. `PipelineOperand::rows` gives Kiln's usual region (block `s`
  along the first dimension); `PipelineOperand::new` takes any region.
- `splice_stablehlo` has no MLIR parser behind it: it reads `@main` one op
  per line, in generic form or in the pretty forms of elementwise ops,
  `convert`, `select`, `chlo.broadcast_*`, `constant`, `compare`,
  `broadcast_in_dim`, `transpose` and `iota`. Each op becomes one pliron op
  carrying its MLIR name and attributes verbatim (`mosaic-ir`
  `dialects/stablehlo.rs`), so the exporter numbers its values like any
  other. CHLO other than `chlo.broadcast_*` is rejected (Kiln runs MLIR's
  `chlo-legalize-to-stablehlo`).
