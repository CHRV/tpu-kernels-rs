# Kiln test cases vs this port

Source: `torch_tpu/csrc/internal/mosaic/kiln/kiln_test.cc` (68 tests, IR checked
with FileCheck) and `kiln_e2e_test.cc` (25 tests, run on a TPU), synced with
torch_tpu `2860c5740` (2026-11-21). Earlier syncs: 2026-10-22 (35 and 6 tests)
and `4b2709094` (2026-10-30, 44 and 13 tests; this file once dated it
2026-11-02). The tests added since the first port are ported in
`crates/tpu-kernel/tests/kiln_ports.rs`, which checks the same ops in the same
order on the built module. "Covered" means an example or test here exercises
the same feature, not that the IR text is identical. Many Kiln checks are
C++-only (`EXPECT_DEATH` on API misuse, `DType`/`Shape` accessors). The second
table lists the tests added after `4b2709094`.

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
| EmitPipelineWithOutputs / e2e PipelinedInputOutputStreaming | covered, TPU run pending | `examples/pipelined_streaming`: an output slot waited for two steps later, the last two after the loop. Upstream now carries slot state through the loop for every output; here only an output with a block index does, so outputs without one keep this schedule and their Mosaic |
| e2e PipelinedTwo2dOutputs | covered, TPU run pending | `examples/pipelined_two_outputs` |
| GridFreeKernelOmitsGridAttributes | covered, Pallas form | no `iteration_bounds` / `window_params` without a grid; `dimension_semantics = []` stays, as Pallas emits it (`dma` golden), where Kiln omits it (`kiln_ports.rs`, `examples/sync_copy`) |
| e2e GridFreeKernelWithVmemOperands | covered | `elementwise` (whole VMEM operands, no grid; `add` golden) |
| SyncCopyScopesItsSemaphore | covered, TPU run pending | `sync_copy_in` / `sync_copy_out` (`pltpu.sync_copy`): `tpu.region { sem_alloc, enqueue_dma, wait_dma2 }`, `examples/sync_copy` (into a VMEM output) |
| e2e SpliceStablehloIntoKernelBody, SpliceStablehloLegalizesChlo | covered, TPU run pending | `KernelBuilder::splice_stablehlo` (`tpu-kernel/src/splice.rs`), `examples/splice`: `f64` demoted, `chlo.broadcast_*` legalized and the scalar broadcast folded, `"needs_hlo_passes": true` in the custom call |
| ScalarMismatchedTypes, DType*, TypeHelpers, ConstructsShapes | n/a | C++ API surface; type checks are in `tests/errors.rs` |
| DTypeInTileAndScalarOps, UnsignedAndSignedCasts | covered | `casts`, `narrow_casts`, `neg_inf` |
| DynamicMemrefSliceSizesAndAll / e2e DynamicMemrefSliceSizesAndScopedDma | covered, with a libtpu limit | `dynamic_dma`, `dynamic_swap` (see AGENTS.md: static tiles at dynamic offsets) |
| DynamicShapeSliceAndAlloca... / HbmAndSemaphore... / DmaValidation... | covered where meaningful | `errors.rs` (priority, grid rank, bounds, dynamic operands, steps); upstream split `HbmAndSemaphoreValidationErrors` into the validation tests of the second table (9f62e55a6) |
| SemaphoreAndBarrierOperations | covered | `semaphores`, `remote_copy`, `DmaSemaphoreGrid` / `SemaphoreGrid` |
| DmaOperations | covered | local, remote, priority (`dma_options`); remote by `core_id` not applicable (one core) |
| UnboundedDynamicDma / e2e DynamicHbmTiledLoopWithDma | covered | `dynamic_scale` (3 row counts) |
| CanonicalizeFoldsMemRefSliceAndEliminatesDeadOps | n/a | no slice/squeeze chains on SMEM scalars are ever emitted |
| e2e TileAndScalarControlFlowOperations | covered | `control_flow`, `fori_loop` |
| e2e GridKernelWithHbmAndDma | covered | `dma_options`, `double_buffer` |

Added upstream after `4b2709094` (2026-10-30 to 2026-11-21):

| Kiln test (commit) | Status | Here |
|---|---|---|
| OnlyPresentSpecsBecomeOperands, 8 cases (c7693dd11) | covered | operands are declared one by one, so a kernel has only those it declares; `kiln_ports.rs` checks the arguments and `scratch_operands` of all 8 combinations |
| IfReturnsValues (b41b4ca7b) | covered | `when_else`, `cond_inferred` with an `f32` and with `(f32, tile)` results (`kiln_ports.rs`) |
| Concat (625bbb86f) | covered | `concatenate`: one tile records nothing, as in Kiln (`kiln_ports.rs`) |
| WindowedLoad, WindowedLoadDynamicOffset (339220dc4) | covered | `load` of `at([Ix::ds(16, 19), Ix::ds(128, 100)])`: one `vector.load` of `vector<19x100xbf16>`, no `shape_cast` (`kiln_ports.rs`) |
| e2e WindowedLoadConcatAndValueIf (339220dc4) | IR only, TPU run pending | built in `kiln_ports.rs`; no example runs it yet |
| EmitPipelineContraction (73a0c4eb0) | covered | `PipelineOperand::block_index`, `PipelineBlock { vmem, index, is_first_step, is_last_step }` (`kiln_ports.rs`: five `i32` carries, one block index per step, the yield order); every DMA, wait and access followed by the memory and initialization checks for blocks in order, reversed, uneven, of one block, beside an output of a block per step and from negative and positive `begin` (`kiln_ports.rs`); typed: `Piped::block_index`, `tpu_kiln::PipelineBlock` (`tpu-kiln/tests/streams.rs`, the same Mosaic as raw) |
| e2e PipelinedBlockPairSums, PipelinedBlocksInAnyOrder (73a0c4eb0) | covered, TPU run pending | `examples/pipelined_blocks_any_order` (pairs, reversed pairs, uneven blocks; 1 and 3 pairs) |
| torch_tpu `matmul.cc` (46d1e1deb, a Kiln kernel, not a test) | covered, TPU run pending | `examples/pipelined_matmul_acc`: `bf16` `[256, 512] @ [512, 384]` in 128-blocks, the `k` steps of an output block accumulated in its slot; checked by `checked_initialization` at build time |
| EmitPipelineMultiSlotInput, EmitPipelineRejectsInvalidNumSlots (d22dc96a2) | covered | `PipelineOperand::num_slots` (inputs; outputs keep 2, fewer than 2 is a `KernelError`), `Piped::num_slots` in tpu-kiln (`kiln_ports.rs`, `streams.rs`); 3 and 4 slots with 1, 2, 3, 4 and 7 steps, mixed 2, 3 and 4 slots from `begin` 1 and -3, and from a run-time `begin` of -2, with and without a block index, pass the memory and initialization checks (`kiln_ports.rs`) |
| e2e PipelinedMultiSlotInput, PipelinedMixedSlots1dWithNonZeroBegin (d22dc96a2) | covered, TPU run pending | `examples/pipelined_multi_slot` (`--slots 4` for four), `examples/pipelined_mixed_slots` (`begin` a run-time 1, as upstream) |
| EmitPipelineWithSqueezedDim, EmitPipelineWithSqueezedOutputDim, EmitPipelineRejectsSqueezedMinorDims, e2e PipelinedSumOfSqueezedSlices, PipelinedSqueezedInputOutputStreaming (216b47a32) | not covered | squeezed block dimensions (`pl.squeezed`) |
| ScalesTheSecondMinorDimByTheBitwidthRatio (10 cases), UntypedRefBitcastPreservesMemorySpace, RejectsInvalidShapesAndDTypes, e2e BitcastU8RowsToI32Words (41b084a5c) | not covered | `tpu.memref_bitcast` is not in `mosaic-ir`; it needs the op, a Pallas golden and an example |
| e2e EqualityOfBoolMasks, InequalityOfBoolMasks (db208e9fd) | IR only, TPU run pending | `mask_eq` = `mask_not(mask_xor)`, `mask_ne` = `mask_xor`, as Kiln lowers them (no `arith.cmpi` on `i1` vectors); built in `kiln_ports.rs`, Mosaic accepted by `check.py`; no example runs them yet, and tpu-kiln has no `==` / `!=` of `Mask` tiles yet |
| e2e BoolAndOnes, BoolAndZeros (a83e24984) | IR only, TPU run pending | `mask_full(dims, value)` (a `dense<true>` / `dense<false>` `i1` constant, where Kiln broadcasts a `Bool` scalar) and `full(.., 1.0)` for `Ones`; built in `kiln_ports.rs`, Mosaic accepted by `check.py`; no `Pred` constant scalar |
| HbmInSpecWithIndexMapIsRejected, HbmOutSpecWithIndexMapIsRejected (9f62e55a6) | covered by the types | `OperandSpec::hbm` takes no index map; only `blocked` (VMEM) does |
| IndexMapWithoutGridIsRejected | covered | `errors.rs` `blocked_operands_need_a_grid` |
| HbmRefCannotBeUsedAsVmemRef | covered by the types | an `HbmRef` is not a `Vmem` (`errors.rs` `hbm_operands_cannot_be_loaded_as_vmem`) |
| InvalidRefAccessesFail | covered | too many indices, empty and out-of-bounds windows, `concatenate` of nothing, of mismatched dtypes, ranks or sizes and out of range axis: `KernelError`s (`kiln_ports.rs`); a masked store takes a `Mask` by type |
| TileMismatchedTypesFail | covered, one difference | `f32` with `s32`, `&` of floats, `reciprocal` of integers are errors (`kiln_ports.rs`); an `s32` and a `u32` tile go together in tpu-kernel (both `i32` vectors), where tpu-kiln's `Int` and `UInt` kinds keep them apart |
| SemaphoreArrayIndexingIsValidated | covered | wrong index count or a constant index out of range: `KernelError::Index` (`kiln_ports.rs`) |
| SmemLoadAndStoreRequire0dRefs | covered, Rust form | `smem_load` / `smem_store` take one index per dimension, checked (`kiln_ports.rs`) |
| SemaphoreAllocationRequiresStaticPositiveShape, SemaphoreSignalAndWaitAreValidated | not covered | `ScratchSpec::DmaSemaphores(0)`, an empty `SemaphoreGrid` and a `signal` of 0 are not rejected here; a DMA semaphore cannot be signalled (types) and amounts are `i32` (types) |
| RewrapHandleWithMismatchedTypeFails | n/a | C++ handle API |

Kiln's 9f62e55a6, e7c97ad21, ae1996edd, f735d6ce8, 750668025, 4c6745694 and
2f4208ea2 (refs typed by memory space, `ValueHandle`, errors returned instead
of aborting) bring the C++ API closer to this one and change no IR.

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
- Accumulation (Kiln's 3/N, 73a0c4eb0) is per output: an output with a
  `block_index` carries its five slot values through the `scf.for` and is
  copied out under `scf.if is_last_step`, as upstream; one without keeps the
  2/N schedule above (Kiln now carries state for every output), so existing
  pipelines kept their Mosaic byte for byte. Its flags are `None` (tpu-kiln:
  known `true`, folded) rather than run-time `true`s. Input slots are
  `(step - begin) % 2` as upstream, written `step % 2` when `begin` is a
  constant `>= 0`; a negative `begin` is accepted (it was refused).
- More input slots (d22dc96a2) follow upstream (`[n, block..]` or a flat
  `[n B]`, the prologue copies of `begin + p` into slot `p` under
  `end - begin > p`, the prefetch of `step + n - 1` under `end - step > n - 1`,
  one guard per slot count, slot `(step - begin) % n`, `step % n` from
  `begin = 0`), except that two-slot inputs keep the guard `step + 1 < end`
  and the slot of the step written before (upstream now uses `end - step > 1`
  and puts the first copy in a constant slot 0), so that their Mosaic stays
  the same.
- `splice_stablehlo` has no MLIR parser behind it: it reads `@main` one op
  per line, in generic form or in the pretty forms of elementwise ops,
  `convert`, `select`, `chlo.broadcast_*`, `constant`, `compare`,
  `broadcast_in_dim`, `transpose` and `iota`. Each op becomes one pliron op
  carrying its MLIR name and attributes verbatim (`mosaic-ir`
  `dialects/stablehlo.rs`), so the exporter numbers its values like any
  other. CHLO other than `chlo.broadcast_*` is rejected (Kiln runs MLIR's
  `chlo-legalize-to-stablehlo`).
