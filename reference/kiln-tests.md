# Kiln test cases vs this port

Source: `torch_tpu/csrc/internal/mosaic/kiln/kiln_test.cc` (35 tests, IR checked
with FileCheck) and `kiln_e2e_test.cc` (6 tests, run on a TPU). Status as of
2026-10-22. "Covered" means an example or test here exercises the same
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
| ForLoopWithInductionVarAndBounds, SteppedFor... | covered | `fori_loop`, `fori_loop_dynamic` (`scalar_types`, `dynamic_scale`) |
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

Left out on purpose: DMAs between SMEM or VMEM refs, Kiln's operator
overloads, and the `EXPECT_DEATH` messages (our errors are `KernelError`
values, tested in `tests/errors.rs`).
