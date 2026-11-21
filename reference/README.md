# References

Environment of the Colab TPU v5e runtime (2026-10-22): jax/jaxlib 0.11.2,
libtpu 0.0.50 (PJRT C API 0.116), torch_tpu 0.2.0rc4.

`libtpu.lock` at the root of the repository is the record of releases: the
pin (0.0.50), the hashes of every release since (0.0.50.1, 0.0.51, 0.0.52,
0.0.53, 0.0.53.1, read from their wheels' `RECORD`), and for each the
examples run on a TPU and what they found. The findings below name the
release they were made with; a new finding goes there too, as a note of its
release's row.

## Verified on hardware

- JAX emits Mosaic at `stable_mosaic.version = 17` (MLIR bytecode, base64 in
  `backend_config.custom_call_config.body`, `serialization_format: 1`,
  `needs_layout_passes: true`).
- libtpu accepts a **textual** body in MLIR generic form (ops prefixed with
  `stable_mosaic.`), hand-written, at version 17 and 15.
- Pure native path works: `pjrt/pjrt_run.c` dlopens `libtpu.so`, calls
  `GetPjrtApi`, compiles a StableHLO **text** module (`format = "mlir"`) holding
  a `stablehlo.custom_call @tpu_custom_call`, runs it, max error 0.
- `PJRT_Client_Compile` rejects empty compile options (`replica_count=0`);
  `pjrt/compile_options.pb` is `xc.CompileOptions().SerializeAsString()`.
  Its relevant part is `executable_build_options { num_replicas: 1, num_partitions: 1 }`.
- Rust kernels built with `tpu-kernel` run with max error 0: elementwise
  (phase 1), blocked matmul on the MXU and manual DMAs (phase 2), loops
  with tuple carries, index maps with Python modulo, bf16 matmul (phase 3),
  softmax, layer norm, causal mask, casts and integer reductions (phase 4),
  ref slices, DMAs of slices and manual double buffering (phase 5).
- Causal flash attention (`f32[512, 128]`, `128x128` blocks) written in
  Rust matches an `f64` reference to 1.9e-3, exactly like the Pallas kernel
  on the same TPU: both products run at the default MXU precision, which
  rounds `f32` operands to `bf16` (a lone `a.T @ b` is off by 2.7e-2 there,
  7e-7 with `precision = fp32`).
- The TPU approximates transcendentals. On these inputs Pallas itself is off
  by 3.5e-6 (exp), 6.9e-5 (log) and 4.4e-5 (tanh) on a v5e, and the Rust
  kernels give the same values (`examples/unary_math.rs`).

## Verified without hardware

- JAX CPU lowers Pallas kernels for TPU (`jax.export(..., platforms=["tpu"])`).
  With the Mosaic version pinned to 17, the bodies are byte-identical to the
  ones produced on the TPU (add, matmul, dma). `tools/mosaic/pallas_refs.py`
  does this.
- jaxlib parses serialized Mosaic, runs the serde pass and verifies the result
  against the real dialects (`tools/mosaic/check.py`).

## Format notes

- Value numbering in generic form follows MLIR's `SSANameState`: unregistered
  ops are not isolated from above, so one counter spans the whole module and
  regions are numbered from a stack (the last nested region first). See
  `mosaic/matmul.body.generic.mlir`, where `transform_2` is numbered first.
- Integer arithmetic carries `overflowFlags = #arith.overflow<none>`;
  `arith.cmpi` stores its predicate as a plain `i64`.
- Pallas' default grid semantics is `arbitrary`.
- Float constants are spelled by `APFloat::toString`, which truncates before
  rounding: `f32` `1e-5` is `9.99999974E-6`, `bf16` `1/3` is
  `3.339840e-01`; `mosaic-ir/src/float_text.rs` reproduces it, tested
  against jaxlib's printer.
- A window that never moves (whole block, zero index map) gets
  `pipeline_mode = #tpu.pipeline_mode<synchronous>`; index maps always end
  with an unused `arith.constant 0`.
- `jnp.max(x, axis, keepdims=True)` lowers to `vector.multi_reduction` into
  a splat of the identity (`-inf`, `0`, `i32::MIN`...) then
  `vector.shape_cast`; `-x` lowers to `0 - x`.
- Python `%` in index maps lowers to `remsi` plus a sign fix-up
  (`cmpi`/`xori`/`andi`/`select`) and a zero-divisor guard.
- `x_ref[pl.ds(i, n)]` loads at `index` offsets (`arith.index_cast` of the
  `i32`); `x_ref[i]` loads with a size-1 dimension, then `vector.shape_cast`
  drops it. `x_ref.at[...]` for a DMA is `tpu.memref_slice` (`i32`
  offsets, `operandSegmentSizes = [1, rank, 0]`), plus `tpu.memref_squeeze`
  for single positions; semaphore arrays are sliced the same way.
  `pl.multiple_of(x, 8)` is `tpu.assume_multiple {multiple = 8 : i32}`.
- `lax.dot_general` puts transpositions in `dimension_numbers`
  (`q @ k.T`: `<[1], [1], [0], [0], [0, 0, 1, 0], [], []>`) and leaves the
  `transpose_*` flags false; `precision=HIGHEST` adds
  `precision = #tpu.contract_precision<fp32>`.
- Shapes: `x.T` is `tpu.transpose {permutation}`, `reshape` and the
  keepdims reduction are `vector.shape_cast`, `x[0:8, 0:128]` is
  `vector.extract_strided_slice`, `pltpu.roll` is `tpu.dynamic_rotate` (the
  dimension is an `si32`), `take_along_axis` is `tpu.dynamic_gather` after a
  negative-index wrap and a `[8, 128, 1]` shape-cast round trip, and
  `x[0, 0]` is `extract_strided_slice` + `vector.extract`.
- Bits: `%`, `//` and `>>` pick the signed or unsigned op from the dtype
  (`remui`, `divui`, `shrui`); `~mask` is an `xori` with an `i1` splat of
  `true`; `jnp.log2` is `log(x) * (1/ln 2)`, `jnp.exp2` is `math.exp2`;
  `pltpu.reciprocal` is `tpu.reciprocal {approx, full_range = true}`.
- Control flow: `pl.when` is an `scf.if` with an empty `else`, `lax.cond`
  an `scf.if` with results; `pl.run_scoped` is a `tpu.region` holding
  `memref.alloca` / `tpu.sem_alloc`; SMEM scalars use `memref.load` /
  `memref.store`; scalar prefetch arrives as leading SMEM arguments, also
  passed to every index map (`scalar_prefetch = n`, no window for them);
  masked stores are `tpu.vector_store ... masked`.
- Semaphores: `pl.semaphore_signal` / `_wait` / `_read` are `tpu.sem_signal`
  / `sem_wait` / `sem_read`; the barrier semaphore is `tpu.sem_barrier`; a
  remote DMA is `tpu.enqueue_dma` with source and target semaphores and a
  device id, waited for twice (send, then receive). A kernel that talks to
  other devices has `has_communication` in its custom-call config, and
  `collective_id` when it uses the barrier.

## Hardware findings of phase 6

- libtpu 0.0.50 cannot legalize `arith.maxui` / `arith.minui`, and
  canonicalizes a compare-and-select back into them. libtpu 0.0.51 (released
  2026-10-21) compiles them but computes a **signed** max/min: with the sign
  bit set, `maxui(0x80000000, 5)` returns 5 and `minui(0x80000000, 9)` returns
  `0x80000000`. `tpu-kernel` therefore flips the sign bit and uses the signed
  op; the `bitwise` example checks it with inputs that have bit 31 set, and
  it passes on both versions.
- Mosaic's `log2` (`ln(x) * log2(e)`) is within 9e-5 of the exact value near
  1, `exp2` within 3e-6, the approximate reciprocal within 1.6e-5.
- A kernel with a remote DMA and the barrier semaphore compiles for one
  device and runs when the peer is the device itself (`examples/remote_copy`),
  but a real peer needs a multi-device program, which `tpu-runtime` does not
  build yet.
- Narrow types (v5e, libtpu 0.0.50):
  - `f16` tiles fail to load ("Invalid vector type for load");
  - `arith.addi` on `i8` vectors fails ("Only vector<i16> and vector<i32> are
    supported, but got 'i8'. Please cast your input."), so 8-bit data is
    widened to 32 bits to compute (`examples/narrow_casts`, `narrow_arith`);
  - `arith.maxsi` on `vector<8x128x2xi16>` cannot be legalized;
  - casts between `s8`/`u8`/`s16`/`u16`/`s32`/`bf16`/`f32`, `add`, `mul`,
    `&`, comparisons and `select` on `s16`, and the `s8 x s8 -> s32` MXU dot
    (`examples/int8_dot`) run with max error 0.
- `tpu.dynamic_gather` with `dimensions = [0, 1]` passes the verifier but
  libtpu 0.0.50 cannot legalize it; one dimension (sublanes or lanes) works.
- `jnp.concatenate` and `jnp.tile` are `tpu.concatenate` (`tile_extras`);
  `jnp.where(m, x, 0.0)` is a `vector.broadcast` of the literal plus
  `arith.select`.
- Dynamic operands (Kiln's `kDynamic`): one Mosaic body with
  `memref<?x128xf32, #tpu.memory_space<hbm>>` arguments compiles for each
  concrete operand shape of the StableHLO call (`examples/dynamic_scale`,
  `dynamic_swap`). `memref.dim` fails on `any` refs ("Failed to propagate
  memory space update"), so dynamic HBM operands use `hbm`. Static-size tiles
  at dynamic offsets work; a view of run-time size at a non-zero offset of a
  dynamic array, or an HBM-to-HBM DMA between run-time-sized views at
  different offsets, halts with "Dynamic shape mismatch".
- Scalars on a v5e: `f32` arithmetic and math, `u32` division, remainder,
  shifts, `maxui`/`minui` and unsigned comparisons, `i32` bit operations and
  0-d SMEM scratch all run (`examples/scalar_types`). `exp`/`log`/`rsqrt`
  are within 2.3e-5.
- DMA priority 1, 2-d DMA semaphore grids (`examples/dma_options`) and
  static HBM-to-HBM copies (`examples/hbm_copy`) run, and so do VMEM-to-VMEM
  and VMEM-to/from-SMEM DMAs (`examples/local_dma`).
- Dynamic-size views: `tpu.memref_slice` with `operandSegmentSizes =
  [1, rank, n_sizes]` gives `memref<?x128xf32>`; `tpu.enqueue_dma` and
  `tpu.wait_dma2` accept such views on both sides (`examples/dynamic_dma`: a
  split point read from SMEM, offsets and sizes through `tpu.assume_multiple`
  of 8, max error 0). The size of a dynamic dimension is the SSA value that
  cut it. Pallas has no reference for this, so there is no golden file.
- `Precision.HIGH` is `#tpu.contract_precision<bf16x3>` (`dot_high` golden). On
  a v5e it is off by 1.3e-4 on `f32[128, 128]` products of values in
  `[-1, 1)`, between the default (2.7e-2) and `fp32` (7e-7) (`examples/dot_options`).
- A whole-array SMEM operand in a kernel with a grid gets a window like a
  whole VMEM array (`transform_n` returning zeros, `window_bounds` = the
  array) but no `pipeline_mode` (`smem_grid` reference; `examples/smem_grid`
  runs on a v5e).
- Conversions follow `_convert_element_type_lowering_rule` (`narrow_casts`
  golden); `trunci` carries `overflowFlags = #arith.overflow<none>`.

- Aliasing: `pallas_call(input_output_aliases={1: 1})` under
  `jax.jit(donate_argnums=(1,))` puts `tf.aliasing_output = 1 : i32` on
  `@main`'s argument and `output_operand_aliases =
  [#stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index =
  1, operand_tuple_indices = []>]` on the custom call (`output_tuple_indices =
  []` for a single result). PJRT donates aliased arguments unless they are in
  `non_donatable_input_indices`; a kept one is copied into the output. A
  one-row DMA into an `f32` HBM array at row 5 works (`examples/cache_update`).

## Qwen3.5 findings (v5e, libtpu 0.0.50)

- Chunked Gated DeltaNet: `(I - A)^-1` for the strictly lower `A` of a
  128-token chunk cannot be built as `(I + A)(I + A^2)(I + A^4)...`: with
  repeated keys the powers reach `C(127, 63) ~ 1e37` and the product is off
  by 1e29 (a 364-token prompt gave NaN). Recursive halving
  (`[[T1, 0], [T2 A21 T1, T2]]`) keeps every intermediate a block of the
  inverse and is exact to 2e-7.
- A tanh-GELU in `f32` is within 3.5e-5 of `f64`, the TPU's `tanh`
  approximation; the `f32` products alone (`precise` linear) are within
  1.5e-6.
- Integer division of `s32` vectors (`arith.divsi`) is exact on the indices
  of a patch grid (`vision_attention` segments).
- Speculative decoding: the 128-row kernels that check a guess round
  differently from the 16-row decoding step; in one run of six a near tie
  (" the" / " a", 159 tokens in) went the other way.
- A PJRT execution has a fixed cost of about 110 us: 101 small kernels take
  0.32 ms as one StableHLO program (`Graph`, private functions called with
  `func.call`, as JAX lowers nested `jit`s) and 11.5 ms one execution each.
  Programs of 238 kernel calls compile in a few seconds and run as fast as
  their kernels: a decoding step went from 37 ms to 6.4 ms.
- One `bf16` MXU pass on the products of the DeltaNet recurrence (state
  recall, update, the in-chunk inverse) doubles the error of a chunk to 7e-2;
  at `f32` precision, with `bf16` inputs and outputs, every DeltaNet kernel is
  within the `bf16` rounding of its output (3.9e-3). transformers runs the
  recurrence in `float32` for a `bf16` model too.
- `vmem_limit_bytes` goes into the backend config as `"scoped_memory_configs":
  [{"memory_space":1, "offset": 0, "size": N}]`, after `custom_call_config`.
  A decoding-step megakernel (24 layers, 320 weight operands, 48 aliased
  memory arrays, 7 MB of Mosaic) compiles in 41 s with 48 MiB of scoped VMEM
  and runs 4 slots in 8.4 ms, against 8.8 ms for the same step as a program
  of 238 kernels: once the executions are gone, the boundaries between
  kernels cost little; what is left is the slot-by-slot recurrence and
  attention, which one chunk of prefetch cannot hide.

## Several chips (Kaggle v5e-8, libtpu 0.0.50)

- PJRT's default assignment of 8 replicas does not follow the order of
  `PJRT_Client_AddressableDevices` on a 2x4 v5e-8: replica 2 went to
  `TPU_3` at `(1,1,0,0)` while the client lists `TPU_2` at `(0,1,0,0)`
  third, and an execution with each replica's buffers on the client's
  devices in order fails ("Buffer passed to Execute() as argument 0 to
  replica 2 is on device TPU_2 ... but replica is assigned to device
  TPU_3"). The runtime orders its cores by
  `PJRT_Client_DefaultDeviceAssignment` and passes the assignment in the
  compile options (`ExecutableBuildOptionsProto.device_assignment`, field
  9: `DeviceAssignmentProto { replica_count, computation_count,
  computation_devices { replica_device_ids } }`).
- A module header saying `mhlo.num_replicas = 1` compiles for 8 replicas
  when the compile options say 8 (kernels without collectives); collectives
  need the header and `replica_groups` to agree.
- Remote DMAs between chips (`examples/ring_copy`) work around the 8 chips.
  A `stablehlo.all_reduce` of `f32[16, 5120]` chained after a kernel costs
  about 26 us per round.
- The all-reduce rounds each part of an array in its own order: 8 identical
  rows on every chip sum to values that differ in the last bits from row 0
  for 8 of 15 rows, and no row is the sum in chip order. Results of a row
  depend on its position, so split models match single-chip ones up to
  near ties only.
- Every collective of `examples/collectives` compiles and is exact on the
  8 chips, bitwise all-reduces and `ragged_all_to_all` (custom call,
  `api_version = 4`, `backend_config = {channel_id = 0, replica_groups}`:
  without `channel_id` XLA's translation crashes) included, as do shuffled
  replica groups. `stablehlo.collective_broadcast` is not implemented by
  libtpu (torch_tpu notes it too): an all-gather and a slice stand in.
- Reshaping or transposing an array before XLA's all-reduce does not fix
  the order in which it adds the chips' values (identical rows still sum
  differently): XLA chooses the physical layout itself. A deterministic sum
  needs our own reduction (`sum_parts` after an all-gather, or the
  remote-DMA `AllReduce` kernel).
- `tpu.device_id` (what Pallas' `axis_index` lowers to) is the replica
  number in a cross-replica program; Pallas' `MESH` device ids are
  `sum(coordinate * stride)`, recomputed at every use.
- Remote DMAs from VMEM into a peer's VMEM scratch work, and so do DMAs
  out of slices of a VMEM output. All-reduces of `f32[16, 5120]`: XLA 12
  us, one shot (each core's part to every other core) 85, two shots 33, a
  ring of neighbours 36; with a `bf16` residual (which XLA does as separate
  ops) 25, 85, 28 and 34 us. Of `f32[128, 5120]`: XLA 22, one shot 597, two
  shots 167, ring 88; with the residual 84, 603, 132 and 74. The ring (both
  ways, 4 pipelined row chunks, 112 remote DMAs and 120 DMA semaphores per
  call) is latency-bound at 16 rows (14 hops one after the other, about 2.4
  us each). Going one way, or in one row chunk, makes it slower (129 and 104
  us at 128 rows), and so does the order `[0, 1, 2, 5, 6, 7, 4, 3]` (175
  us), which would be a ring if the runtime's 8 cores snaked through the
  2x4; so the runtime's order `0..7` is the ring.
- Several processes on one host: `TPU_VISIBLE_CHIPS` with
  `TPU_CHIPS_PER_PROCESS_BOUNDS` (`1,1,1` for a chip, `2,2,1` for chips 0-3
  or 4-7), `TPU_PROCESS_BOUNDS=1,1,1` and a port of its own each. Processes
  started together can fail on `/tmp/libtpu_lockfile`; a second process of
  four chips is refused ("The TPU is already in use") unless
  `ALLOW_MULTIPLE_LIBTPU_LOAD=1` (then two of four chips run side by side,
  started 20 s apart).
- Narrow outputs: the router's top-k ids and weights written as
  `s32[32, 8]` / `f32[32, 8]` came out wrong on libtpu 0.0.50 and right once
  written 128 lanes wide. The probe that isolates it (`moe_check
  probe_narrow`) gets 248 of 256 values wrong in `[32, 8]`, but also 64 of
  4096 in its own `[32, 128]` variant, so it does not pin the cause down
  yet. A lane sum of a one-row tile into `[1, 1]` is right in isolation
  (`probe_row_sum`).
- A program of 600 to 700 Mosaic calls on 8 replicas (Qwen3.8-27B's passes)
  takes minutes to compile (348 s for the step, chunk and head passes);
  `PJRT_Executable_Serialize` / `PJRT_Executable_DeserializeAndLoad` round
  trip such executables, device assignment included.

## libtpu releases (Colab v5e1, 2026-11-21)

Loaded through `tpu-libtpu` from the fetched cache (`scripts/libtpu-fetch.sh`),
`TPU_LIBTPU_VERBOSE=1`:

| release | PJRT C API | platform version | StableHLO versions |
|---|---|---|---|
| 0.0.50 (pinned, `strict`) | 0.116 | `TFRT TPU v5 lite`, built Oct 7 2026, cl/994787025 | 0.9.0 to 1.21.0 |
| 0.0.53.1 (`warn`) | 0.117 | `TFRT TPU v5 lite`, built Nov 17 2026, cl/1023598134 | 0.9.0 to 1.25.1 |

`xla_version` is 2 on both. Every single-chip example of tpu-runtime (57,
the 8 `pipelined_*` ones included: accumulating outputs, 3 and 4 input
slots, a run-time `begin`) is exact on both releases. On 0.0.50,
`TPU_XLA_OPTIONS=xla_tpu_autofdo=false,xla_jf_program_hbm_alignment_in_kib=1`
is accepted and changes no result (`program`, `matmul`,
`pipelined_matmul_acc`, `weight_stream`; compile times unchanged on these
small programs). qwen35 on 0.0.50, after the fixes of this day: greedy tokens
unchanged, speculative decoding gives the same tokens as before them (the
second prompt's near tie at token 19, `" is"` / `" was"`, flips in both),
and as many tokens as plain decoding at the end of the context (`--max-len
384`); `serve --mega`: 4 of 4 requests give the tokens of the request alone;
the AutoRound int4 checkpoint still loads (4.5 ms per token). qwen35, MoE and
the multi-chip examples were not run on 0.0.53.1.

## Files

- `mosaic/<k>.body.generic.mlir`: serialized body in generic form, the
  format the Rust exporter must reproduce.
- `mosaic/<k>.body.pretty.mlir`: deserialized, readable form.
- `mosaic/{add,matmul,dma}.{stablehlo.mlir,body.bin}`: lowered on the TPU,
  StableHLO wrapper and raw bytecode body.
- `mosaic/{index_map_arith,fori_loop,bf16_matmul,softmax,layernorm,causal_mask,unary_math,casts,reductions,ref_slices,double_buffer,dot_options,flash_attention,dot_high,smem_grid,tile_shapes,bitwise,when_else,gather_extract,run_scoped,scalar_prefetch,semaphores,masked_store,stream_out,remote_copy}.*`:
  lowered locally with `tools/mosaic/pallas_refs.py`.
- `mosaic/hand_mul.*`: hand-written kernel, executed successfully.
- `phase0/`: scripts run via `colab exec` during phase 0.
