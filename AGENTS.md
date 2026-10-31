# TPU kernels in Rust

Write Mosaic TPU kernels in Rust and run them through libtpu's PJRT C API,
with no Python in the loop. Phase 0 findings (formats, versions, what libtpu
accepts) are in `reference/README.md`; read it before changing an exporter.

## Pipeline and crates

```
tpu-kernel ──► mosaic-ir ──► mosaic-export ──► tpu-hlo ──► tpu-pjrt ──► libtpu.so
 (Kiln API)    (pliron IR)    (generic MLIR     (StableHLO   (PJRT C API,
                               text, versioned)  custom_call) dlopen)
                              tpu-runtime glues them together
```

| Crate | Role | Depends on (workspace) |
|---|---|---|
| `tpu-types` | `DType`, `TensorSpec`: shared vocabulary | none (leaf) |
| `tpu-pjrt-sys` | raw bindings, generated from `include/pjrt_c_api.h` | none (leaf) |
| `tpu-hlo` | StableHLO text wrapping a kernel in `tpu_custom_call` | tpu-types |
| `tpu-pjrt` | safe PJRT wrapper: plugin, client, buffers, executables | tpu-pjrt-sys, tpu-types |
| `mosaic-ir` | pliron ops/types/attrs mirroring MLIR (`func`, `arith`, `math`, `scf`, `vector`, `tpu`) | tpu-types |
| `mosaic-export` | pliron module → `stable_mosaic.`-prefixed generic MLIR | mosaic-ir |
| `tpu-kernel` | Kiln-shaped authoring API (`Kernel`, `Ref`, `Tile`) | mosaic-ir, tpu-types |
| `tpu-runtime` | `lower` (no TPU), `Runtime::compile` / `run`, `compile_replicated` / `run_replicated` for several cores, and `DeviceArray` / `run_device` for arrays that stay in TPU memory | all of the above |
| `qwen35` | Qwen3.5-2B: checkpoint, tokenizer, kernels, chunked prompt reading, images, generation | tpu-kernel, tpu-runtime, tpu-types |

Two independent stacks meet only in `tpu-runtime`: the **IR stack**
(`mosaic-ir`, `mosaic-export`, `tpu-kernel`) and the **execution stack**
(`tpu-pjrt-sys`, `tpu-pjrt`, `tpu-hlo`). The execution stack never depends on
pliron, so it builds in seconds.

## Working in parallel

- One agent, one crate. Each crate builds and tests alone:
  `cargo test -p <crate>`, `cargo clippy -p <crate> --all-targets`.
- Cross-crate contracts are the public items listed in each `lib.rs`. Change
  a contract only in its own commit, and update its callers in the same
  change.
- Where things go:
  - **New MLIR op**: `mosaic-ir/src/dialects/<dialect>.rs`. Set every
    attribute Pallas emits, with the same values.
  - **New type or attribute**: `mosaic-ir/src/{types,attributes}.rs`, with
    its `MlirType` / `MlirAttr` impl next to it. The exporter needs no change.
  - **New authoring feature**: `tpu-kernel/src/builder.rs` (memory, control
    flow, DMAs, matmul), `tpu-kernel/src/tile_ops.rs` (elementwise math,
    comparisons, conversions, reductions, broadcasts) or
    `tpu-kernel/src/slicing.rs` (parts of refs, DMAs of slices, double
    buffering).
  - **New PJRT call**: `tpu-pjrt`. Regenerate the bindings with
    `scripts/regen-pjrt-bindings.sh`; never edit `bindings.rs` by hand.
- Golden files: `reference/mosaic/*.body.generic.mlir` are real JAX outputs.
  An exporter test must match them byte for byte
  (`mosaic-export/tests/golden.rs`, `golden_phase6.rs`). Generate them with
  `tools/mosaic/pallas_refs.py` (add the Pallas kernel to its `KERNELS`);
  never edit them by hand.
- A new op is done when (1) a golden test reproduces the Pallas reference
  that uses it, (2) an example using it passes `scripts/verify-examples.sh`,
  and (3) the example passes on a TPU.

## Commands

```sh
cargo test --workspace && cargo clippy --workspace --all-targets   # must stay clean
cargo fmt --all
cargo run -p tpu-runtime --example matmul -- --emit                # print Mosaic + StableHLO
scripts/setup-jax.sh                                               # once: .venv-jax (JAX CPU)
scripts/verify-examples.sh                                         # verify every example's Mosaic, no TPU
.venv-jax/bin/python -I tools/mosaic/pallas_refs.py reference/mosaic NAME   # new reference
scripts/colab-run-example.sh tpu tpu-runtime "matmul dma"          # run on a real TPU
```

Most work needs no TPU. JAX CPU lowers Pallas kernels for TPU (output
identical to the TPU's) and jaxlib carries the real `tpu` dialect verifier, so
`tools/mosaic/check.py` catches malformed kernels locally. Only libtpu's
layout and code generation passes, and numerics, need the hardware.

TPU access goes through the Colab CLI: create a session with
`colab new --tpu v5e1 -s tpu`, and **stop it when done** (`colab stop -s tpu`),
because it consumes compute units. The TPU accepts one process at a time: do
not import `jax` in the session's kernel before running a Rust binary.

## Qwen3.5-2B (qwen35)

The model runs end to end on a v5e: the 24 layers (18 Gated DeltaNet, 6 gated
attention), the vision tower, and the multi-token prediction head, batch 1,
`bf16` weights and `f32` activations. Greedy
tokens match Hugging Face transformers (float32, CPU) on the prompts of
`tools/qwen35/prompts.txt` (64 and 48 new tokens, one prompt of 364 tokens),
with logits within 0.02, whether the prompt is read in chunks or token by
token. A prompt is read 128 tokens per pass (364 tokens in 120 ms); each new
token takes about 37 ms, at any `max_len` (8192 runs): each layer is a dozen
PJRT calls.

- `kernels/`:
  - one token, copied on 16 rows (`f32[16, width]`, 16 being the `bf16` tile
    height): `embed`, `delta_step`;
  - a chunk of 128 tokens, one per row: `embed_chunk`, `delta_chunk` (the
    chunked Gated DeltaNet of transformers; the in-chunk inverse `(I - A)^-1`
    is built by recursive halving, since the powers of `A` overflow `f32` when
    keys repeat), `take_rows` (the last token of a chunk, for the logits);
  - both: `rmsnorm`, `linear` (with residual), `swiglu` (row count given),
    `attention_chunk` (`count` tokens at `start`; the key-value caches stay in
    HBM, aliased in and out and written one row per DMA, and are read 128
    rows at a time with a running softmax, up to the last token only);
  - `pick`: per-row argmax, or a Gumbel-max sample of `softmax(logits / T)`
    with noise from a hash of `(key, row, index)` that `uniform_host`
    reproduces.
  `reference/` has no golden files for them: `examples/kernel_check.rs` checks
  each against a host computation.
- `Model::load(runtime, dir, max_len)` (`max_len` a multiple of 128),
  `Model::read` (a prompt, in chunks), `Model::step` (one token), `logits`,
  `choose`, `generate` with `GenerateOptions` and `Sampling` (temperature,
  top-k, top-p, seed: greedy and plain temperature run on the device, top-k
  and top-p on the host, from the logits).
- Checks:
  - `scripts/verify-examples.sh` also verifies the Mosaic of every kernel;
  - `scripts/colab-run-example.sh tpu qwen35 kernel_check "run"` runs them;
  - `scripts/colab-qwen35.sh tpu` downloads the checkpoint to
    `/content/Qwen3.5-2B` and uploads `tools/qwen35`; then
    `generate /content/Qwen3.5-2B --prompts /content/qwen35-tools/qwen35/prompts.txt
    --max-len 1024` (add `--stepwise` to read prompts token by token), and
    `colab exec -s tpu -f tools/qwen35/run_reference.py` for transformers on
    the same prompts (after the Rust runs: the TPU takes one process).
- Speculative decoding (`GenerateOptions::speculative`, `generate
  --speculative`, greedy only): the multi-token prediction head (`mtp.*`, one
  full-attention layer with its own cache, fed the final-normed hidden state
  and the next token's embedding) guesses the token after next; one chunked
  pass reads `pending + [guess]` and keeps the guess when the model agrees,
  else puts the DeltaNet states back (the kernels write new arrays, so the
  old ones are still there). 80% of the guesses are accepted on
  `tools/qwen35/prompts.txt`-like text, about 26 ms per token instead of
  41. The tokens are those of plain greedy decoding, up to the rounding of
  the 128-row kernels that check the guesses: one run in six flipped a near
  tie (" the" / " a") after 159 tokens.
- Vision (`Model::encode_image`, `read_segments` / `generate_segments` with
  `Segment::{Text, Image}`, `generate --image FILE`): `image.rs` prepares the
  image like `Qwen2VLImageProcessorFast` (`smart_resize` to multiples of 32,
  antialiased bicubic with `a = -0.5`, `[-1, 1]`, 16-pixel patches of 2
  frames in 2x2-block order); the tower runs on the TPU in `f32`
  (`linear_with` with `precise`, bias and GELU / tanh-GELU, `layernorm`,
  `vision_rope` (axial: 16 frequency pairs per head follow the row, 16 the
  column), `vision_attention` (two 64-lane heads per tile, padding patches
  masked), `merge_rows` (2x2 blocks side by side, by a 0/1 product)), its
  kernels compiled once per padded patch count; `insert_rows` puts the
  features in place of the `<|image_pad|>` tokens, which get M-RoPE
  positions (time, row, column, interleaved `[11, 11, 10]`), and decoding
  continues at the largest position plus one. Greedy tokens match
  transformers (float32) over 48 tokens for a 448x320 image (not resized) and
  a 960x686 one (resized), logits within 0.1 (`tools/qwen35/get_images.py`,
  `reference_image.py`, `image_prompts.txt`). Speculative decoding reads text
  prompts only.
- Video (`Video { frames, indices, fps }`, `sample_frames` (2 per second,
  4 to 768, `np.linspace(...).round()`), `frame_times`, `Model::encode_video`,
  `Segment::Video(embedding, pair)`, `generate --video DIR --fps F`): pairs of
  frames become the patches' two frames, each pair attends only to itself in
  the tower (`vision_attention` takes `[count, segment]`), and the prompt is
  written like the processor of transformers: `<|vision_start|>`, then for
  each pair `<T seconds><|vision_start|>`, its `<|video_pad|>` tokens (M-RoPE
  positions of an image) and `<|vision_end|>`, then `<|vision_end|>`
  (`tools/qwen35/get_video.py`, `reference_video.py`, `video_prompts.txt`).
  On 16 frames at 8 fps (4 sampled, 2 pairs, a 302-token prompt) the 48
  greedy tokens match transformers (float32), first logits within 0.05. The
  reference needs no TPU: a Colab CPU session runs it (`colab new -s cpu`).

## Authoring API (tpu-kernel)

- `Kernel::builder(name).grid(..).input(..).output(..).scratch(..).build(body)`.
- Grid axes default to `Arbitrary` (in order), like Pallas; mark independent
  axes `Parallel` explicitly.
- Operands: `OperandSpec::vmem` (whole array in VMEM), `::blocked(array,
  block, IndexMap)` (Mosaic pipelines one block per grid point), `::hbm`
  (left in HBM, moved with DMAs). Index maps get an `IndexBuilder` with the
  same scalar ops as the body (`iadd`, `imul`, `imod` = Python `%`...).
- Body:
  - tiles: `load`, `store`, `add`..`min` (float and integer), `full`,
    `neg_inf`, `splat`, `iota`, `broadcast` (scalar), `broadcast_to` (size-1 dims),
    `zeros_like`, `dot` (f32 accumulation, bf16 inputs allowed) and
    `dot_with` (`DotOptions`: transposed operands, `ContractPrecision`: `Bf16`, `Bf16x3`, `Fp32`);
  - parts of refs: `x.at([Ix::ds(start, len), Ix::at(i), Ix::All])` gives
    a `VmemSlice` that `load` / `store` / `zeros_like` accept (`Ix::at`
    drops the dimension); dynamic offsets on the last two dimensions go
    through `multiple_of` (`pl.multiple_of`);
  - math: `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `abs`, `neg`;
  - masks: `compare_tiles` -> `Mask`, `select_tiles` (also
    `select_or_literal`, `select_literal_or`, `select_scalars`),
    `mask_and`/`mask_or`;
  - `cast` between `f32`, `bf16`, `f16` and the 8-, 16- and 32-bit integers,
    with Pallas's rules (`extf`/`truncf`, `extsi`/`extui`/`trunci`,
    `fptosi`/`uitofp`...); `reduce_sum`/`max`/`min` along an axis, kept with
    size 1 (f32 and s32, rank >= 2);
  - scalars: `program_id`, `constant`, `iadd`.., `compare`, `select`,
    `multiple_of`;
  - DMAs: `copy_in` / `copy_out` between a `VmemBuffer` and an `HbmRef` or
    a part of one (`hbm.at([...])`), then `wait`; a part can have a
    run-time size (`Ix::ds_dynamic(start, len)`, `len` a `Scalar`, Kiln's
    `Slice(offset, Scalar)`): the VMEM buffer is cut to the same size, and
    `dim`, `has_static_shape` and `is_dynamic_dim` read the sizes back; `stream_in` streams an
    HBM array through two VMEM slots (`ScratchSpec::DmaSemaphores(2)`),
    overlapping the copy of chunk `i + 1` with the work on chunk `i`;
  - control flow: `when`, `fori_loop` carrying any `Carry` (a `Tile`, a
    `Scalar`, or tuples of them).
- Safety rules enforced by types or at build time: `VmemBuffer` and
  `DmaSemaphore` move into a `Dma` and come back only from `wait`; a
  `VmemSlice` borrows its buffer, which then cannot go into a DMA; a DMA not
  waited for, or started inside `when` / `fori_loop` and waited outside, is a
  `KernelError`; `stream_in` owns the slots and semaphores while it streams;
  static slice bounds and loop carry types are checked.
- Host data: `tpu_types::HostArray` (bytes + spec, `f32`/`bf16`/`s32`
  constructors) is what `CompiledKernel::run` takes and returns.
- Whole-array operands of a grid kernel get `pipeline_mode = synchronous`
  (one buffer), like in Pallas.
- More body operations:
  - tile shapes: `transpose`, `permute`, `reshape`, `squeeze`, `to_shape`
    (reshape or broadcast), `slice` (static window), `lanes` (slice or
    repeat the last dimension), `concatenate`, `roll` (`pltpu.roll`),
    `take_along_axis` and `gather` (`tpu.dynamic_gather`, one dimension on
    libtpu 0.0.50);
  - integers: `bit_and` / `bit_or` / `bit_xor`, `shift_left` /
    `shift_right`, `rem`, `floor_mod`, `mask_not`, `mask_to_tile`, `bitcast`;
    `u32` tiles work with `add`..`min`, comparisons and shifts;
  - math: `exp2`, `log2`, `reciprocal(approx)`;
  - control flow: `when_else`, `cond` (branches return a `Carry`, typed by
    `like`), `fori_loop_step`, `run_scoped` (scratch that lives in a scope);
  - memory: `store_masked`, SMEM (`OperandSpec::smem`,
    `ScratchSpec::Smem`, `smem_load` / `smem_store` / `_f32`), scalar
    prefetch (`KernelDef::scalar_prefetch`, read by the body through
    `args.prefetch(i)` and by index maps through `IndexBuilder::prefetch`),
    `extract_scalar` / `extract_int`, `to_float`, `broadcast_float`;
  - semaphores: `ScratchSpec::Semaphore(s)` (`signal`, `wait_signal`,
    `read_semaphore`, `semaphore_at`), `stream_out` (double-buffered writes
    to HBM);
  - devices: `KernelDef::collective_id`, `barrier_semaphore`,
    `signal_remote`, `copy_remote` / `wait_remote`. Kiln's `DeviceId` is a
    logical device id (`impl Into<ScalarArg>`).
- Data types: `DType` has `f32`, `bf16`, `f16`, `s8`/`u8`, `s16`/`u16`,
  `s32`/`u32`, `s64`/`u64` and `pred`. `s64`/`u64` exist for host arrays and
  PJRT only (Pallas has no 64-bit tiles either, `cast` rejects them). On a
  v5e with libtpu 0.0.50, `f16` vectors cannot be loaded, 8-bit vectors
  cannot be added or multiplied (cast to `s32` first), and `max`/`min` fail
  on packed 16-bit integers; loads, stores, casts, `add`, `mul`, bit ops,
  comparisons and `select` on 16-bit integers work, and so does the `s8`
  matmul (`dot` of two `s8` tiles gives `s32`).
- Dynamic shapes:
  - Operands in HBM (and whole VMEM operands) can declare `tpu_types::DYNAMIC`
    dimensions. The Mosaic body is the same for every size
    (`memref<?x128xf32, hbm>`); `Runtime::compile_for(kernel, inputs,
    outputs)` / `lower_for` give the StableHLO call concrete shapes, and the
    compiled kernel runs on exactly those shapes (`compile` rejects
    dynamic kernels).
  - `k.dim(&x.at([]), axis)` (`vmem_dim` for VMEM refs) reads a size as an
    `i32` (`memref.dim`), `has_static_shape` / `is_dynamic_dim` tell which
    are dynamic; `fori_loop_dynamic(lower, upper, step, ..)` takes `Scalar`
    bounds. A dynamic VMEM ref cannot be loaded whole, only through windows
    of static size.
  - `Ix::ds_dynamic(start, len)` cuts a DMA view to a run-time size; the VMEM
    buffer is cut to the same size.
  - libtpu 0.0.50 limits: `memref.dim` only compiles on `hbm` refs (so
    dynamic HBM operands use that space; static ones keep Pallas's `any`);
    a run-time-sized view of a dynamic array at a non-zero offset halts with
    "Dynamic shape mismatch" (use static tiles in a loop, as
    `examples/dynamic_scale` and `dynamic_swap` do); an HBM-to-HBM DMA
    between views of run-time size at different offsets halts the same way;
    static HBM-to-HBM copies work (`examples/hbm_copy`). Offsets and sizes of
    the last two dimensions go through `multiple_of`.
  - No Pallas golden exists for these (Pallas never emits them); the
    examples are verified by `tools/mosaic/check.py` and run on a v5e.
- Scalars: `Scalar` (`i32`) with `iadd`.., bit ops `iand`/`ior`/`ixor`/
  `ishl`/`ishr`; `FloatScalar` (`f32`) with `float_constant`, `fadd`..`fmax`,
  `fexp`/`flog`/`fsqrt`/`frsqrt`/`fabs`/`fneg`, `fcompare`, `fselect`,
  `to_int`; `UScalar` (`u32`) with `unsigned_constant`, `uadd`..`umin`,
  `ushr`, `ucompare`, `uselect`. All three load from and store to SMEM
  (`smem_load`, `_f32`, `_u32`), including 0-d SMEM scratch. Scalar
  `umax`/`umin` compile on a v5e (`examples/scalar_types`).
- DMAs: `copy_in_with` / `copy_out_with` / `copy_hbm_with` take `DmaOptions {
  priority }` (0 or 1); `copy_hbm` copies between two HBM views;
  `ScratchSpec::DmaSemaphoreGrid(dims)` / `SemaphoreGrid(dims)` give
  multi-dimensional semaphore arrays (`dma_semaphore_grid_at`,
  `semaphore_grid_at`). `copy_vmem` / `wait_vmem` (VMEM to VMEM) and
  `copy_to_smem` / `copy_from_smem` / `wait_smem` (`examples/local_dma`). Not
  done: Kiln's `Canonicalize` pass, which folds
  `memref_slice`/`memref_squeeze` chains into SMEM loads: our `smem_load` /
  `smem_store` already index the array directly, so there is nothing to fold.
- In-place outputs: `KernelDef::alias(input, output)` (Pallas'
  `input_output_aliases`) makes an output share an input's buffer, so it
  starts with the input's contents and the body writes only what changes.
  `CompiledKernel::call` takes `Arg::Keep` (XLA copies the input first) or
  `Arg::Donate` (no copy, the array is consumed); `run` / `run_device` never
  donate. `examples/cache_update` writes one row of an HBM cache at a
  position that is not a multiple of 8.
- Multi-device: `Runtime::compile_replicated(kernel, n)` compiles the same
  program for the first `n` cores (`num_replicas = n`), `run_replicated` /
  `run_devices` take one argument list per core, `upload_to(core, ..)` places
  arrays; a kernel learns its peers through an SMEM input (`examples/ring_copy`).
  Only run on a single-chip v5e (Colab offers nothing larger), where the ring
  has one core: the `n > 1` path is written against the PJRT API but never
  executed on hardware.
- Known limits: unsigned `max`/`min`
  go through the sign bit. libtpu 0.0.50 cannot legalize `maxui`/`minui`, and
  0.0.51 compiles them but computes a signed max/min (`reference/README.md`).

## Code style

Google has no public Rust style guide yet; Chromium and Android use the
community style enforced by rustfmt, with these Google conventions on top:

- Formatting: `rustfmt.toml` = AOSP settings (`use_small_heuristics = "Max"`,
  Unix newlines). Always run `cargo fmt`.
- `unsafe`: every block has a `// SAFETY:` comment explaining why its
  preconditions hold (`clippy::undocumented_unsafe_blocks`). Inside an
  `unsafe fn`, operations still need their own `unsafe` blocks
  (`unsafe_op_in_unsafe_fn = deny`).
- No `unwrap` / `expect` in library code: return errors (`thiserror` enums,
  one per crate). Allowed in tests.
- Documentation: every public item has a `///` doc whose first line is a
  summary sentence (`missing_docs`). Each crate's `//!` says what it does and
  what it must not depend on.
- Imports: `std`, then external crates, then `crate::`, separated by blank
  lines, one `use` per path.
- Naming follows the Rust API guidelines. MLIR names stay verbatim in
  strings and docs (`tpu.vector_store`), Rust names are idiomatic
  (`VectorStoreOp`).
- Comments explain why, not what. Keep them current.
- MSRV is 1.91 (pliron's macros need it).
