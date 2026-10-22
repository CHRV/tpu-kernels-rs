# References

Environment of the Colab TPU v5e runtime (2026-10-22): jax/jaxlib 0.11.2,
libtpu 0.0.50 (PJRT C API 0.116), torch_tpu 0.2.0rc4.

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

## Files

- `mosaic/<k>.body.generic.mlir`: serialized body in generic form, the
  format the Rust exporter must reproduce.
- `mosaic/<k>.body.pretty.mlir`: deserialized, readable form.
- `mosaic/{add,matmul,dma}.{stablehlo.mlir,body.bin}`: lowered on the TPU,
  StableHLO wrapper and raw bytecode body.
- `mosaic/{index_map_arith,fori_loop,bf16_matmul,softmax,layernorm,causal_mask,unary_math,casts,reductions,ref_slices,double_buffer,dot_options,flash_attention}.*`:
  lowered locally with `tools/mosaic/pallas_refs.py`.
- `mosaic/hand_mul.*`: hand-written kernel, executed successfully.
- `phase0/`: scripts run via `colab exec` during phase 0.
