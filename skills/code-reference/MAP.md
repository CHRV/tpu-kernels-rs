# Routing map

A kernel question → the *one* file or directory that answers it. **This repo first**, then tokamax,
then jax.

**Path convention.** Repo paths are relative to the repo root. `<tokamax>` is
`code-reference/tokamax` and `<jax>` is `code-reference/jax`; the tokamax package sits inside its
repo, so a source path reads `<tokamax>/tokamax/_src/ops/<op>/…`. Everything `gpu_*`, `mgpu_*`,
`pallas_triton*`, `pallas_mosaic_gpu*`, `cutedsl`, `sm80`/`sm90`/`sm100` is a different compiler and
is not yours.

**Provenance.** Repo rows: read from this tree. Tokamax rows: enumerated from disk at
`openxla/tokamax@622c0bb` (2026-11-09); the one-line meanings come from each `base.py` module
docstring, not from reading the kernels. jax rows: inherited from the original suite's map (read
2026-09-10), **not re-verified**. Treat an annotation as a hypothesis worth one grep, and fix the row
when it turns out wrong (§ Gaps).

## Fast lookup

| Question | here (Kiln) | tokamax | jax |
| --- | --- | --- | --- |
| A first kernel, any shape | `crates/tpu-runtime/examples/matmul.rs`, `crates/tpu-kiln/examples/kiln.rs` | none | `jax/experimental/pallas/ops/tpu/example_kernel.py`, `docs/pallas/quickstart.md` |
| Grid, block specs, index maps | `crates/tpu-kernel/src/{kernel,spec,index_map}.rs`; `matmul`, `dma` examples; goldens `reference/mosaic/*` | none | `docs/pallas/grid_blockspec.md` |
| DMA, semaphores, scratch | `crates/tpu-kernel/src/{builder,scratch,slicing}.rs`; `dma_options`, `local_dma`, `hbm_copy` examples | none | `tests/pallas/tpu_pallas_test.py` (grep only) |
| Manual double buffering, streaming | `stream_in`/`chunk_stream` (`examples/weight_stream`), `emit_pipeline` (`crates/tpu-kernel/src/pipeline.rs`, `pipelined_*` examples) | none | `tests/pallas/tpu_pallas_pipeline_test.py`, `docs/pallas/pipelining.md` |
| Loops and branches in a kernel | `fori_loop`, `while_loop`, `cond_inferred` (`crates/tpu-kernel/src/builder.rs`); `#[tpu_kiln::flow]` (`crates/tpu-kiln/examples/kiln_tour.rs`, `crates/tpu-kiln/tests/flow.rs`) | none | `lax.fori_loop`/`pl.when` in any `ops/tpu` kernel |
| Scalar prefetch, data-dependent blocks | `scalar_prefetch`, `gather_smem` examples; `moe.rs` `ragged_dot` (the plan in scalar prefetch picks each step's tile) | `ragged_dot/`, `ragged_gather/` | `ops/tpu/megablox/`, `tests/pallas/tpu_gmm_test.py` |
| Dynamic shapes | `dynamic_scale`, `dynamic_swap`, `dynamic_dma` examples (`Ix::ds_dynamic`) | none | `tests/pallas/pallas_shape_poly_test.py` |
| In-place update, aliasing | `cache_update` example, `KernelDef::alias` | none | `input_output_aliases` in any `ops/tpu` kernel |
| Several chips, remote DMA, collectives | `crates/tpu-kernel/src/{remote,devices,all_reduce}.rs`; `ring_copy`, `mesh_copy`, `rdma_all_reduce`, `collectives` examples | none | `tests/pallas/tpu_pallas_distributed_test.py`, `ops/tpu/all_gather.py` |
| Compiling a chain of kernels as one program | `crates/tpu-hlo` `Graph`; `crates/qwen35/src/passes.rs`; `examples/program` | none | `jax.jit` around several `pallas_call`s |
| **Attention: chunked prefill, decode** | `crates/tpu-transformer-kernels/src/attention.rs` (`attention_chunk`, `attention_batch`) | `ops/attention/` (`pallas_mosaic_tpu{,_common,_vjp}.py`, `base.py`, `test_base.py`), `ops/splash_attention/` (`reference.py`, `splash_attention_kernel.py`, masks) | `ops/tpu/splash_attention/`, `flash_attention.py`; tests `tpu_splash_attention_*_test.py` |
| **Paged / ragged paged attention** | none (the cache is dense per slot) | `ops/batched_rpa/` (`reference.py`, `kernel/`) | `ops/tpu/ragged_paged_attention/`, `paged_attention/`; `tpu_ragged_paged_attention_test.py` |
| **Gated DeltaNet (linear attention)** | `crates/tpu-transformer-kernels/src/delta.rs` (`delta_step`, `delta_batch`, `delta_chunk`); host checks in `crates/qwen35/examples/kernel_check.rs` | `ops/causal_conv1d_gated_delta_rule/` (`reference.py`: `ragged_gated_delta_rule_ref`, `ragged_conv1d_*`; `compute_gdn.py`, `compute_conv1d.py`) and the Kimi variant `ops/kda/` (`reference.py`, `docs/ops/kda/chunk_kda_fwd_design_doc.md`) | none |
| **MoE router top-k** | `moe.rs` `router`; `crates/qwen35/examples/moe_check.rs` | `ops/router_topk/` (`reference.py` `rowmax_topk`, `test_base.py`, `arg_specs.py`) | none |
| **General top-k** (sampling, DSA) | `sample.rs` `pick` (argmax, Gumbel); top-k and top-p are on the host today | `ops/topk/` (`reference.py` `topk`, `pallas_mosaic_tpu_kernel.py`) | none |
| **Grouped GEMM / MoE experts** | `moe.rs` (`ragged_dot`, `ragged_swiglu`, `ragged_plan`, `capacity_plan`); `moe_check` | `ops/ragged_dot/` (the per-op convention; `pallas_mosaic_tpu{,_kernel,_v2}.py`), `ops/gmm_v2/` (`gmm_v2.py`, `tgmm_v2.py`) | `ops/tpu/megablox/`, `tests/pallas/tpu_gmm_test.py` |
| **Token gather / scatter / dispatch / combine** | `moe.rs` `dispatch`, `combine` | `ops/ragged_gather/`, `ops/ragged_gather_reduce/` (each has a TPU Pallas kernel and tests) | none |
| **Linear / quantized matmul** | `linear.rs` (`linear_with`, `linear_int4`, `swiglu_int4`, `pack_int4*`) | `ops/linear_softmax_cross_entropy_loss/` (final projection fused with a loss); `_src/quantization.py`, `precision.py` | `ops/tpu/matmul.py` |
| RMSNorm / LayerNorm | `norm.rs` `rmsnorm`; `vision.rs` `layernorm` | `ops/normalization/` (`base.py`, `test_base.py`: **no TPU kernel**, use as a contract) | none |
| SwiGLU / gated MLP | `linear.rs` `swiglu` | `ops/gated_linear_unit/` (**no TPU kernel**; `base.py` is the contract) | none |
| Whole decoding step in one kernel (megakernel) | `crates/tpu-transformer-kernels/src/mega.rs` (`decode_step`, `chunk_stream`) | `ops/experimental/fused_moe*/`, `mla/` (unstable) | none |
| Reading a failing kernel | `crates/tpu-kernel/tests/errors.rs`, `tools/mosaic/check.py`, `references/hardware-facts.md` | none | `tests/pallas/pallas_error_handling_test.py` |
| "Does this op lower on a v5e?" | `AGENTS.md` "Data types", `reference/README.md` phase 6, `reference/kiln-tests.md` | none | `tests/pallas/tpu_ops_test.py` |
| Cost model, roofline | the `roofline-analysis` skill | none | `tests/pallas/pallas_cost_estimate_test.py` |
| **How to lay out a kernel and its test** | § Per-op convention below; `crates/qwen35/examples/kernel_check.rs` | the same, on `ops/ragged_dot/` or `ops/router_topk/` | none |
| Autotuning block sizes | none | `_src/autotuning/`, `tokamax/autotuning.py`, `docs/autotuning.md` | none |
| Benchmarking | `crates/tpu-runtime/examples/program.rs`; `reference/*.md` | `_src/benchmarking.py`, an op's `bench.py`, `docs/benchmarking.md` | none |
| A kernel's backward pass | not ported (inference only) | `ops/attention/pallas_mosaic_tpu_vjp.py`, `ops/triangle_multiplication/…_vjp.py`, `ops/kda/…_bwd_kernel.py` | none |
| Numerical tolerance helpers | `crates/qwen35/examples/kernel_check.rs` | `_src/numerics.py`, `_src/test_utils.py` | none |
| Inspecting what a kernel lowers to | `-- --emit`, `tools/mosaic/check.py`, `check_hlo.py` | `_src/hlo_utils.py` | none |

## tokamax ops with a TPU kernel (`@622c0bb`)

Every directory below has `base.py` (the op and its config). Roles: **R** `reference.py` (pure JAX
oracle), **T** `test_base.py` (shared correctness suite), **A** `arg_specs.py` (shapes shared by test
and benchmark), **K** `pallas_mosaic_tpu*.py` (TPU kernel). A GPU-only file is not listed.

| op directory | what it is (from `base.py`) | files | used by this repo |
| --- | --- | --- | --- |
| `router_topk/` | sort-free MoE router top-k: k passes of row max → lowest matching column → mask | R T A K | `moe.rs` `router`: compare edge cases (NaN rows, ties, partial last block) |
| `topk/` | top-k over `(b, n)` scores with per-row lengths, indices `-1`-padded | R T A K | sampling top-k/top-p on the host today |
| `ragged_dot/` | ragged (grouped) matmul; two TPU implementations side by side (`_v2`) | T A K | `moe.rs` `ragged_dot` |
| `gmm_v2/` | grouped matmul and its transpose, second generation | K | `moe.rs` |
| `ragged_gather/`, `ragged_gather_reduce/` | gather rows by ragged index; gather and reduce | T A K (+R for reduce) | `moe.rs` `dispatch`/`combine` |
| `causal_conv1d_gated_delta_rule/` | Gated DeltaNet and its causal conv1d, ragged, recurrent state | R T A K | `delta.rs`: the oracle for `delta_step`/`delta_chunk` |
| `kda/` | Kimi Delta Attention (experimental), chunked fwd/bwd, context-parallel utils | R K | a chunked-delta-rule template |
| `attention/` | attention (fwd, VJP), `xla_chunked.py` is a plain-XLA chunked variant | T A K | `attention.rs` |
| `splash_attention/` | splash attention, masks (`splash_attention_mask*.py`), ring attention | R K | `attention.rs` |
| `batched_rpa/` | batched ragged paged attention (bRPA) | R A K | none (dense caches) |
| `linear_softmax_cross_entropy_loss/` | final projection fused with the loss, `chunked_xla.py` | R A K | `linear.rs` + `sample.rs` pick |
| `triangle_multiplication/` | AlphaFold triangle update | K (+VJP) | none |
| `lightning_indexer/`, `sparse_mla/`, `masked_dense_mla/` | DeepSeek sparse attention: indexer, sparse MLA, masked dense MLA | R T A K | none (not Qwen) |
| `csa_gather/`, `deepseek_rope/`, `dsv4_compressor/`, `grouped_lowrank_proj/`, `mhc/`, `proj_and_save_state/` | DeepSeek-V4 pieces (CSA cache gather, RoPE, compressor, `wo_a` projection, hyper-connections) | R T A K | none |
| `normalization/`, `gated_linear_unit/` | RMSNorm/LayerNorm; SwiGLU family | T A, **no TPU kernel** | `norm.rs`, `linear.rs`: the contract |
| `experimental/` | `dedup_moe`, `flex_attention`, `fused_fp8_matmul`, `fused_moe*`, `gdn2`, `mhc_lite`, `mla*`, `moba`, `nsa`, `raven`, `routing_moe`, `rwkv7` | unstable | read for ideas, never cite as settled |

Most of these were written for v6e/v7x: expect fp8, 256-wide MXU padding and larger VMEM budgets in
their block sizes and `arg_specs`. Take the mechanism.

## Per-op convention (copy it)

Worked on `<tokamax>/tokamax/_src/ops/router_topk/` (small) and `ragged_dot/` (every role):

| file | role | copy it when |
| --- | --- | --- |
| `base.py` | the abstract op and its config, shared by every backend | more than one implementation |
| **`reference.py`** | the op in plain JAX, as the mathematical contract and the XLA implementation | **always**: it is the oracle |
| **`test_base.py`** | the correctness suite each backend's test **subclasses**, written before any backend exists | **always**: a variant cannot then be "tested" by a suite that covers only what that variant happens to do |
| `arg_specs.py` | the canonical shape/dtype set the benchmark and the autotuner both consume (named, tagged, e.g. `e512_k10_t64`) | the benchmark and the test must agree on shapes |
| `pallas_mosaic_tpu.py` | the TPU wrapper: grid, block sizes, config plumbing | always |
| `pallas_mosaic_tpu_kernel.py` | the kernel body, and nothing else | always: wrapper and body in separate files let a second body reuse the wrapper |
| `pallas_mosaic_tpu_test.py` | subclasses `test_base`, adds TPU-only cases | always |
| `pallas_mosaic_tpu_v2.py` | a challenger beside the incumbent, not replacing it | you have a second implementation |

**`router_topk/test_base.py` is a ready-made list of fault classes and edge cells** for any
selection kernel: a partial last block must not leak into real rows; an all-NaN row still selects k
distinct experts; ties go to the lowest id; scores at the sentinel; half-precision scores; routing
geometries (rows × experts × k). Mirror it for the fault control of `write-tpu-kernels` Step 1.3.

In Rust: `kernel_check` plays the role of `test_base` (each kernel against a host computation); a
JAX-CPU run of the `reference.py` can feed it expected outputs.

## jax: what each TPU-relevant file is for (inherited, not re-verified)

Grep these; never read them whole, several are thousands of lines.

| file | what is in it |
| --- | --- |
| `tests/pallas/tpu_pallas_test.py` | the main body of Mosaic-TPU semantics; first place to grep for any `pltpu.*` primitive |
| `tpu_pallas_pipeline_test.py`, `tpu_pallas_async_test.py` | `emit_pipeline`, manual multiple-buffering; async DMA start/wait |
| `tpu_pallas_memory_space_test.py`, `tpu_pallas_state_test.py` | VMEM/SMEM/HBM placement; accumulators across grid steps |
| `tpu_pallas_distributed_test.py`, `tpu_all_gather_test.py` | cross-device kernels, remote DMA |
| `tpu_gmm_test.py` | grouped matmul (megablox): group sizes, ragged boundaries, the reference to diff against |
| `tpu_ragged_paged_attention_test.py`, `tpu_paged_attention_kernel_test.py` | ragged paged attention; paged attention |
| `tpu_splash_attention_kernel_test.py`, `…_mask_test.py` | splash attention and its masks |
| `tpu_ops_test.py`, `ops_test.py` | which `jnp`/`lax` ops lower inside a kernel, with which dtypes |
| `indexing_test.py` | ref indexing and slicing rules |
| `tpu_pallas_interpret_test.py` | interpret mode (no equivalent here) |
| `jax/experimental/pallas/ops/tpu/` | shipped kernels: `matmul.py`, `flash_attention.py`, `splash_attention/`, `megablox/`, `paged_attention/`, `ragged_paged_attention/`, `all_gather.py`, `random/` |

Skip SparseCore (`tpu_sparsecore_*`, `tpu_sc.py`): this repo has no SparseCore support.

## Docs worth reading whole

- `<tokamax>/docs/library_design.md`, `code_style.md`: the op framework and its conventions.
- `<tokamax>/docs/basic_usage.md`, `supported_ops.md`, `autotuning.md`, `benchmarking.md`.
- `<tokamax>/docs/splash_attention.md`, `docs/ops/kda/*design_doc.md`: the chunked-delta-rule design.
- `<jax>/docs/pallas/{quickstart,grid_blockspec,pipelining}.md`.

## Do not read

- Anything `gpu_*`, `mgpu_*`, `triton*`, `pallas_mosaic_gpu*`, `cutedsl`, `*_sm80/90/100*`.
- `<tokamax>/tokamax/_src/pallas/block.py` (Triton/GPU despite the name).
- `<tokamax>/tokamax/_src/ops/experimental/` for anything you intend to cite as settled.
- Any checkout outside `code-reference/`, and the model-specific DeepSeek ops unless the block is one.

## Gaps

Strike a line when closed, and add the row above.

- The jax rows are not re-verified against a fresh clone.
- The tokamax annotations are `base.py`-docstring-derived; the first route you follow should confirm
  or correct its row.
- No tokamax route for a **dense KV-cache** decode kernel (this repo's `attention_batch`); the nearest
  is `batched_rpa/`, which is paged.
- No route for **int4 weight-only matmul** in tokamax; `_src/quantization.py` and `fused_fp8_matmul/`
  (experimental) are fp8. The repo's `linear_int4` has no upstream analogue found yet.
- Re-enumerate the TPU ops when the clone moves:

  ```bash
  cd code-reference/tokamax/tokamax/_src/ops && for d in */; do \
    printf '%-36s %s\n' "${d%/}" "$(ls "$d" | grep -E 'pallas_mosaic_tpu|reference|test_base|arg_specs' | tr '\n' ' ')"; done
  ```
