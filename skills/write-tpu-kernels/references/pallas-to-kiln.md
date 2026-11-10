# Pallas / tokamax → this repo's Kiln API

Read this when porting a Pallas kernel (tokamax, jax) or when an upstream example is the only
worked form of what you need. Names on the right are `tpu-kernel` (`crates/tpu-kernel`) unless
marked `kiln` (`crates/tpu-kiln`, typed tiles; `Signature` and `#[tpu_kiln::flow]`). Grep the crate for the signature; the API
moves less than Pallas's but it is not frozen.

`[source: AGENTS.md "Authoring API", crates/tpu-kernel/src/{kernel,spec,builder,tile_ops}.rs]`

## Structure

| Pallas | here |
| --- | --- |
| `pl.pallas_call(kernel, out_shape, grid=…, in_specs, out_specs, scratch_shapes)` | `Kernel::builder(name).grid(..).input(..).output(..).scratch(..).build(\|k, a\| …)` |
| `grid=(n, m)` | `.grid(Grid)`. Axes default to `Arbitrary` (in order), like Pallas; mark independent axes `Parallel` explicitly |
| `dimension_semantics=("parallel", "arbitrary")` | the same, set on the grid axes |
| `pl.BlockSpec(block, index_map)` | `OperandSpec::blocked(array, block, IndexMap)`; the index map gets an `IndexBuilder` with `iadd`, `imul`, `imod` (= Python `%`) |
| no `BlockSpec`, whole array in VMEM | `OperandSpec::vmem(spec)` (a grid kernel gets `pipeline_mode = synchronous`, like Pallas) |
| `memory_space=pltpu.ANY` / HBM | `OperandSpec::hbm(spec)` (dynamic dims use `hbm`, not `any`: libtpu 0.0.50) |
| `memory_space=pltpu.SMEM` | `OperandSpec::smem(spec)`, `ScratchSpec::Smem` |
| `pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=n)` | `KernelDef::scalar_prefetch(array)`; body `args.prefetch(i)`, index maps `IndexBuilder::prefetch` |
| scratch `pltpu.VMEM(shape, dtype)` | `ScratchSpec::Vmem(TensorSpec)` |
| `pltpu.SemaphoreType.DMA((n,))` / `REGULAR` | `ScratchSpec::DmaSemaphores(n)` / `DmaSemaphore`; `Semaphore(s)`, `Semaphores(n)`; grids `DmaSemaphoreGrid(dims)`, `SemaphoreGrid(dims)` |
| `input_output_aliases={i: o}` | `KernelDef::alias(i, o)`; in a program `Arg::Donate` / `Graph::donate` |
| `CompilerParams(vmem_limit_bytes=…)` | `KernelDef::vmem_limit(bytes)` |
| `CompilerParams(collective_id=…)` | `KernelDef::collective_id(id)` |
| a `jax.jit` around several `pallas_call`s | `tpu_hlo::Graph` (`argument`, `call`, `output`, `donate`), compiled by `Runtime::compile_graph` |
| `@jax.jit` + `shard_map` over devices | `Runtime::with_cores(n)`, `Graph::replicated(n)`, collectives in `tpu-hlo` |

## Body

| Pallas | here |
| --- | --- |
| `x_ref[...]` / `o_ref[...] = v` | `k.load(&r)` / `k.store(&r, v)` (`kiln`: `Vmem::load`, `Vmem::store`) |
| `x_ref.at[pl.ds(i, n), j, :]` | `x.at([Ix::ds(i, n), Ix::at(j), Ix::All])` → `VmemSlice` (`Ix::at` drops the dimension) |
| `pl.multiple_of(i, 8)` | `multiple_of` (needed for dynamic offsets on the last two dimensions) |
| `pl.program_id(a)` | `program_id(a)` |
| `pl.when(c)(f)` | `when`; with an else `when_else`; `lax.cond` → `cond` (typed by `like`) or `cond_inferred` |
| `lax.fori_loop(lo, hi, f, init)` | `fori_loop` (carry any `Carry`: tile, scalar, tuples), `fori_loop_step`, `fori_loop_dynamic(lower, upper, step, ..)` with `Scalar` bounds |
| `lax.while_loop` | `while_loop(init, condition, body)` (`scf.while`; the memory checker needs a known condition) |
| `jnp.dot(a, b, preferred_element_type=f32)` | `dot` (f32 accumulation, bf16 inputs allowed) |
| `precision=HIGHEST` / `HIGH`, `dimension_numbers` transposes | `dot_with(DotOptions)`: transposed operands, `ContractPrecision::{Bf16, Bf16x3, Fp32}` |
| `jnp.exp/log/sqrt/tanh/abs`, `lax.rsqrt` | `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `abs`, `neg`; `exp2`, `log2`, `reciprocal(approx)` |
| `jnp.where(m, a, b)` | `compare_tiles` → `Mask`, `select_tiles` (+ `select_or_literal`, `select_literal_or`, `select_scalars`), `mask_and`/`mask_or`/`mask_not` |
| `jnp.sum/max/min(axis, keepdims=True)` | `reduce_sum`/`reduce_max`/`reduce_min` (f32 and s32, rank ≥ 2, result kept with size 1) |
| `x.astype(t)` | `cast` (Pallas's rules: `extf`/`truncf`, `extsi`/`extui`/`trunci`, `fptosi`/`uitofp`) |
| `jnp.concatenate`, `.T`, `.reshape`, broadcasting | `concatenate`, `transpose`/`permute`, `reshape`/`squeeze`/`to_shape`, `broadcast_to` (size-1 dims), `broadcast` (scalar), `lanes` |
| `pltpu.roll` | `roll` |
| `jnp.take_along_axis`, gather | `take_along_axis`, `gather` (`tpu.dynamic_gather`, **one dimension** on libtpu 0.0.50) |
| `jnp.iota`, `jnp.full`, `jnp.zeros_like` | `iota`, `full`, `neg_inf`, `splat`, `zeros_like` |
| integer `&`, `|`, `^`, `<<`, `>>`, `%` | `bit_and`/`bit_or`/`bit_xor`, `shift_left`/`shift_right`, `rem`, `floor_mod` |
| scalar math on SMEM values | `Scalar` (`i32`), `FloatScalar` (`f32`), `UScalar` (`u32`); `smem_load`/`smem_store` |
| `x_ref[...] = v` under a mask | `store_masked` |

## DMAs and pipelining

| Pallas | here |
| --- | --- |
| `pltpu.make_async_copy(src, dst, sem)`, `.start()`, `.wait()` | `copy_in` (HBM→VMEM) / `copy_out` (VMEM→HBM) / `copy_hbm` / `copy_vmem` / `copy_to_smem` / `copy_from_smem`, then `wait`. `VmemBuffer` and `DmaSemaphore` **move into the `Dma` and come back only from `wait`**: a DMA not waited for is a `KernelError` |
| DMA priority | `copy_in_with(DmaOptions { priority })` |
| a copy of `hbm.at[pl.ds(i, n)]` | `hbm.at([Ix::ds(..)])`; run-time size `Ix::ds_dynamic(start, len)` |
| manual double buffering | `stream_in` (two VMEM slots, `ScratchSpec::DmaSemaphores(2)`), `stream_out`, `chunk_stream` / `stream_next` / `finish_stream` for several arrays |
| `pltpu.emit_pipeline(body, grid, in_specs, out_specs)` | `k.emit_pipeline(begin, end, inputs, outputs, body)` (`PipelineOperand`, `BlockRegion`) |
| `pltpu.async_remote_copy`, `semaphore_signal`, `device_id` | `copy_remote` / `wait_remote`, `signal_remote`, `k.device_id()`, `Mesh::new([("tp", 4)])`, `k.axis_index(&mesh, "tp")` |
| all-reduce as a kernel | `tpu_kernel::AllReduce` (one shot, two shots, ring) |

## What Pallas has that this repo does not

| Pallas | status here |
| --- | --- |
| `InterpretParams` (run on CPU) | none. Lower with `--emit`, verify with `tools/mosaic/check.py`, compare on a TPU; or run the Pallas original on JAX CPU as the oracle |
| `pl.debug_print`, `pl.CostEstimate` | not ported. Compare against the oracle; price with the `roofline-analysis` skill |
| `get_tpu_info()`, `get_sublane_tiling(dtype)` | constants live in `references/hardware-facts.md` and the roofline chip table |
| SparseCore (`pl.kernel(..., mesh=VectorSubcoreMesh)`) | not supported by this repo (no SparseCore dialect, no run on one) |
| vmap, shape polymorphism of a `pallas_call` | dynamic dims only (`tpu_types::DYNAMIC`, `compile_for`) |
| the fuser (`pallas.fuser`) | not ported; fuse by writing the epilogue in the kernel |
| fp8 tiles (tokamax's v7x kernels) | not in `DType`; `s8` matmul works (`s8 × s8 → s32`) |

## Porting checklist

1. Read the Pallas form's *mechanism* (grid, pipelining axis, scratch), not its constants: tokamax
   blocks are tuned for other chips.
2. Add the Pallas kernel to `tools/mosaic/pallas_refs.py` `KERNELS` and generate the golden
   (`.venv-jax/bin/python -I tools/mosaic/pallas_refs.py reference/mosaic NAME`); the exporter must
   match it byte for byte. Never edit a golden by hand.
3. Check each op of the golden against `AGENTS.md` "Data types" for v5e limits before assuming it
   runs (`f16` loads, 8-bit adds, packed 16-bit `max`/`min`, 2-D `dynamic_gather`).
4. Use the tokamax `reference.py` as the oracle on JAX CPU, not as the thing to match bit for bit.
