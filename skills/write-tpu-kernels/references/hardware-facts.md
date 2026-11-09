# Hardware facts and limits: TPU v5e, libtpu 0.0.50

Read whole at step 1. Every line carries its origin. `[repo: …]` is a finding already measured in
this repo (the section of `reference/README.md`, `AGENTS.md`, or a `reference/*.md` report);
`[spec]` is a datasheet number, not measured here; `[assumed]` is a gap to fill.

This file replaces the v7x (Ironwood) facts of the original suite. **Do not carry a v7x or
SparseCore number onto a v5e**: MXU width, VMEM size, link bandwidth and the instruction set differ.

Targets: Colab `v5e1` (one chip, jax/jaxlib 0.11.2, libtpu 0.0.50, torch_tpu 0.2.0rc4) and Kaggle
v5e-8 (eight chips, libtpu 0.0.50 installed beside the notebook's own). Another libtpu is another
column: 0.0.51 computes signed `maxui`/`minui` where 0.0.50 refuses them.

## 1. Chip denominator

| quantity | v5e | origin |
| --- | --- | --- |
| TensorCores per chip | 1 | [spec] |
| MXU | 4 per core, 128×128, so contractions pad to **128** (v6e/v7x: 256) | [spec] |
| peak bf16 / int8 | 197 TFLOP/s / 394 TOP/s | [spec] |
| HBM | 16 GiB at about 820 GB/s | [spec]; weights 3.8 GB per step "take 4.6 ms at 820 GB/s" [repo: AGENTS.md Qwen3.5] |
| VMEM | 128 MiB, default scoped limit **16 MiB**; raise with `KernelDef::vmem_limit` (48 MiB worked for the 24-layer megakernel) | [repo: AGENTS.md "Scoped VMEM", `reference/README.md`] |
| VPU rate | about 1/16 of the MXU on elementwise work | [assumed]: carried from the original suite's v7x spec; measure before relying on it |
| ICI, 8 chips | 2×4 topology; XLA all-reduce of `f32[16, 5120]` about 12–26 µs per round | [repo: `reference/README.md` Several chips] |

## 2. Memory system

- HBM→VMEM DMA is the only way into a kernel with `OperandSpec::hbm`; a whole-array `vmem` operand
  is copied by the pipeline before the body runs. `[repo: AGENTS.md]`
- A kernel streams a weight matrix at HBM speed only if the next chunk is copied during the current
  one: `chunk_stream` copies the first chunk of the next matrix during the norms, the recurrence and
  attention. `[repo: AGENTS.md megakernel]`
- DMA priority 0 or 1; VMEM↔VMEM, VMEM↔SMEM and static HBM→HBM copies run; a DMA between
  run-time-sized HBM views at different offsets halts ("Dynamic shape mismatch"). `[repo: reference/README.md phase 6]`
- `memref.dim` compiles only on `hbm` refs; dynamic HBM operands use `hbm`, static ones keep `any`.
  `[repo: same]`
- A DMA must be waited for in the region that started it: starting inside `when`/`fori_loop` and
  waiting outside is a `KernelError`. `[repo: AGENTS.md safety rules]`

## 3. MXU dtypes and precision

- Default `dot` rounds `f32` operands to `bf16`: a `f32[128,128]` product is off by **2.7e-2**;
  `Bf16x3` (`Precision.HIGH`) 1.3e-4; `Fp32` 7e-7. Pallas does the same. `[repo: reference/README.md]`
- `s8 × s8 → s32` runs (`examples/int8_dot`). No fp8 `DType`. `[repo]`
- The TPU approximates transcendentals: exp 3.5e-6, log 6.9e-5, tanh 4.4e-5 off the exact value;
  `log2` within 9e-5, `exp2` 3e-6, approximate reciprocal 1.6e-5; scalar `exp`/`log`/`rsqrt` 2.3e-5.
  Pallas gives the same values. `[repo: reference/README.md]`
- A recurrence whose state feeds the next step needs `f32` products: one `bf16` MXU pass on the
  DeltaNet products doubled a chunk's error to 7e-2; at `f32` precision with `bf16` inputs/outputs the
  kernels are within the `bf16` rounding (3.9e-3). `[repo: reference/README.md Qwen3.5]`

## 4. Tiling and legality

- Sublane tile heights: `f32` 8, `bf16` 16, 8-bit 32; lanes 128. Activations are copied onto 16 rows
  for `bf16`. Dynamic offsets on the last two dimensions go through `multiple_of`. `[repo: AGENTS.md]`
- `f16` tiles cannot be loaded ("Invalid vector type for load"). `[repo: phase 6]`
- `arith.addi`/`muli` on `i8` vectors fail; widen to 32 bits. `arith.maxsi` on packed 16-bit
  integers cannot be legalized; loads, stores, casts, `add`, `mul`, bit ops, compares and `select`
  on 16-bit integers work. `[repo: phase 6]`
- `arith.maxui`/`minui`: not legalizable on 0.0.50, signed result on 0.0.51. `tpu-kernel` flips the
  sign bit and uses the signed op. `[repo: phase 6]`
- `tpu.dynamic_gather` with `dimensions = [0, 1]` passes the verifier but libtpu cannot legalize it;
  one dimension works. `[repo: phase 6]`
- Router-style outputs: top-k ids and weights written `[32, 8]` came out wrong; written 128 lanes wide
  they were right. The probe did not pin the cause (64 of 4096 wrong in its own `[32,128]` variant).
  Write narrow outputs 128 lanes wide and check. `[repo: reference/README.md Several chips, moe_check]`

## 5. Layout and relayout costs

[assumed]: no relayout cost has been measured in this repo yet. A profile that shows XLU time on a
kernel is the first measurement to write down here.

## 6. Capacities

- VMEM scoped limit 16 MiB by default; the working set must fit or the compile fails (no spill of
  declared scratch). `[repo]`
- A decoding-step megakernel with 320 weight operands and 48 aliased memory arrays (7 MB of Mosaic)
  compiled in 41 s with 48 MiB scoped VMEM. `[repo: reference/README.md Qwen3.5]`
- Programs of 600–700 Mosaic calls on 8 replicas compile in minutes (348 s for the 27B passes);
  `with_compilation_cache` reloads them in about 13 s. `[repo: AGENTS.md]`

## 7. Dispatch and call overheads

- A PJRT execution costs about **110 µs** on its own. 101 small kernels: 0.32 ms as one StableHLO
  program, 11.5 ms one execution each; a decoding step went from 37 ms to 6.4 ms. Count the
  execution before pricing the kernel. `[repo: reference/README.md Qwen3.5]`
- Inside a `Graph` program, the boundary between kernels costs little once the executions are gone
  (megakernel 8.4 ms vs 8.8 ms for 238 kernels). `[repo]`
- A remote-DMA all-reduce ring on `f32[16, 5120]` is latency-bound (14 hops, about 2.4 µs each). `[repo]`

## 8. Dynamic indexing and pipelining

- Dynamic shapes: one Mosaic body for every size, concrete shapes at the StableHLO call
  (`compile_for`); a view of run-time size at a non-zero offset of a dynamic array halts; use static
  tiles in a loop. `[repo]`
- `fori_loop_dynamic` takes `Scalar` bounds; `scf.while` is lowered by `while_loop` (golden
  `while_loop`), and its run on a TPU is pending approval at the time of writing. `[repo]`
- Whole-array SMEM operand in a grid kernel gets a window but no `pipeline_mode`. `[repo]`

## 9. Instruments that lie

1. **Hoisted loops.** XLA removes a call on loop-invariant operands (rule M2). A hoisted program
   still returns the right answer. Check the `tpu_custom_call` count in `--emit-hlo`.
2. **Per-execution cost in a per-kernel number.** One kernel per PJRT execution adds ~110 µs and a
   host sync to each reading (rule M2, cost class 6).
3. **Compile time in the first rep**, and the compilation cache hiding it in later runs.
4. **Trace overhead.** Detailed instruction tracing makes serving wall time meaningless (a one-step
   trace was 470 MB); the device duration of the outer call moved only from 5.960 to 5.967 ms.
   Never compare a profiled run's throughput with an unprofiled one. `[repo: profiling-2026-11-07.md]`
5. **XLA's all-reduce is position-dependent**: identical rows sum to different last bits depending
   on the row. A split model matches the single-chip one only up to near ties; use
   `CoreSum::Rdma`/`Ordered` for determinism. `[repo]`
6. **Donated arguments are consumed** (`Arg::Donate`); `run`/`run_device` never donate. A loop that
   reuses a donated array measures an error path or a copy. `[repo]`
7. **Near ties in greedy tokens.** A flipped token is not an error when the logits differ by less than
   a `bf16` step (0.125 near 16); compare logits, then tokens. `[repo: AGENTS.md Qwen3.5]`
8. **Colab takes one process at a time**: importing `jax` in the session's kernel before a Rust run
   makes the run fail. Restart the kernel. `[repo: scripts/colab-run-example.sh]`
9. **Flags change the executable.** Do not reuse a compile cache across `LIBTPU_INIT_ARGS`
   configurations; unknown flags can abort the process. `[repo: profiling-2026-11-07.md]`

## 10. SparseCore

Not supported by this repo. Skip every SparseCore entry of the original wiki.

## 11. Not established

- relayout and XLU costs on a v5e (section 5);
- VPU throughput and exact VMEM bandwidth;
- the `scf.while` run on a TPU;
- any v6e/v7x behaviour (tokamax kernels are tuned for them).
