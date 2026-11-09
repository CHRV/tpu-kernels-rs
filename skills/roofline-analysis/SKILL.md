---
name: roofline-analysis
description: Models the analytic roofline of a block of compute on a TPU v5e (this repo's target): FLOPs, HBM bytes, padding of thin matmuls to the MXU, the per-execution cost, collective volume, and whether each op is memory, compute or launch bound; and the two floors the write-tpu-kernels skill gates on (today's decomposition F1, full fusion F2). Use when asked "what is the hardware floor for this op", "is this memory or compute bound", "how much headroom is there", "how fast could this kernel possibly be", "what does fusing these kernels buy", or before designing or stopping a kernel campaign. Runs a fixed script, not mental arithmetic.
scripts:
- scripts/op_roofline.py
- scripts/example-projection-decode.json
---

# Roofline analysis

Work out how fast something *could* run on a TPU v5e from shapes and hardware limits alone.

```
time = max(HBM time, compute time) + collectives + executions
```

Compute and memory overlap inside an op; collectives and PJRT executions are charged on top.

Adapted from `google-pytorch/tpu-agent-suite` (Apache-2.0), where the skill models whole GLM-5.2
serving jobs on v7x with a 400 KB script and 600 KB of per-model specs. This version keeps the method
(the script holds the arithmetic, the config holds data; the padding trap; F1 and F2) and is scoped to
what a kernel author in this repo needs: one op or one block, on a v5e, plus the whole-model
weight-stream floor. It does **not** model whole-model serving on other chips.

**Every number it prints is `[modelled]`.** Chip numbers are `[spec]`; the VPU rate and the padding
rule are `[assumed]` until one measured kernel confirms them (see § What is not established).

## Which one are you being asked for?

| the ask | go to |
| --- | --- |
| a kernel, a fused region, one op | Path A |
| the floor of a decoding step of a whole model | Path B (weights stream) |
| what a kernel boundary or a PJRT execution costs | § Boundaries and executions |

If ambiguous, prefer A: it is cheap.

---

## Path A: a block of code, or one op

### 1. Get the shapes

Read the code. Per call you need: input and output tensor shapes, weight shapes, dtypes, and how many
times it runs per pass. If the dtypes are not in the code, say so instead of assuming `bf16`. In this
repo they come from the `OperandSpec`s (`crates/tpu-transformer-kernels/src`) and from
`qwen35::weight_specs` / `config.json`. Take the **per-core** shapes after sharding.

### 2. List the sub-operations a component really has

Do not skip this. The ones that get forgotten:

- **Everything on the VPU**: norms, residual adds, RoPE, softmax, SwiGLU, top-k, masks, casts. A small
  FLOP count is not automatically free; most turn out memory-bound, but price them to find out.
- **Data movement that is not a collective**: the MoE dispatch and combine, the cache row writes,
  copies onto 16 rows (`bf16` tile height).
- **Activation traffic**: a GEMM reads its input and writes its output. At decode (16 rows) the
  weights dominate; at a 128-token chunk the activations are no longer small.
- **Epilogues and dtype conversions** between kernels (`f32` out, `bf16` in).

### 3. Write the config and run the script

```bash
python3 skills/roofline-analysis/scripts/op_roofline.py my-block.json [--executions N]
python3 skills/roofline-analysis/scripts/op_roofline.py --selftest
```

`scripts/example-projection-decode.json` shows the format (header of the script has the full
description). Each tensor is `external` (weights, inputs, outputs, caches) or `intermediate`
(produced and consumed inside the block; list it in both ops). The script prints, per op, compute
time, memory time and what binds, then:

- **F1** = Σ over ops of `max(memory, compute)`, every intermediate written and read back;
- **F2** = `max(external bytes / BW, Σ compute)`, intermediates never leave the chip;
- **fusion prize** = F1 − F2, to be set against the benchmark's own spread and against the
  per-execution cost.

Do the arithmetic with the script, never in your head. When you must hand-check one op:

```
FLOPs   = 2 × pad(m, 8) × pad(k, 128) × pad(n, 128) × count × passes
compute = FLOPs / peak(dtype)            # bf16 197 TFLOP/s, int8 394 TOP/s [spec]
memory  = bytes / 819 GB/s               # [spec]; AGENTS.md uses 820
```

#### MXU padding: the trap, at 128 on a v5e

The v5e MXU is 128×128 (v6e and v7x: 256), so the padding multipliers of the original suite's tables
(8× for a 32-head reduction) do not carry: on a v5e that reduction pads 32 → 128, **4×**. The rule is
easy; **finding the contraction is not**. The trap is an op that is a matmul but is not *described*
as one: a weighted sum, a score aggregation, a head reduction, a gather-and-combine, a lane-sum done
by a ones-vector product. Formulas written as `2·B·S²·H` state the **useful** work; the MXU charges
the **padded** work. The script reports when padding exceeds 2×; quote both numbers: "X GFLOP, of which
Y is padding" says a kernel fix exists (fold the reduction into a wider matmul, move it to the VPU);
"X GFLOP" says buy a bigger chip.

`f32` operands run as several `bf16` passes: `Precision.DEFAULT` rounds to `bf16` (1 pass), `HIGH`
= `Bf16x3` (3), `HIGHEST` = `Fp32` (6). `passes` multiplies the MXU time; this is the price of the
`f32` DeltaNet products.

#### Collectives

Price them from the measured table, not from a formula of your own (the on-package and the
off-package links differ, and the XLA all-reduce is not a textbook ring):

| collective (8 chips of a v5e-8, libtpu 0.0.50) | `f32[16, 5120]` | `f32[128, 5120]` | origin |
| --- | --- | --- | --- |
| XLA all-reduce | 12 µs | 22 µs | `[measured: reference/README.md]` |
| same, with a `bf16` residual (separate XLA ops) | 25 | 84 | same |
| `tpu_kernel::AllReduce` two shots, with residual | 28 | 132 | same |
| ring of neighbours, with residual | 34 | 74 | same |
| one shot, with residual | 85 | 603 | same |

Other sizes are `[assumed]` until measured (`examples/all_reduce`).

### 4. Boundaries and executions

- **A kernel boundary inside a `Graph` program** is an HBM write and read of the intermediate:
  `2 × bytes / BW`. The script prices it as F1 − F2.
- **A PJRT execution** is about 110 µs `[measured: reference/README.md]` on its own: `--executions N`.
  101 small kernels were 0.32 ms as one program and 11.5 ms as 101 executions. For a kernel of tens
  of µs, the execution is the floor; check it before tuning the kernel.
- **Compile and first-call costs** are not part of a roofline; report them separately.

---

## Path B: the floor of a decoding step

A decoding step of a dense model streams its weights once, so its floor is
`bytes of weights read per step / 819 GB/s`, plus the per-chip all-reduces and the attention and
recurrence terms that do not hide under the stream. In this repo:

| config | floor | measured | origin |
| --- | --- | --- | --- |
| Qwen3.5-2B `bf16`, 3.8 GB read per step | 4.6 ms | 6.4 ms per token | `[measured: AGENTS.md]` |
| the same, int4 AutoRound | bytes read per step / 819 GB/s | 4.5 ms | `[measured: AGENTS.md]` |
| Qwen3.8-27B int4, 8 chips | bytes read per chip per step / 819 GB/s | 10.9–12.3 ms | `[measured: AGENTS.md]` |

Do not use the size of the loaded checkpoint as the bytes read: it includes the vision tower, and the
embedding table of which a step gathers only a few rows (the output projection is read whole). Count
the bytes from the passes (`qwen35::programs`), tensor by tensor, and put them through
the script.

The gap to the floor is the question a kernel campaign answers: for the 2B, the DeltaNet recurrence
and attention go slot by slot (about 0.7 ms per slot and step in the batched pass) and the weight
stream does not hide them.

For anything else (whole-model serving rooflines, other chips, sharding sweeps) use the original
suite's skill at `google-pytorch/tpu-agent-suite`; its configs are v7x.

---

## What is not established

- **The padding rule** pads `k` and `n` to 128 and `m` to the 8-row sublane. It is the conventional
  model of a weight-stationary 128×128 array and **has not been measured on a v5e here**. Measure one
  thin matmul (`n = 1`, `k = 32`) in a chained clock (M2 of `write-tpu-kernels`) and record the result
  in `references/hardware-facts.md`.
- **The VPU rate** is the original suite's 1/16 of the MXU. A verdict that says "VPU-bound" is
  `[assumed]` until a kernel's VPU pass is timed.
- **VMEM bandwidth** and the cost of relayouts are not modelled: a kernel whose time exceeds F1 by
  more than 1.25× is where to look for them.
- **Other chips.** `CHIPS` in the script holds only the v5e. Add a chip with its datasheet numbers
  tagged `[spec]` and its MXU edge.
