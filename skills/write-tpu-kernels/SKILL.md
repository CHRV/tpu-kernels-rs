---
name: write-tpu-kernels
description: Designs, proves, builds, probes and optimizes a Mosaic TPU kernel written in Rust with this repo's Kiln API (`tpu-kernel`, `tpu-kiln`'s `#[tpu_kiln::flow]`), for a block of model compute across the model's phases (prompt chunk, first and last decode step), or returns an evidenced verdict that no new kernel is warranted. Design-heavy (70/30 design-to-code), delivered in two stages (A reaches the floor of today's decomposition, B moves toward the fused floor), priced by the roofline-analysis skill. Builds an accuracy test (float64 oracle, native-dtype reference, fault-injection control) and a microbenchmark first; learns every API from a cited working example (this repo, tokamax, jax) through the code-reference skill; gates every performance claim on a removal arm the way it gates correctness on a fault the oracle catches. Use when creating, tuning, porting from Pallas/tokamax or profiling a kernel for attention, MoE, GEMM, norms, recurrences or a fused region, or when asked to "write a kernel for", "port this Pallas kernel", "speed up this kernel", "fuse these ops". Not for host-only Rust, CPU/GPU ops, or the JAX/Pallas side of a kernel that stays in Python.
references:
- references/
---

# `write-tpu-kernels`

Turn a block of compute into a Mosaic kernel, written in Rust, that runs near its hardware floor at
its original precision in every phase it is called in, or deliver an evidenced verdict that no new
kernel is warranted.

Adapted from `google-pytorch/tpu-agent-suite` (Apache-2.0). The method (floors, gates, measurement
rules M1–M9, fault controls) is theirs; the target is this repo's stack, not Pallas and vLLM. What
changed is listed in `skills/README.md`.

**Runs on the main thread.** It reads upstream code and logs through subagents (rule 13), asks the
user before any TPU run, and stops for a human at the gates.

## What your caller must give you

- **The block**: a crate and function (`crates/tpu-transformer-kernels/src`, re-exported by `crates/qwen35/src/kernels.rs`),
  or a Pallas / tokamax kernel to port, with the file and the op it computes.
- **The model and the operating points**: model, prompt chunk, batch or slots, `max_len`, cache
  precision. Shapes you derive from `config.json` or the passes (`qwen35::programs`); a
  caller-supplied shape is a hypothesis to check.
- **The sharding**: cores (`Runtime::with_cores(n)`) and how each layer is split. The kernel sees one
  core's slice.
- **The precisions**: storage, movement and accumulation per operand (`bf16` in, `f32` accumulate…).
- **The target**: Colab `v5e1` (`scripts/colab-run-example.sh`) or Kaggle v5e-8
  (`scripts/kaggle-run-example.sh`), and whether the user allows a TPU run. TPU time consumes compute
  units: **ask before every run, and stop the Colab session when done** (`colab stop -s tpu`).

If one is missing, ask (`AskUserQuestion`) before Step 1. A guessed input produces a confident kernel
for a different problem.

---

## Core rules

**Design**

1. **70/30 design before code, per stage.** Steps 0–3 get most of the effort. A wrong dataflow costs
   ten times more to fix in code than on paper. Probes that answer a *fact* (does this lower, what
   does the Mosaic look like, does libtpu accept it) are design and are encouraged; timing a candidate
   is not, and waits for the freeze.
2. **Two stages.** A reaches the floor of today's decomposition, B moves toward full fusion. Both are
   designed up front; A ships first and must not rule out B.
3. **Ask two questions.** *What is this computation and where must it run* (op DAG, floors, cost
   classes) **and** *what does a competent kernel of this shape contain* (affordances).
4. **Elimination before tuning.** Before retiling, ask whether a native primitive, a fold into an
   existing matmul, or a different unit deletes the structure.
5. **Every phase, every time.** Floors, gates, predictions and results are per phase; a phase that
   regresses is a regression.

**Evidence**

6. **A correctness claim needs a fault the oracle catches.** A green oracle is evidence only after an
   injected fault turned it red on the cell class production runs.
7. **A performance claim needs a removal that moves the clock.** "X costs N" is a hypothesis until an
   arm without X measured about N less.
8. **Every number carries its origin**: `[measured: <run>]`, `[modelled]`, `[spec]`, `[fact: <id>]`,
   `[source: path:lines@sha]`, `[assumed]`. A roofline is always `[modelled]`.
9. **A null holds only on the axis and configuration it was measured on.** Record both.

**Sources and process**

10. **Learn the API from a working example, never from memory.** Every Kiln or Pallas call the design
    uses is copied in shape from a cited example found through the `code-reference` skill: first this
    repo (`crates/*/examples`, `crates/tpu-transformer-kernels/src`), then tokamax and jax.
11. **Upstream is an example, not an oracle.** tokamax and jax kernels target other generations,
    precisions and shapes (v6e/v7x, fp8). Take the mechanism, the API usage and the test structure;
    re-derive the buffer math for a v5e. A tokamax `reference.py` is different: it is a *mathematical
    contract* and can serve as the oracle (see 1.3).
12. **No hardcoded constants or dtypes.** Dtypes from the `OperandSpec`s, limits from
    `references/hardware-facts.md`, throughput from the `roofline-analysis` skill.
13. **The main thread never reads raw logs or large upstream files.** Search, log reading and trace
    reading happen in subagents that return citations or a compact handover.
14. **Repo rules apply** (`AGENTS.md`): no `unwrap`/`expect` in library code, every public item
    documented, `cargo fmt`, `cargo test --workspace && cargo clippy --workspace --all-targets` clean.
    A new op is done when a golden test reproduces the Pallas reference that uses it, an example
    passes `scripts/verify-examples.sh`, and the example passes on a TPU.

---

## Conventions

| | |
| --- | --- |
| **Time delta** | `(new − old) / old × 100`. **Negative is faster.** |
| **Speedup** | `old / new`. `> 1.0×` is faster. |
| **Phases** | the passes of the model: for Qwen3.5, `chunk` (128 tokens per pass), `decode_first` and `decode_last` (the batched step at the first and last cache length); see `crates/qwen35/src/passes.rs`. Other blocks name their own, but always at least two. |
| **Precision** | storage and accumulator dtypes stated separately (`bf16` in, `f32` accumulate, `bf16` out). |
| **Citations** | `path:line-line@sha`, as `code-reference` returns them. Repo paths are relative to the repo root. |
| **Frozen text** | probe READMEs and whiteboard versions are never edited after their md5 is recorded; corrections go in the next version. |

---

## Workspace and the wiki

The campaign workspace is `<campaign>` = `target/campaigns/<slug>/` (under `/target`, so it is
ignored by git and disposable). The wiki is `skills/write-tpu-kernels/references/`, durable and
versioned with the repo.

```
<campaign>/                     DISPOSABLE
├── WHITEBOARD.v1.md   design; frozen at the gate. Re-freezes add v2, v3 … beside it.
├── STRATEGY.md        run log: every win, rejection and null, as it happens
├── roofline/          op_roofline.py inputs and output for F1 and F2
├── instruments/       accuracy check + microbenchmark, frozen before Job #1
├── incumbent/         Mosaic and trace of the incumbent
├── probes/<nn>-<slug>/  probe example, frozen README.md, <run>.txt
├── variants/          candidates, one module each, created only after the freeze gate
└── final/             final_report.md (the diff is the git diff of the kernel crate)

skills/write-tpu-kernels/references/   DURABLE
├── PROTOCOL.md        read/write protocol: read before touching this tree
├── INDEX.md           one row per entry, and a by-stage list
├── hardware-facts.md  v5e limits, libtpu 0.0.50 findings, instruments that lie
├── pallas-to-kiln.md  translation table for porting
└── strategies/        one earned rule per file, each hardware-labelled
```

**Reading.** At each step open `references/INDEX.md`, take the rows its by-stage list gives, and read
only those bodies. Check each entry's `hardware:` and `libtpu:` labels against your target; a
mismatch means re-measure, not carry. Cite what you use as `[fact: <id>]`.

| step | wiki stage |
| --- | --- |
| 0–1: context, operating points, instruments | `hardware-facts.md` whole + stage 1 |
| 2: floors, dataflow, cost classes, affordances | stage 2 |
| 3: algebra, unit trading, freeze | stage 3 |
| 4: lowering | stage 4, `pallas-to-kiln.md` |
| 5: probing | stage 5 + `hardware-facts.md` "Instruments that lie", **before** dispatch |

**Constants have one source each.** Throughput (HBM bandwidth, MXU and VPU rates, link bandwidth,
per-call intercept) comes from the `roofline-analysis` skill; `hardware-facts.md` owns limits and
behaviour (VMEM, tiling legality, what lowers). If they disagree on a shared number, stop and report.

---

# The flow

```
STEP 0  SYSTEM CONTEXT (paper): op DAG by class · eliminate by unit · 2× bytes per unit boundary
        · denominator T_block/T_step · is the inherited decomposition still right?
STEP 1  OPERATING POINTS, INSTRUMENTS, BASELINE: phases → accuracy check + microbenchmark
        → freeze → incumbent Mosaic/trace → Job #1 per phase
STEP 2  TWO FLOORS, DESIGN OF BOTH STAGES: F1 today's decomposition · F2 full fusion · gate
        · examples before API · dataflow + working set · cost classes · affordances
STEP 3  ALGEBRA, UNIT TRADING, FREEZE GATE
  STAGE A: Step 4 lower + affordance audit · Step 5 probe → re-freeze on refutation → deliver
  STAGE B: re-freeze on A's measured numbers · one boundary per rung: Step 4 → Step 5 → deliver
```

---

## Step 0: System context

**On paper, before Step 1.** Steps 1–5 make a decomposition fast; Step 0 asks whether it is the right
one.

1. **Write the op DAG.** Every op with shapes and dtypes, classified as exactly one of: dense
   contraction · elementwise · reduction · transcendental · data-dependent addressing · layout
   change. The class, not the op's name, maps to silicon.
2. **Eliminate by capability.** Most ops have one legal unit. Check each unit's hard limits
   (`hardware-facts.md`: no 8-bit vector add, no `f16` load, `max`/`min` on packed 16-bit integers…)
   before costing anything.
3. **Price every kernel boundary as an HBM round trip**: `2 × intermediate_bytes`. Inside a `Graph`
   program the boundary is a real HBM write and read, but not a PJRT execution (about 110 µs each,
   `reference/README.md`): count both. A placement locally worse on one op that deletes a boundary
   usually wins. Note which boundaries *could* be removed and what would have to lower; this is the
   raw material for stage B. The megakernel (`kernels::decode_step`) is the existing proof that
   removing all of them is possible and what it costs (41 s compile).
4. **Record the denominator**: `T_block / T_step` per phase, as `measured`, `modelled` or `UNKNOWN`.
   Concurrent units cost `max()`, not `sum()`.
5. **Name the assumption behind the inherited decomposition** and check whether anything since
   (the wiki, a new Kiln feature, a libtpu bump) has falsified it.

---

## Step 1: Operating points, instruments, baseline

Everything later is judged by what this step builds. Build it before designing anything.

### 1.1 Operating points: the model's phases

Write the roofline inputs for the block per phase (`roofline-analysis`, Path A): per-core tokens,
batch, cache length, dtypes, after sharding. Record them in `WHITEBOARD.v1.md` with the flags that
shape them (`max_len`, slots, `Numerics`, int4 group size, `CoreSum`).

### 1.2 Start from an existing test, not a blank file

Before writing either instrument, dispatch `code-reference` for (a) the closest kernel **in this
repo** and its check (`crates/qwen35/examples/kernel_check.rs` is the model: each kernel against a
host computation), and (b) the nearest tokamax op and its `reference.py`, `test_base.py` and
`arg_specs.py`. Borrow their structure:

- **the tokamax per-op convention**: one correctness suite written against the mathematical contract
  before any backend exists, which the incumbent and every candidate both run; one shape/dtype spec
  consumed by both test and benchmark so they cannot disagree.
- **how upstream builds realistic inputs**: ragged lengths, page tables, masks, routing skew.

### 1.3 The accuracy check: `<campaign>/instruments/` (a Rust example plus an optional JAX oracle)

Three parts, run on every phase cell plus edge cells:

| part | role |
| --- | --- |
| **math oracle** | `f64`. In Rust, a plain host computation (as `kernel_check` does); or a tokamax `reference.py` run on JAX CPU in `.venv-jax` (`scripts/setup-jax.sh`), written as `.npy`/safetensors and loaded by the Rust check. Separates algorithmic drift from rounding when the math is reordered. |
| **native reference** | the op in its original dtypes with its real accumulator (the incumbent kernel, or the JAX op at `Precision.DEFAULT` on CPU): calibrates `atol` / `rtol`. |
| **fault control** | deliberately broken variants the check must reject (wrong mask, off-by-one row, stale accumulator, dropped tail, wrong lane order), with the catch rate **per cell class**. |

**Edge cells** because phases break differently: extents that are not a multiple of the tile; length
0, 1 and one either side of a 128-row chunk or 8-row sublane boundary; a one-token chunk; the
maximum slots; a row of NaN or ties for top-k and argmax.

A fault class blind on the cell class production runs means the gate has not been built, however
many cells pass.

### 1.4 The microbenchmark: `<campaign>/instruments/bench` (a Rust example)

Cells are the phases, exactly, so every measured number joins a modelled one.

- **Cache, when the kernel reads one**: at production `max_len`, precision and fill, with positions
  drawn like production. A cache filled with identical rows flatters the DMA pattern.
- **Prefill** runs as a chunk with its prior context in the cache, not as a fresh prompt.
- **Ragged decode** is one extra cell with lengths spread across `[decode_first, decode_last]`.
- **Value-dependent cost** (routing skew, top-k ties, masks) uses production's distribution.
- **Reporting**: per rep, per cell: time, compile seconds, median with rep 0 held out. Obey M1 and M2
  from the first version.

**Freeze `instruments/` before Job #1**: record each file's md5 in the whiteboard (commit only if the
user asked). From here the evaluation criteria are read-only.

### 1.5 The incumbent: from artifacts, not source

Without a TPU, `--emit` of the example prints the Mosaic and StableHLO the incumbent produces
(`cargo run -p <crate> --example <name> -- --emit`); check it with `scripts/verify-examples.sh` or
`tools/mosaic/check.py`. From it write down: grid, block shapes, VMEM operands and scratch, DMA
count, `dimension_semantics`, buffer counts, and the number of `tpu_custom_call`s in the program.
Identify the incumbent by the kernel's name string in the Mosaic, never by a directory name.

With a TPU (ask first): capture a trace with `tpu_pjrt::Profiler` (`crates/tpu-runtime/examples/profile.rs`,
`serve --profile-mega`), `LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true` set before the
process loads libtpu, then read it with `xprof get_kernel_stats DIR` and `xprof get_llo_analysis DIR`
(method and caveats: `reference/profiling-2026-11-07.md`). A subagent reads the trace and returns only:
kernel name, per-call device time, tile parameters, VMEM use, spills, the XLA ops around the call.

**Capture cheaply.** One input size; the default trace, not the instruction-level one, unless a named
question needs it (the detailed trace of one decode step was 470 MB). Write traces to the VM's local
disk and copy back only the kernel's own files. Never put a trace in the repo.

### 1.6 Job #1: the baseline, per phase

Run the incumbent verbatim at every cell. Print the **XLA op breakdown of the measured region** (the
StableHLO from `--emit-hlo`): that is the template every candidate's region is compared against (M4).
Record per-phase times as `[measured: <run>]`.

---

## Step 2: Two floors, and the design of both stages

### 2.1 Two floors via `roofline-analysis`

Ask for two numbers per phase:

| | **F1: today's decomposition** | **F2: full fusion** |
| --- | --- | --- |
| boundaries | today's kernel boundaries kept | none inside the block |
| HBM | every intermediate written and read back | the block's external inputs, weights, caches and outputs only |
| time | Σ over ops of `max(HBM, compute)` | `max(total HBM / BW, total compute)`, DMA hidden under compute |
| its gap | **baseline → F1 is tuning headroom** | **F1 → F2 is the fusion prize** |

Include the per-execution intercept (about 110 µs per PJRT execution, near zero inside a `Graph`) and
any collective on top. **F2 is a target only if fusion is legal**: if two ops sit on different units
with no handoff that lowers without HBM, F2 is a `projection`; do not plan a stage B toward it. Both
floors are `[modelled]`.

### 2.2 The gate, per phase

| per-phase condition | action |
| --- | --- |
| baseline ≤ 1.25 × F1, fusion prize under noise or F2 a projection | **stop at floor** (`stopped at floor` / `baseline optimal`) through `critical-review` with an exit argument |
| baseline ≤ 1.25 × F1, fusion prize above noise | skip stage A for this phase; stage B |
| baseline > 1.25 × F1 | stage A; plan stage B if the prize is above noise |
| bytes already at the theoretical minimum | **gate inapplicable**; the levers left are rows, descriptors and events |

"Above noise" is absolute: `(F1 − F2) × calls per step` against the benchmark's own spread and the
denominator.

### 2.3 Examples before API: `code-reference`

Plausible-looking kernels that do not lower, or lower into something else, come from writing from
memory. Dispatch `code-reference` for:

1. **Design exemplars**: shipped kernels nearest this block in shape class, **in this repo first**
   (`crates/tpu-transformer-kernels/src`: `attention.rs`, `delta.rs`,
   `linear.rs`, `moe.rs`, `mega.rs`), then `jax/experimental/pallas/ops/tpu` and tokamax. Read for
   *mechanism*: how they pipeline, tile, handle ragged tails, lay out scratch. Ask of each: which
   generation, dtype and shape was it built for, and which choices were forced by a limit a v5e does
   not share?
2. **One working example per API.** For every `tpu-kernel` call the design uses (`OperandSpec`,
   `emit_pipeline`, `copy_in`/`wait`, `fori_loop_dynamic`, `cond_inferred`, `dot_with`, scalar prefetch,
   `alias`…), the example in `crates/*/examples` that exercises it. When porting, the Pallas form
   from `references/pallas-to-kiln.md`.
3. **Lowering questions**: "does this op lower inside a kernel", "what does this error mean". Answer
   from `hardware-facts.md`, `reference/README.md` and `tools/mosaic/check.py` before spending a run.

Record an **API ledger** in the whiteboard: one row per API, with its citation and the exact form
(argument names, shapes, memory space). An API with no row goes back to `code-reference` before Step 4.

### 2.4 Dataflow, working set, primitives

- **Pipeline diagram**: DMA in, compute, DMA out across steps T−1, T, T+1 with the buffer each uses.
  **Name the pipelining axis.**
- **Working set**: `buffers × Σ(tile elements × sizeof(dtype)) + scratch ≤ VMEM limit`, per phase,
  arithmetic shown. The default scoped limit is 16 MiB of the v5e's 128 MiB; more needs
  `KernelDef::vmem_limit(bytes)`. A scratch that does not fit fails to compile rather than spilling.
- **Accumulators**: dtype and residency stated.
- **Primitive audit**: before designing a data structure, list what the unit offers (`hardware-facts.md`,
  the exemplars): `roll`, `take_along_axis`, `tpu.dynamic_gather` (one dimension), cross-lane
  reductions, masked stores, scalar prefetch, `Ix::ds_dynamic`, remote DMA.
- **Structural deletion test**: which intermediates, tables or scratch can be removed outright?

### 2.5 Cost classes: each with a critical-path verdict

Fill every row. Status is `examined: <work> → <critical-path contribution> [by: ablation | overlap
measurement | argued]` or `UNEXAMINED: <why>`. A work count is not a verdict: work concurrent with a
longer transfer contributes `max(0, T_work − T_cover)`, often zero. An `argued` verdict is
`[modelled]` until backed by an ablation (M8).

| # | cost class | instrument that reveals the work |
| --- | --- | --- |
| 1 | structural elimination | the primitive audit and deletion test |
| 2 | bulk memory traffic | F1/F2 bytes against measured time |
| 3 | per-element ALU in the innermost body | the body's op list written out × trip count |
| 4 | cross-lane serializing ops | a per-chunk cost model, not the trip count |
| 5 | bank / port conflicts | latency that moves with input *distribution* at constant op count |
| 6 | launch / fixed overhead | the intercept of an M-sweep (M2); also the PJRT execution cost |
| 7 | boundary and layout handoff | shapes and pads at the wrapper; `2 ×` bytes per boundary |
| 8 | inter-unit concurrency | can the block overlap other work at all: `max()`, not `sum()` |

The unexamined rows are a deliverable: rows 1, 3, 4 and 5 have no natural profiler view.

### 2.6 Implementation affordances: declared now, audited in Step 4

Score every row `planned`, `NA: <reason>` or `absent: <reason>`. You may add rows, not remove them.

| affordance | how Step 4 checks it |
| --- | --- |
| every critical-path HBM→VMEM transfer is double- or multi-buffered | `OperandSpec::blocked` (one block per grid point), `stream_in`, `emit_pipeline`, or the slot count of a manual loop; the `--emit` Mosaic shows the buffers |
| every VMEM→HBM write is async, waited on as late as possible | no `wait` directly after its own `copy_out` |
| tail and ragged tiles run a narrower body | `has_static_shape`, masks, `Ix::ds_dynamic`; a distinct path for the last step |
| zero-trip and common-case fast paths | a `when`/`cond_inferred` ahead of loop setup |
| no host-computable work inside the program | the region's XLA breakdown (`--emit-hlo`) has only the custom calls plus declared ops |
| per-call setup (plans, index tables, constants) hoisted | built once at load (`Graph` compiled at `Model::load`), not per step |
| the epilogue is chunked or overlapped with the next load | it does not serialize after the last DMA |
| the accumulator stays resident across the contraction loop | no HBM round trip of partial sums; scratch accumulator |
| grid axes permit the core split | `Parallel` marked on independent axes (the default is `Arbitrary`) |
| data-dependent indices arrive by scalar prefetch | `args.prefetch(i)`, not loaded inside the body |
| outputs that update an input are aliased | `KernelDef::alias`, `Arg::Donate` in the program |

### 2.7 Design both stages

- **Stage A**: designed in full: the per-kernel changes that reach F1, with the boundaries kept.
- **Stage B**: a **ladder of boundary removals**, ranked by bytes saved, each rung with its own
  modelled floor. Ask `code-reference` how upstream fuses across the same boundary (a matmul with its
  epilogue, a gather into its consumer) before sketching a rung.
- **Does A rule out B?** Check every stage-A choice that fixes an interface: output layout and dtype,
  tiling axes, grid order.

---

## Step 3: Algebra, unit trading, and the freeze gate

### 3.1 Algebraic rewrites

Standing techniques, not measured rules; prove each against the `f64` oracle before relying on it:
concatenating narrow contractions into one wide one so MXU lanes do not idle; factoring shared terms;
online accumulation (flash-style, Welford) instead of materialized intermediates; for recurrences,
**check the stability of the rewrite** (the DeltaNet `(I − A)⁻¹` as a product of powers overflowed
`f32` to 1e37 on repeated keys; recursive halving did not, `reference/README.md`).

### 3.2 Unit trading: a search, not a list

Moving work between units (above all VPU work onto an idle MXU) is one of the largest and least
obvious levers; no profile suggests it. Split each op into its **linear and non-linear parts**: any
linear map is a matmul by a constant matrix. Try the **folds** first: a scale into a weight, a
transpose into `dot_with` options (`DotOptions` transposes).

**Decision rule, four costs, per phase:**

1. **Padding.** A thin matmul (a reduction to width 1) is padded to the MXU: **128 on a v5e** (256 on
   v6e/v7x, so tokamax's and the original suite's padded-FLOP numbers do not carry). Price the padded
   FLOPs with `roofline-analysis`.
2. **Critical path and slack.** It pays only if the VPU pass is on the critical path (M8) *and* the
   MXU has idle capacity in that phase. Decode usually has MXU slack; a 128-token chunk often binds it.
3. **Precision.** A `bf16` MXU pass loses bits: default `dot` rounds `f32` operands to `bf16`
   (2.7e-2 error on a `f32[128,128]` product); `ContractPrecision::Bf16x3` gives 1.3e-4, `Fp32`
   7e-7. The oracle decides. The DeltaNet recurrence needs `f32` products.
4. **The constant matrix.** It needs VMEM and a source: built once and kept, or generated per tile
   (VPU work of its own).

Every VPU pass the verdicts put on the critical path, and every op whose unit is still a choice after
Step 0, gets a row in the whiteboard's **unit-trading table**:

| op | linear part | candidate formulation | padded cost per phase | slack per phase | precision plan | matrix source | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |

Every row ends in a candidate, "linear part too small to pay" with the number, or "no formulation
found" with what was searched. Run the search in a **research subagent** with the op list, shapes,
the linear split and this rule; it returns candidates with citations, not code. A surviving candidate
becomes a probe arm, with a removal arm showing the pass it replaces is on the critical path.

### 3.3 The freeze gate: stop before coding

No module appears under `variants/` until every item is checked in the current whiteboard version.
Then record its md5.

| # | item | what proves it |
| --- | --- | --- |
| | **Computation** | |
| 1 | operating points locked | phases, per-core shapes, exact dtypes |
| 2 | floors per phase | F1 and F2, with F2's legality marked |
| 3 | primitives audited, deletion evaluated | the inventory, and why each surviving buffer survives |
| 4 | algebra proved | every rewrite checked against the `f64` oracle |
| 5 | unit-trading table complete | every row ends in a verdict |
| | **Implementation** | |
| 6 | incumbent recorded | name, tiles, VMEM, buffer counts, from the Mosaic (and trace if run) |
| 7 | API ledger complete | every API has a cited example in the form it will be used |
| 8 | affordances declared | every row scored |
| 9 | working set proven, per phase | exact bytes ≤ VMEM limit, arithmetic shown |
| 10 | pipeline axis named | which axis, and what overlaps on it |
| 11 | stage A does not rule out stage B | the interface check from 2.7 |
| | **Evidence plan** | |
| 12 | cost classes filled | every row a verdict with its instrument, or `UNEXAMINED: <why>` |
| 13 | fault control designed | the faults, and which cell classes discriminate each, per phase |
| 14 | predictions written | signed, falsifiable, per lever, per phase (M5) |
| 15 | sweep drivers computed | the work driver at every cell of every planned sweep (M6) |
| 16 | denominator recorded | `measured` / `modelled` / `UNKNOWN`, plus the overlap bound |

---

## Step 4: Lowering, then the affordance audit

1. **Translate** the frozen design into the kernel crate, copying each API's form from its ledger row.
   Keep the wrapper (grid, block sizes, `Kernel::builder`, operands) and the body in separate
   functions so a second variant can reuse the wrapper, as upstream does. Earlier variants stay
   buildable beside the new one: an edit in place leaves no baseline. For straight-line kernels with
   loops and branches, `tpu-kiln` (`crates/tpu-kiln`: typed tiles, `#[tpu_kiln::flow]` for `for` / `while` / `if` / `match`) is shorter; for
   grids, scalar prefetch, aliasing and collectives, use `tpu-kernel`'s builder.
2. **Build and lower without a TPU**: `cargo run -p <crate> --example <name> -- --emit`, then
   `scripts/verify-examples.sh` (JAX CPU's `tpu` dialect verifier, `tools/mosaic/check.py`). A
   malformed kernel is caught here at no TPU cost. `cargo test -p tpu-kernel` rejects DMAs not waited
   for, loop carries of the wrong type, static slice bounds, reads of unwritten outputs.
3. **A compile or lowering error goes to `code-reference` first.** Ask for the example that exercises
   the failing API and diff your usage against it, then check `hardware-facts.md`, before trying
   variations. A rejected construct is a fact about your usage until an example shows it failing too.
4. **Pallas golden when the op is new**: add the Pallas kernel to `tools/mosaic/pallas_refs.py`,
   generate `reference/mosaic/NAME.body.generic.mlir` (never by hand), and make the exporter test match
   it byte for byte (`crates/mosaic-export/tests/golden*.rs`).
5. **Accuracy check**: the candidate passes at every phase cell **and** every injected fault fails.
6. **Affordance audit**: check the code and its Mosaic against every row of 2.6. An affordance
   declared `planned` and absent is a bug.

---

## Step 5: Probe, measure, deliver

### 5.1 Arms

One run, one frozen question in `probes/<nn>-<slug>/README.md`. A probe is a Rust example that runs
arm 0 (the incumbent, verbatim) and the other arms in the same process, interleaved, and prints one
result file. Run it with `scripts/colab-run-example.sh tpu <crate> "<example>" "<args>"` (one chip) or
`scripts/kaggle-run-example.sh <crate> "<example>"` (v5e-8). **Ask the user before each run.** The TPU
takes one process at a time; save the log as `probes/<nn>-<slug>/<run>.txt`. The Kaggle proxy URL is a
credential: environment or a file outside the repo, never in a script or a commit.

- **Arm 0** is always the incumbent, verbatim (M4).
- The other arms are levers from different cost classes, or removal arms backing an attribution (M8).
  A one-parameter sweep is allowed only when the question *is* a knee, and M6 holds.

### 5.2 The measurement rules

**Clock rules: is this number a number?**

**M1: build every program before the timing loop.** Compile every `(arm, cell)` first
(`Runtime::compile`, `compile_graph`), then time by indexing. Print per-unit compile seconds (a
decode megakernel takes 41 s, the 27B passes 348 s); hold rep 0 out of the median. A late rep costing
what rep 0 cost means that arm is recompiling. The compilation cache (`with_compilation_cache`) hides
compile time across runs: name it in the report.

**M2: the chained clock, and the hoist check that guards it.** Timing M back-to-back calls of a kernel
in one `Graph` program must feed each call's output into the next call (the loop carry); calls on
loop-invariant operands are common-subexpression-eliminated by XLA, M calls run once, and a hoisted
program still returns the right answer, so no correctness check catches it. Three defences, all
required:

1. assert the program's `tpu_custom_call` count (from `--emit-hlo`) equals the expected multiple of M;
2. take per-call cost from an M-sweep least-squares slope, never divide-by-M (the intercept is cost
   class 6: the 110 µs PJRT execution, the host sync);
3. treat a raw `T(M_hi) / T(1)` near 1, or any reading under the floor, as a hoist.

Donated and aliased arguments (`Arg::Donate`, `Graph::donate`) are consumed: re-upload or chain them.
Never stack heavy cell groups on one chip.

**M3: dispatch, never block.** Long runs go in the background (`COLAB_TIMEOUT` for runs over 15 min);
never `sleep` in the foreground. A correctness gate that has not returned has not passed.

**Claim rules: does the number mean what the report says?**

**M4: same artifact, same run, same surrounding work.** Arm 0 is the code production runs, not a
rebuild; incumbent and candidate run in the same process, interleaved. **Both measured regions
contain the same non-kernel work**: print both StableHLO op breakdowns and diff them.

**M5: freeze predictions before dispatch.** Signed, falsifiable, per lever and per phase, plus the
abort condition that would make the probe void rather than informative. Record the README's md5
before the run.

**M6: the sweep must move its driver.** Before the run compute the work driver (grid steps, tiles,
bytes moved, DMA count, taken from the code that builds the kernel) at every cell, print it, assert it
changes in the predicted direction. A flat driver voids the sweep before it costs a run.

**M7: correctness: show the oracle can fail.** Report the fault control's catch rate per cell class
with every correctness claim. A class blind on production's cells is named as blind, not a pass.

**M8: performance: show the cost can be removed.**
- *"X costs N µs"* needs a removal arm (the kernel without X, allowed to give wrong numbers and
  labelled timing-only) whose delta is about N, at that phase.
- *A gap split across parts* is a sum of direct per-part arms against an independently measured
  whole; what is left is **unattributed**. One-at-a-time ablation deltas neither sum to the whole nor
  bound it when the parts contend for the same slots.
- *Instruments that agree* are independent only if they reach the answer by different routes.
- Until backed, an attribution is `[modelled]`: it may suggest a probe, not justify a redesign.

**M9: measure at the scope the work lives, and compose with a ladder.** A lever that deletes work
*between* kernels reads as zero on either kernel's clock. Ship on whole-program time per phase
against the incumbent. Confirm a stack with a forward ladder plus one leave-one-out; over 3 pp of
disagreement means the levers interact. No phase may regress.

### 5.3 Re-freeze when the design's numbers are refuted

**Trigger**: a measurement lands outside the frozen range of a modelled number the lever ranking
depends on (a floor, a byte count, a regime split, an attribution).

**Action, before the next probe**: write `WHITEBOARD.v<n+1>.md` beside the untouched `v<n>`; open it
with a modelled → measured table; recompute floors and ranking; re-run the freeze gate on what changed;
dispatch `critical-review` on the new version's attributions with the raw artifacts. Predictions made
under `v<n>` are still scored against `v<n>`. **Stage B always opens with a re-freeze.**

### 5.4 Routing from the profiling result

| signal | route |
| --- | --- |
| relayouts / transposes dominate | Step 3: layout, scan order, or a unit trade into `DotOptions` |
| VPU saturated, on the critical path | Step 3.2: unit trading |
| DMA wait | Step 2.6: buffering depth, async writes, the pipelining axis |
| spills | tile knee, in Step 5 |
| ratio to floor **widens** as work is removed | the floor models the wrong resource: fixed cost binds (per-execution cost, launch, sync). Go back to Step 0 or cost class 6 |

Cap each question at 2–3 probes. Not converging means the whiteboard is wrong, not the parameters.

### 5.5 Deliver a stage

A stage, and each stage-B rung, is delivered when it has:

- a whole-program, per-phase result against the incumbent in one run, with replicates;
- a correctness run with the fault control;
- every attribution backed per M8;
- the repo's gates: golden test if the op is new, `scripts/verify-examples.sh`, `cargo test --workspace`,
  clippy and `cargo fmt` clean, doc comments on every public item;
- a `critical-review` verdict, dispatched with run logs, artifact paths and the exact command each run
  used (the reviewer recomputes, it does not read prose).

Then apply the stage-B gate: A delivered, and the fusion prize above noise against the updated F1.
**Do not commit unless the user asks.**

---

## Subagent handover

Subagents write `probes/<nn>-<slug>/{probe example, README.md, <run>.txt}` and return **only** this.
Every field in angle brackets is filled from the run; no number is copied from a template.

```yaml
subagent_handover:
  probe_id: "<slug>"
  question: "<the frozen question>"
  prediction_freeze: { readme_md5: "<md5>", frozen_at: "<iso8601, before the run>" }
  run: "<log path, command, target (colab v5e1 | kaggle v5e-8), libtpu version>"
  status: "SUCCESS | FAILED_ALIGNMENT | COMPILER_REJECT | TIMEOUT | VOID"
  clock_check:            # M1/M2
    custom_call_count: "<expected vs observed>"
    m_sweep_slope_used: <true|false>
    hoist_ratio: "<T(M_hi)/T(1)>"
  region_symmetry: "<non-kernel op diff between arm 0 and candidates: none | listed>"   # M4
  driver_check: "<driver per cell, direction asserted: pass | VOID>"                   # M6
  arms:
    - name: "<arm>"
      per_phase: { <phase>: "<us, delta>" }
      oracle: "<PASS | FAIL>"
  fault_control: "<caught n/N per cell class; blind classes named>"                    # M7
  attributions:                                                                        # M8
    - { claim: "<X costs N us at phase>", backing: "<removal arm id | UNBACKED>" }
  profiling_summary: "<what binds, per phase, from the trace read>"
  answer: "<one sentence answering the frozen question>"
  predictions_scored: "<each prediction: within range | refuted, with the number>"
  refreeze_triggered: "<no | which modelled number, modelled vs measured>"
  route_action: "Adopt | Re-freeze | Step 0 | Step 2 | Step 3 | Step 5"
  distilled_strategy: |
    lever: <cost class or affordance>; hardware: <chip>; libtpu: <version>; phase: <phases>
    result: <delta> [measured: <run>]; axis/config: <required for a null>
    mechanism: <why the silicon did this>; scope: <what it does not apply to>
```

The main thread updates the whiteboard (or opens the next version) and copies `distilled_strategy`
into `STRATEGY.md` **including when the arm lost**.

---

## Finishing: promote, report, review

### 1. Promote `STRATEGY.md` into the wiki

Follow `references/PROTOCOL.md`. The filter is one question: *would this change what someone
optimizing a different kernel does next month?* A win with no mechanism fails it; a measured null with
a mechanism and its axis passes. Also sweep the report's rejections, refuted predictions, correctness
findings, unit-trading verdicts and API-ledger surprises. Add entries under
`skills/write-tpu-kernels/references/strategies/` with one `INDEX.md` row each; findings about the
platform itself (libtpu, formats) also go in `reference/README.md` as the repo already does. Do not
commit unless asked.

### 2. Write `<campaign>/final/final_report.md` and return the summary

```yaml
write_tpu_kernels_summary:
  block: "<crate::function @ per-core shapes, dtypes (in/acc/out), sharding>"
  hardware_target: "<chip, libtpu version>"
  status: "completed | stopped at floor | baseline optimal | blocked"
  denominator: { t_block_over_t_step: "<per phase, tagged | UNKNOWN>", overlap_bound: "<us | not overlappable>" }
  floors:                               # [modelled], from roofline-analysis
    <phase>: { F1_us: "<>", F2_us: "<>", F2_legality: "legal | projection: <why>", binds: "<>" }
  stages:
    A: { status: "delivered | skipped: <why> | not reached", run: "<log>", critical_review: "<verdict>" }
    B: { status: "<rungs delivered> | not entered: <why>", run: "<log>", critical_review: "<verdict>" }
  result:                               # whole-program, per phase, against the verbatim incumbent, one run
    <phase>: { baseline_us: "<>", candidate_us: "<>", speedup: "<>" }
    replicates: "<n draws, agreeing to x%>"
  correctness: { oracles: "f64 + native", fault_control: "<catch rates; blind classes>", run: "<log>" }
  levers:
    - { class: "<cost class | affordance | unit trade>", change: "<>", mechanism: "<>", delta_per_phase: "<>", backing: "<arm id>" }
  rejected:
    - { lever: "<>", verdict: "<null on the <named> axis/config>", run: "<log>" }
  cost_class_coverage:
    examined: <count>
    unexamined: ["<class>: <why>"]      # [] only if every row was instrumented
  affordances_absent: ["<affordance>: <why>"]
  unit_trading: { tried: ["<op>: <verdict>"], no_formulation: ["<op>: <what was searched>"] }
  refreezes: ["<v2: what was refuted>"]
  repo_gates: { golden: "<test | n/a>", verify_examples: "<pass>", workspace_tests: "<pass>", tpu_run: "<pass | pending approval>" }
  carried:                              # results that are not kernel changes, each with a route
    - "<finding> -> <owner>"
  strategies_promoted:
    - { id: "<id>", hardware: "<chip>", generality: "<narrow | unit-wide | general>", path: "<path>" }
```

`cost_class_coverage.unexamined`, `affordances_absent` and `carried` are not optional. A candidate
headed for the model still owes an end-to-end check (for qwen35: `generate` against transformers on
`tools/qwen35/prompts.txt`, GSM8K when numerics changed); list it under `carried`.

### 3. Reviews before returning

| status | before returning |
| --- | --- |
| `completed` | **`critical-review`, always**, on `final_report.md` with the raw artifacts: logs, paths, the commands read back. The main thread does not review its own claims. |
| `stopped at floor` \| `baseline optimal` | an exit review through `critical-review` (use its "decision to stop" section), always if `cost_class_coverage.unexamined` or `affordances_absent` is non-empty. A floor computed from the wrong quantity stops the search authoritatively. |
| `blocked` | **always** the exit review, with the verbatim failure, a minimal reproduction, the repairs tried, and the examples the failing usage was diffed against. A compiler that rejected the kernel is a fact about the attempt, not about the kernel. |

If the verdict is `EXIT PREMATURE`, run its top continuation before returning. The design budget
exists because a second design costs less than the first.
