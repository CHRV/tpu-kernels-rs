# TPU memory: first formal model

This experiment specifies obligations for a checked Rust kernel DSL. Lean
proves properties of an abstract memory protocol; TLA+ checks concurrent DMA
interleavings in a finite instance. **Neither proves the current Rust code,
Mosaic compiler, libtpu, firmware or TPU hardware memory-safe.** Production
code now includes an opt-in checker for a conservative subset described below.
These checks require no TPU.

## Memory hierarchy and scope

| Space | Role | Obligation represented here |
|---|---|---|
| Host RAM | Host allocations and device transfers | Explicit owner and authorized host-DMA route |
| HBM | Main device memory | Bounds, ownership, and leases on DMA source/destination |
| VMEM | Local vector scratch memory | Bounds and no conflicting accesses while DMA owns a region |
| SMEM | Local scalar scratch memory | Same abstract region/ownership rules |
| Registers | Computation after loads | Not modeled |
| ICI | Communication between devices, not another memory tier | Separate authorization obligation |

HBM data is transferred to lower memory levels for computation; VMEM and SMEM
are distinct spaces, not successive automatic CPU-style caches. See the
[Pallas TPU memory description](https://docs.jax.dev/en/latest/pallas/tpu/details.html).
Remote transfers have separate send/receive completion conditions; our first
model conservatively collapses them into one completion event. See
[Pallas distributed DMA semantics](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html#async-remote-copy-operation).

Lean's `Space.hbm chip`, `Space.vmem chip core` and `Space.smem chip core`
are **logical allocation domains**, not claims about physical chiplets,
memory controllers, or hardware access restrictions on every TPU generation.
Distinct domain labels denote disjoint memory by assumption. The allocator
must justify that assumption, including aliases between views.

## What Lean checks

[`TPUMemory.lean`](TPUMemory.lean) uses only `Std` and the pinned Lean 4.35.0:

- A slice satisfying `offset + count <= size` stays inside its parent.
- Its addresses remain below a machine-address limit if the entire parent
  allocation does. Arithmetic uses natural numbers; conversion to bytes,
  signed indices and fixed-width arithmetic remain implementation obligations.
- Ordered, non-overlapping slices cannot alias; different logical spaces
  cannot alias under the domain assumption above.
- Every reachable state of an exclusive destination follows
  `available -> inFlight -> completed -> available`; its outstanding ticket
  retains the current owner and allocation generation.
- The abstract access policy forbids reading/writing during a transfer and
  reading an allocation immediately after reassignment, until initialized.
- Concrete witnesses show why bounds do not imply alignment and why
  reassignment during a transfer breaks the ownership invariant.
- A two-route policy requires sound authorization for both host DMA and ICI.
  A countermodel permits cross-owner ICI access even with a sound host policy.
  This is a logical independence result, not a hardware vulnerability test.

The file prints the axiom dependencies of 14 results. All checked without
`sorry` or custom axioms; some use Lean's standard `propext`, `Quot.sound`
and `Classical.choice`. There is no automatic translation from Rust to Lean.

## What TLA+ checks

[`DmaLifecycle.tla`](DmaLifecycle.tla) has four disjoint whole-buffer regions
(HBM, two VMEM buffers, SMEM), two transfer slots and two owners. Shared DMA
reads are allowed; overlapping writes and read/write pairs are forbidden.
Leases persist until wait observes completion. Reassignment invalidates
initialization. Writes and completed transfers initialize the *whole* region.

Measured locally on 2026-11-07 with `bash formal/check.sh`, Lean 4.35.0,
TLC 2.19 (revision `5a47802`), Java 21.0.5, two workers, fingerprint 0, seed 1:

| Configuration | Result |
|---|---|
| `DmaLifecycle.cfg` | Six invariants hold; 185,472 distinct states, 4,562,689 generated states, empty queue, maximum depth 21; about 5 seconds |
| `NoLocks.cfg` | Expected `NoConflictingDma` violation after two transitions |
| `EarlyWait.cfg` | Expected `LeaseHoldsUntilCompletion` violation after two transitions |
| `BusyReassign.cfg` | Expected `OwnersStable` violation after two transitions |

The six invariants check types, conflicting DMA accesses, lease duration,
stable owners, initialized sources and initialized completed destinations.
TLC uses fingerprints; this finite exploration is not a universal Lean proof.

Counterexample traces, omitting unchanged fields:

1. **No locks:** start transfer 0 HBM -> VMEM0; start transfer 1 HBM -> VMEM0.
   Both now write the same destination.
2. **Early wait:** start transfer 0; return its slot to idle before completion.
   Hardware is still active although the software lease has been released.
3. **Busy reassignment:** start transfer 0 HBM -> VMEM0 for owner 0; reassign
   HBM to owner 1. The transfer still holds owner 0's ticket.

These intentionally broken configurations test the specification's ability
to detect errors. They are not reproductions of bugs on a TPU.

## Implemented Rust subset

`Kernel::builder("name").checked_memory()` now validates the final body IR
before returning a kernel, reporting `KernelError::Memory` if a rule cannot
be established. It does not change the emitted operations and adds no
execution-time work. The ordinary low-level API remains available.

The checker tracks allocation identities (including `KernelDef::alias`),
rectangular static regions in allocation coordinates, and pending transfers.
It supports local HBM/VMEM/SMEM DMAs, static slices and squeezes,
vector/scalar loads and stores, register computations, bounded loops,
conditions and the `stream_in` double-buffering helper. Sources acquire
shared read leases; destinations acquire exclusive write leases until the
matching semaphore/source/destination wait. This also checks SMEM accesses
through copied handles. A transfer cannot overlap its own source/destination.

Bounds use checked integer addition and positive static extents; allocation
products must fit a conservative `i32::MAX / 8` element bound. Regions are
tracked in element coordinates under the existing dense same-type layout
contract, not arbitrary byte-strided or reinterpreted views. Alignment
annotations are accepted only when their scalar operand is a known constant
and a positive divisor divides it exactly. Indices that cannot be reduced by
the checker, including unsupported scalar arithmetic, are rejected. Loop induction and
carried scalar values are evaluated exactly, as are supported signed i32
addition, subtraction, multiplication, division, remainder, comparisons and
selects. Overflow prevents the result from being used as a proof. Every
visited offset must be in bounds and each alignment annotation divisible.

The subset requires an empty grid and no blocked operands. For a loop with
known bounds and positive step, checking visits every iteration and preserves
pending DMA leases across iterations. It tracks semaphores by allocation and
coordinates, so reconstructing a slice cannot bypass its outstanding lease.
A known condition selects its actual branch; an unknown condition checks both
branches and requires equal outgoing DMA leases, retaining a yielded constant
only when both branches agree. Checks are limited to 100,000 operation/iteration
visits and nesting depth 64; exceeding either limit is a rejection, not an
assumed success. These checks do not unroll or rewrite the emitted TPU loops.

Other nested regions (scoped allocations and `emit_pipeline`), unknown memory
operations, remote DMAs and synchronization remain rejected. Runtime-loaded
indices, runtime loop bounds and dynamic allocation shapes remain unsupported.
Host RAM is not an operand space of this checker.

Callers must supply independent allocations unless an alias is declared,
use handles from the current kernel, and initialize all data before reading
or copying it. These assumptions are not checked at execution time. The
checker does not implement tenant reassignment or capability enforcement.
Generation tickets, initialization tracking, ICI permissions and a formal
Rust-to-Lean refinement remain future work. It therefore enforces a portion
of the modeled obligations, not the full Lean/TLA+ specification.

Run its integration tests with `cargo test -p tpu-kernel --test memory_check`.
They exercise overlapping/disjoint writes, shared reads, release at wait,
input/output aliases, self-copies, SMEM accesses, sliced/squeezed views,
unknown indices, alignment promises, bounded loops and carries, unknown
conditional branches, late-iteration bounds errors, arithmetic overflow,
semaphore aliases, prefetch source conflicts and check-budget exhaustion.
`crates/tpu-runtime/examples/checked_matmul.rs` computes A[128,512] times
B[512,128], streaming B through two 128-row slots while multiplying the
current block. `double_buffer.rs` also enables the checker. Both pass the
real Mosaic verifier locally. The new Lean lemmas prove the mathematical
per-tile bound and distinction of alternating slots; they do not prove that
our Rust interpreter implements Lean's semantics.

## Remaining obligations for the Rust DSL

| Current implementation | Next obligation |
|---|---|
| [`VmemBuffer`](../crates/tpu-kernel/src/values.rs) is owned by a pending DMA | Preserve that ownership through every DSL lowering |
| `HbmRef` is `Copy`, `HbmView` is cloneable; checked IR analysis now tracks static regions for [`copy_in` / `copy_out` / `copy_hbm`](../crates/tpu-kernel/src/builder.rs) | Extend static same-type region analysis to dynamic ranges and arbitrary layouts |
| [`resolve`](../crates/tpu-kernel/src/slicing.rs) checks static windows; checked mode rejects unknown indices | Prove dynamic bounds or emit checks, including nonnegative indices and arithmetic overflow |
| `multiple_of` is an unchecked promise in the ordinary API; checked mode verifies constant divisibility | Add witnesses for symbolic alignment |
| [`remote.rs`](../crates/tpu-kernel/src/remote.rs) exposes peer operations | Carry authorization for the destination allocation and peer; a valid peer ID alone is not a tenant policy |

Start with checked regions and DMA leases, then connect the generated IR to
those rules. Register/memory capacity accounting, layouts and byte strides,
partial initialization, stale external handles, semaphore byte counts,
independent remote send/receive completion, process crashes, cancellation,
and progress/deadlock freedom are not proved here. The model assumes callers
cannot bypass the access policy. It does not establish secure erasure,
noninterference, or isolation against arbitrary precompiled executables.

## Reproduce

```sh
bash formal/check.sh
```

The runner checks Lean with warnings treated as errors, then expects one
successful TLC run and three specific invariant violations (exit code 12).
Syntax errors or unexpected failures are not accepted as counterexamples.
Full logs and state files are retained in the printed temporary directory.
The Lean axiom audit is in `lean.log`.

Tools found on this workstation:

- Lean through `$HOME/.elan/bin/lean` (4.35.0 pinned in `lean-toolchain`).
- TLA+ at `$HOME/.cache/tla/tla2tools-1.7.4.jar`. Despite its filename, this
  jar reports **TLC 2.19**, not TLC 1.7.4.
- Java at `$HOME/development/android-studio/jbr/bin/java`.

Override `LEAN_BIN`, `TLA_JAR` and `JAVA_BIN` for another installation. The
runner does not install tools. TLC needs permission to open a local RMI
socket even for this standalone check; a sandbox denying sockets prevents
the model checker from starting. No distributed workers or TPU are used.

Implementation validation: `cargo test --workspace -j 1` passed, the final
`tpu-kernel` suite includes 17 memory-policy integration tests and the
`checked_memory` documentation example, and
`cargo clippy --workspace --all-targets` passed without diagnostics from the
new code. The checker validates authoring IR without changing its operations or the
exporter. `scripts/verify-examples.sh` verified every `tpu-runtime` example
(including `checked_matmul` and `double_buffer`) and both KV scatter variants;
the subsequent Qwen stage was stopped during expensive CPU reference
construction. The entire script is therefore not reported as passed.
Hardware validation of the new examples is recorded below.

On 2026-11-07, `colab new --tpu v5e1 -s checked-memory` failed with
`Service Unavailable`. A subsequent `colab sessions` reported no active
sessions. Numerical validation of `checked_matmul` on TPU remains pending.
When capacity is available, run:

```sh
colab new --tpu v5e1 -s checked-memory
scripts/colab-run-example.sh checked-memory tpu-runtime "checked_matmul double_buffer"
colab stop -s checked-memory
```

See the [safe/unsafe accelerator audit](safety-audit.md) for a source-level
classification, 14 additional Lean results in `TPUSafety.lean`, concrete
low-level guard probes, and the boundary between safe interfaces, unsafe
escape hatches, progress properties and trusted hardware/compiler assumptions.
The proof runner now checks both Lean modules.

The [first compiler translation validator](compiler-validation.md) links a
small functional theorem to real DSL-generated Mosaic artifacts. Run
`RUSTC_WRAPPER= bash formal/check-compiler.sh` for the general proof, accepted
certificates and deliberate wrong-compilation rejection tests. Its source
extraction and backend semantics remain explicit trusted boundaries.

## Loop-carried DMA tokens (`DmaLoop.lean`, `DmaLoop.tla`)

A proposed rule, not yet in `tpu-kernel`: a started DMA is a value that owns its
VMEM buffer until `wait` returns it, and it may be carried through `fori_loop`,
`while_loop` and `when` like a tile. The type of every carried variable must be
the same at the end of a body as at its start, and both arms of a conditional
must end with the same types. It would let a kernel start the DMA of the next
slot or block before it works on the current one (software pipelining), which
the present rule (a DMA must be waited for in the region that started it)
forbids.

**Lean** (`DmaLoop.lean`, Lean 4.35.0, `Std` only, no `sorry`; the axioms are
`propext` and `Quot.sound`). A small language with `start`, `wait`, `use`,
`release`, `move`, sequence, a loop run any number of times (zero included) and
a conditional with either arm. Execution is a relation, so a theorem covers
every trip count and every branch. Proved for every well-typed statement:

- `preservation`: from a store that agrees with the context, every execution
  ends in a store that agrees with the final context, and no physical buffer is
  held by two variables;
- `no_stuck`: no execution gets stuck, that is, a `wait` never has nothing to
  wait for (on hardware, a hang) and a `use` always finds its buffer idle;
- `no_use_while_in_flight`: a buffer a variable holds is in no DMA;
- `no_dma_left`: if the final context holds no DMA, no execution leaves one
  unwaited;
- `pipeline_safe`: the double-buffered pipeline (first DMA, loop of prefetching
  iterations, last wait) neither sticks nor leaks, whatever the trip count.

It also proves what the rule rejects: a `wait` with no DMA started, a loop that
starts a DMA it does not wait for (`leaking_loop`), and a prefetch under a
condition (`guarded_prefetch_rejected`). The last one is the price: a loop whose
last iteration skips the prefetch is safe at run time (see TLA+ below) but does
not type, so it must be peeled, as `pipeline` is.

**TLA+** (`DmaLoop.tla`, six `DmaLoop-*.cfg`). The unrolled steps of the
pipeline for 0 to 5 blocks, against an engine that completes transfers at any
time, with two buffers. Invariants: no second DMA into a busy buffer, no use of
a buffer before its wait or of the wrong block, every DMA waited at the end,
every block used once, and no deadlock.

| Configuration | Expected result | Found |
|---|---|---|
| `peeled` | passes | 152 states generated, no error |
| `guarded` (prefetch only if there is a next block) | passes: safe, but rejected by the Lean rule | 152 states, no error |
| `always` (prefetch on the last iteration too) | `NoDmaLeft` violated | 56 states |
| `unguarded` (first DMA started with zero blocks) | `NoDmaLeft` violated | 10 states |
| `late` (use before wait) | `NoBad` violated | 23 states |
| `doublewait` (one wait too many) | deadlock | 57 states |

**What this does not show.** The Rust code: the model is of the rule, and an
implementation can still disagree with it. Rust is affine, not linear, so a
`Dma` can be dropped; the in-flight counter of `KernelBuilder` must still
catch that, and the model does not represent it. Hardware: the engine is the
abstract one, completion is assumed, and `wait` is assumed to return only after
completion. Addresses inside a buffer (`TPUMemory.lean`) and several buffers
sharing one semaphore are not covered. The TLA+ instance is finite (0 to 5
blocks, two buffers).

## Kinds and static ranks of the typed frontend (`KilnTypes.lean`)

The Kiln frontend plan types a tile by a static rank `D` (1 to 4) and a kind
`K` in {Float, Int, UInt, Mask}; dimensions and dtype stay run-time values of
the `tpu-kernel` builder. `KilnTypes.lean` (Lean 4.35.0, `Std` only, no `sorry`)
models the static judgment (`infer`), the builder (`eval`, a partial function on
`(dtype, dims)` with the error classes of `tpu-kernel`) and the cast table, for
a small term language holding the operation families of the plan (unary and
binary arithmetic, comparisons, `select`, `dot`, reductions, broadcast,
`squeeze` / `expand` / `reshape` / `transpose` / `slice`, `take_along`, `iota`,
`cast`, `bitcast`).

| Theorem | Says |
|---|---|
| `static_sound` (T3) | for a well-typed term, every builder error is a build-time class (`Err.build`): never a kind error, a rank error or an unbound variable |
| `preservation` (T4) | a tile the builder returns has the kind and the rank of the inferred type |
| `semBin_progress` (T5) | for the binary operations, when the build-time conditions hold the builder returns the operand: no spurious diagnostic |
| `cast_agrees` (T2) | the kind-driven cast table equals a line-by-line transcription of `tile_ops.rs::cast`, on the 9 non-`pred` dtypes |
| `cast_total` (T1) | a cast between non-mask kinds always lowers, except `bf16` ↔ `f16` (`UnsupportedDType` in Pallas and in `tpu-kernel`) |
| `cast_mask`, `cast_static_build` | a mask casts to `s32` / `u32` (`mask_to_tile`); other integer widths are `maskWidth`; mask to float is a type error |
| `sound_s`, `fold_sound` | scalars (a value known while building, or computed by the device): a scalar the checker accepts evaluates to a value of its kind, and folding the known ones (wrapping 32-bit arithmetic; a division by zero is left to the device) changes nothing the device computes; `bcastS` (`broadcast` / `broadcast_float`) and `rollS` extend T3 and T4 |
| rank table (T6) | `example`s: `squeeze` D→D−1, `expand` D→D+1, `reshape` D→E, `dot` rank 2, reductions keep D, comparisons give Mask |

The same file lists the programs the type checker must reject (`exp` on Int,
`select` on a non-mask, Float + Int, `squeeze` on rank 1, a cast to Mask or
Mask to Float, `dot` on UInt, rank 5): they are the trybuild snapshots of the
prototype. Four mutations of the typing rules (drop the kind equality of binary
operations, allow comparing masks, allow Mask to Float, let `squeeze` accept rank
1) each make the file fail to compile.

**What this does not show.** The Rust trait impls and macros: this is a model of
the rules they must follow, so the trybuild snapshots and the byte-identical
Mosaic of the prototype stay the check of the code. Values (only types and
shapes are modelled), memory handles (`Vmem<D, K>` etc. follow `var`), `roll` and
`concat` (the pattern of `slice`), and the hardware limits of the v5e (a single
class, `targetUnsupported`).

## Regions of the typed frontend (`KilnRegions.lean`)

`KilnRegions.lean` (imports `KilnTypes`; Lean 4.35.0, `Std` only, no `sorry`, axioms
`propext` and `Quot.sound`) adds `when` / `cond` / `for_range` / `while_loop` to the model
of the straight-line part. A program (`Prog`) is a sequence of tile operations (`KilnTypes.Expr`),
device scalars, stores, `if` with two arms and loops with carries; values are numbered in the
order they are defined. `build` is the builder: it records each region body ONCE, as `tpu-kernel`
does, opens a scope for it and closes the scope on every path; every value carries the scope
that defined it. `chk` is the static judgment of the Rust types (an `if` needs a mask scalar and
arms of one type, a loop carries no mask and gives back the types it was given).

| Theorem | Says |
|---|---|
| `bracket` (R1) | `build` leaves the open scopes as it found them, whether it succeeds or fails; `regionNoRestore`, which closes only on success, is the counterexample |
| `region_sound` (R2, R4) | when `chk` accepts a program and the builder's values have the assumed types, `build` returns values of the types `chk` computed (so the carries of a loop and the arms of an `if` keep kind and rank on every path) or fails with a class a correct kernel can reach: dtype or dimensions that differ, a store out of bounds, a value out of scope; never a kind, rank, arity, mask carried or unbound value |
| `no_escape` (R3) | what a successful build recorded is read by an independent stack machine (`runEv`: a use is valid if some open scope defined the value, a close never closes the kernel's scope) without getting stuck, and ends with the kernel's scope only. The builder's tags and the machine's frames are two accounts of the same thing; `build_inv` is the simulation |
| `writes_in_bounds` (R7) | a store indexed by the induction variable of a loop with static bounds `lo..hi` is inside its buffer for every iteration (`start + stride * (hi - 1) + size ≤ rows`); a store indexed by a loop with run-time bounds is refused (`dynBound`) |

The same file lists the programs the builder must refuse, run by `decide`: the value of a loop
body stored after the loop and the value of the `then` arm used in the `else` arm (`escaped`), a
loop that carries a float and yields an integer or a `bf16` (`kindMis` / `dtypeMis`), arms of
different kinds, a mask carried, sixteen-row windows at a stride of sixteen over `0..5` into 64
rows (`oob`; `0..4` fits exactly), a store in a loop with run-time bounds. `chk` rejects the ones
a type rules out and accepts the ones only the builder can tell (dtype, bounds, scope). In Rust,
`tpu-kiln/tests/regions.rs` has the first three families (`escapeLoop`, `escapeArm`, `carryDType`,
with the line of the mistake), the `compile_fail` doctests of `tpu-kiln` the kind and mask carries.
`tests/scopes.rs` has the cases a review found that the model does not see: a DMA view, a scoped
buffer or a DMA token carried out of its region.

**Limits of the claims.**
* `no_escape` reads the trace the builder itself recorded: it shows that the scope tags and the
  frames of the machine agree, for every use that goes through `lookup`. It cannot see a use that
  skips the check (handles with index uses, scoped scratch, DMA tokens are not values of the
  model; the Rust checks them in `Tile::live`, `Scalar::checked`, `VmemBuf::held`,
  `HbmView::raw`, `Dma::wait`).
* `writes_in_bounds` (R7) states the rule a window must meet in a loop with static bounds. The
  Rust check is the memory checker of `tpu-kernel` (`KernelDef::checked_memory`, on with
  `Signature::checked_memory`), which refuses a window (a store, a load or a DMA) that leaves its
  buffer on the last iteration and one indexed by a loop with run-time bounds
  (`tpu-kiln/tests/bounds.rs`: `oob` over `0..5`, `0..4` accepted, `dynBound`). `tpu_kiln::build`
  does not turn it on by itself, since it also refuses what it cannot prove (remote DMAs need an
  authorization, aliases must be declared); without it the device is the only check.
* Both arms of an `if` on a device mask run while the kernel is built, so effects on Rust
  values that are not locals (a field, a push) happen for both arms: the model has no such
  effects, and the macro cannot tell a device mask from a `bool` before types are known. An
  input operand can be stored to (the model has no read-only operands).
* `while` has two regions in Rust and one in the model; the loop index is not a value; known
  conditions and scalars, the priority of errors, and panics are not modelled.

**What this does not show.** The Rust closures and lifetimes of `Kx::when` / `Kx::for_range`;
the unsafe re-entrant host that keeps the scope stack (the Rust tests and a review cover it;
Miri is not installed here);
DMAs and semaphores (`DmaLoop.lean`, `DmaLoop.tla`); values (only dtypes and shapes); the
placement of constants; the Mosaic text. Loops with run-time bounds are modelled only as far
as scope and carries: the bounds of their stores belong to the memory checker of the kernel
builder.

## Typed DMA sugar (`DmaSugar.lean`, `DmaSugar.tla`)

A proposed `tpu-kiln` API, not yet implemented: `b.fetch(&src, &mut sem)` (start and wait), `wait()`
returning a `Filled` witness through which the data is read (not enforced: the buffer can still be
read without it), and the tuple wait `(a.copy_in(..), b.copy_in(..)).wait()`. Unlike `DmaLoop`, the
model is of the present rule (a token is waited for in the region that started it), with the
checks of `tpu-kiln` (`InFlight`, `DmaScope`, `Unawaited`) and of `tpu-kernel` (the count at the
end of a region and of the kernel). `bash formal/check-sugar.sh` runs both.

**Lean** (no imports, no `sorry`; axioms `propext`, `Quot.sound`, and `Classical.choice` through the
core lemmas on `List.erase`, used by the region and witness theorems only). A region is recorded once, between `enter` and `leave`.

| Theorem | Says |
|---|---|
| `bfetch_refines`, `step_sim`, `exec_sim` | an accepted sugared program ends in the builder state, with the same trace of operations in the same order, as its expansion into the present API: the sugar adds no behaviour, it can only refuse more |
| `device_safe`, `sugar_device_safe` | when distinct semaphore handles are distinct semaphores, the trace runs on the strict device: no read or write of a buffer in flight, no second DMA on a semaphore in use, no wait that matches no DMA |
| `wait_in_start_region`, `leave_closes`, `sugar_leave_closes` | a token is waited for only in its region; when a region ends, no DMA it started is in flight, dropped or forgotten ones included |
| `no_stale_read` | when `Filled<'b>` holds the loan of its buffer, a witness never reads a later fill than its own |
| `semAt_distinct` | `semAt h p` (`DmaSemGrid::at`, a position known while the kernel is built) hands each position out once (`SemaphoreTaken`), so the handles it made name distinct semaphores, in every run |
| `clash_free`, `known_device_safe`, `sugar_known_device_safe` | a kernel whose semaphores all come from `semAt` runs safely on the device whenever the builder accepts it: for known positions the injectivity hypothesis is a theorem |
| `grid_device_safe` | with `semAtComputed` (`DmaSemGrid::at_computed`, unchecked), the hypothesis that remains is that no handle was made on a semaphore another live handle names (the ghost `clash` stays false) |

`decide` runs the pitfalls: a reversed tuple wait gives another trace (as safe); a dropped
`copy_in` result is `Unawaited`, a forgotten one the count's `leak`; an owned witness kept across a
second `fetch` reads the new fill with the trace of plain loads (a borrowing one is refused); a
witness read after its region is refused when `Filled::load` checks its scope, and otherwise reads
no data when the region runs zero times; two handles of one semaphore are accepted and the strict
device refuses the trace (with handles that exist from the start, as before; and with a computed
position equal to a known one, `clash` recorded). On a grid: `semAt` twice on position 0 is
`semTaken`; positions 0 and 1 held together, a DMA on each, are accepted; a handle is kept and
reused after its wait; a handle nothing made is refused.

For computed positions nothing else checks the hypothesis: `checked_memory` (`memory_check.rs`)
refuses a DMA whose semaphore overlaps an outstanding one, but only for local DMAs whose indices
it can evaluate exactly (constants, loops with constant bounds); it rejects any other index ("dynamic
index lacks a bounds proof") and every remote DMA ("remote DMA requires a peer authorization
proof"), so it is no backstop for the remote copies that use grids.

**TLA+** (`DmaSugar.tla`, 15 `DmaSugar-*.cfg`, 0 to 4 iterations, counting semaphores: a wait takes
its own size from whatever has landed). TLC 2.19:

| Configuration | Expected | Found |
|---|---|---|
| `fetch`, `pair`, `pipelined`, `staggered`, `inside` | pass | 50, 150, 98, 170, 192 states |
| `reversed-safe` (reversed tuple wait, safety only) | pass | 150 states |
| `alias-pair-data` (tuple wait, one semaphore, sizes 1 and 2) | pass: the reads come after every wait | 170 states |
| `reversed` | `WaitsInStartOrder` | 34 states |
| `dropped` | `NoDmaLeft` | 9 states |
| `stale` | `NoStaleRead` | 30 states |
| `outside` (witness read after a device `if`), `afterloop` (after a loop) | `ReadsOwnBlock` | 19, 10 states |
| `alias-pair` | `SemExclusive` | 12 states |
| `alias-staggered`, `alias-pipelined` | `NoReadInFlight`: the other copy satisfies the wait | 53, 49 states |

The passing counts are exact; a failing run stops at the first violation found by two workers, so
its count varies by a few states between runs.

**What this does not show.** The Rust code, the borrow checker (a `borrow` refusal stands for it,
and an explicit `endW` for the end of a non-lexical lifetime, so `Filled` must have no `Drop`), the
hardware (the counting semaphore of `tpu.wait_dma2` is an assumption), DMAs out of VMEM to HBM
(`copy_out` follows the same rules as `copy_in` and is not modelled separately), remote DMAs and
streams (`Stream` waits are its own; the `pipelined` variant is their schedule).

The constraints of the sugar are implemented in `tpu-kiln` (`crates/tpu-kiln/src/dma.rs`):
`fetch` is `copy_in` then `wait` (not `sync_copy_in`); `WaitAll` waits in tuple order;
`Filled` borrows the buffer, is neither `Copy` nor `Clone` and has no `Drop`, and checks that
the region of its wait is open (`tests/dma.rs`, and a `compile_fail` doctest for the stale
witness). The Lean and TLA+ models are not linked to that code.
