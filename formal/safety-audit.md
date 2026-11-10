# Safe versus unsafe accelerator operations

This audit concerns the TPU backend in this repository, not an unspecified GPU
ISA. `safe` below means a proposed Rust interface discharges its accelerator
memory obligations through types, verification or checked runtime operations.
It does not mean every function currently written without `unsafe` has already
been proved sound. A TPU invalid access is not automatically a demonstrated
case of Rust host undefined behavior.

Lean checks the mathematical obligations in [TPUSafety.lean](TPUSafety.lean),
which imports [TPUMemory.lean](TPUMemory.lean). Both are abstract models;
there is no proof translating our Rust implementation, generated Mosaic,
libtpu or firmware into them. New results use only Lean's standard axioms,
with no `sorry` or custom axioms. Run `bash formal/check.sh` to check them.

## Classification

| Operation/property | Can have a safe interface when… | Current repository status |
|---|---|---|
| Pure tile arithmetic, helpers and returned tile values | Real element/shape types match and the lowering preserves their meaning | `tpu-kiln` has typed tiles with a kind and a static rank, scoped handles and ordinary Rust functions/assignments, modelled in `KilnTypes.lean` and `KilnRegions.lean`; the `#[module]` macro frontend has typed witnesses. The Lean call model covers the older subset; refinement of the newer frontends is still needed |
| HBM/VMEM/SMEM slicing and loads/stores | Bounds, layout, alignment, allocation identity and initialization are established | `checked_memory` handles supported static shapes and bounded index computations; general low-level API is less restrictive |
| Shared read access | No active overlapping writer exists | Shared leases are modeled; the checked IR interpreter tracks outstanding local DMA leases |
| Writing or passing a mutable view | Every overlapping reader/writer is excluded until completion | Checked local subset enforces this; copied raw handles alone do not establish exclusivity |
| Parallel tile writes | The allocator and partition map establish physically disjoint regions | Disjoint partition theorem proved; grids/blocked operands remain rejected by the checker |
| Dynamic indices | A bound is proved or checked before issuing the access | Bounded loop values are interpreted; runtime-loaded unknown values are rejected in checked mode. Unknown does not mean inherently unsafe |
| DMA and double buffering | Source/read and destination/write leases persist, counts and semaphore use agree, and reuse follows completion | Checked local streaming is supported. The formal model does not describe the physical DMA engine or semaphore counters |
| Remote DMA over ICI | Sender/receiver allocations, authorized peer, transfer sizes, protocol and both completion conditions are validated | Raw remote API exists, but checked mode rejects it. Shape checks and a peer ID alone are insufficient |
| Host launch and donation | Allocations remain owned/alive and donation consumes ownership or prevents subsequent use | Runtime `Arg::Donate` consumes `DeviceArray`; PJRT wrapper waits for all completion events. This is inspected implementation, not a Lean refinement proof |
| Execute the artifact that was checked | Validation and compilation share the same immutable owned artifact | Generic opt-in `PreparedKernel`/`compile_validated` path prevents a second lowering. Caller callback, wrapper, cache and libtpu remain trusted; aliases are rejected by this path. Lean checking runs separately under `formal/`, not in the Rust runtime |
| Async cancellation/forgotten launch | A runtime/owned allocation retains protection independently of user guard destruction, or the API provides a genuinely scoped execution mechanism | Future API obligation: the current execution path waits synchronously. A `Drop`-only guard would not suffice |
| Reading fresh scratch or partially written output | The entire read interval has been initialized | The plain checker does not track initialization; `checked_initialization` (an opt-in extension of it, `Signature::checked_initialization` in `tpu-kiln`) does, on the final IR: a load or a DMA source must read written boxes on every path, an unknown conditional keeps what both arms wrote, a masked store writes nothing, and every output that is not an alias must be covered at the end. Grids stay excluded, and the check is not a proof about the hardware or about layouts |
| Unchecked pointers, offsets, layout reinterpretation, alignment promises, raw device programs | The caller supplies every omitted invariant | These belong behind explicit unsafe escape hatches if not otherwise validated. No blanket safe execution guarantee for arbitrary precompiled binaries |

NaNs, infinities, numerical rounding differences and a rejected unsupported
hardware type are not, by themselves, memory-safety violations. Deadlock and
nontermination are progress failures; safe Rust alone does not rule them out.
Bounds errors can be returned safely without requiring an unsafe API. A foreign
call can likewise be wrapped by a safe function if its implementation enforces
the foreign contract for all safe callers. No operation is condemned to remain
unsafe merely because we have not implemented its proof/check yet.

## New Lean results

| Result | Established statement or negative witness |
|---|---|
| `acquire_preserves_race_freedom` | Adding a lease compatible with every existing lease preserves pairwise compatibility |
| `release_preserves_race_freedom` | Filtering a compatible lease list preserves pairwise compatibility; this does **not** justify releasing an active hardware transfer |
| `shared_reads_compatible` | Two reads can share an interval |
| `overlapping_write_rejected` | Overlapping write/read leases cannot be compatible |
| `parallel_tiles_disjoint` | Distinct ordered indices mapped to `[i*b,(i+1)*b)` cannot overlap |
| `distinct_labels_not_disjoint` | Different logical labels may refer to the exact same physical interval |
| `wrapping_bounds_counterexample` | In an 8-bit toy address model, `250+16` wraps to 10 and passes a broken check despite the true extent exceeding 256 |
| `partial_write_not_full_initialization` | Initializing `[0,8)` says nothing about element 12 of `[0,16)` |
| `send_completion_not_receive_completion` | Completed emission is not completed reception |
| `receive_completion_not_send_completion` | Completed reception is not completed emission |
| `forgetting_guard_not_completion` | Dropping a software protection while hardware is active breaks the modeled async invariant |
| `actual_completion_allows_release` | Releasing after completion satisfies that invariant |
| `flattened_peer_id_insufficient` | Coordinate `(0,2)` is invalid in a 2x2 mesh even though its flattened value 2 is in `[0,4)` |
| `safe_trace_can_stall` | A memory-safe in-flight state can stutter forever without a fairness/progress assumption |

The completion witnesses are independent Boolean-event models. They establish
logical independence of the two obligations, not the exact set of states
reachable in a particular chip's interconnect. Likewise, interval partitions
assume faithful allocation mapping: separate names or `&mut` on separate host
wrapper objects do not prove disjoint physical TPU allocations.

## Concrete implementation inspection and probes

On 2026-11-07 an offline Rust consumer probe confirmed the following at build
time, without running a TPU:

1. [`smem_positions`](../crates/tpu-kernel/src/smem.rs) checks rank, not bounds.
   An SMEM input `s32[4]` read at index `4` is accepted by the ordinary builder.
   The same constructed IR is rejected with `checked_memory` enabled.
2. [`multiple_of`](../crates/tpu-kernel/src/slicing.rs) explicitly documents its
   unchecked promise. The ordinary builder accepts `multiple_of(1, 128)`;
   checked mode rejects it.
3. [`Mesh::device`](../crates/tpu-kernel/src/devices.rs) rejects coordinates
   `[0,2]` in a 2x2 mesh, whereas `Mesh::at([0,2])` accepts a peer descriptor.
   The latter checks rank, not per-axis bounds; `peer_id` then linearizes the
   coordinates. No hardware effect or privilege escalation was tested.

Other inspected boundaries:

- [`MemorySpace::Any`](../crates/mosaic-ir/src/types.rs) is unplaced memory,
  not evidence of a new disjoint physical domain or an authorization boundary.
- [`RemoteView`](../crates/tpu-kernel/src/devices.rs) borrows VMEM through a
  shared lifetime. Its documentation explicitly leaves reading a remote
  destination before wait to the caller. A shared borrow does not prevent
  such a read. The checked mode excludes these operations.
- [`copy_remote` / `wait_remote`](../crates/tpu-kernel/src/remote.rs) check
  shapes and emit distinct send/receive waits; they do not establish tenant
  authorization or a complete multi-device protocol.
- [`execute_donating`](../crates/tpu-pjrt/src/executable.rs) takes borrowed
  buffers at the low-level PJRT interface; its contract prohibits subsequent
  use after donation. The higher-level runtime's owning `Arg::Donate` is the
  appropriate place to enforce that obligation by construction.
- The DSL's `Input`/`Output` remain syntax markers. The module frontend now
  emits private typed Rust witnesses for helper arguments and tile returns;
  rustc checks those bodies/signatures. The newer no-macro `kiln` frontend
  records through real context-branded handles and owning memory capabilities.
  Compile-fail checks cover scope escape, nested-context mixing, moved DMA
  buffers and exclusive HBM borrows. Dropped/forgotten DMA descriptors leave
  independent pending records and reject the build. General sliced views,
  backend refinement and physical-allocation guarantees remain future work.

These are boundary findings, not claims that each will lead to host UB or that
libtpu fails to reject the submitted program. This audit does not change the
public Rust API or add `unsafe` keywords; that migration needs explicit
contracts and caller updates.

## Trusted boundary and design decisions

For the typed frontend, keep register tiles copyable, but make mutable memory
capabilities non-cloneable. Tie returned views to their parent allocation and
execution context. Track access rights by physical allocation identity and
region, not the spelling of a reference. Expose dynamic operations safely
when a runtime check can discharge the condition. Keep unvalidated promises
and raw imports as narrow, documented unsafe escape hatches.

For async execution, use independent in-flight ownership/locks or a properly
scoped API: waiting in `Drop` alone is insufficient because safe Rust may call
`mem::forget`. Merely storing a raw address until completion does not keep the
allocation alive or prevent a second wrapper from mutating it.

Remaining external assumptions include allocator identity/layout, compiler
correctness, hardware bounds/permission enforcement, device memory ordering,
actual semaphore behavior, and fault handling. ICI isolation, IOMMU policies,
secure erasure and arbitrary untrusted executables are not proved here.

## Primary references

- [Pallas TPU architecture and memory](https://docs.jax.dev/en/latest/pallas/tpu/details.html): local memories, asynchronous DMA and grid semantics. TPU grid execution must not be treated as CUDA SIMT execution by default.
- [Pallas distributed DMA](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html#async-remote-copy-operation): distinct send/receive waits. Its [failure modes](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html#failure-modes) include corruption, crashes and hangs when synchronization is incorrect.
- [Rust's unsafe/soundness boundary](https://doc.rust-lang.org/reference/behavior-considered-undefined.html): unsafe code must satisfy its obligations even when called from safe code; `unsafe` does not authorize invalid behavior.
- [Rust `mem::forget`](https://doc.rust-lang.org/std/mem/fn.forget.html): destructors are not guaranteed to run, including when constructing safe abstractions over unsafe operations.
