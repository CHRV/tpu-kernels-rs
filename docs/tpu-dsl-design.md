# A Rust DSL for the TPU memory model

This implementation studies cuTile-rs at NVIDIA/cuda-rust revision
[`367bc0f8e671070e00eebc7e5498f3e8eebefc72`](https://github.com/NVIDIA/cuda-rust/commit/367bc0f8e671070e00eebc7e5498f3e8eebefc72),
then implements the language mechanisms against this repository's existing
Mosaic builder. No CUDA compiler or CUDA runtime is used.

## Kiln: ordinary Rust, recorded

`tpu_dsl::kiln` provides a separate ordinary-Rust frontend: real
`Tile<'k,T,R,C>` and `Scalar<'k,T>` handles refer to private, scoped graph
nodes. Overloaded Rust operators append nodes directly. Functions, generics,
scalar configuration parameters, local structs, assignments and
destructuring run as normal Rust; no source is parsed for types and there is
no second witness function on this path.

`#[kiln::kernel]` is a thin rewrite on top: operand parameters become
declarations in a `build` scope, and the body's control flow is routed
through functions whose behavior depends on the types, the way the C++
Kiln's `For` / `If` take lambdas. A `for` over a range calls
`kiln::__private::for_loop` with the body as a closure taking the index and
the carried variables; the macro finds the carried variables syntactically
(outer locals the body assigns, following shadowing) and writes them back
with a destructuring assignment, so rustc still checks every use. An `if`
becomes one closure `FnMut(bool, state)` called once (a `bool` condition) or
twice inside `scf.if` regions (a `Scalar<bool>`), and comparisons go through
traits whose blanket impls keep Rust's meaning for Rust values. Unlike the
C++ API, the carried values are not declared by hand (`For(lo, hi, step,
{&x, &y}, ...)`), and a loop is on the device unless marked `#[unroll]`. The
recorded graph is a tree of regions (`For`, `If`, `While`, each with its
arguments, body and yields), lowered through `fori_loop_dynamic`,
`cond_inferred` / `when` and `while_loop`; a value is only visible in the
region that defines it and its descendants, as in MLIR.

`#[kiln::function]` applies the same rewrite to a helper and keeps its
signature, which must return a `kiln::Result` (recording a region can
fail). A helper has no build scope of its own: the private functions take an
`Option<&Scope>`, which the helper fills from its parameters that know one
(tiles, device scalars, operands, `&Scope`, through the `Scoped` trait), and
a loop falls back on its bounds and carried values. A branch needs none: a
device condition carries its scope. A thread-local current scope, as in the
C++ Kiln, would have to forge the scope's brand lifetime, so it is not used.

`build` invokes a higher-ranked callback with an invariant context brand.
Handles borrow that context and cannot escape or mix with a nested build's
handles. The context owns a private `RefCell` graph, with no raw ambient
thread-local builder. Constructors and graph IDs are private, and operations
also check context identity. The recording graph is lowered once using the
existing `tpu-kernel` API and its conservative final memory check.

Input capabilities grant immutable loads. Output capabilities grant exclusive
whole writes; every output must be initialized. Owned scratch checks
initialization before reading or copying out. Buffers and semaphores move into
DMA descriptors; an actual shared/exclusive HBM reference keeps the source or
destination borrowed until wait. A separate graph pending set survives
descriptor drop/forget, so losing a DMA cannot manufacture completion. No
physical transfer starts until the resulting program is compiled and launched.

Assignments rebind immutable value descriptors; memory writes use `store`.
Arithmetic and i32 bitwise/remainder/shift compound assignments are standard
Rust traits. `.cast::<U>()` emits an explicit numerical conversion. Exact
bf16→f32 and i8/u8→i32/f32 conversions implement `From`/`Into`; ordinary Rust
`as` cannot be overloaded for custom vector objects. Scalar `full` constructors
require matching element-family literals. Device arithmetic follows the
backend's overflow, division, shift and rounding contracts, not CPU Rust panic
or saturation behavior.

This first direct frontend is straight-line on the device: ordinary host
loops unroll/specialize the graph. Device-side regions, dynamic shapes, slices
and remote ICI operations are not exposed by it yet. The existing macro
frontend remains available and can emit its restricted device-side `for`.
Neither frontend is an untrusted-code sandbox. The returned backend `Kernel`,
raw IR manipulation, runtime buffer mapping and libtpu remain outside the
typed recording contract. These implementation checks are not an end-to-end
proof of the compiler or physical memory isolation.

## What comes from the cuTile-rs design

The upstream [module macro](https://github.com/NVIDIA/cuda-rust/blob/367bc0f8e671070e00eebc7e5498f3e8eebefc72/cutile-rs/cutile-macro/src/_module.rs)
has two consumers of device source: Rust checks emitted types and functions,
while the JIT compiler works from the captured original source AST. Its
[shadow dispatch](https://github.com/NVIDIA/cuda-rust/blob/367bc0f8e671070e00eebc7e5498f3e8eebefc72/cutile-rs/cutile-macro/src/shadow_dispatch.rs)
bridges rank-polymorphic operations to Rust trait resolution. Its
[device core](https://github.com/NVIDIA/cuda-rust/blob/367bc0f8e671070e00eebc7e5498f3e8eebefc72/cutile-rs/cutile/src/_core.rs)
distinguishes values, borrowed tensor/partition access, ownership and ordered
memory operations. Module discovery and specialization are separate compiler
concerns, described by the upstream registry and specialization modules.

The local DSL preserves private Rust device functions using real public
`Tile<T,R,C>`, `Vmem<T,R,C>` and `Hbm<T,R,C>` witness types. It separately
translates their parsed syntax into builder operations. Both consumers see the
same pre-expansion module; the captured token source is available for inspection.
Unlike cuTile's runtime AST compiler, this first TPU implementation generates
the builder at macro expansion and uses ordinary Rust monomorphization for
element/shape generics. It does not claim a new cross-crate JIT or arbitrary
Rust compilation.

## Adaptation decisions

| Language concept | TPU representation and implementation |
|---|---|
| A tile value | Rank-two `Tile<T,R,C>`; shape/element mismatches are Rust type errors |
| Type/shape specialization | `T: Element` / `Arithmetic` / `Float`, `const R: usize`, `const C: usize`; no unstable array const generics |
| Whole vector operands | `&Vmem` input and `&mut Vmem` output; ordinary Mosaic whole-array operands |
| External tensor memory | `&Hbm` input and `&mut Hbm` output; explicit copies to/from VMEM |
| Local storage | Owned `vmem::<T,R,C>()`, lowered to a VMEM scratch operand |
| Transfer ordering | `copy_in`/`copy_out` consume scratch and semaphore; `wait` returns both and ends the HBM borrow |
| Initialization | Whole store or completed incoming transfer; fresh scratch/output reads are rejected |
| Matrix multiplication | `dot` to MXU; f32 result for bf16/f32 inputs and i32 result for int8 |
| Pure helper calls and returns | Generic Rust signatures checked by rustc, calls statically inlined into the builder |
| Numeric literals | f32 literals with floating tiles and i32 literals with i32 tiles; explicit tile splats, including literal-left operand order |
| Mutable tile variables | SSA updates; tile type/shape remains checked by the preserved Rust function |
| `for` over a range | `scf.for` (`fori_loop_dynamic`) carrying the assigned outer mutable locals as a nested tuple; device `i32` index; known or device bounds, known step; nests; never unrolled on the host |
| `if` / `else if` / `else`, `match` on `i32` | Nested `scf.if` (`cond_inferred`): every arm yields the carried locals and the value; a condition known while building is a host `if` that records one branch |
| Scalars | `i32` / `f32` / `bool`: known values stay host Rust and fold, device values are `arith` scalars; the two meet as device constants |
| Elementwise conditions | `.lt()` .. `.ne()` give a `Mask<R,C>`; `&`, `|`, `!`; `select`, `.max()`, `.min()` |
| Backend | Existing Mosaic export → StableHLO custom call → PJRT/libtpu, with no Python |

Whole VMEM operands still have normal host-facing input/output arrays. Naming
the device view `Vmem` does not assert that a host `HostArray` physically resides
in VMEM. Mosaic handles whole-array staging. Static HBM memrefs retain the
existing `any` pre-layout memory attribute, as real Pallas references do;
the declared operand placement and explicit DMA establish their use. The
exporter's serialization has not been changed.

## What Kiln adds to the language design

The upstream [Kiln umbrella header](https://github.com/google-pytorch/torch_tpu/blob/e48c9b9e8216c2e5f58fa7496271d50179706489/csrc/internal/mosaic/kiln/kiln.h)
describes an embedded C++ language modeled on Pallas. Kiln provides typed memory references, value/scalar arithmetic,
slicing, scoped allocation, control flow and explicit transfers.

Our existing `tpu-kernel` builder already follows much of that API; see
[`reference/kiln-tests.md`](../reference/kiln-tests.md). The new Rust syntax
builds on it rather than adding another Mosaic backend. It adds Kiln-style
literal arithmetic (`x * 2.0`, `10.0 - x`) and ordinary Rust compound assignments
(`+=`, `-=`, `*=`, `/=`), including inside tile-carry loops. Float literals are
f32 and integer literals are i32, following the Rust operator signatures;
there is no implicit integer-to-float conversion as in Kiln's literal wrapper.

Kiln's [control-flow API](https://github.com/google-pytorch/torch_tpu/blob/e48c9b9e8216c2e5f58fa7496271d50179706489/csrc/internal/mosaic/kiln/core/control_flow.h)
explicitly declares the values a `For` transports. Here the syntax translator
finds the outer mutable locals a loop body or a branch assigns (a scan that
follows shadowing) and produces the corresponding SSA carries, while rustc
checks the original assignments. An `scf.if` needs its result types when it
is created, before the macro's generated code knows the type of a tile a
branch returns, so `KernelBuilder::cond_inferred` records both arms in
detached blocks first and takes the types from the `then` arm. Kiln's
[reference API](https://github.com/google-pytorch/torch_tpu/blob/e48c9b9e8216c2e5f58fa7496271d50179706489/csrc/internal/mosaic/kiln/core/ref.h)
and [pipeline API](https://github.com/google-pytorch/torch_tpu/blob/e48c9b9e8216c2e5f58fa7496271d50179706489/csrc/internal/mosaic/kiln/lib/pipeline.h)
remain the guides for future DSL slices, scoped scratch and double buffering.
Those features exist in the low-level builder; they are not silently claimed
as supported by the new typed syntax. Its checked subset remains conservative.

The checked memory interpreter already validates local DMA leases and bounded
`scf.for` interpretation. This change additionally allows the existing
register-only `tpu.transpose` op through its pure-operation allowlist, with the
same exclusion of pointer/semaphore operands and results.

## Checks and boundaries

The macro rejects unknown syntax, arbitrary CPU calls, recursive helper
expansion, missing output writes, fresh scratch reads, incomplete DMA waits and
unsupported memory spaces. It retains the 10,000 expression-visit and 64 helper
depth limits. The preserved Rust functions check argument/return shapes, element
types, `&mut` access, moved VMEM buffers and DMA HBM borrow lifetimes. The backend
checker provides a second, independent check of its supported memory subset.
These are implementation checks, not a proof that Rust's borrow semantics
refine the real TPU DMA engine.
The preserved Rust code establishes typing/ownership constraints, not ordinary
CPU Rust arithmetic execution: tile overflow, division and floating-point
rounding follow the device operations, with no inserted CPU panic checks.

The language currently excludes distributed/ICI operations, dynamic indexing,
blocked/partitioned grids, arbitrary user structs/traits, cross-module helper
resolution, generic helper elements inferred solely from a return type, and
memory-operand helper functions. Control flow has no `while`, `break`,
`continue`, early `return` or `if let`; masks and booleans cannot be carried
by a region (they are not `scf` carry types here), and a region cannot move a
buffer, semaphore or DMA declared outside it. Hardware layouts, VMEM capacity and numerical
behavior still depend on the target generation and libtpu.

All Lean proofs and their checking stay in `formal/`. Rust only emits candidate
certificates in the existing offline workflow. The newer typed/generic/DMA and
loop syntax has not been added to that Lean translation validator. Acceptance
of legacy certificates is not a proof of these new lowering rules.

Tests cover generic specializations, casts across helper generic scopes, bf16
and int8 accumulator types, DMA/wait IR, and tile-carry loops.
`tests/control_flow.rs` runs the emitted Mosaic of nested loops, `if` chains,
`match` arms, masks, known conditions, stores and DMAs inside regions on
uniform arrays with a small interpreter, and the macro's unit tests cover
writes that count only on every path and the rejected control flow. Compile-fail
examples cover incompatible returned shapes, incorrect accumulation types,
uninitialized scratch, missing waits, use of a moved buffer and overlapping
exclusive HBM borrows. The emitted examples are also checked by the real local
Mosaic dialect verifier. On a TPU (Colab v5e, libtpu 0.0.50, 2026-11-09) the `kiln` examples
`kiln --run` and `kiln_tour --run` pass against Rust references: `scf.for`,
`scf.while`, `scf.if`, `match` chains, DMAs in a device loop and
`#[kiln::function]` helpers. The `#[module]` paths of this document's earlier
sections have not been run on a TPU.
