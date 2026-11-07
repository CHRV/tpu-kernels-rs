# First compiler translation-validation theorem

This is an executable first step, not a proof of the entire Rust-to-TPU chain.
It connects actual compiler-generated Mosaic text to a small functional model.
It is separate from the memory-protocol proofs in `TPUMemory` and `TPUSafety`.

## Supported slice

One top-level `#[kernel]` function, with positive literal dimensions and
same-shaped, whole f32 VMEM arrays. Its body may contain immutable tile
bindings/copies, `load(input)`, parentheses, binary `+`, `-`, `*`, `/`, and
`store(output, tile)`. Every output must be written. Multiple inputs/outputs
and interleaved parameter declarations are supported. Outputs cannot alias
inputs or be read back in this model. Inputs denote fixed immutable values.

Unary negation, literals in arithmetic, matmul, conversions, loops, device
functions, DMA, grids, blocked operands and dynamic shapes are outside this
certificate subset and are rejected. The ordinary DSL/backend may support
more operations than the certificate generator. No unsupported operation is
silently treated as an arithmetic primitive.

## Actual path

1. `tpu-dsl/examples/certify.rs` contains real macro-compiled functions. The
   original file is captured independently with `include_str!`.
2. `tpu-runtime::lower` emits the actual serialized `Lowered.mosaic` body.
3. `tpu_dsl::validation::generate_certificate` separately traverses the original
   Rust syntax with syn to extract source expressions and ordered whole-output
   writes. It does not use the macro's expression-lowering implementation.
4. A restricted decoder reads SSA dependencies and operation names from the
   actual emitted text and produces a target instruction list.
5. The generated Lean file contains source expressions, target instructions,
   and **every line of the actual Mosaic text, including newline bytes**.
6. Lean symbolically executes the target instructions and compares the
   reconstructed output expressions with the source expressions. It also
   compares all artifact lines with its own canonical version-17 renderer.
7. Only a successful Lean check establishes an accepted certificate. Merely
   returning a candidate certificate from Rust does not establish correctness.

The exact text check includes the signature, operation order, SSA names,
operand positions, zero offsets, types, fast-math settings, store attributes,
function attributes and serialization version. The Rust decoder is therefore
not allowed to hide an ignored target attribute: Lean's canonical text check
rejects it. Harmless whitespace/SSA-name changes can also be rejected; this
first validator is deliberately incomplete. No hashes or substring-only
validation substitute for equality. Text is compared in line chunks to keep
kernel reduction tractable, then reconstructed with `String.join`.

## What Lean proves

[`CompilerProof.lean`](CompilerProof.lean) defines:

- `Expr`: immutable inputs and binary arithmetic expressions;
- `Instr`: input loads, binary operations on SSA registers and output stores;
- `run`: independent sequential execution with a register list. Undefined
  register references return `none`;
- `symbolic`: the same machine instantiated with expression trees;
- `validate`: equality of reconstructed and declared output-write traces;
- `renderLines`: the supported generic-Mosaic grammar;
- `validateArtifact`: trace validation **and** exact artifact-line equality.

`run_map` proves that execution commutes with any interpretation preserving
inputs and binary operations. `validation_sound` specializes this theorem:

```text
validate(source, target) = true
  implies
run(target, inputs, operators)
  = some(evaluate every source output expression)
```

`artifact_validation_sound` adds exact correspondence between the target
model and the supplied text chunks. Each accepted generated certificate
then proves that its joined `actualMosaic` equals the canonical rendering,
and that its target machine yields the source's ordered output-write trace.
This holds for every value domain and common **pure deterministic** operator
interpretation, not just the example's test values.

In particular, the proof does not approximate f32 by real numbers and does not
assume associativity, commutativity, distributivity or arithmetic tolerances.
One may instantiate the value domain with register tiles/bit patterns and the
appropriate primitive functions. Establishing that those functions correctly
model the real Mosaic floating-point instructions is still an external
obligation. Nondeterministic rounding/traps require richer semantics.

All three general theorems and the accepted certificates check with Lean
4.35.0 using `propext` and `Quot.sound`, without `sorry`, custom axioms,
`native_decide`, or `Lean.ofReduceBool`. No theorem about a second handwritten
Rust implementation is substituted for a theorem about this Lean checker.

## Trusted boundary: what is NOT proved

- The original Rust-to-model extractor, syn parser, parameter classification,
  shape validation, literal parsing and transport of exact text chunks are
  Rust code, not proved in Lean. `originalRust` is recorded in the certificate
  for inspection; Lean does **not** prove it parses to the declared `source`.
  A caller supplying unrelated source text can obtain a theorem about that
  text's extracted model, not evidence of the application's source provenance.
- The source model is an untyped expression calculus; homogeneous f32 tile
  shapes and legal input/output indices are checked by the Rust boundary.
  General Rust type preservation, borrow checking, lifetimes and function
  returns are not proved here.
- The canonical renderer specifies a restricted MLIR grammar. We have not
  formally proved a correspondence to the actual jaxlib/libtpu MLIR parser or
  the semantics of its primitive operations. Actual dialect verification is
  an additional check, not a semantic proof.
- The theorem describes immutable inputs and whole-output write events.
  It is not a proof of memory safety, allocator identity, alias freedom,
  initialization of arbitrary scratch, device faults or termination of all
  accepted hardware programs. Those require additional invariants and
  simulation relations.
- Only `Lowered.mosaic` is bound. StableHLO custom-call metadata, PJRT argument
  plumbing, runtime buffer donation, libtpu code generation, firmware and
  hardware remain outside this proof. A candidate certificate does not
  automatically gate every runtime compilation or launch.

Consequently, the precise claim is: *a proved translation validator for a
small model, applied to models extracted from real source/output artifacts,
with exact canonical binding of the emitted Mosaic text*. It is not yet an
end-to-end verified Rust compiler.

Next reductions of this trusted boundary are a verified source parser/typed
elaboration, a validated MLIR decoder/primitive specification, and a runtime
path that executes only the exact validated artifact. Extensions to function
calls and DMA should carry their own preservation/safety theorems.

## Reproduce and mutation tests

```sh
RUSTC_WRAPPER= bash formal/check-compiler.sh
```

`RUSTC_WRAPPER=` is needed on this workstation because sccache cannot run in
its sandbox; it is not part of the proof. The runner pins Lean through
`formal/lean-toolchain`, compiles the proof library into a temporary directory,
uses Cargo to compile/emit real kernels, and checks their certificates.
It leaves the Lean sources, Mosaic and logs in the printed directory.
No Python, Java or TPU is required for this runner.

Checked locally on 2026-11-07:

| Artifact | Expected/observed result |
|---|---|
| `certified_square` | Accepted Lean certificate for the actual emitted body |
| `certified_arithmetic` | Accepted, including interleaved parameters and all four binary operators |
| `wrong_operator` | Rejected: emitted multiply changed to add, source unchanged |
| `wrong_attributes` | Rejected: fast-math changed from `none` to `fast`, dataflow unchanged |

The negative tests must fail specifically because Lean proves the validation
proposition false. Syntax failures, recursion limits and resource failures
are not counted as successful mutation detection. Both positive artifacts
also pass `tools/mosaic/check.py` with local jaxlib.

Rust tests in `crates/tpu-dsl/tests/certificates.rs` exercise extraction,
artifact-byte transport, visible source/target mismatches and rejection of
unsupported operations, undefined SSA registers and CPU calls. They complement,
but do not replace, the actual Lean checks.
