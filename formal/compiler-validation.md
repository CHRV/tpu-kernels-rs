# First compiler translation-validation theorem

This is an executable first step, not a proof of the entire Rust-to-TPU chain.
It connects actual compiler-generated Mosaic text to a small functional model.
It is separate from the memory-protocol proofs in `TPUMemory` and `TPUSafety`.

## Supported slice

One top-level `#[kernel]` function, or an entry inside `#[tpu_dsl::module]`,
with positive literal dimensions and
same-shaped, whole f32 VMEM arrays. Its body may contain immutable tile
bindings/copies, `load(input)`, parentheses, binary `+`, `-`, `*`, `/`, and
`store(output, tile)`. Pure helpers can take and return `Tile<R,C>`, call other
helpers, and use immutable bindings followed by a tail return expression.
Select a module entry as `module_name::entry_name`. Certificate extraction
currently requires every helper argument and return to have the entry's same
shape, including unused helpers. Every output must be written. Multiple inputs/outputs
and interleaved parameter declarations are supported. Outputs cannot alias
inputs or be read back in this model. Inputs denote fixed immutable values.

Unary negation, literals in arithmetic, matmul, conversions, loops, generics,
recursive functions, tuples, DMA, grids, blocked operands and dynamic shapes are outside this
certificate subset and are rejected. The ordinary DSL/backend may support
more operations than the certificate generator. No unsupported operation is
silently treated as an arithmetic primitive.

## Actual path

1. `tpu-dsl/examples/certify.rs` contains real macro-compiled functions. The
   original file is captured independently with `include_str!`.
2. `tpu-runtime::lower` emits the actual serialized `Lowered.mosaic` body.
3. `tpu_dsl::validation::generate_certificate` separately traverses the original
   Rust syntax with syn to extract helper declarations, source expressions and ordered whole-output
   writes. It does not use the macro's expression-lowering implementation.
4. A restricted decoder reads SSA dependencies and operation names from the
   actual emitted text and produces a target instruction list.
5. The generated Lean file contains source expressions, target instructions,
   and **every line of the actual Mosaic text, including newline bytes**.
6. Lean evaluates helper calls in the source model with explicit parameter
   environments, arity checks and a depth/fuel bound of 128. The Rust extractor
   keeps a table of functions and call nodes rather than inlining helpers first.
   Lean then symbolically executes the target instructions and compares the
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
- `SourceExpr`, `Function`, `evalCalls`: source calls, arguments and tail returns;
- `expandSource`: symbolic interpretation of calls with 128 fuel in certificates;
- `validateFunctions`: source-call evaluation followed by artifact validation;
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

`calls_map` and `source_map` establish preservation of helper evaluation under
interpretation of values and operators. `function_artifact_sound` composes
these results with `artifact_validation_sound`: target execution equals the
source execution **with calls**, including parameter substitution and returned
values. Fuel exhaustion rejects a certificate, rather than assuming success.
It is a bound on proof computation, not a promise of general recursive Rust.

All six general theorems and the accepted certificates check with Lean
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
  The frontend now emits a private, typed Rust witness module containing the
  helper bodies/signatures. Rust checks argument shapes and return shapes in
  that module, while a separate lowering statically inlines the helpers into
  the TPU builder. These witness types are uninhabited and cannot be used to
  run the helper on the CPU. Correspondence of that witness to the lowered IR
  remains a compiler obligation; it is not a Lean proof of Rust type
  preservation, borrow checking or lifetimes.
- The canonical renderer specifies a restricted MLIR grammar. We have not
  formally proved a correspondence to the actual jaxlib/libtpu MLIR parser or
  the semantics of its primitive operations. Actual dialect verification is
  an additional check, not a semantic proof.
- The theorem describes immutable inputs and whole-output write events.
  It is not a proof of memory safety, allocator identity, alias freedom,
  initialization of arbitrary scratch, device faults or termination of all
  accepted hardware programs. Those require additional invariants and
  simulation relations.
- Only `Lowered.mosaic` is bound by the Lean theorem. StableHLO custom-call
  metadata, PJRT argument plumbing, runtime buffer donation, libtpu code
  generation, firmware and hardware remain outside this proof. An opt-in
  `PreparedKernel`/`compile_validated` path now prevents regeneration or
  replacement of the accepted artifact; ordinary compilation is still available.

Consequently, the precise claim is: *a proved translation validator for a
small model, applied to models extracted from real source/output artifacts,
with exact canonical binding of the emitted Mosaic text*. It is not yet an
end-to-end verified Rust compiler.

Next reductions of this trusted boundary are a verified source parser/typed
elaboration and a validated MLIR decoder/primitive specification. Loops and DMA
still need their own preservation/safety theorems.

## Proof execution stays outside the runtime

Proof checking is performed by `formal/check-compiler.sh`. Rust emits
candidate certificates through the `certify` example; only the separate
Lean invocation accepts or rejects them. No Rust library API starts Lean,
embeds the Lean proof core or requires Lean to compile/execute an application.

The generic `PreparedKernel`/`compile_validated` API still lets a caller inspect
and validate an immutable artifact before compiling that exact artifact. Its
callback is trusted; it does not itself establish that a formal proof exists.
Ordinary compilation remains available. This is not an enforcement boundary
against a malicious application.

The newer typed DSL (`Tile<T,R,C>`, const generics, borrowed HBM/VMEM and
literal-bounded tile-carry loops) is checked by rustc and the conservative
memory checker. Those new source forms are outside this Lean certificate
extractor's current subset. Existing arithmetic/helper certificates remain
checked; they must not be presented as proofs of the new generic or DMA
lowering. A preservation proof for loops and a compiler-refinement proof for
DMA remain separate formal work.
The ordinary Rust `tpu-kiln` frontend is outside this Lean translation validator
(its own rules are modelled in `KilnTypes.lean` and `KilnRegions.lean`). Its
scope/ownership checks, explicit conversions and final backend memory validation
are implementation guarantees, not new Lean theorems. No Lean process is invoked by the Rust builder or runtime.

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
| `certified_helpers` | Accepted: helper calling another helper, arguments and return value preserved |
| `wrong_operator` | Rejected: emitted multiply changed to add, source unchanged |
| `wrong_attributes` | Rejected: fast-math changed from `none` to `fast`, dataflow unchanged |
| `wrong_helper_return` | Rejected: the inlined helper's multiplication changed to addition |
| `wrong_helper_arguments` | Rejected: valid SSA operands swapped in the helper's subtraction |

The negative tests must fail specifically because Lean proves the validation
proposition false. Syntax failures, recursion limits and resource failures
are not counted as successful mutation detection. All three positive artifacts
also pass `tools/mosaic/check.py` with local jaxlib.

Rust tests in `crates/tpu-dsl/tests/certificates.rs` exercise extraction,
artifact-byte transport, visible source/target mismatches and rejection of
unsupported operations, undefined SSA registers and CPU calls. They complement,
but do not replace, the actual Lean checks.
