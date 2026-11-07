# TPU DSL

`#[tpu_dsl::kernel]` consumes a deliberately restricted Rust-like syntax and
produces a zero-argument Rust function returning `Result<Kernel, KernelError>`.
`Input<ROWS, COLS>` and `Output<ROWS, COLS>` are syntax markers interpreted
by the macro, not exported Rust types. The dependency must be available
as `tpu_dsl` because generated code uses that path. Dimensions are positive integer literals;
each describes one whole, static f32 VMEM tile, not a grid of tiles. Inputs and
outputs appear in their respective runtime argument order, independently of
whether the source signature interleaves them. Every output must be stored.

```rust
use tpu_dsl::kernel;
#[kernel]
fn square(x: Input<16, 128>, out: Output<16, 128>) {
    let value = load(x);
    store(out, value * value);
}
let kernel = square()?;
# Ok::<(), tpu_dsl::KernelError>(())
```

The supported body is immutable tile bindings, `load(input)`,
`store(output, tile)`, `dot(tile, tile)`, tile arithmetic `+ - * /`, unary
`-` and parentheses. Other expressions, control flow, attributes inside the
body or on parameters, and shadowing are rejected. The body is translated
at compile time and never executed as arbitrary CPU Rust. Backend build errors
are returned; conservative `checked_memory` is enabled. This is not a proof
of compiler or hardware safety.

`cargo run -p tpu-dsl --example kernels -- --emit-mosaic` emits the square;
add `matmul` to select one-tile matmul. Omit `--emit-mosaic` to compile and
run through PJRT using `TPU_LIBRARY_PATH`.

An experimental offline [translation validator](../../formal/compiler-validation.md)
can generate candidate Lean certificates for the narrower whole-tile binary
arithmetic subset. `RUSTC_WRAPPER= bash formal/check-compiler.sh` checks real
three emitted artifacts and four deliberately corrupted compilations. Candidate
creation alone is not validation; Lean must accept the generated proof.

## Device helper functions

`#[tpu_dsl::module]` groups private device helpers and one or more `#[entry]`
functions. Each entry becomes a zero-argument kernel constructor. Helpers take
and return `Tile<ROWS, COLS>`; dimensions are positive integer literals.
Helper bodies contain immutable tile bindings and a final expression made of
helper calls, tiles, arithmetic and parentheses. Entry bodies retain the
`#[kernel]` subset and may also call helpers. Calls are statically inlined,
arguments are evaluated once, and helpers cannot recurse. Names cannot be
shadowed within a function. Attributes inside functions, unknown functions,
qualified calls, generics, control flow, tuples, grids and DMA are unsupported.

```rust
#[tpu_dsl::module]
mod ops {
    fn twice(x: Tile<16, 128>) -> Tile<16, 128> { x + x }
    fn square_twice(x: Tile<16, 128>) -> Tile<16, 128> {
        let y = twice(x);
        y * y
    }
    #[entry]
    pub fn apply(x: Input<16, 128>, out: Output<16, 128>) {
        store(out, square_twice(load(x)));
    }
}
let kernel = ops::apply()?;
# Ok::<(), tpu_dsl::KernelError>(())
```

The expansion also creates a private module containing typed Rust versions of
these functions, so rustc checks argument, operation and return tile shapes.
Its tile and operand types are uninhabited, and its functions are inaccessible
to host callers: this is a compile-time witness, not a CPU implementation or a
proof of TPU execution. The kernel construction path emits builder operations
and propagates their errors. As with `#[kernel]`, the conservative memory
checker runs by default. Run `cargo run -p tpu-dsl --example device` to emit
the resulting Mosaic.

## Execute the accepted artifact

`LeanChecker` invokes pinned Lean 4.35.0 against an embedded copy of the proof
core in a fresh private temporary directory. It generates the candidate itself,
replaces `LEAN_PATH`, rejects failed checks or version mismatches, and kills and
reaps a checker process after its deadline (60 seconds per process by default).
The embedded core is compiled once per checker; every artifact is checked anew.
The configured executable is trusted. This is a local developer tool, not a
sandbox for adversarial Rust or Lean programs.

```rust,ignore
use tpu_dsl::validation::LeanChecker;
use tpu_runtime::{PreparedKernel, Runtime};

let prepared = PreparedKernel::new(&ops::apply()?, Default::default())?;
let checker = LeanChecker::new("lean");
let accepted = prepared.validate(|mosaic| {
    checker.verify(include_str!("my_kernels.rs"), "ops::apply", mosaic)
})?;
let runtime = Runtime::from_env()?;
let compiled = runtime.compile_validated(accepted)?;
```

The prepared artifact owns its Mosaic, StableHLO, argument specifications and
alias metadata; callers have read-only access. Validation returns an opaque
token on success. `compile_validated` consumes it and uses the same texts,
without lowering the kernel again. Preparation currently rejects input/output
aliases to preserve the model's immutable-input assumption. The callback must
actually run a sound check: supplying `Ok(())` bypasses proof checking, and
ordinary `Runtime::compile` is still available. This API is not a tenant
isolation boundary or a proof of StableHLO/PJRT/libtpu semantics.

Run `cargo run -p tpu-dsl --example validated -- --check-only` for a complete
helper-call example with no TPU. Omit `--check-only` to run it through PJRT.
Set `LEAN_BIN` if `lean` is not on PATH. The numerical TPU portion of this
example has not yet been run on hardware.
