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
emitted artifacts and two deliberately corrupted compilations. Candidate
creation alone is not validation; Lean must accept the generated proof.
