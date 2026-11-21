# TPU DSL

## Kiln: kernels as Rust functions (moved)

The first Kiln frontend of this crate, `tpu_dsl::kiln` with `#[kiln::kernel]`, is gone: its
successor is the `tpu-kiln` crate (typed tiles `Tile<'c, D, K>` with a kind and a static rank,
`Signature` for the operands, `#[tpu_kiln::flow]` for device loops and branches, DMAs and streams
that borrow their buffers, regions checked when the kernel is built, rules modelled in
`formal/KilnTypes.lean` and `formal/KilnRegions.lean`). The same kernel, in the new frontend:

```rust,ignore
use tpu_kiln::{Float, FloatDType, Kx, Signature, Spec, Tile, flow};

#[flow]
fn rounds<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>, gain: f32) -> Tile<'c, 2, Float> {
    let mut y = x;
    let mut odd = kx.int(0);
    #[device]
    for i in 0..6 {                  // scf.for; `i` is a Scalar
        if i % 2 == 0 {              // a mask scalar: scf.if
            y = y * gain + 1.0;
        } else {
            odd += 1;                // `y` and `odd` are carried
        }
    }
    #[device]
    while odd < 7 {                  // scf.while
        y += x;
        odd += 2;
    }
    for _ in 0..2 {                  // a Rust loop: two copies of the body
        y *= 0.5;
    }
    if gain > 1.0 { y } else { -y }  // a bool: decided now
}

let mut signature = Signature::new("rounds");
let x = signature.input(Spec::new(FloatDType::F32, [16, 128]));
let out = signature.output(Spec::new(FloatDType::F32, [16, 128]));
let kernel = signature.build(|kx, args| {
    let y = rounds(kx, kx.open_in(args, x)?.load(), 2.0);
    kx.open_out(args, out)?.store(y);
    Ok(())
})?;
```

What changed for a reader of the old text: loops are Rust loops unless marked `#[device]` (the
old default was the other way round, with `#[unroll]`); scalars made from Rust values are
`kx.int(..)`; helpers are `#[flow]` functions returning their value, not a `Result`; the
operands are declared by a `Signature` and opened with `open_*`, not by the parameters of the
function. Initialization and bounds are checked by the memory checker of `tpu-kernel`, on with
`Signature::checked_memory` / `Signature::checked_initialization` (windows and paths, which the
old whole-buffer tracking could not tell apart). The examples `kiln` and `kiln_tour` are in
`crates/tpu-kiln/examples/`; `scripts/verify-dsl.sh` checks them, the typed-macro and the legacy
emitted examples without a TPU. They emit the Mosaic of the old examples byte for byte.

## Optional macro frontend

The typed form is inspired by cuTile-rs's split between Rust type checking and
device IR generation, adapted to Mosaic's TPU memory model. It uses normal
Rust const parameters rather than array-valued const generics:

```rust
#[tpu_dsl::module]
mod kernels {
    use tpu_dsl::device::*;

    fn twice<T: Arithmetic, const R: usize, const C: usize>(x: Tile<T,R,C>) -> Tile<T,R,C> {
        x + x
    }
    fn four<T: Arithmetic, const R: usize, const C: usize>(x: Tile<T,R,C>) -> Tile<T,R,C> {
        let mut sum = x;
        for _ in 0..3 { sum += x; }
        sum
    }
    #[entry]
    pub fn apply<T: Arithmetic, const R: usize, const C: usize>(
        x: &Vmem<T,R,C>, out: &mut Vmem<T,R,C>,
    ) {
        store(out, twice(four(load(x))));
    }
}
let kernel = kernels::apply::<f32,16,128>()?;
# Ok::<(), tpu_dsl::KernelError>(())
```

`Tile<T,R,C>` describes a vector value. `&Vmem<T,R,C>` reads a whole VMEM
operand; `&mut Vmem<T,R,C>` declares a whole output, which must be initialized
before reading. `&Hbm` / `&mut Hbm` declare HBM operands and require explicit
DMAs. Mutable entry operands are outputs allocated by the runtime, not aliases
of supplied input buffers. This first typed form is rank two, with one empty
grid; it does not yet describe partitions, dynamic indices or distributed ICI.

The supported tile expressions include arithmetic, negation, `dot`, `exp`,
`sqrt`, `tanh`, `.transpose()` and `.cast::<ELEMENT>()`. Floating MXU inputs
produce f32 accumulation; int8 inputs produce i32. `i8`/`u8` are storage
elements and must be widened before ordinary vector arithmetic. The sealed
traits `Element`, `Arithmetic`, `Float` and `DotElement` make these distinctions
visible to Rust. Float tile operations accept f32 literals (`x * 2.0`,
`10.0 - x`); i32 tiles accept i32 literals (`x + 1`). Literals are splatted
to the tile shape and dtype. `+=`, `-=`, `*=` and `/=` preserve the same rules.
Shapes and element types must match through function calls and returns. Concrete dimensions are checked when constructing the kernel;
invalid/overflowing dimensions return `KernelError` before execution.
Tile operations have the Mosaic backend's numerical behavior; the Rust
witness does not add CPU debug-overflow checks, divide-by-zero panics or
guarantees about floating-point rounding on the hardware.

Rust `let` shadowing and mutable tile assignments are supported.

## Loops, conditions and `match`

```rust
#[tpu_dsl::module]
mod flow {
    use tpu_dsl::device::*;

    fn weight(i: i32) -> f32 {
        if i < 2 { 0.5 } else { 2.0 }
    }
    #[entry]
    pub fn rounds<const R: usize>(x: &Vmem<f32,R,128>, out: &mut Vmem<f32,R,128>) {
        let x = load(x);
        let mut y = select(x.lt(0.0), x * 0.25, x);    // elementwise
        let mut count = 1;
        for i in 0..R as i32 / 8 {                       // scf.for
            for j in 0..i {                              // bounds from the outer index
                y += x * ((i * 10 + j) as f32);
            }
            y = match i % 3 {                            // nested scf.if
                0 => y * weight(i),
                1 | 2 => y.max(-1.0),
                _ => y,
            };
            if i == 1 { count += 1; } else if i > 5 { count -= 1; }
        }
        let scale = if R > 8 { 2.0 } else { 1.0 };       // R is known: no scf.if
        store(out, y * (count as f32) * scale);
    }
}
let kernel = flow::rounds::<16>()?;
# Ok::<(), tpu_dsl::KernelError>(())
```

Device code has two kinds of scalars. `i32`, `f32` and `bool` values derived
from literals and `const` parameters (`R as i32`, `R > 8`) are known when the
kernel is built: they stay host Rust, so an `if` or `match` on them is a Rust
`if` that records one branch, and arithmetic on them is folded. Values derived
from a loop index are device scalars (`arith` on `i32`, `f32` and `i1`). Where
the two meet, the known value becomes a device constant. `as i32` and `as f32`
convert between them, `.max()` / `.min()` take extrema, and comparisons,
`&&`, `||` and `!` give conditions (both sides of `&&` / `||` are evaluated:
conditions have no side effects). A `let mut` scalar is always a device value.

- `for i in a..b`, `a..=b` or `(a..b).step_by(s)` is an `scf.for`, never
  unrolled; `i` (or `_`) is a device `i32`, the bounds can be known or device
  values (`for j in 0..i`), the step must be known. Loops nest. The outer
  mutable locals a body assigns (tiles, `i32` and `f32` scalars) are carried.
- `if` / `else if` / `else` and `match` on an `i32` are `scf.if` regions, as
  statements or as values (`let y = if c { a } else { b };`, a helper's
  result). Arms take literals, `|`, ranges (`3..=5`, `..0`), a name (`n if
  n > 6`), guards, and must end with `_` or a name. Every branch yields the
  carried locals, and the value if any: tiles and device scalars, not
  booleans or masks. A condition or guard that assigns (`if { a += 1; a > 2 }`)
  does so on every path that tests it, as in Rust; the guard of an arm whose
  pattern can fail (`3 if ..`) cannot assign outer locals.
- `x.lt(y)`, `.le`, `.gt`, `.ge`, `.eq`, `.ne` compare tiles elementwise (with
  a tile or a scalar) into a `Mask<R, C>`; masks combine with `&`, `|`, `!`;
  `select(mask, a, b)` picks elementwise (`jnp.where`); `x.max(y)` and
  `x.min(y)` are elementwise too. Tiles also combine with device scalars
  (`x * (i as f32)` broadcasts).
- Helpers take tiles, masks and `i32` / `f32` / `bool` scalars and return one
  of them; known arguments stay known in the inlined body, so a helper's
  `if` on one picks a branch while building.
- Stores and DMAs work inside regions. An output or scratch counts as written
  after a conditional only if every branch writes it, and after a loop only
  if its bounds are literals (or names of literals) and it runs at least once.
  A DMA started in a region is waited for in it, and a buffer, semaphore or
  DMA declared outside a loop or branch cannot be moved inside it: declare it
  inside (the scratch is still allocated once per kernel).
- Not supported: `while`, `loop`, `break`, `continue`, `return`, `if let`,
  labels, mutable masks and booleans, and `match` on anything but `i32`.

The kernel builder rejects code whose memory the conservative checker cannot
follow, so loop bounds must reduce to constants for it (they do in this
gridless form) and its bounded-analysis budget applies.

## Explicit HBM ↔ VMEM copies

```rust
#[tpu_dsl::module]
mod memory {
    use tpu_dsl::device::*;
    #[entry]
    pub fn double<T: Arithmetic, const R: usize, const C: usize>(
        x: &Hbm<T,R,C>, out: &mut Hbm<T,R,C>,
    ) {
        let buffer = vmem::<T,R,C>();
        let semaphore = semaphore();
        let incoming = copy_in(x, buffer, semaphore);
        let (mut buffer, semaphore) = wait(incoming);
        let x = load(&buffer);
        store(&mut buffer, x + x);
        let outgoing = copy_out(buffer, out, semaphore);
        let (_, _) = wait(outgoing);
    }
}
let kernel = memory::double::<f32,16,128>()?;
# Ok::<(), tpu_dsl::KernelError>(())
```

A DMA consumes its VMEM buffer and semaphore, and retains the HBM borrow until
`wait`. Fresh scratch is uninitialized; a whole store or a completed incoming
DMA initializes it. All transfers must be waited for, including outgoing
ones. Rust checks moves and borrows in the preserved device functions; the
lowering also checks initialization, missing waits and written outputs, and
the generated kernel enables the existing conservative memory checker.
There are no automatic waits hidden in destructors.

Device functions are a restricted Rust subset that produces TPU IR. Public
types in `device` are uninhabited witnesses, not CPU implementations or
physical-allocation proofs. Unsupported expressions, arbitrary CPU calls,
recursion, imports other than `use tpu_dsl::device::*`, and arbitrary structs
or traits are rejected. Helpers take and return values; memory helpers are
not implemented yet. Documentation comments on the module and its functions
are kept. The preserved `__TPU_SOURCE` is pre-expansion token text,
without guaranteed original comments/spacing. See [the design](../../docs/tpu-dsl-design.md).

`cargo run -p tpu-dsl --example tpu_dsl` emits the VMEM example; `-- --hbm`,
`-- --loop`, `-- --mxu` and `-- --control` select the DMA, carried-loop, bf16
MXU and loop / `match` / `select` examples. `-- --literal` emits
scalar-literal arithmetic and compound assignments. Add `--run` for the
numerical checks (all but MXU) using `TPU_LIBRARY_PATH`. These examples have
not yet been run on a physical TPU. `tests/control_flow.rs` runs the emitted
Mosaic of loops, conditionals and `match` on uniform arrays with a small
interpreter. `bash scripts/verify-dsl.sh` checks the six typed, twelve kiln
and three legacy examples with the local real Mosaic dialect verifier, without
loading a model.

Formal proofs are checked separately by `formal/check-compiler.sh`. The Rust
compiler/runtime does not start Lean. The existing certificate extractor
covers the older arithmetic/helper subset, not this new typed/generic/DMA
syntax; its proof must not be extended to those features by assumption.

## Legacy whole-array syntax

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
