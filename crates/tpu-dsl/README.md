# TPU DSL

## Kiln: kernels as Rust functions

`tpu_dsl::kiln` is the preferred interface: ordinary Rust functions,
generics, structs, traits, scalar parameters and assignments. Its
`Tile<'k,T,R,C>` and `Scalar<'k,T>` values are real scoped IR handles,
distinct from the typed macro frontend's uninhabited types under `device`.

```rust
use tpu_dsl::kiln::{self, Scalar, Tile};

fn affine<'k>(x: Tile<'k, f32, 16, 128>, gain: f32) -> Tile<'k, f32, 16, 128> {
    x * gain + 1.0
}

#[kiln::kernel]
fn rounds(x: &Input<f32, 16, 128>, out: &mut Output<f32, 16, 128>, gain: f32) {
    let x = x.load();
    let mut y = x;
    let mut odd = Scalar::from(0);
    for i in 0..6 {               // scf.for; `i` is a Scalar<i32>
        if i % 2 == 0 {           // a Scalar<bool>: scf.if
            y = affine(y, gain);
        } else {
            odd += 1;             // `y` and `odd` are carried
        }
    }
    while odd < 7 {               // scf.while
        y += x;
        odd += 2;
    }
    #[unroll]                     // a Rust loop: two copies of the body
    for _ in 0..2 {
        y *= 0.5;
    }
    let y = if gain > 1.0 { y } else { -y }; // a bool: decided now
    out.store(y)?;
}

let kernel = rounds(2.0)?;
# Ok::<(), kiln::KernelError>(())
```

`#[kiln::kernel]` turns the function into one returning
`kiln::Result<kiln::Kernel>`. Operand parameters (`&Input<T, R, C>`, `&mut
Output<T, R, C>`, `&HbmInput`, `&mut HbmOutput`, `Buffer`, `Semaphore`, and
`&Scope` for scratch and constants) become the kernel's operands in order;
the other parameters (`gain` above) stay parameters of the function. The body
runs once on the CPU: tile and scalar operations record device operations.

- `for` over `a..b`, `a..=b` or `(a..b).step_by(s)` is an `scf.for` and
  `while` an `scf.while`, recorded once, unless `#[unroll]` is written above
  them: then they are Rust loops, run while the kernel is built. A `for` over
  anything else (a slice of layers) and every `loop` need `#[unroll]`. A
  device loop carries the outer variables its body assigns; they must be
  tiles or `Scalar<i32>` / `Scalar<f32>` (start a counter as
  `Scalar::from(0)`), and the body cannot `break` or `return`.
- `if` follows the type of its condition: a `bool` picks the branch while
  building, a `Scalar<bool>` records both arms in an `scf.if` that yields
  the variables they assign and the branch's value. Scalars made from Rust
  values are folded, so conditions on them are decided while building.
- `match` on literals, ranges, `|`, `_`, names and guards is the chain of
  `if`s it means (a device integer gives `scf.if`s); it ends with a `_` or a
  name. A `match` on an enum is a Rust `match`.
- `<`, `==`, `&&`, `||` give a `bool` on Rust values and a `Scalar<bool>` when
  a side is a device scalar. `as` keeps its Rust meaning; device scalars
  convert with `to_f32` / `to_i32`.

A helper is an ordinary Rust function on tiles and scalars, recorded where it
is called (Mosaic has no calls). Marked `#[kiln::function]`, its body is
rewritten like a kernel's, so its loops and branches can run on the TPU; it
then returns a `kiln::Result` and callers write `f(..)?`:

```rust,ignore
#[kiln::function]
fn power<'k>(x: Tile<'k, f32, 8, 128>, n: Scalar<'k, i32>) -> kiln::Result<Tile<'k, f32, 8, 128>> {
    let mut y = x;
    for _ in 1..n {               // scf.for when `n` is computed on the TPU
        y *= x;
    }
    Ok(if n == 0 { x * 0.0 + 1.0 } else { y })
}
// In a kernel: `for i in 0..4 { acc += power(x, i)?; }`
```

Its device loops take the build scope from its tile, scalar, operand or
`&Scope` parameters, else from their bounds or carried values; a loop with
none of them (only known scalars) is an error when the kernel is built.
Separate kernels are chained into one program with `Graph` (`tpu-runtime`).

Regions are checked when the kernel is built: a DMA started in a loop or
branch must be waited for in it; a write counts after a device `if` when both
arms make it, after a loop when its known bounds make it run at least once;
a value computed in a region and smuggled out (pushed into a `Vec`) is an
error. Both arms of a device `if` run while building, so effects on Rust
values (printing, pushing) happen for both.

Underneath, `kiln::build(name, |s| ...)` runs a closure with a fresh `Scope`
(`s.input()`, `s.output()`, `s.vmem()`...); declarations and operators record
typed nodes, and the graph is lowered through the `tpu-kernel` builder with
`checked_memory` enabled. Handles are scoped with an invariant lifetime brand
and every cross-handle operation also checks context identity. Internal
recording uses a private `RefCell`, not an ambient raw thread-local builder.
This API does not invoke Lean.

`let`, `let mut`, shadowing, `=`, tuple/destructuring assignments, ordinary
functions/returns, const/type generics, traits and where clauses use Rust's
own semantics. Floating and i32 tiles support `+ - * /` and their compound
assignments. i32 also supports `% & | ^ << >>`, their assignments and `!`.
Assignments rebind value descriptors; `.store(value)` writes a whole memory
allocation. A local variable's type/shape cannot change on assignment; use
an explicit conversion and a new/shadowed binding when changing its type.

```rust,ignore
let narrow = input.load().cast::<i8>();
let mut x: Tile<'_,i32,16,128> = narrow.into();
x += 10;
x %= 7;
x &= 31;
x <<= 1;
let float = x.cast::<f32>();
output.store(float)?;
```

`.cast::<U>()` emits the backend's numerical conversion and preserves the
shape. The standard `From`/`Into` traits cover bf16→f32, i8/u8→i32 and
i8/u8→f32, in addition to Rust's identity conversion. Narrowing/possibly lossy
conversions stay explicit. Rust cannot overload `as` for custom tile objects.
`s.zeros::<T,R,C>()` and `s.full::<T,R,C>(scalar)` construct complete tiles;
the scalar must match the element family (f32 for floats, matching integer
types for integer storage).

`input`/`output` declare whole VMEM operands. Only the input exposes `load`;
the exclusive output exposes `store`. `hbm_input`/`hbm_output` use explicit
local DMAs. `vmem` creates uninitialized owned scratch, whose `load()` returns
an error until a whole store or completed incoming DMA initializes it.
Buffers and semaphores are not cloneable. `copy_in`/`copy_out` consume them
and retain the HBM borrow; the descriptor's `.wait()` records a device wait
and returns both. Pending transfers are tracked independently of descriptor
destruction, so dropping/forgetting a DMA still rejects the build. All declared
outputs must be initialized. No physical device work starts during recording.

Grids, slices, remote ICI operations and dynamic shapes are not exposed yet.
The backend's numerical behavior, including integer overflow/division and
shift-count preconditions, applies; Rust CPU overflow/panic checks are not
added to the device program (scalars known while building are folded with
the TPU's wrapping rules). Runtime, libtpu and physical isolation are
outside these construction checks.

`cargo run -p tpu-dsl --example kiln` emits a straight-line kernel. Add
`-- --dma`, `-- --integers`, `-- --convert` or `-- --mxu` for memory transfers,
conversion/assignment, exact widening or MXU examples. Add `--run` to execute
against `TPU_LIBRARY_PATH`. `--example kiln_tour NAME` prints one of the
control-flow kernels (`layers`, `loops`, `branches`, `while`, `match`,
`chunks`, `helpers`), and `kiln_tour --run` runs them all against Rust;
`tests/kiln_control.rs` runs their Mosaic on uniform arrays. These numerical
hardware paths have not yet been run on a TPU. `scripts/verify-dsl.sh`
checks the kiln, kiln_tour, typed-macro and legacy emitted examples without
a TPU.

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
  booleans or masks.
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
