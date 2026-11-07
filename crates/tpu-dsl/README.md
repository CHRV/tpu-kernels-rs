# TPU DSL

## Ordinary Rust builder: no procedural macro

`tpu_dsl::kiln` is the preferred interface for ordinary Rust functions,
generics, local structs, traits, scalar parameters and assignments. Its
`Tile<'k,T,R,C>` values are real scoped IR handles, distinct from the macro
frontend's uninhabited types under `device`.

```rust
use tpu_dsl::kiln::{self, Tile};
fn affine<'k>(x: Tile<'k,f32,16,128>, gain: f32) -> Tile<'k,f32,16,128> {
    let mut y = x;
    y *= gain;
    y += 1.0;
    y
}
let kernel = kiln::build("affine", |s| {
    let input = s.input::<f32,16,128>()?;
    let mut out = s.output()?;
    out.store(affine(input.load(), 2.0))?;
    Ok(())
})?;
# Ok::<(), kiln::KernelError>(())
```

`build` runs the supplied Rust function once on the CPU. Declarations and
operators record typed nodes; the resulting graph is lowered through the
existing Mosaic builder with `checked_memory` enabled. There is no captured
AST or witness implementation on this path. Handles are scoped with an
invariant lifetime brand and every cross-handle operation also checks context
identity. Internal recording uses a private `RefCell`, not an ambient raw
thread-local builder. This API does not invoke Lean.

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

Ordinary `for`/`if` and scalar helper arguments execute on the CPU while
constructing the program; loops unroll/specialize IR. This initial no-macro
builder does not yet expose device-side conditionals/loops, grids, slices,
remote ICI operations or dynamic shapes. The backend's numerical behavior,
including integer overflow/division and shift-count preconditions, applies;
Rust CPU overflow/panic checks are not added to the device program. Runtime,
libtpu and physical isolation are outside these construction checks.

`cargo run -p tpu-dsl --example kiln` emits the ordinary-Rust app. Add
`-- --dma`, `-- --integers`, `-- --convert` or `-- --mxu` for memory transfers,
conversion/assignment, exact widening or MXU examples. Add `--run` to execute
against `TPU_LIBRARY_PATH`. The new app's numerical hardware paths have not
yet been run on a TPU. `scripts/verify-dsl.sh` checks all five no-macro,
five typed-macro and three legacy emitted examples without a TPU.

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
Scalar literals are supported directly in expressions, not as separate
scalar locals or general scalar-parameter helpers yet. Shapes and element types must match through function calls
and returns. Concrete dimensions are checked when constructing the kernel;
invalid/overflowing dimensions return `KernelError` before execution.
Tile operations have the Mosaic backend's numerical behavior; the Rust
witness does not add CPU debug-overflow checks, divide-by-zero panics or
guarantees about floating-point rounding on the hardware.

Rust `let` shadowing and mutable tile assignments are supported. A
`for _ in LOWER..UPPER` over nonnegative i32 literals carries assigned outer
mutable tiles through a real Mosaic `scf.for`; its body is not unrolled by
the host. Loop bodies currently support tile bindings and assignments, with
no shadowing of outer names, nested loops, loop-index use, or DMA statements.
The conservative checker also imposes its bounded-analysis budget.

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
or traits are rejected. Helpers take/return tiles; memory helpers are not
implemented yet. The preserved `__TPU_SOURCE` is pre-expansion token text,
without guaranteed original comments/spacing. See [the design](../../docs/tpu-dsl-design.md).

`cargo run -p tpu-dsl --example tpu_dsl` emits the VMEM example; `-- --hbm`,
`-- --loop` and `-- --mxu` select the DMA, carried-loop and bf16 MXU examples.
`-- --literal` emits scalar-literal arithmetic and compound assignments.
Add `--run` for the VMEM, HBM or loop numerical checks using `TPU_LIBRARY_PATH`.
These new examples have not yet been run on a physical TPU.
`bash scripts/verify-dsl.sh` checks all five typed and three legacy examples
with the local real Mosaic dialect verifier, without loading a model.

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
