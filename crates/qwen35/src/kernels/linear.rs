//! Matrix products with a weight matrix in `[out, in]` layout.

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{
    DType, DotOptions, Grid, IndexMap, Kernel, KernelBuilder, KernelError, OperandSpec, Tile,
};
use tpu_types::spec;

/// Largest weight block, in bytes. Mosaic pipelines two of them (two for
/// `swiglu`, four), which must fit the scoped VMEM of the core.
const MAX_BLOCK_BYTES: i64 = 2 << 20;

/// The width of the output block: the widest multiple of 128 that divides
/// `n` and keeps a `[block, k]` `bf16` weight block under
/// [`MAX_BLOCK_BYTES`], or all of `n` when it is narrower than that.
fn block_width(n: i64, k: i64) -> Result<i64, KernelError> {
    let fits = |b: i64| b * k * 2 <= MAX_BLOCK_BYTES;
    if n % 128 != 0 {
        return if fits(n) {
            Ok(n)
        } else {
            Err(KernelError::Shape(format!("no block width for {n} outputs of {k} inputs")))
        };
    }
    (1..=n / 128)
        .rev()
        .map(|m| m * 128)
        .find(|&b| n % b == 0 && fits(b))
        .ok_or_else(|| KernelError::Shape(format!("no block width for {n} outputs of {k} inputs")))
}

fn rows_of_weight() -> IndexMap {
    IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]))
}

fn columns_of_activation() -> IndexMap {
    IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]]))
}

/// `x[rows, k] @ w[n, k].T` in `f32`, plus `residual[rows, n]` when asked.
///
/// Inputs: `x` (`f32`), `w` (`bf16`), and the residual (`f32`) if any.
/// Output: `f32[rows, n]`. `x` is rounded to `bf16` for the product, like
/// the checkpoint's own `bf16` activations. `rows` is a multiple of 16.
pub fn linear(rows: i64, k: i64, n: i64, residual: bool) -> Result<Kernel, KernelError> {
    let bn = block_width(n, k)?;
    let mut builder = Kernel::builder(if residual { "linear_residual" } else { "linear" })
        .grid(Grid::new([n / bn]).semantics([Parallel]))
        .input(OperandSpec::vmem(spec::f32([rows, k])))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], rows_of_weight()));
    if residual {
        builder = builder.input(OperandSpec::blocked(
            spec::f32([rows, n]),
            [rows, bn],
            columns_of_activation(),
        ));
    }
    builder
        .output(OperandSpec::blocked(spec::f32([rows, n]), [rows, bn], columns_of_activation()))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let w = b.load(&args.input(1)?)?;
            let mut y = project(b, x, w)?;
            if residual {
                let r = b.load(&args.input(2)?)?;
                y = b.add(y, r)?;
            }
            b.store(&args.output(0)?, y)
        })
}

/// `silu(x @ gate.T) * (x @ up.T)`: the gated MLP up-projection.
///
/// Inputs: `x` (`f32[rows, k]`), `gate` and `up` (`bf16[n, k]`). Output:
/// `f32[rows, n]`.
pub fn swiglu(rows: i64, k: i64, n: i64) -> Result<Kernel, KernelError> {
    // Two weight blocks per step: half the width of a plain product.
    let bn = block_width(n, 2 * k)?;
    Kernel::builder("swiglu")
        .grid(Grid::new([n / bn]).semantics([Parallel]))
        .input(OperandSpec::vmem(spec::f32([rows, k])))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], rows_of_weight()))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], rows_of_weight()))
        .output(OperandSpec::blocked(spec::f32([rows, n]), [rows, bn], columns_of_activation()))
        .build(|b, args| {
            let x = b.load(&args.input(0)?)?;
            let gate_w = b.load(&args.input(1)?)?;
            let up_w = b.load(&args.input(2)?)?;
            let gate = project(b, x, gate_w)?;
            let up = project(b, x, up_w)?;
            let silu = silu(b, gate)?;
            let y = b.mul(silu, up)?;
            b.store(&args.output(0)?, y)
        })
}

/// `x @ w.T` with `x` rounded to `bf16`, accumulated in `f32`.
fn project(b: &mut KernelBuilder<'_>, x: Tile, w: Tile) -> Result<Tile, KernelError> {
    let x = b.cast(x, DType::BF16)?;
    b.dot_with(x, w, DotOptions { transpose_rhs: true, ..DotOptions::default() })
}

/// `x * sigmoid(x)`.
pub(crate) fn silu(b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
    let negated = b.neg(x)?;
    let exp = b.exp(negated)?;
    let one = b.splat(1.0, x)?;
    let denominator = b.add(one, exp)?;
    b.div(x, denominator)
}

/// `1 / (1 + exp(-x))`.
pub(crate) fn sigmoid(b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
    let negated = b.neg(x)?;
    let exp = b.exp(negated)?;
    let one = b.splat(1.0, x)?;
    let denominator = b.add(one, exp)?;
    b.div(one, denominator)
}
