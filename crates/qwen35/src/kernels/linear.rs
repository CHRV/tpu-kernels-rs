//! Matrix products with a weight matrix in `[out, in]` layout.

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{
    Comparison, ContractPrecision, DType, DotOptions, Grid, IndexMap, Kernel, KernelBuilder,
    KernelError, OperandSpec, Tile,
};
use tpu_types::spec;

/// Largest weight block, in bytes. Mosaic pipelines two of them (two for
/// `swiglu`, four), which must fit the scoped VMEM of the core.
const MAX_BLOCK_BYTES: i64 = 2 << 20;

/// Rows of an activation block when there are more rows than this.
const ROW_BLOCK: i64 = 128;

/// The width of the output block: the widest multiple of 128 that divides
/// `n` and keeps a `[block, k]` weight block of `bytes` bytes per weight
/// under [`MAX_BLOCK_BYTES`] (128 if none does), or all of `n` when it is
/// narrower than that.
fn block_width_for(n: i64, k: i64, bytes: i64) -> Result<i64, KernelError> {
    let fits = |b: i64| b * k * bytes <= MAX_BLOCK_BYTES;
    if n % 128 != 0 {
        return if fits(n) {
            Ok(n)
        } else {
            Err(KernelError::Shape(format!("no block width for {n} outputs of {k} inputs")))
        };
    }
    Ok((1..=n / 128).rev().map(|m| m * 128).find(|&b| n % b == 0 && fits(b)).unwrap_or(128))
}

fn block_width(n: i64, k: i64) -> Result<i64, KernelError> {
    block_width_for(n, k, 2)
}

fn rows_of_weight() -> IndexMap {
    IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]))
}

fn columns_of_activation() -> IndexMap {
    IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]]))
}

/// The function [`linear_with`] applies to `x @ w.T + bias`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Activation {
    /// None.
    #[default]
    Identity,
    /// `x * Φ(x)` with the exact normal CDF (`nn.GELU()`), through an
    /// approximation of `erf` within 1.5e-7.
    Gelu,
    /// The `tanh` approximation of GELU (`gelu_pytorch_tanh`).
    GeluTanh,
}

/// What [`linear_with`] computes around the product `x @ w.T`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearOptions {
    /// Adds a bias input, `f32[1, n]`.
    pub bias: bool,
    /// Applied after the bias.
    pub activation: Activation,
    /// Adds a residual input, `f32[rows, n]`, last.
    pub residual: bool,
    /// Keeps `x` in `f32` and multiplies at full `f32` precision (`bf16`
    /// weights are exact in `f32`), like a `float32` model; otherwise `x` is
    /// rounded to `bf16`.
    pub precise: bool,
}

/// `activation(x[rows, k] @ w[n, k].T + bias) + residual`, each part as
/// `options` asks.
///
/// Inputs, in order: `x` (`f32`), `w` (`bf16`), the bias (`f32[1, n]`) and
/// the residual (`f32[rows, n]`) if any. Output: `f32[rows, n]`. `rows` is a
/// multiple of 16; above 128 rows, a multiple of 128, read 128 at a time.
pub fn linear_with(
    rows: i64,
    k: i64,
    n: i64,
    options: LinearOptions,
) -> Result<Kernel, KernelError> {
    let bn = block_width_for(n, k, if options.precise { 6 } else { 2 })?;
    let rb = if rows > ROW_BLOCK { ROW_BLOCK } else { rows };
    if rows % rb != 0 {
        return Err(KernelError::Shape(format!("{rows} rows are not blocks of {ROW_BLOCK}")));
    }
    // With row blocks the grid is (row block, column block); otherwise only
    // the column blocks, as before.
    let row_blocks = rows / rb;
    let column = if row_blocks > 1 { 1 } else { 0 };
    let x_map = move || {
        IndexMap::new(move |ib, grid| {
            let row = if column == 1 { grid[0] } else { ib.constant(0) };
            Ok(vec![row, ib.constant(0)])
        })
    };
    let w_map = move || IndexMap::new(move |ib, grid| Ok(vec![grid[column], ib.constant(0)]));
    let bias_map = move || IndexMap::new(move |ib, grid| Ok(vec![ib.constant(0), grid[column]]));
    let out_map = move || {
        IndexMap::new(move |ib, grid| {
            let row = if column == 1 { grid[0] } else { ib.constant(0) };
            Ok(vec![row, grid[column]])
        })
    };
    let grid = if row_blocks > 1 {
        Grid::new([row_blocks, n / bn]).semantics([Parallel, Parallel])
    } else {
        Grid::new([n / bn]).semantics([Parallel])
    };
    let mut builder = Kernel::builder("linear")
        .grid(grid)
        .input(OperandSpec::blocked(spec::f32([rows, k]), [rb, k], x_map()))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], w_map()));
    if options.bias {
        builder = builder.input(OperandSpec::blocked(spec::f32([1, n]), [1, bn], bias_map()));
    }
    if options.residual {
        builder = builder.input(OperandSpec::blocked(spec::f32([rows, n]), [rb, bn], out_map()));
    }
    builder.output(OperandSpec::blocked(spec::f32([rows, n]), [rb, bn], out_map())).build(
        move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let w = b.load(&args.input(1)?)?;
            let mut y = if options.precise {
                let w = b.cast(w, DType::F32)?;
                let precise = DotOptions {
                    transpose_rhs: true,
                    precision: Some(ContractPrecision::Fp32),
                    ..DotOptions::default()
                };
                b.dot_with(x, w, precise)?
            } else {
                project(b, x, w)?
            };
            let mut next = 2;
            if options.bias {
                let bias = b.load(&args.input(next)?)?;
                let bias = b.broadcast_to(bias, &[rb, bn])?;
                y = b.add(y, bias)?;
                next += 1;
            }
            y = match options.activation {
                Activation::Identity => y,
                Activation::Gelu => gelu(b, y)?,
                Activation::GeluTanh => gelu_tanh(b, y)?,
            };
            if options.residual {
                let r = b.load(&args.input(next)?)?;
                y = b.add(y, r)?;
            }
            b.store(&args.output(0)?, y)
        },
    )
}

/// `x * Φ(x)`, `Φ` the normal CDF, with `erf` from Abramowitz and Stegun
/// 7.1.26 (absolute error below 1.5e-7).
fn gelu(b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
    let scaled = b.splat(std::f64::consts::FRAC_1_SQRT_2, x)?;
    let u = b.mul(x, scaled)?;
    let z = b.abs(u)?;
    let p = b.splat(0.327_591_1, z)?;
    let one = b.splat(1.0, z)?;
    let pz = b.mul(p, z)?;
    let denominator = b.add(one, pz)?;
    let t = b.div(one, denominator)?;
    let mut poly = b.splat(1.061_405_429, t)?;
    for coefficient in [-1.453_152_027, 1.421_413_741, -0.284_496_736, 0.254_829_592] {
        let product = b.mul(poly, t)?;
        let c = b.splat(coefficient, t)?;
        poly = b.add(product, c)?;
    }
    poly = b.mul(poly, t)?;
    let square = b.mul(z, z)?;
    let negated = b.neg(square)?;
    let decay = b.exp(negated)?;
    let tail = b.mul(poly, decay)?;
    let erf_abs = b.sub(one, tail)?;
    let zero = b.splat(0.0, u)?;
    let negative = b.compare_tiles(u, Comparison::Lt, zero)?;
    let flipped = b.neg(erf_abs)?;
    let erf = b.select_tiles(negative, flipped, erf_abs)?;
    let cdf = b.add(one, erf)?;
    let half = b.splat(0.5, x)?;
    let cdf = b.mul(cdf, half)?;
    b.mul(x, cdf)
}

/// `0.5 x (1 + tanh(sqrt(2 / π) (x + 0.044715 x^3)))`.
fn gelu_tanh(b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
    let cube = b.mul(x, x)?;
    let cube = b.mul(cube, x)?;
    let c = b.splat(0.044_715, x)?;
    let cube = b.mul(cube, c)?;
    let inner = b.add(x, cube)?;
    let scale = b.splat((2.0 / std::f64::consts::PI).sqrt(), x)?;
    let inner = b.mul(inner, scale)?;
    let tanh = b.tanh(inner)?;
    let one = b.splat(1.0, x)?;
    let sum = b.add(one, tanh)?;
    let half = b.splat(0.5, x)?;
    let half_x = b.mul(x, half)?;
    b.mul(half_x, sum)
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
