//! Matrix products with a weight matrix in `[out, in]` layout.

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{
    Comparison, ContractPrecision, DType, DotOptions, Grid, IndexMap, Ix, Kernel, KernelBuilder,
    KernelError, OperandSpec, Tile,
};
use tpu_types::{TensorSpec, spec};

use super::Numerics;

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearOptions {
    /// Adds a bias input, `f32[1, n]`.
    pub bias: bool,
    /// Applied after the bias.
    pub activation: Activation,
    /// Adds a residual input, `[rows, n]`, last.
    pub residual: bool,
    /// Keeps `x` in `f32` and multiplies at full `f32` precision (`bf16`
    /// weights are exact in `f32`), like a `float32` model; otherwise `x` is
    /// rounded to `bf16`. Only for `f32` activations.
    pub precise: bool,
    /// The type of `x`, the residual and the output.
    pub numerics: Numerics,
}

impl Default for LinearOptions {
    fn default() -> Self {
        Self {
            bias: false,
            activation: Activation::Identity,
            residual: false,
            precise: false,
            numerics: Numerics::F32,
        }
    }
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
    if options.precise && options.numerics != Numerics::F32 {
        return Err(KernelError::Operand("a precise product needs f32 activations".into()));
    }
    let act = |dims: [i64; 2]| options.numerics.spec(dims);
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
        .input(OperandSpec::blocked(act([rows, k]), [rb, k], x_map()))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], w_map()));
    if options.bias {
        builder = builder.input(OperandSpec::blocked(spec::f32([1, n]), [1, bn], bias_map()));
    }
    if options.residual {
        builder = builder.input(OperandSpec::blocked(act([rows, n]), [rb, bn], out_map()));
    }
    builder.output(OperandSpec::blocked(act([rows, n]), [rb, bn], out_map())).build(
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
                let r = b.cast(r, DType::F32)?;
                y = b.add(y, r)?;
            }
            let y = b.cast(y, options.numerics.dtype())?;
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

/// `x[rows, k] @ w[n, k].T`, accumulated in `f32`, plus `residual[rows, n]`
/// when asked.
///
/// Inputs: `x`, `w` (`bf16`), and the residual if any; activations of the
/// `numerics` type. Output: `[rows, n]`. `x` is rounded to `bf16` for the
/// product, like the checkpoint's own `bf16` activations. `rows` is a
/// multiple of 16.
pub fn linear(
    rows: i64,
    k: i64,
    n: i64,
    residual: bool,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    let bn = block_width(n, k)?;
    let mut builder = Kernel::builder(if residual { "linear_residual" } else { "linear" })
        .grid(Grid::new([n / bn]).semantics([Parallel]))
        .input(OperandSpec::vmem(numerics.spec([rows, k])))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], rows_of_weight()));
    if residual {
        builder = builder.input(OperandSpec::blocked(
            numerics.spec([rows, n]),
            [rows, bn],
            columns_of_activation(),
        ));
    }
    builder
        .output(OperandSpec::blocked(numerics.spec([rows, n]), [rows, bn], columns_of_activation()))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let w = b.load(&args.input(1)?)?;
            let mut y = project(b, x, w)?;
            if residual {
                let r = b.load(&args.input(2)?)?;
                let r = b.cast(r, DType::F32)?;
                y = b.add(y, r)?;
            }
            let y = b.cast(y, numerics.dtype())?;
            b.store(&args.output(0)?, y)
        })
}

/// [`linear`] without the residual and with an `f32` output: one core's
/// part of a product split over cores along `k` (its rows of `x`'s inputs),
/// which the cores then add up in `f32`.
pub fn linear_partial(
    rows: i64,
    k: i64,
    n: i64,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    let bn = block_width(n, k)?;
    Kernel::builder("linear_partial")
        .grid(Grid::new([n / bn]).semantics([Parallel]))
        .input(OperandSpec::vmem(numerics.spec([rows, k])))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], rows_of_weight()))
        .output(OperandSpec::blocked(spec::f32([rows, n]), [rows, bn], columns_of_activation()))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let w = b.load(&args.input(1)?)?;
            let y = project(b, x, w)?;
            b.store(&args.output(0)?, y)
        })
}

/// `silu(x @ gate.T) * (x @ up.T)`: the gated MLP up-projection.
///
/// Inputs: `x` (`[rows, k]`), `gate` and `up` (`bf16[n, k]`). Output:
/// `[rows, n]`; activations of the `numerics` type.
pub fn swiglu(rows: i64, k: i64, n: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    // Two weight blocks per step: half the width of a plain product.
    let bn = block_width(n, 2 * k)?;
    Kernel::builder("swiglu")
        .grid(Grid::new([n / bn]).semantics([Parallel]))
        .input(OperandSpec::vmem(numerics.spec([rows, k])))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], rows_of_weight()))
        .input(OperandSpec::blocked(spec::bf16([n, k]), [bn, k], rows_of_weight()))
        .output(OperandSpec::blocked(numerics.spec([rows, n]), [rows, bn], columns_of_activation()))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let gate_w = b.load(&args.input(1)?)?;
            let up_w = b.load(&args.input(2)?)?;
            let gate = project(b, x, gate_w)?;
            let up = project(b, x, up_w)?;
            let silu = silu(b, gate)?;
            let y = b.mul(silu, up)?;
            let y = b.cast(y, numerics.dtype())?;
            b.store(&args.output(0)?, y)
        })
}

/// Weights of an int4 matrix packed in an `s32`: [`INT4_PER_WORD`] of them.
pub const INT4_PER_WORD: i64 = 8;

/// The widest output block of an int4 product: a multiple of 128 that
/// divides `n`, at most 512 columns (the dequantized slices are `f32[k / 8,
/// block]` temporaries), and packed weights within [`MAX_BLOCK_BYTES`].
fn int4_block_width(n: i64, k: i64) -> Result<i64, KernelError> {
    [512, 384, 256, 128]
        .into_iter()
        .find(|&b| n % b == 0 && k / INT4_PER_WORD * b * 4 <= MAX_BLOCK_BYTES)
        .ok_or_else(|| KernelError::Shape(format!("no int4 block for {n} outputs of {k} inputs")))
}

/// Rows of `k` an int4 product unpacks at a time: a lane tile, or a group
/// when groups are larger.
fn int4_window(group: i64) -> i64 {
    group.max(128)
}

fn check_int4(k: i64, group: i64) -> Result<(), KernelError> {
    let slice = k / INT4_PER_WORD;
    let window = int4_window(group);
    if k % INT4_PER_WORD != 0 || group % 8 != 0 || window % group != 0 || slice % window != 0 {
        return Err(KernelError::Shape(format!(
            "int4 weights of {k} inputs in groups of {group}: need k / 8 a multiple of \
             {window} and groups of whole tiles"
        )));
    }
    Ok(())
}

/// The packed int4 weights of a `[k, n]` matrix, and their scales: what
/// [`linear_int4`] and [`swiglu_int4`] take for each matrix.
///
/// `packed` is `s32[k / 8, block]`: bits `4j..4j + 4` of row `i` hold the
/// signed weight of input `j * k / 8 + i` (slice `j` of the inputs), so
/// that each nibble is a contiguous slice of `k`. `scales` is `[k / group,
/// block]` of the `scales` type (`f32` or `bf16`), one per group of `group`
/// inputs and output.
fn int4_operands(k: i64, n: i64, bn: i64, group: i64, scales: DType) -> [OperandSpec; 2] {
    let scales = TensorSpec::new(scales, vec![k / group, n]);
    [
        OperandSpec::blocked(
            spec::s32([k / INT4_PER_WORD, n]),
            [k / INT4_PER_WORD, bn],
            columns_of_activation(),
        ),
        OperandSpec::blocked(scales, [k / group, bn], columns_of_activation()),
    ]
}

/// `x @ w` for an int4 `w` given as [`int4_operands`], read from VMEM a
/// window of [`int4_window`] rows at a time (so that no temporary is larger
/// than `f32[window, block]`): each of the eight nibbles of a window is
/// unpacked (a shift left then an arithmetic shift right leave the signed
/// value) and multiplied with its part of `x` (rounded to `bf16`), scaled as
/// [`scaled_product`] does; accumulated in `f32`.
fn project_int4(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    packed: &tpu_kernel::Ref,
    scales: &tpu_kernel::Ref,
    group: i64,
) -> Result<Tile, KernelError> {
    project_int4_with(b, x, packed, scales, group, false)
}

fn project_int4_with(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    packed: &tpu_kernel::Ref,
    scales: &tpu_kernel::Ref,
    group: i64,
    reconstruct: bool,
) -> Result<Tile, KernelError> {
    let x = b.cast(x, DType::BF16)?;
    let (rows, k) = (b.dims(x)[0], b.dims(x)[1]);
    let slice = k / INT4_PER_WORD;
    let window = int4_window(group);
    let groups = window / group;
    let mut acc = None;
    for t in 0..slice / window {
        let words = b.load(&packed.at([Ix::ds((t * window) as i32, window), Ix::All]))?;
        for j in 0..INT4_PER_WORD {
            let up = b.splat((28 - 4 * j) as f64, words)?;
            let down = b.splat(28.0, words)?;
            let raised = b.shift_left(words, up)?;
            let weights = b.shift_right(raised, down)?;
            let weights = b.cast(weights, DType::F32)?;
            let first = j * slice + t * window;
            let rows_of_scales = [Ix::ds((first / group) as i32, groups), Ix::All];
            let window_scales = b.load(&scales.at(rows_of_scales))?;
            let window_scales = b.cast(window_scales, DType::F32)?;
            let part = b.slice(x, &[0, first], &[rows, window])?;
            let product = if reconstruct {
                let mut rows_of_scales = Vec::new();
                for g in 0..groups {
                    let row = b.slice(window_scales, &[g, 0], &[1, b.dims(window_scales)[1]])?;
                    rows_of_scales.push(b.broadcast_to(row, &[group, b.dims(window_scales)[1]])?);
                }
                let scales = b.concatenate(&rows_of_scales, 0)?;
                let weights = b.mul(weights, scales)?;
                let weights = b.cast(weights, DType::BF16)?;
                b.dot(part, weights)?
            } else {
                scaled_product(b, part, weights, window_scales, group)?
            };
            acc = Some(match acc {
                Some(acc) => b.add(acc, product)?,
                None => product,
            });
        }
    }
    acc.ok_or_else(|| KernelError::Shape("an int4 product with no inputs".to_owned()))
}

/// `part @ (weights * scales)` for one window of int4 `weights` (`f32[window,
/// width]`, the integers), with `scales` (`f32[window / group, width]`) per
/// group of `group` rows, accumulated in `f32`. With one group per window
/// (groups of 128 or more), the integers go to the MXU as they are (exact in
/// `bf16`) and the scales multiply the product, `rows` values per column
/// instead of `window`; smaller groups scale each weight, rounded to `bf16`.
fn scaled_product(
    b: &mut KernelBuilder<'_>,
    part: Tile,
    weights: Tile,
    scales: Tile,
    group: i64,
) -> Result<Tile, KernelError> {
    let (rows, width) = (b.dims(part)[0], b.dims(weights)[1]);
    let groups = b.dims(scales)[0];
    if groups == 1 {
        let weights = b.cast(weights, DType::BF16)?;
        let product = b.dot(part, weights)?;
        let scales = b.broadcast_to(scales, &[rows, width])?;
        return b.mul(product, scales);
    }
    let mut spread = Vec::new();
    for g in 0..groups {
        let row = b.slice(scales, &[g, 0], &[1, width])?;
        spread.push(b.broadcast_to(row, &[group, width])?);
    }
    let spread = b.concatenate(&spread, 0)?;
    let weights = b.mul(weights, spread)?;
    let weights = b.cast(weights, DType::BF16)?;
    b.dot(part, weights)
}

/// Packs int4 weights `q` (`[k, n]`, row-major, each in `-8..8`) the way
/// [`linear_int4`] reads them: `s32[k / 8, n]`, the weight of input `j * k /
/// 8 + i` in bits `4j..4j + 4` of row `i`.
pub fn pack_int4(q: &[i8], k: usize, n: usize) -> Vec<i32> {
    let slice = k / INT4_PER_WORD as usize;
    let mut packed = vec![0i32; slice * n];
    for (index, &value) in q.iter().enumerate().take(k * n) {
        let (input, output) = (index / n, index % n);
        let (j, i) = (input / slice, input % slice);
        // The nibble's two's complement; `as u32` keeps its four low bits.
        let nibble = (i32::from(value) & 0xF) as u32;
        packed[i * n + output] |= (nibble << (4 * j)) as i32;
    }
    packed
}

/// [`linear`] with an int4 weight matrix (W4A16): `x[rows, k] @ w[k, n]`
/// plus `residual[rows, n]` when asked, `w[i, o] = q[i, o] * scale[i /
/// group, o]` with `q` in `-8..8`.
///
/// Inputs: `x`, `packed` (`s32[k / 8, n]`) and `scales` (`[k / group, n]`,
/// `f32` or `bf16`) as described in [`int4_operands`], and the residual if
/// any.
/// Output: `[rows, n]`, of the `numerics` type.
pub fn linear_int4(
    rows: i64,
    k: i64,
    n: i64,
    (group, scales): (i64, DType),
    residual: bool,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    linear_int4_with(rows, k, n, (group, scales), residual, numerics, false)
}

/// W4A16 with an explicit dequantized-weight boundary. When `reconstruct`
/// is true each saved int4 integer is multiplied by its saved scale and
/// rounded to bf16 BEFORE the MXU product; no scale is factored out of a dot.
/// This changes no packed integers or scale values and performs no requantization.
pub fn linear_int4_with(
    rows: i64,
    k: i64,
    n: i64,
    (group, scales): (i64, DType),
    residual: bool,
    numerics: Numerics,
    reconstruct: bool,
) -> Result<Kernel, KernelError> {
    check_int4(k, group)?;
    let bn = int4_block_width(n, k)?;
    let [packed, scales] = int4_operands(k, n, bn, group, scales);
    let name = if residual { "linear_int4_residual" } else { "linear_int4" };
    let mut builder = Kernel::builder(name)
        .grid(Grid::new([n / bn]).semantics([Parallel]))
        .input(OperandSpec::vmem(numerics.spec([rows, k])))
        .input(packed)
        .input(scales);
    if residual {
        builder = builder.input(OperandSpec::blocked(
            numerics.spec([rows, n]),
            [rows, bn],
            columns_of_activation(),
        ));
    }
    builder
        .output(OperandSpec::blocked(numerics.spec([rows, n]), [rows, bn], columns_of_activation()))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let (packed, scales) = (args.input(1)?, args.input(2)?);
            let mut y = project_int4_with(b, x, &packed, &scales, group, reconstruct)?;
            if residual {
                let r = b.load(&args.input(3)?)?;
                let r = b.cast(r, DType::F32)?;
                y = b.add(y, r)?;
            }
            let y = b.cast(y, numerics.dtype())?;
            b.store(&args.output(0)?, y)
        })
}

/// Outputs of a block of [`linear_int4_partial`]: eight slices of 128, one
/// per nibble of its packed words.
pub const INT4_OUTPUT_BLOCK: i64 = INT4_PER_WORD * 128;

/// Packs int4 weights `q` (`[k, n]`, row-major, each in `-8..8`) the way
/// [`linear_int4_partial`] reads them, eight outputs per `s32`: `s32[k, n /
/// 8]`, where column `128 b + c` of row `i` holds in bits `4j..4j + 4` the
/// weight of input `i` and output `1024 b + 128 j + c`. `n` is a multiple of
/// [`INT4_OUTPUT_BLOCK`].
pub fn pack_int4_outputs(q: &[i8], k: usize, n: usize) -> Vec<i32> {
    let (block, lanes) = (INT4_OUTPUT_BLOCK as usize, 128);
    let columns = n / INT4_PER_WORD as usize;
    let mut packed = vec![0i32; k * columns];
    for (index, &value) in q.iter().enumerate().take(k * n) {
        let (input, output) = (index / n, index % n);
        let (b, within) = (output / block, output % block);
        let (j, c) = (within / lanes, within % lanes);
        let nibble = (i32::from(value) & 0xF) as u32;
        packed[input * columns + b * lanes + c] |= (nibble << (4 * j)) as i32;
    }
    packed
}

/// [`linear_partial`] with an int4 weight matrix: `x[rows, k] @ w[k, n]` in
/// `f32`, `w` packed by outputs ([`pack_int4_outputs`]), so that `k` (one
/// core's share of the inputs of a split product: 768 or 2176 for
/// Qwen3.8-27B on eight cores) need only be a multiple of the window of
/// [`project_int4`], not of eight of them.
///
/// Inputs: `x`, `packed` (`s32[k, n / 8]`), `scales` (`[k / group, n]`, `f32`
/// or `bf16`). Output: `f32[rows, n]`. Each grid step makes
/// [`INT4_OUTPUT_BLOCK`] outputs from 128 columns of `packed`: for each
/// window of inputs, the eight nibbles are unpacked and multiplied
/// ([`scaled_product`]) into eight accumulators of 128 outputs.
pub fn linear_int4_partial(
    rows: i64,
    k: i64,
    n: i64,
    (group, scales): (i64, DType),
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    let window = int4_window(group);
    let lanes = 128;
    if n % INT4_OUTPUT_BLOCK != 0 || group % 8 != 0 || window % group != 0 || k % window != 0 {
        return Err(KernelError::Shape(format!(
            "int4 weights of {k} inputs and {n} outputs in groups of {group}: need k a \
             multiple of {window} and n of {INT4_OUTPUT_BLOCK}"
        )));
    }
    if k * lanes * 4 > 2 * MAX_BLOCK_BYTES {
        return Err(KernelError::Shape(format!("{k} int4 inputs are too many for one block")));
    }
    let groups = window / group;
    Kernel::builder("linear_int4_partial")
        .grid(Grid::new([n / INT4_OUTPUT_BLOCK]).semantics([Parallel]))
        .input(OperandSpec::vmem(numerics.spec([rows, k])))
        .input(OperandSpec::blocked(
            spec::s32([k, n / INT4_PER_WORD]),
            [k, lanes],
            columns_of_activation(),
        ))
        .input(OperandSpec::blocked(
            TensorSpec::new(scales, vec![k / group, n]),
            [k / group, INT4_OUTPUT_BLOCK],
            columns_of_activation(),
        ))
        .output(OperandSpec::blocked(
            spec::f32([rows, n]),
            [rows, INT4_OUTPUT_BLOCK],
            columns_of_activation(),
        ))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let x = b.cast(x, DType::BF16)?;
            let (packed, scales) = (args.input(1)?, args.input(2)?);
            let mut acc: Vec<Option<Tile>> = vec![None; INT4_PER_WORD as usize];
            for t in 0..k / window {
                let words = b.load(&packed.at([Ix::ds((t * window) as i32, window), Ix::All]))?;
                let rows_of_scales = [Ix::ds((t * window / group) as i32, groups), Ix::All];
                let window_scales = b.load(&scales.at(rows_of_scales))?;
                let window_scales = b.cast(window_scales, DType::F32)?;
                let part = b.slice(x, &[0, t * window], &[rows, window])?;
                for (j, acc) in acc.iter_mut().enumerate() {
                    let j = j as i64;
                    let up = b.splat((28 - 4 * j) as f64, words)?;
                    let down = b.splat(28.0, words)?;
                    let raised = b.shift_left(words, up)?;
                    let weights = b.shift_right(raised, down)?;
                    let weights = b.cast(weights, DType::F32)?;
                    let these = b.slice(window_scales, &[0, j * lanes], &[groups, lanes])?;
                    let product = scaled_product(b, part, weights, these, group)?;
                    *acc = Some(match *acc {
                        Some(sum) => b.add(sum, product)?,
                        None => product,
                    });
                }
            }
            let parts = acc
                .into_iter()
                .collect::<Option<Vec<Tile>>>()
                .ok_or_else(|| KernelError::Shape("an int4 product with no inputs".to_owned()))?;
            let y = b.concatenate(&parts, 1)?;
            b.store(&args.output(0)?, y)
        })
}

/// [`swiglu`] with int4 `gate` and `up` matrices: `silu(x @ gate) * (x @
/// up)`. Inputs: `x`, then `packed` and `scales` of `gate`, then of `up`
/// ([`int4_operands`]).
pub fn swiglu_int4(
    rows: i64,
    k: i64,
    n: i64,
    (group, scales): (i64, DType),
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    check_int4(k, group)?;
    // Two matrices per step.
    let bn = int4_block_width(n, 2 * k)?;
    let [gate_packed, gate_scales] = int4_operands(k, n, bn, group, scales);
    let [up_packed, up_scales] = int4_operands(k, n, bn, group, scales);
    Kernel::builder("swiglu_int4")
        .grid(Grid::new([n / bn]).semantics([Parallel]))
        .input(OperandSpec::vmem(numerics.spec([rows, k])))
        .input(gate_packed)
        .input(gate_scales)
        .input(up_packed)
        .input(up_scales)
        .output(OperandSpec::blocked(numerics.spec([rows, n]), [rows, bn], columns_of_activation()))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let (gate_packed, gate_scales) = (args.input(1)?, args.input(2)?);
            let (up_packed, up_scales) = (args.input(3)?, args.input(4)?);
            let gate = project_int4(b, x, &gate_packed, &gate_scales, group)?;
            let up = project_int4(b, x, &up_packed, &up_scales, group)?;
            let silu = silu(b, gate)?;
            let y = b.mul(silu, up)?;
            let y = b.cast(y, numerics.dtype())?;
            b.store(&args.output(0)?, y)
        })
}

/// `x @ w.T` with `x` rounded to `bf16`, accumulated in `f32`.
pub(super) fn project(b: &mut KernelBuilder<'_>, x: Tile, w: Tile) -> Result<Tile, KernelError> {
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
