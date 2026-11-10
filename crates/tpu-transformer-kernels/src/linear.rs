//! Matrix products with a weight matrix in `[out, in]` layout.

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{
    ContractPrecision, DType, DotOptions, Grid, IndexMap, Ix, Kernel, KernelBuilder, KernelError,
    Tile as RawTile,
};
use tpu_kiln::{
    Float, FloatDType, In, Int, IntDType, Kx, Signature, Spec, Tile, Vmem, lift1, lift2,
};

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
    let dtype = options.numerics.float_dtype();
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
    let mut kernel = Signature::new("linear");
    kernel.grid(if row_blocks > 1 {
        Grid::new([row_blocks, n / bn]).semantics([Parallel, Parallel])
    } else {
        Grid::new([n / bn]).semantics([Parallel])
    });
    let x = kernel.input_blocked(Spec::new(dtype, [rows, k]), [rb, k], x_map());
    let w = kernel.input_blocked(Spec::new(FloatDType::BF16, [n, k]), [bn, k], w_map());
    let bias = options
        .bias
        .then(|| kernel.input_blocked(Spec::new(FloatDType::F32, [1, n]), [1, bn], bias_map()));
    let residual = options
        .residual
        .then(|| kernel.input_blocked(Spec::new(dtype, [rows, n]), [rb, bn], out_map()));
    let out = kernel.output_blocked(Spec::new(dtype, [rows, n]), [rb, bn], out_map());
    Ok(kernel.build(move |kx, args| {
        let x = kx.open_in(args, x)?.load();
        let w = kx.open_in(args, w)?.load();
        let mut y = if options.precise {
            let precise = DotOptions {
                transpose_rhs: true,
                precision: Some(ContractPrecision::Fp32),
                ..DotOptions::default()
            };
            x.dot_with(w.cast(FloatDType::F32), precise)
        } else {
            project_tiles(x, w)
        };
        if let Some(bias) = bias {
            y += kx.open_in(args, bias)?.load().broadcast_to([rb, bn]);
        }
        y = match options.activation {
            Activation::Identity => y,
            Activation::Gelu => gelu(y),
            Activation::GeluTanh => gelu_tanh(y),
        };
        if let Some(residual) = residual {
            y += kx.open_in(args, residual)?.load().cast(FloatDType::F32);
        }
        kx.open_out(args, out)?.store(y.cast(dtype));
        Ok(())
    })?)
}

/// `x * Φ(x)`, `Φ` the normal CDF, with `erf` from Abramowitz and Stegun
/// 7.1.26 (absolute error below 1.5e-7).
fn gelu<const D: usize>(x: Tile<'_, D, Float>) -> Tile<'_, D, Float> {
    let scaled = x.splat(std::f64::consts::FRAC_1_SQRT_2);
    let u = x * scaled;
    let z = u.abs();
    let p = z.splat(0.327_591_1);
    let one = z.splat(1.0);
    let pz = p * z;
    let denominator = one + pz;
    let t = one / denominator;
    let mut poly = t.splat(1.061_405_429);
    for coefficient in [-1.453_152_027, 1.421_413_741, -0.284_496_736, 0.254_829_592] {
        let product = poly * t;
        let c = t.splat(coefficient);
        poly = product + c;
    }
    poly *= t;
    let square = z * z;
    let decay = (-square).exp();
    let tail = poly * decay;
    let erf_abs = one - tail;
    let zero = u.splat(0.0);
    let negative = u.lt(zero);
    let flipped = -erf_abs;
    let erf = negative.select(flipped, erf_abs);
    let cdf = one + erf;
    let half = x.splat(0.5);
    let cdf = cdf * half;
    x * cdf
}

/// `0.5 x (1 + tanh(sqrt(2 / π) (x + 0.044715 x^3)))`.
fn gelu_tanh<const D: usize>(x: Tile<'_, D, Float>) -> Tile<'_, D, Float> {
    let cube = x * x;
    let cube = cube * x;
    let c = x.splat(0.044_715);
    let cube = cube * c;
    let inner = x + cube;
    let scale = x.splat((2.0 / std::f64::consts::PI).sqrt());
    let inner = inner * scale;
    let tanh = inner.tanh();
    let one = x.splat(1.0);
    let sum = one + tanh;
    let half = x.splat(0.5);
    let half_x = x * half;
    half_x * sum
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
    let dtype = numerics.float_dtype();
    let bn = block_width(n, k)?;
    let mut kernel = Signature::new(if residual { "linear_residual" } else { "linear" });
    kernel.grid(Grid::new([n / bn]).semantics([Parallel]));
    let x = kernel.input(Spec::new(dtype, [rows, k]));
    let w = kernel.input_blocked(Spec::new(FloatDType::BF16, [n, k]), [bn, k], rows_of_weight());
    let r = residual.then(|| {
        kernel.input_blocked(Spec::new(dtype, [rows, n]), [rows, bn], columns_of_activation())
    });
    let out =
        kernel.output_blocked(Spec::new(dtype, [rows, n]), [rows, bn], columns_of_activation());
    Ok(kernel.build(move |kx, args| {
        let x = kx.open_in(args, x)?.load();
        let w = kx.open_in(args, w)?.load();
        let mut y = project_tiles(x, w);
        if let Some(r) = r {
            y += kx.open_in(args, r)?.load().cast(FloatDType::F32);
        }
        kx.open_out(args, out)?.store(y.cast(dtype));
        Ok(())
    })?)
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
    let mut kernel = Signature::new("linear_partial");
    kernel.grid(Grid::new([n / bn]).semantics([Parallel]));
    let x = kernel.input(Spec::new(numerics.float_dtype(), [rows, k]));
    let w = kernel.input_blocked(Spec::new(FloatDType::BF16, [n, k]), [bn, k], rows_of_weight());
    let out = kernel.output_blocked(
        Spec::new(FloatDType::F32, [rows, n]),
        [rows, bn],
        columns_of_activation(),
    );
    Ok(kernel.build(move |kx, args| {
        let x = kx.open_in(args, x)?.load();
        let w = kx.open_in(args, w)?.load();
        kx.open_out(args, out)?.store(project_tiles(x, w));
        Ok(())
    })?)
}

/// `silu(x @ gate.T) * (x @ up.T)`: the gated MLP up-projection.
///
/// Inputs: `x` (`[rows, k]`), `gate` and `up` (`bf16[n, k]`). Output:
/// `[rows, n]`; activations of the `numerics` type.
pub fn swiglu(rows: i64, k: i64, n: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    let dtype = numerics.float_dtype();
    // Two weight blocks per step: half the width of a plain product.
    let bn = block_width(n, 2 * k)?;
    let mut kernel = Signature::new("swiglu");
    kernel.grid(Grid::new([n / bn]).semantics([Parallel]));
    let x = kernel.input(Spec::new(dtype, [rows, k]));
    let gate = kernel.input_blocked(Spec::new(FloatDType::BF16, [n, k]), [bn, k], rows_of_weight());
    let up = kernel.input_blocked(Spec::new(FloatDType::BF16, [n, k]), [bn, k], rows_of_weight());
    let out =
        kernel.output_blocked(Spec::new(dtype, [rows, n]), [rows, bn], columns_of_activation());
    Ok(kernel.build(move |kx, args| {
        let x = kx.open_in(args, x)?.load();
        let gate_w = kx.open_in(args, gate)?.load();
        let up_w = kx.open_in(args, up)?.load();
        let gate = project_tiles(x, gate_w);
        let up = project_tiles(x, up_w);
        let y = silu_tile(gate) * up;
        kx.open_out(args, out)?.store(y.cast(dtype));
        Ok(())
    })?)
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
fn int4_operands(
    kernel: &mut Signature,
    k: i64,
    n: i64,
    bn: i64,
    group: i64,
    scales: DType,
) -> Result<(In<2, Int>, In<2, Float>), KernelError> {
    let scales = float_target(scales)?;
    let packed = kernel.input_blocked(
        Spec::new(IntDType::S32, [k / INT4_PER_WORD, n]),
        [k / INT4_PER_WORD, bn],
        columns_of_activation(),
    );
    let scales = kernel.input_blocked(
        Spec::new(scales, [k / group, n]),
        [k / group, bn],
        columns_of_activation(),
    );
    Ok((packed, scales))
}

/// `x @ w` for an int4 `w` given as [`int4_operands`], read from VMEM a
/// window of [`int4_window`] rows at a time (so that no temporary is larger
/// than `f32[window, block]`): each of the eight nibbles of a window is
/// unpacked (a shift left then an arithmetic shift right leave the signed
/// value) and multiplied with its part of `x` (rounded to `bf16`), scaled as
/// [`scaled_product`] does; accumulated in `f32`.
fn project_int4<'c>(
    kx: Kx<'c>,
    x: Tile<'c, 2, Float>,
    packed: &Vmem<'c, 2, Int>,
    scales: &Vmem<'c, 2, Float>,
    group: i64,
) -> Tile<'c, 2, Float> {
    project_int4_with(kx, x, packed, scales, group, false)
}

fn project_int4_with<'c>(
    kx: Kx<'c>,
    x: Tile<'c, 2, Float>,
    packed: &Vmem<'c, 2, Int>,
    scales: &Vmem<'c, 2, Float>,
    group: i64,
    reconstruct: bool,
) -> Tile<'c, 2, Float> {
    let x = x.cast(FloatDType::BF16);
    let [rows, k] = x.dims();
    let slice = k / INT4_PER_WORD;
    let window = int4_window(group);
    let groups = window / group;
    let mut acc: Option<Tile<'c, 2, Float>> = None;
    for t in 0..slice / window {
        let words = packed.load_at([Ix::ds((t * window) as i32, window), Ix::All]);
        for j in 0..INT4_PER_WORD {
            let weights = nibble(words, j);
            let first = j * slice + t * window;
            let rows_of_scales = [Ix::ds((first / group) as i32, groups), Ix::All];
            let window_scales = scales.load_at(rows_of_scales).cast(FloatDType::F32);
            let part = x.slice([0, first], [rows, window]);
            let product = if reconstruct {
                let width = window_scales.dims()[1];
                let spread: Vec<_> = (0..groups)
                    .map(|g| window_scales.slice([g, 0], [1, width]).broadcast_to([group, width]))
                    .collect();
                let scales = kx.concat(&spread, 0);
                let weights = (weights * scales).cast(FloatDType::BF16);
                part.dot(weights)
            } else {
                scaled_product(kx, part, weights, window_scales, group)
            };
            acc = Some(match acc {
                Some(acc) => acc + product,
                None => product,
            });
        }
    }
    acc.unwrap_or_else(|| {
        kx.raw::<()>(|_| Err(KernelError::Shape("an int4 product with no inputs".to_owned())));
        x
    })
}

/// The signed 4-bit value in bits `4j..4j + 4` of each word, as `f32`: a shift left, then
/// an arithmetic shift right.
fn nibble<'c>(words: Tile<'c, 2, Int>, j: i64) -> Tile<'c, 2, Float> {
    let up = words.splat((28 - 4 * j) as f64);
    let down = words.splat(28.0);
    ((words << up) >> down).cast(FloatDType::F32)
}

/// `part @ (weights * scales)` for one window of int4 `weights` (`f32[window,
/// width]`, the integers), with `scales` (`f32[window / group, width]`) per
/// group of `group` rows, accumulated in `f32`. With one group per window
/// (groups of 128 or more), the integers go to the MXU as they are (exact in
/// `bf16`) and the scales multiply the product, `rows` values per column
/// instead of `window`; smaller groups scale each weight, rounded to `bf16`.
fn scaled_product<'c>(
    kx: Kx<'c>,
    part: Tile<'c, 2, Float>,
    weights: Tile<'c, 2, Float>,
    scales: Tile<'c, 2, Float>,
    group: i64,
) -> Tile<'c, 2, Float> {
    let (rows, width) = (part.dims()[0], weights.dims()[1]);
    let groups = scales.dims()[0];
    if groups == 1 {
        let product = part.dot(weights.cast(FloatDType::BF16));
        return product * scales.broadcast_to([rows, width]);
    }
    let spread: Vec<_> = (0..groups)
        .map(|g| scales.slice([g, 0], [1, width]).broadcast_to([group, width]))
        .collect();
    let spread = kx.concat(&spread, 0);
    part.dot((weights * spread).cast(FloatDType::BF16))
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
    let dtype = numerics.float_dtype();
    let bn = int4_block_width(n, k)?;
    let name = if residual { "linear_int4_residual" } else { "linear_int4" };
    let mut kernel = Signature::new(name);
    kernel.grid(Grid::new([n / bn]).semantics([Parallel]));
    let x = kernel.input(Spec::new(dtype, [rows, k]));
    let (packed, scales) = int4_operands(&mut kernel, k, n, bn, group, scales)?;
    let r = residual.then(|| {
        kernel.input_blocked(Spec::new(dtype, [rows, n]), [rows, bn], columns_of_activation())
    });
    let out =
        kernel.output_blocked(Spec::new(dtype, [rows, n]), [rows, bn], columns_of_activation());
    Ok(kernel.build(move |kx, args| {
        let x = kx.open_in(args, x)?.load();
        let (packed, scales) = (kx.open_in(args, packed)?, kx.open_in(args, scales)?);
        let mut y = project_int4_with(kx, x, &packed, &scales, group, reconstruct);
        if let Some(r) = r {
            y += kx.open_in(args, r)?.load().cast(FloatDType::F32);
        }
        kx.open_out(args, out)?.store(y.cast(dtype));
        Ok(())
    })?)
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
    let scales = float_target(scales)?;
    let groups = window / group;
    let mut kernel = Signature::new("linear_int4_partial");
    kernel.grid(Grid::new([n / INT4_OUTPUT_BLOCK]).semantics([Parallel]));
    let x = kernel.input(Spec::new(numerics.float_dtype(), [rows, k]));
    let packed = kernel.input_blocked(
        Spec::new(IntDType::S32, [k, n / INT4_PER_WORD]),
        [k, lanes],
        columns_of_activation(),
    );
    let scales = kernel.input_blocked(
        Spec::new(scales, [k / group, n]),
        [k / group, INT4_OUTPUT_BLOCK],
        columns_of_activation(),
    );
    let out = kernel.output_blocked(
        Spec::new(FloatDType::F32, [rows, n]),
        [rows, INT4_OUTPUT_BLOCK],
        columns_of_activation(),
    );
    Ok(kernel.build(move |kx, args| {
        let x = kx.open_in(args, x)?.load().cast(FloatDType::BF16);
        let (packed, scales) = (kx.open_in(args, packed)?, kx.open_in(args, scales)?);
        let mut acc: Vec<Option<Tile<'_, 2, Float>>> = vec![None; INT4_PER_WORD as usize];
        for t in 0..k / window {
            let words = packed.load_at([Ix::ds((t * window) as i32, window), Ix::All]);
            let rows_of_scales = [Ix::ds((t * window / group) as i32, groups), Ix::All];
            let window_scales = scales.load_at(rows_of_scales).cast(FloatDType::F32);
            let part = x.slice([0, t * window], [rows, window]);
            for (j, acc) in acc.iter_mut().enumerate() {
                let j = j as i64;
                let weights = nibble(words, j);
                let these = window_scales.slice([0, j * lanes], [groups, lanes]);
                let product = scaled_product(kx, part, weights, these, group);
                *acc = Some(match *acc {
                    Some(sum) => sum + product,
                    None => product,
                });
            }
        }
        let parts: Option<Vec<Tile<'_, 2, Float>>> = acc.into_iter().collect();
        let Some(parts) = parts else {
            kx.raw::<()>(|_| Err(KernelError::Shape("an int4 product with no inputs".to_owned())));
            return Ok(());
        };
        kx.open_out(args, out)?.store(kx.concat(&parts, 1));
        Ok(())
    })?)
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
    let dtype = numerics.float_dtype();
    // Two matrices per step.
    let bn = int4_block_width(n, 2 * k)?;
    let mut kernel = Signature::new("swiglu_int4");
    kernel.grid(Grid::new([n / bn]).semantics([Parallel]));
    let x = kernel.input(Spec::new(dtype, [rows, k]));
    let (gate_packed, gate_scales) = int4_operands(&mut kernel, k, n, bn, group, scales)?;
    let (up_packed, up_scales) = int4_operands(&mut kernel, k, n, bn, group, scales)?;
    let out =
        kernel.output_blocked(Spec::new(dtype, [rows, n]), [rows, bn], columns_of_activation());
    Ok(kernel.build(move |kx, args| {
        let x = kx.open_in(args, x)?.load();
        let (gate_packed, gate_scales) =
            (kx.open_in(args, gate_packed)?, kx.open_in(args, gate_scales)?);
        let (up_packed, up_scales) = (kx.open_in(args, up_packed)?, kx.open_in(args, up_scales)?);
        let gate = project_int4(kx, x, &gate_packed, &gate_scales, group);
        let up = project_int4(kx, x, &up_packed, &up_scales, group);
        let y = silu_tile(gate) * up;
        kx.open_out(args, out)?.store(y.cast(dtype));
        Ok(())
    })?)
}

/// `x @ w.T` with `x` rounded to `bf16`, accumulated in `f32`.
pub(super) fn project_tiles<'c>(
    x: Tile<'c, 2, Float>,
    w: Tile<'c, 2, Float>,
) -> Tile<'c, 2, Float> {
    x.cast(FloatDType::BF16)
        .dot_with(w, DotOptions { transpose_rhs: true, ..DotOptions::default() })
}

/// `x * sigmoid(x)`.
pub(super) fn silu_tile<const D: usize>(x: Tile<'_, D, Float>) -> Tile<'_, D, Float> {
    let exp = (-x).exp();
    let one = x.splat(1.0);
    let denominator = one + exp;
    x / denominator
}

/// `1 / (1 + exp(-x))`.
pub(super) fn sigmoid_tile<const D: usize>(x: Tile<'_, D, Float>) -> Tile<'_, D, Float> {
    let exp = (-x).exp();
    let one = x.splat(1.0);
    let denominator = one + exp;
    one / denominator
}

/// [`project_tiles`] for code that holds `tpu-kernel` tiles.
pub(super) fn project(
    b: &mut KernelBuilder<'_>,
    x: RawTile,
    w: RawTile,
) -> Result<RawTile, KernelError> {
    lift2::<2, Float>(b, x, w, project_tiles)
}

/// `x * sigmoid(x)`.
pub(crate) fn silu(b: &mut KernelBuilder<'_>, x: RawTile) -> Result<RawTile, KernelError> {
    lift1::<2, Float>(b, x, silu_tile)
}

/// `1 / (1 + exp(-x))`.
pub(crate) fn sigmoid(b: &mut KernelBuilder<'_>, x: RawTile) -> Result<RawTile, KernelError> {
    lift1::<2, Float>(b, x, sigmoid_tile)
}

/// The float dtype `dtype`, for scales.
fn float_target(dtype: DType) -> Result<FloatDType, KernelError> {
    FloatDType::new(dtype)
        .ok_or(KernelError::UnsupportedDType { op: "int4 scales (f32 or bf16)", dtype })
}
