//! Gated DeltaNet (linear attention) for one decoding step.

use tpu_kernel::{
    Comparison, ContractPrecision, DType, DotOptions, Ix, Kernel, KernelBuilder, KernelError,
    OperandSpec, Tile,
};
use tpu_types::spec;

use super::ROWS;
use super::linear::{sigmoid, silu};

/// Key, value and query heads.
pub const DELTA_HEADS: i64 = 16;
/// Width of a head (one lane tile).
pub const DELTA_HEAD_DIM: i64 = 128;
/// Width of the stream the convolution runs on: queries, keys, values.
pub const CONV_WIDTH: i64 = 3 * DELTA_HEADS * DELTA_HEAD_DIM;
/// Taps of the causal convolution.
pub const CONV_TAPS: i64 = 4;
/// Width of one of the queries, keys, or values.
const SECTION: i64 = DELTA_HEADS * DELTA_HEAD_DIM;
/// Lanes of the per-head scalars (`a`, `b`, `A_log`, `dt_bias`): the first
/// 16 are used.
const LANES: i64 = 128;
/// `F.softplus` returns its input above this value.
const SOFTPLUS_THRESHOLD: f64 = 20.0;

/// One Gated DeltaNet step: causal convolution of the projected stream,
/// the delta-rule update of each head's state, and the gated norm.
///
/// Inputs, in order:
///
/// * `qkv` (`f32[ROWS, CONV_WIDTH]`): the projection of the current
///   token (all rows equal);
/// * `z` (`f32[ROWS, SECTION]`): the output gate's projection;
/// * `b`, `a` (`f32[ROWS, 128]`): the projections of `beta` and the decay,
///   one value per head in the first 16 lanes;
/// * `conv_state` (`f32[ROWS, CONV_WIDTH]`): the three previous inputs of
///   the convolution, oldest in row 0;
/// * `conv_weight` (`f32[ROWS, CONV_WIDTH]`): row `j` is tap `j` (the
///   checkpoint's `conv1d.weight[:, 0, j]`);
/// * `a_log`, `dt_bias` (`f32[1, 128]`): per-head parameters, first 16
///   lanes;
/// * `norm` (`f32[1, 128]`): the scale of the gated norm;
/// * `state` (`f32[DELTA_HEADS * 128, 128]`): per head, the `[key,
///   value]` memory matrix.
///
/// Outputs: the normalized, gated attention output `f32[ROWS, SECTION]`
/// (before the output projection), the new convolution state (the three
/// last inputs in rows 0 to 2, the current one repeated below), and the
/// new memory matrices.
pub fn delta_step(eps: f32) -> Result<Kernel, KernelError> {
    let wide = |rows| OperandSpec::vmem(spec::f32([rows, CONV_WIDTH]));
    let per_head = || OperandSpec::vmem(spec::f32([1, LANES]));
    Kernel::builder("delta_step")
        .input(wide(ROWS))
        .input(OperandSpec::vmem(spec::f32([ROWS, SECTION])))
        .input(OperandSpec::vmem(spec::f32([ROWS, LANES])))
        .input(OperandSpec::vmem(spec::f32([ROWS, LANES])))
        .input(wide(ROWS))
        .input(wide(ROWS))
        .input(per_head())
        .input(per_head())
        .input(per_head())
        .input(OperandSpec::vmem(spec::f32([DELTA_HEADS * DELTA_HEAD_DIM, DELTA_HEAD_DIM])))
        .output(OperandSpec::vmem(spec::f32([ROWS, SECTION])))
        .output(wide(ROWS))
        .output(OperandSpec::vmem(spec::f32([DELTA_HEADS * DELTA_HEAD_DIM, DELTA_HEAD_DIM])))
        .build(move |b, args| {
            let qkv = b.load(&args.input(0)?)?;
            let z = b.load(&args.input(1)?)?;
            let beta_input = b.load(&args.input(2)?)?;
            let decay_input = b.load(&args.input(3)?)?;
            let conv_state = b.load(&args.input(4)?)?;
            let conv_weight = b.load(&args.input(5)?)?;
            let a_log = b.load(&args.input(6)?)?;
            let a_log = b.broadcast_to(a_log, &[ROWS, LANES])?;
            let dt_bias = b.load(&args.input(7)?)?;
            let dt_bias = b.broadcast_to(dt_bias, &[ROWS, LANES])?;
            let norm = b.load(&args.input(8)?)?;
            let state_in = args.input(9)?;
            let (out, conv_out, state_out) = (args.output(0)?, args.output(1)?, args.output(2)?);

            // Causal convolution: tap `j` sees the input `3 - j` steps ago.
            let mut sum = {
                let tap = row(b, conv_weight, 3)?;
                b.mul(tap, qkv)?
            };
            for j in 0..CONV_TAPS - 1 {
                let (tap, input) = (row(b, conv_weight, j)?, row(b, conv_state, j)?);
                let product = b.mul(tap, input)?;
                sum = b.add(sum, product)?;
            }
            let y = silu(b, sum)?;

            // The state keeps the three last inputs, the current one last.
            let rows = b.iota(&[ROWS, CONV_WIDTH], 0)?;
            let mut next = qkv;
            for j in (0..CONV_TAPS - 2).rev() {
                let older = row(b, conv_state, j + 1)?;
                let index = b.splat(j as f64, rows)?;
                let is_row = b.compare_tiles(rows, Comparison::Eq, index)?;
                next = b.select_tiles(is_row, older, next)?;
            }
            b.store(&conv_out, next)?;

            // Per-head decay `g` and `beta`, for all heads at once.
            let decay = {
                let sum = b.add(decay_input, dt_bias)?;
                let threshold = b.splat(SOFTPLUS_THRESHOLD, sum)?;
                let large = b.compare_tiles(sum, Comparison::Gt, threshold)?;
                let exp = b.exp(sum)?;
                let one = b.splat(1.0, sum)?;
                let log = b.add(one, exp)?;
                let log = b.log(log)?;
                let softplus = b.select_tiles(large, sum, log)?;
                let rate = b.exp(a_log)?;
                let rate = b.neg(rate)?;
                b.mul(rate, softplus)?
            };
            let decay = b.exp(decay)?;
            let beta = sigmoid(b, beta_input)?;

            let lanes = b.iota(&[ROWS, LANES], 1)?;
            let token_rows = b.iota(&[ROWS, DELTA_HEAD_DIM], 0)?;
            let zero_row = b.full(&[ROWS, DELTA_HEAD_DIM], DType::S32, 0.0)?;
            let is_token = b.compare_tiles(token_rows, Comparison::Eq, zero_row)?;

            let precise =
                DotOptions { precision: Some(ContractPrecision::Fp32), ..DotOptions::default() };
            let outer = DotOptions { transpose_lhs: true, ..precise };
            for h in 0..DELTA_HEADS {
                let column = h * DELTA_HEAD_DIM;
                let q = section(b, y, 0, h)?;
                let k = section(b, y, 1, h)?;
                let v = section(b, y, 2, h)?;
                let q = l2_normalize(b, q)?;
                let q_scale = b.splat(1.0 / (DELTA_HEAD_DIM as f64).sqrt(), q)?;
                let q = b.mul(q, q_scale)?;
                let k = l2_normalize(b, k)?;

                let decay_h = lane(b, decay, lanes, h)?;
                let beta_h = lane(b, beta, lanes, h)?;
                let rows_of_head = [Ix::ds(column as i32, DELTA_HEAD_DIM), Ix::All];
                let state = b.load(&state_in.at(rows_of_head))?;
                let decay_state = b.broadcast_to(decay_h, &[DELTA_HEAD_DIM, DELTA_HEAD_DIM])?;
                let state = b.mul(state, decay_state)?;
                let recalled = b.dot_with(k, state, precise)?;
                let error = b.sub(v, recalled)?;
                let beta_h = b.broadcast_to(beta_h, &[ROWS, DELTA_HEAD_DIM])?;
                let error = b.mul(error, beta_h)?;
                let zero = b.splat(0.0, k)?;
                let k_token = b.select_tiles(is_token, k, zero)?;
                let update = b.dot_with(k_token, error, outer)?;
                let state = b.add(state, update)?;
                b.store(&state_out.at(rows_of_head), state)?;
                let attended = b.dot_with(q, state, precise)?;

                // Gated RMS norm.
                let squares = b.mul(attended, attended)?;
                let sum = b.reduce_sum(squares, 1)?;
                let width = b.splat(DELTA_HEAD_DIM as f64, sum)?;
                let mean = b.div(sum, width)?;
                let eps = b.splat(f64::from(eps), mean)?;
                let variance = b.add(mean, eps)?;
                let inv_rms = b.rsqrt(variance)?;
                let inv_rms = b.broadcast_to(inv_rms, &[ROWS, DELTA_HEAD_DIM])?;
                let scale = b.broadcast_to(norm, &[ROWS, DELTA_HEAD_DIM])?;
                let normalized = b.mul(attended, inv_rms)?;
                let normalized = b.mul(normalized, scale)?;
                let gate = b.slice(z, &[0, column], &[ROWS, DELTA_HEAD_DIM])?;
                let gate = silu(b, gate)?;
                let gated = b.mul(normalized, gate)?;
                b.store(&out.at([Ix::All, Ix::ds(column as i32, DELTA_HEAD_DIM)]), gated)?;
            }
            Ok(())
        })
}

/// Row `index` of `x`, repeated on every row.
fn row(b: &mut KernelBuilder<'_>, x: Tile, index: i64) -> Result<Tile, KernelError> {
    let dims = b.dims(x);
    let rows = b.iota(&dims, 0)?;
    let wanted = b.splat(index as f64, rows)?;
    let is_row = b.compare_tiles(rows, Comparison::Eq, wanted)?;
    let zero = b.splat(0.0, x)?;
    let picked = b.select_tiles(is_row, x, zero)?;
    let sum = b.reduce_sum(picked, 0)?;
    b.broadcast_to(sum, &dims)
}

/// Head `h` of query (0), key (1) or value (2) in the convolved stream.
fn section(b: &mut KernelBuilder<'_>, y: Tile, which: i64, h: i64) -> Result<Tile, KernelError> {
    b.slice(y, &[0, which * SECTION + h * DELTA_HEAD_DIM], &[ROWS, DELTA_HEAD_DIM])
}

/// `x / sqrt(sum(x^2) + 1e-6)` along the lanes.
fn l2_normalize(b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
    let squares = b.mul(x, x)?;
    let sum = b.reduce_sum(squares, 1)?;
    let eps = b.splat(1e-6, sum)?;
    let norm = b.add(sum, eps)?;
    let inv = b.rsqrt(norm)?;
    let inv = b.broadcast_to(inv, &[ROWS, DELTA_HEAD_DIM])?;
    b.mul(x, inv)
}

/// Lane `h` of the first row of `x`, as a `[1, 1]` tile.
fn lane(b: &mut KernelBuilder<'_>, x: Tile, lanes: Tile, h: i64) -> Result<Tile, KernelError> {
    let wanted = b.splat(h as f64, lanes)?;
    let is_lane = b.compare_tiles(lanes, Comparison::Eq, wanted)?;
    let zero = b.splat(0.0, x)?;
    let picked = b.select_tiles(is_lane, x, zero)?;
    let sum = b.reduce_sum(picked, 1)?;
    b.slice(sum, &[0, 0], &[1, 1])
}
