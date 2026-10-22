//! Gated softmax attention for one decoding step.

use tpu_kernel::{
    Comparison, ContractPrecision, DotOptions, Ix, Kernel, KernelBuilder, KernelError, OperandSpec,
    Tile,
};
use tpu_types::spec;

use super::ROWS;
use super::linear::sigmoid;

/// Query heads.
pub const HEADS: i64 = 8;
/// Key and value heads (each serves `HEADS / KV_HEADS` query heads).
pub const KV_HEADS: i64 = 2;
/// Width of a head: two lane tiles.
pub const HEAD_DIM: i64 = 256;
/// Lanes of a tile: the part of a head that RoPE rotates lies in the
/// first one (the rotated width is 64).
const LANES: i64 = 128;

/// One attention step over a key-value cache of `cache_len` positions.
///
/// Inputs, in order:
///
/// * scalar prefetch `s32[1]`: the position of the current token;
/// * `qg` (`f32[ROWS, HEADS * 2 * HEAD_DIM]`): the query projection, per
///   head the query followed by its output gate;
/// * `k`, `v` (`f32[ROWS, KV_HEADS * HEAD_DIM]`): the key and value of the
///   current token;
/// * `q_norm`, `k_norm` (`f32[1, HEAD_DIM]`): per-head norm scales (the
///   checkpoint weight plus one);
/// * `cos`, `sin_lo`, `sin_hi` (`f32[ROWS, 128]`): the rotation of the
///   current position on the first lane tile of a head. With `θ` the
///   angle of lane `i % 32`, lanes below 64 hold `cos θ`, `-sin θ` (lanes
///   below 32) and `sin θ` (lanes 32 to 63); other lanes hold 1, 0, 0;
/// * `k_cache`, `v_cache` (`f32[cache_len, KV_HEADS * HEAD_DIM]`).
///
/// Outputs: the gated attention output `f32[ROWS, HEADS * HEAD_DIM]`
/// (before the output projection) and the two caches with the current
/// token written at its position. Rows of the cache beyond the position
/// are ignored.
pub fn attention_decode(cache_len: i64, eps: f32) -> Result<Kernel, KernelError> {
    let t = cache_len;
    let kv_width = KV_HEADS * HEAD_DIM;
    let rotation = || OperandSpec::vmem(spec::f32([ROWS, LANES]));
    Kernel::builder("attention_decode")
        .scalar_prefetch(spec::s32([1]))
        .input(OperandSpec::vmem(spec::f32([ROWS, HEADS * 2 * HEAD_DIM])))
        .input(OperandSpec::vmem(spec::f32([ROWS, kv_width])))
        .input(OperandSpec::vmem(spec::f32([ROWS, kv_width])))
        .input(OperandSpec::vmem(spec::f32([1, HEAD_DIM])))
        .input(OperandSpec::vmem(spec::f32([1, HEAD_DIM])))
        .input(rotation())
        .input(rotation())
        .input(rotation())
        .input(OperandSpec::vmem(spec::f32([t, kv_width])))
        .input(OperandSpec::vmem(spec::f32([t, kv_width])))
        .output(OperandSpec::vmem(spec::f32([ROWS, HEADS * HEAD_DIM])))
        .output(OperandSpec::vmem(spec::f32([t, kv_width])))
        .output(OperandSpec::vmem(spec::f32([t, kv_width])))
        .build(move |b, args| {
            let position = args.prefetch(0)?;
            let position = b.smem_load(&position, &[0.into()])?;
            let (qg, k, v) = (args.input(0)?, args.input(1)?, args.input(2)?);
            let (q_norm, k_norm) = (b.load(&args.input(3)?)?, b.load(&args.input(4)?)?);
            let cos = b.load(&args.input(5)?)?;
            let sin_lo = b.load(&args.input(6)?)?;
            let sin_hi = b.load(&args.input(7)?)?;
            let (k_cache, v_cache) = (args.input(8)?, args.input(9)?);
            let (out, k_out, v_out) = (args.output(0)?, args.output(1)?, args.output(2)?);
            let rope = Rotation { cos, sin_lo, sin_hi };

            // The row of the cache that holds the current token.
            let rows = b.iota(&[t, LANES], 0)?;
            let here = b.broadcast(position, rows)?;
            let is_current = b.compare_tiles(rows, Comparison::Eq, here)?;

            let scores_rows = b.iota(&[ROWS, t], 1)?;
            let scores_here = b.broadcast(position, scores_rows)?;
            let masked = b.compare_tiles(scores_rows, Comparison::Gt, scores_here)?;

            let qg = b.load(&qg)?;
            let k = b.load(&k)?;
            let v = b.load(&v)?;
            let per_group = HEADS / KV_HEADS;
            for g in 0..KV_HEADS {
                let base = g * HEAD_DIM;
                // Key: norm over the head, rotate the first tile; value as is.
                let (ka, kb) = (tile(b, k, 0, base)?, tile(b, k, 0, base + LANES)?);
                let (ka, kb) = rms_norm(b, ka, kb, k_norm, eps)?;
                let ka = rope.apply(b, ka)?;
                let (va, vb) = (tile(b, v, 0, base)?, tile(b, v, 0, base + LANES)?);
                // Write the token into the cache; keep the tiles for the
                // scores and the weighted sum.
                let mut keys = Vec::new();
                let mut values = Vec::new();
                for (new_k, new_v, offset) in [(ka, va, base), (kb, vb, base + LANES)] {
                    for (new, cache, cache_out, kept) in [
                        (new_k, &k_cache, &k_out, &mut keys),
                        (new_v, &v_cache, &v_out, &mut values),
                    ] {
                        let window = [Ix::All, Ix::ds(offset as i32, LANES)];
                        let old = b.load(&cache.at(window))?;
                        let row = b.slice(new, &[0, 0], &[1, LANES])?;
                        let row = b.broadcast_to(row, &[t, LANES])?;
                        let updated = b.select_tiles(is_current, row, old)?;
                        b.store(&cache_out.at(window), updated)?;
                        kept.push(updated);
                    }
                }
                for h in g * per_group..(g + 1) * per_group {
                    let head = h * 2 * HEAD_DIM;
                    let (qa, qb) = (tile(b, qg, 0, head)?, tile(b, qg, 0, head + LANES)?);
                    let (qa, qb) = rms_norm(b, qa, qb, q_norm, eps)?;
                    let qa = rope.apply(b, qa)?;
                    let precise = DotOptions {
                        transpose_rhs: true,
                        precision: Some(ContractPrecision::Fp32),
                        ..DotOptions::default()
                    };
                    let sa = b.dot_with(qa, keys[0], precise)?;
                    let sb = b.dot_with(qb, keys[1], precise)?;
                    let scores = b.add(sa, sb)?;
                    let scale = b.splat(1.0 / (HEAD_DIM as f64).sqrt(), scores)?;
                    let scores = b.mul(scores, scale)?;
                    let floor = b.splat(-1e30, scores)?;
                    let scores = b.select_tiles(masked, floor, scores)?;
                    let weights = softmax(b, scores)?;
                    let plain = DotOptions {
                        precision: Some(ContractPrecision::Fp32),
                        ..DotOptions::default()
                    };
                    let oa = b.dot_with(weights, values[0], plain)?;
                    let ob = b.dot_with(weights, values[1], plain)?;
                    // Output gate.
                    let (ga, gb) = (
                        tile(b, qg, 0, head + HEAD_DIM)?,
                        tile(b, qg, 0, head + HEAD_DIM + LANES)?,
                    );
                    let (ga, gb) = (sigmoid(b, ga)?, sigmoid(b, gb)?);
                    let (oa, ob) = (b.mul(oa, ga)?, b.mul(ob, gb)?);
                    let column = h * HEAD_DIM;
                    b.store(&out.at([Ix::All, Ix::ds(column as i32, LANES)]), oa)?;
                    b.store(&out.at([Ix::All, Ix::ds((column + LANES) as i32, LANES)]), ob)?;
                }
            }
            Ok(())
        })
}

/// The rotation of one position on the first lane tile of a head.
struct Rotation {
    cos: Tile,
    sin_lo: Tile,
    sin_hi: Tile,
}

impl Rotation {
    /// `x * cos + roll(x, 96) * sin_lo + roll(x, 32) * sin_hi`, which is
    /// `x * cos + rotate_half(x) * sin` on the rotated lanes and `x`
    /// elsewhere.
    fn apply(&self, b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
        let from_above = b.roll(x, 96, 1)?;
        let from_below = b.roll(x, 32, 1)?;
        let plain = b.mul(x, self.cos)?;
        let low = b.mul(from_above, self.sin_lo)?;
        let high = b.mul(from_below, self.sin_hi)?;
        let sum = b.add(plain, low)?;
        b.add(sum, high)
    }
}

/// The `[ROWS, LANES]` window of `x` starting at (`row`, `column`).
fn tile(b: &mut KernelBuilder<'_>, x: Tile, row: i64, column: i64) -> Result<Tile, KernelError> {
    b.slice(x, &[row, column], &[ROWS, LANES])
}

/// RMS norm over a head given as two lane tiles, scaled by `scale`
/// (`f32[1, HEAD_DIM]`).
fn rms_norm(
    b: &mut KernelBuilder<'_>,
    low: Tile,
    high: Tile,
    scale: Tile,
    eps: f32,
) -> Result<(Tile, Tile), KernelError> {
    let (low_squares, high_squares) = (b.mul(low, low)?, b.mul(high, high)?);
    let (low_sum, high_sum) = (b.reduce_sum(low_squares, 1)?, b.reduce_sum(high_squares, 1)?);
    let sum = b.add(low_sum, high_sum)?;
    let width = b.splat(HEAD_DIM as f64, sum)?;
    let mean = b.div(sum, width)?;
    let eps = b.splat(f64::from(eps), mean)?;
    let variance = b.add(mean, eps)?;
    let inv_rms = b.rsqrt(variance)?;
    let inv_rms = b.broadcast_to(inv_rms, &[ROWS, LANES])?;
    let scale_low = b.slice(scale, &[0, 0], &[1, LANES])?;
    let scale_high = b.slice(scale, &[0, LANES], &[1, LANES])?;
    let scale_low = b.broadcast_to(scale_low, &[ROWS, LANES])?;
    let scale_high = b.broadcast_to(scale_high, &[ROWS, LANES])?;
    let low = b.mul(low, inv_rms)?;
    let high = b.mul(high, inv_rms)?;
    Ok((b.mul(low, scale_low)?, b.mul(high, scale_high)?))
}

/// Softmax of each row.
fn softmax(b: &mut KernelBuilder<'_>, scores: Tile) -> Result<Tile, KernelError> {
    let dims = b.dims(scores);
    let max = b.reduce_max(scores, 1)?;
    let max = b.broadcast_to(max, &dims)?;
    let shifted = b.sub(scores, max)?;
    let exp = b.exp(shifted)?;
    let sum = b.reduce_sum(exp, 1)?;
    let sum = b.broadcast_to(sum, &dims)?;
    b.div(exp, sum)
}
