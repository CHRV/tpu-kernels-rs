//! Gated softmax attention over a key-value cache.

use tpu_kernel::{
    Comparison, ContractPrecision, DotOptions, Ix, Kernel, KernelBuilder, KernelError, OperandSpec,
    ScratchSpec, Tile,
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

/// Rows of the cache read at a time by [`attention_chunk`].
pub const CACHE_BLOCK: i64 = 128;

/// Causal attention of `chunk` consecutive tokens over a key-value cache of
/// `cache_len` positions kept in HBM.
///
/// The scalar-prefetch input is `s32[2] = [start, count]`: the tokens sit at
/// positions `start..start + count` of the cache (`count <= chunk`); rows
/// of the chunk at and beyond `count` are padding, whose outputs are
/// meaningless. Other inputs, in order:
///
/// * `qg` (`f32[chunk, HEADS * 2 * HEAD_DIM]`): the query projection, per
///   head the query followed by its output gate;
/// * `k`, `v` (`f32[chunk, KV_HEADS * HEAD_DIM]`): keys and values of the
///   tokens;
/// * `q_norm`, `k_norm` (`f32[1, HEAD_DIM]`): per-head norm scales (the
///   checkpoint weight plus one);
/// * `cos`, `sin_lo`, `sin_hi` (`f32[chunk, 128]`): row `r` rotates the
///   token of row `r`, as in [`attention_decode`];
/// * `k_cache`, `v_cache` (`f32[cache_len, KV_HEADS * HEAD_DIM]`, in HBM).
///
/// Outputs: the gated attention output `f32[chunk, HEADS * HEAD_DIM]`
/// (before the output projection), and the two caches, aliased to the
/// inputs and updated in place: the kernel writes the normalized, rotated
/// keys and the values of the `count` tokens, then reads the cache up to
/// the last of them, [`CACHE_BLOCK`] rows at a time, with a running
/// softmax. `cache_len` is a multiple of [`CACHE_BLOCK`].
pub fn attention_chunk(chunk: i64, cache_len: i64, eps: f32) -> Result<Kernel, KernelError> {
    if cache_len % CACHE_BLOCK != 0 || chunk % 8 != 0 {
        return Err(KernelError::Shape(format!(
            "cache of {cache_len} rows, chunk of {chunk}: need multiples of {CACHE_BLOCK} and 8"
        )));
    }
    let (c, t, block) = (chunk, cache_len, CACHE_BLOCK);
    let kv_width = KV_HEADS * HEAD_DIM;
    let rotation = || OperandSpec::vmem(spec::f32([c, LANES]));
    let cache = || OperandSpec::hbm(spec::f32([t, kv_width]));
    let vmem = |rows: i64, cols: i64| ScratchSpec::Vmem(spec::f32([rows, cols]));
    Kernel::builder("attention_chunk")
        .scalar_prefetch(spec::s32([2]))
        .input(OperandSpec::vmem(spec::f32([c, HEADS * 2 * HEAD_DIM])))
        .input(OperandSpec::vmem(spec::f32([c, kv_width])))
        .input(OperandSpec::vmem(spec::f32([c, kv_width])))
        .input(OperandSpec::vmem(spec::f32([1, HEAD_DIM])))
        .input(OperandSpec::vmem(spec::f32([1, HEAD_DIM])))
        .input(rotation())
        .input(rotation())
        .input(rotation())
        .input(cache())
        .input(cache())
        .output(OperandSpec::vmem(spec::f32([c, HEADS * HEAD_DIM])))
        .output(cache())
        .output(cache())
        .alias(8, 1)
        .alias(9, 2)
        // One row of keys and of values on its way to the cache.
        .scratch(vmem(1, kv_width))
        .scratch(vmem(1, kv_width))
        // A block of the cache.
        .scratch(vmem(block, kv_width))
        .scratch(vmem(block, kv_width))
        // Normalized, rotated queries; running max, sum and output.
        .scratch(vmem(c, HEADS * HEAD_DIM))
        .scratch(vmem(c, HEADS * LANES))
        .scratch(vmem(c, HEADS * LANES))
        .scratch(vmem(c, HEADS * HEAD_DIM))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |b, args| {
            let prefetch = args.prefetch(0)?;
            let start = b.smem_load(&prefetch, &[0.into()])?;
            let count = b.smem_load(&prefetch, &[1.into()])?;
            let (qg, k, v) =
                (b.load(&args.input(0)?)?, b.load(&args.input(1)?)?, b.load(&args.input(2)?)?);
            let (q_norm, k_norm) = (b.load(&args.input(3)?)?, b.load(&args.input(4)?)?);
            let rope = Rotation {
                cos: b.load(&args.input(5)?)?,
                sin_lo: b.load(&args.input(6)?)?,
                sin_hi: b.load(&args.input(7)?)?,
            };
            let out = args.output(0)?;
            let (k_cache, v_cache) = (args.hbm_output(1)?, args.hbm_output(2)?);
            let (k_row, v_row) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let (k_block, v_block) = (args.take_vmem(2)?, args.take_vmem(3)?);
            let (q_ref, m_ref, l_ref, acc_ref) =
                (args.take_vmem(4)?, args.take_vmem(5)?, args.take_vmem(6)?, args.take_vmem(7)?);
            let (k_row_sem, v_row_sem) = (args.take_semaphore(8)?, args.take_semaphore(9)?);
            let (k_block_sem, v_block_sem) = (args.take_semaphore(10)?, args.take_semaphore(11)?);

            // Keys: norm over each head, rotate its first tile.
            let mut key_tiles = Vec::new();
            for g in 0..KV_HEADS {
                let base = g * HEAD_DIM;
                let (ka, kb) = (window(b, k, c, base)?, window(b, k, c, base + LANES)?);
                let (ka, kb) = rms_norm(b, ka, kb, k_norm, c, eps)?;
                key_tiles.push(rope.apply(b, ka)?);
                key_tiles.push(kb);
            }
            let keys = b.concatenate(&key_tiles, 1)?;

            // Write the tokens into the cache, one row at a time.
            b.fori_loop_dynamic(0, count, 1, (), move |b, r, ()| {
                let at = b.iadd(start, r);
                for (tile, buffer, semaphore, cache) in
                    [(keys, k_row, k_row_sem, &k_cache), (v, v_row, v_row_sem, &v_cache)]
                {
                    let row = pick_row(b, tile, r)?;
                    b.store(&buffer, row)?;
                    let dma = b.copy_out(buffer, cache.at([Ix::ds(at, 1), Ix::All]), semaphore)?;
                    let _ = b.wait(dma);
                }
                Ok(())
            })?;

            // Queries, normalized and rotated; empty running statistics.
            for h in 0..HEADS {
                let head = h * 2 * HEAD_DIM;
                let (qa, qb) = (window(b, qg, c, head)?, window(b, qg, c, head + LANES)?);
                let (qa, qb) = rms_norm(b, qa, qb, q_norm, c, eps)?;
                let qa = rope.apply(b, qa)?;
                let column = h * HEAD_DIM;
                b.store(&q_ref.at([Ix::All, Ix::ds(column as i32, LANES)]), qa)?;
                b.store(&q_ref.at([Ix::All, Ix::ds((column + LANES) as i32, LANES)]), qb)?;
            }
            let floor = b.full(&[c, HEADS * LANES], tpu_kernel::DType::F32, -1e30)?;
            b.store(&m_ref, floor)?;
            let zeros = b.zeros_like(&l_ref)?;
            b.store(&l_ref, zeros)?;
            let zeros = b.zeros_like(&acc_ref)?;
            b.store(&acc_ref, zeros)?;

            // Blocks of the cache up to the last token.
            let end = b.iadd(start, count);
            let blocks = b.iadd(end, (block - 1) as i32);
            let blocks = b.idiv(blocks, block as i32);
            let query_rows = b.iota(&[c, block], 0)?;
            let query_start = b.broadcast(start, query_rows)?;
            let query_index = b.add(query_rows, query_start)?;
            let key_columns = b.iota(&[c, block], 1)?;
            let (q_view, m_view, l_view, acc_view) = (&q_ref, &m_ref, &l_ref, &acc_ref);
            b.fori_loop_dynamic(0, blocks, 1, (), move |b, i, ()| {
                let first = b.imul(i, block as i32);
                let first = b.multiple_of(first, block as i32);
                let rows = [Ix::ds(first, block), Ix::All];
                let k_dma = b.copy_in(k_cache.at(rows), k_block, k_block_sem)?;
                let v_dma = b.copy_in(v_cache.at(rows), v_block, v_block_sem)?;
                let (k_block, _) = b.wait(k_dma);
                let (v_block, _) = b.wait(v_dma);
                let key_block = b.load(&k_block)?;
                let value_block = b.load(&v_block)?;
                let key_first = b.broadcast(first, key_columns)?;
                let key_index = b.add(key_columns, key_first)?;
                let masked = b.compare_tiles(key_index, Comparison::Gt, query_index)?;

                let precise = DotOptions {
                    transpose_rhs: true,
                    precision: Some(ContractPrecision::Fp32),
                    ..DotOptions::default()
                };
                let plain = DotOptions {
                    precision: Some(ContractPrecision::Fp32),
                    ..DotOptions::default()
                };
                for h in 0..HEADS {
                    let g = h / (HEADS / KV_HEADS);
                    let base = g * HEAD_DIM;
                    let column = h * HEAD_DIM;
                    let stat = [Ix::All, Ix::ds((h * LANES) as i32, LANES)];
                    let (low, high) = (
                        [Ix::All, Ix::ds(column as i32, LANES)],
                        [Ix::All, Ix::ds((column + LANES) as i32, LANES)],
                    );
                    let qa = b.load(&q_view.at(low))?;
                    let qb = b.load(&q_view.at(high))?;
                    let ka = window(b, key_block, block, base)?;
                    let kb = window(b, key_block, block, base + LANES)?;
                    let sa = b.dot_with(qa, ka, precise)?;
                    let sb = b.dot_with(qb, kb, precise)?;
                    let scores = b.add(sa, sb)?;
                    let scale = b.splat(1.0 / (HEAD_DIM as f64).sqrt(), scores)?;
                    let scores = b.mul(scores, scale)?;
                    let floor = b.splat(-1e30, scores)?;
                    let scores = b.select_tiles(masked, floor, scores)?;

                    let old_max = b.load(&m_view.at(stat))?;
                    let row_max = b.reduce_max(scores, 1)?;
                    let row_max = b.broadcast_to(row_max, &[c, LANES])?;
                    let new_max = b.max(old_max, row_max)?;
                    // `block` is the width of a tile, so the row statistics
                    // and the scores have the same shape.
                    let shifted = b.sub(scores, new_max)?;
                    let p = b.exp(shifted)?;
                    let drift = b.sub(old_max, new_max)?;
                    let correction = b.exp(drift)?;
                    let old_sum = b.load(&l_view.at(stat))?;
                    let scaled_sum = b.mul(old_sum, correction)?;
                    let row_sum = b.reduce_sum(p, 1)?;
                    let row_sum = b.broadcast_to(row_sum, &[c, LANES])?;
                    let new_sum = b.add(scaled_sum, row_sum)?;
                    b.store(&m_view.at(stat), new_max)?;
                    b.store(&l_view.at(stat), new_sum)?;

                    let va = window(b, value_block, block, base)?;
                    let vb = window(b, value_block, block, base + LANES)?;
                    for (part, values) in [(low, va), (high, vb)] {
                        let old = b.load(&acc_view.at(part))?;
                        let old = b.mul(old, correction)?;
                        let added = b.dot_with(p, values, plain)?;
                        let new = b.add(old, added)?;
                        b.store(&acc_view.at(part), new)?;
                    }
                }
                Ok(())
            })?;

            // Normalize and gate.
            for h in 0..HEADS {
                let head = h * 2 * HEAD_DIM;
                let column = h * HEAD_DIM;
                let sum = b.load(&l_ref.at([Ix::All, Ix::ds((h * LANES) as i32, LANES)]))?;
                for half in 0..2 {
                    let part = [Ix::All, Ix::ds((column + half * LANES) as i32, LANES)];
                    let acc = b.load(&acc_ref.at(part))?;
                    let attended = b.div(acc, sum)?;
                    let gate = window(b, qg, c, head + HEAD_DIM + half * LANES)?;
                    let gate = sigmoid(b, gate)?;
                    let gated = b.mul(attended, gate)?;
                    b.store(&out.at(part), gated)?;
                }
            }
            Ok(())
        })
}

/// Row `r` (a run-time value) of `x`, as a `[1, width]` tile.
fn pick_row(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    r: tpu_kernel::Scalar,
) -> Result<Tile, KernelError> {
    let dims = b.dims(x);
    let rows = b.iota(&dims, 0)?;
    let wanted = b.broadcast(r, rows)?;
    let is_row = b.compare_tiles(rows, Comparison::Eq, wanted)?;
    let zero = b.splat(0.0, x)?;
    let picked = b.select_tiles(is_row, x, zero)?;
    b.reduce_sum(picked, 0)
}

/// The `[rows, LANES]` window of `x` starting at `column`.
fn window(b: &mut KernelBuilder<'_>, x: Tile, rows: i64, column: i64) -> Result<Tile, KernelError> {
    b.slice(x, &[0, column], &[rows, LANES])
}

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
                let (ka, kb) = rms_norm(b, ka, kb, k_norm, ROWS, eps)?;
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
                    let (qa, qb) = rms_norm(b, qa, qb, q_norm, ROWS, eps)?;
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

/// RMS norm over a head given as two lane tiles of `rows` rows, scaled by
/// `scale` (`f32[1, HEAD_DIM]`).
fn rms_norm(
    b: &mut KernelBuilder<'_>,
    low: Tile,
    high: Tile,
    scale: Tile,
    rows: i64,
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
    let inv_rms = b.broadcast_to(inv_rms, &[rows, LANES])?;
    let scale_low = b.slice(scale, &[0, 0], &[1, LANES])?;
    let scale_high = b.slice(scale, &[0, LANES], &[1, LANES])?;
    let scale_low = b.broadcast_to(scale_low, &[rows, LANES])?;
    let scale_high = b.broadcast_to(scale_high, &[rows, LANES])?;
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
