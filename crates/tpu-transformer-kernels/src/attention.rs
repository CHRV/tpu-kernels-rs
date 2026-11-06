//! Gated softmax attention over a key-value cache.

use tpu_kernel::{
    Comparison, DType, DmaSemaphore, DotOptions, HbmRef, Ix, Kernel, KernelBuilder, KernelError,
    Mask, OperandSpec, Scalar, ScratchSpec, SmemRef, Tile, VmemBuffer,
};
use tpu_types::spec;

use super::linear::sigmoid;
use super::{CHUNK_VMEM_LIMIT, Heads, Numerics, TakeScratch, Window};

/// Width of a head: two lane tiles.
pub const HEAD_DIM: i64 = 256;
/// Lanes of a tile: the part of a head that RoPE rotates lies in the
/// first one (the rotated width is 64).
const LANES: i64 = 128;

/// Rows of the cache read at a time by [`attention_chunk`].
pub const CACHE_BLOCK: i64 = 128;
/// Rows of the cache written at a time: one `bf16` tile.
const WRITE_BLOCK: i64 = 16;

/// Causal attention of `chunk` consecutive tokens over a key-value cache of
/// `cache_len` positions kept in HBM.
///
/// The scalar-prefetch input is `s32[2] = [start, count]`: the tokens sit at
/// positions `start..start + count` of the cache (`count <= chunk`). Row `r`
/// attends to the positions up to `start + r`, and never beyond the last
/// token: a padding row (`r >= count`) gives the output of the last token
/// when it repeats it, so that one token copied on every row stays the same
/// on every row. Other inputs, in order:
///
/// * `qg` (`[chunk, heads * 2 * HEAD_DIM]`): the query projection, per
///   head the query followed by its output gate;
/// * `k`, `v` (`[chunk, kv_heads * HEAD_DIM]`): keys and values of the
///   tokens;
/// * `q_norm`, `k_norm` (`f32[1, HEAD_DIM]`): per-head norm scales (the
///   checkpoint weight plus one);
/// * `cos`, `sin_lo`, `sin_hi` (`f32[chunk, 128]`): the rotation of the
///   token of each row on the first lane tile of a head. With `θ` the angle
///   of lane `i % 32`, lanes below 64 hold `cos θ`, `-sin θ` (lanes below
///   32) and `sin θ` (lanes 32 to 63); other lanes hold 1, 0, 0;
/// * `k_cache`, `v_cache` (`[cache_len, kv_heads * HEAD_DIM]`, in HBM).
///
/// Activations and caches are of the `numerics` type. Outputs: the gated
/// attention output `[chunk, heads * HEAD_DIM]` (before the output
/// projection), and the two caches, aliased to the inputs and updated in
/// place: the kernel writes the normalized, rotated keys and the values of
/// the `count` tokens, 16 rows at a time, then reads the cache up to the
/// last of them, [`CACHE_BLOCK`] rows at a time, with a running softmax.
/// `cache_len` is a multiple of [`CACHE_BLOCK`].
pub fn attention_chunk(
    heads: Heads,
    chunk: i64,
    cache_len: i64,
    eps: f32,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    check_heads(heads)?;
    if cache_len % CACHE_BLOCK != 0 || chunk % 8 != 0 {
        return Err(KernelError::Shape(format!(
            "cache of {cache_len} rows, chunk of {chunk}: need multiples of {CACHE_BLOCK} and 8"
        )));
    }
    let c = chunk;
    attention_kernel("attention_chunk", heads, c, cache_len, 2, numerics).build(move |b, args| {
        let prefetch = args.prefetch(0)?;
        let start = b.smem_load(&prefetch, &[0.into()])?;
        let count = b.smem_load(&prefetch, &[1.into()])?;
        let inputs = load_inputs(b, args)?;
        let caches = (args.hbm_output(1)?, args.hbm_output(2)?);
        let (kept, moved) = take_parts(args, caches)?;
        let (qg, keys, v) = prepare(b, &inputs, &kept, heads, eps, numerics)?;

        // Write the tokens into the cache.
        let span = (start, count);
        let first_row = b.constant(0);
        let Moved { k_tile, v_tile, blocks } = moved;
        write_rows(b, &kept.caches.0, keys, k_tile, span, first_row, c, numerics)?;
        write_rows(b, &kept.caches.1, v, v_tile, span, first_row, c, numerics)?;

        // Row r attends up to start + r, and not past the last token.
        let end = b.iadd(start, count);
        let end_block = b.iadd(end, (CACHE_BLOCK - 1) as i32);
        let end_block = b.idiv(end_block, CACHE_BLOCK as i32);
        let query_rows = b.iota(&[c, CACHE_BLOCK], 0)?;
        let query_start = b.broadcast(start, query_rows)?;
        let query_index = b.add(query_rows, query_start)?;
        let ends = b.broadcast(end, query_rows)?;
        let mask = move |b: &mut KernelBuilder<'_>, key_index: Tile| {
            let after_query = b.compare_tiles(key_index, Comparison::Gt, query_index)?;
            let after_tokens = b.compare_tiles(key_index, Comparison::Ge, ends)?;
            b.mask_or(after_query, after_tokens)
        };
        let zero = b.constant(0);
        let stats = kept.stats();
        let blocks_read = (zero, end_block);
        attend_blocks(b, &kept.caches, blocks, stats, blocks_read, &mask, (heads, c), numerics)?;
        finish(b, stats, qg, &args.output(0)?, (heads, c), numerics)
    })
}

/// One decoding step for `slots` independent sequences on `rows` rows: row
/// `r < slots` is a token of the sequence in cache slot `r`, rows `r *
/// cache_len..(r + 1) * cache_len` of the caches (continuous batching); the
/// other rows are padding.
///
/// The scalar-prefetch input is `s32[rows]`, the position of each row's
/// token in its slot; the other inputs and the outputs are those of
/// [`attention_chunk`], the caches `[slots * cache_len, kv_heads *
/// HEAD_DIM]`. Each row writes its key and value at its position, then
/// attends to its slot up to it. The rows are done one after the other;
/// while row `r` is done, the others are masked (their statistics either
/// stay, or are reset when their own turn comes).
pub fn attention_batch(
    heads: Heads,
    rows: i64,
    slots: i64,
    cache_len: i64,
    eps: f32,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    check_heads(heads)?;
    if cache_len % CACHE_BLOCK != 0 || rows % 16 != 0 || !(1..=rows).contains(&slots) {
        return Err(KernelError::Shape(format!(
            "{slots} slots of {cache_len} rows on {rows} rows: need multiples of {CACHE_BLOCK} \
             and 16, and 1 to {rows} slots"
        )));
    }
    let c = rows;
    attention_kernel("attention_batch", heads, c, slots * cache_len, rows, numerics).build(
        move |b, args| {
            let positions = args.prefetch(0)?;
            let inputs = load_inputs(b, args)?;
            let caches = (args.hbm_output(1)?, args.hbm_output(2)?);
            let out = args.output(0)?;
            let rows = RowsOf { positions, first: 0, slots, cache_len };
            attention_rows(b, &inputs, caches, args, (heads, rows), eps, numerics, &out)
        },
    )
}

/// The projections and parameters an attention step reads, as tiles:
/// `qg`, `k`, `v` in `f32`, the norm scales, and the rotation of each row.
pub(super) struct AttentionInputs {
    pub(super) qg: Tile,
    pub(super) k: Tile,
    pub(super) v: Tile,
    pub(super) q_norm: Tile,
    pub(super) k_norm: Tile,
    pub(super) rope: Rotation,
}

/// Inputs 0 to 7 of an attention kernel.
fn load_inputs(
    b: &mut KernelBuilder<'_>,
    args: &tpu_kernel::Args,
) -> Result<AttentionInputs, KernelError> {
    let mut loaded = Vec::new();
    for i in 0..3 {
        let x = b.load(&args.input(i)?)?;
        loaded.push(b.cast(x, DType::F32)?);
    }
    Ok(AttentionInputs {
        qg: loaded[0],
        k: loaded[1],
        v: loaded[2],
        q_norm: b.load(&args.input(3)?)?,
        k_norm: b.load(&args.input(4)?)?,
        rope: Rotation {
            cos: b.load(&args.input(5)?)?,
            sin_lo: b.load(&args.input(6)?)?,
            sin_hi: b.load(&args.input(7)?)?,
        },
    })
}

/// Which rows [`attention_rows`] does: the first `slots`, row `r` at
/// position `positions[first + r]` of slot `r` (rows `r * cache_len..` of
/// the caches).
pub(super) struct RowsOf {
    pub(super) positions: SmemRef,
    pub(super) first: i32,
    pub(super) slots: i64,
    pub(super) cache_len: i64,
}

/// One decoding step of attention for the first `rows.slots` rows of
/// `inputs`, each in its own cache slot (see [`attention_batch`]), with the
/// scratch of [`attention_scratch`]; writes the gated output to `out`
/// (rows past the slots get zeros).
#[allow(clippy::too_many_arguments)]
pub(super) fn attention_rows(
    b: &mut KernelBuilder<'_>,
    inputs: &AttentionInputs,
    caches: (HbmRef, HbmRef),
    scratch: &mut impl TakeScratch,
    (heads, rows): (Heads, RowsOf),
    eps: f32,
    numerics: Numerics,
    out: &impl Window,
) -> Result<(), KernelError> {
    let c = b.dims(inputs.qg)[0];
    let (kept, moved) = take_parts(scratch, caches)?;
    let (qg, keys, v) = prepare(b, inputs, &kept, heads, eps, numerics)?;
    let query_rows = b.iota(&[c, CACHE_BLOCK], 0)?;
    let one = b.constant(1);
    let Moved { k_tile, v_tile, blocks } = moved;
    let (caches, stats) = (&kept.caches, kept.stats());
    let RowsOf { positions, first: offset, slots, cache_len } = rows;
    b.fori_loop(0, slots as i32, (), move |b, r, ()| {
        let at_position = b.iadd(r, offset);
        let position = b.smem_load(&positions, &[at_position.into()])?;
        let base = b.imul(r, cache_len as i32);
        let at = b.iadd(base, position);
        write_rows(b, &caches.0, keys, k_tile, (at, one), r, c, numerics)?;
        write_rows(b, &caches.1, v, v_tile, (at, one), r, c, numerics)?;
        let first = b.idiv(base, CACHE_BLOCK as i32);
        let last = b.idiv(at, CACHE_BLOCK as i32);
        let last = b.iadd(last, 1);
        let (bases, ats, own) = (
            b.broadcast(base, query_rows)?,
            b.broadcast(at, query_rows)?,
            b.broadcast(r, query_rows)?,
        );
        let mask = move |b: &mut KernelBuilder<'_>, key_index: Tile| {
            let after = b.compare_tiles(key_index, Comparison::Gt, ats)?;
            let before = b.compare_tiles(key_index, Comparison::Lt, bases)?;
            let other = b.compare_tiles(query_rows, Comparison::Ne, own)?;
            let outside = b.mask_or(after, before)?;
            b.mask_or(outside, other)
        };
        attend_blocks(b, caches, blocks, stats, (first, last), &mask, (heads, c), numerics)
    })?;
    finish(b, stats, qg, out, (heads, c), numerics)
}

/// The operands and scratch of [`attention_chunk`] and [`attention_batch`]:
/// `c` rows, caches of `cache_rows` rows, a scalar-prefetch array of
/// `prefetch` values.
fn attention_kernel(
    name: &str,
    heads: Heads,
    c: i64,
    cache_rows: i64,
    prefetch: i64,
    numerics: Numerics,
) -> tpu_kernel::KernelDef {
    let kv_width = heads.kv_width();
    let rotation = || OperandSpec::vmem(spec::f32([c, LANES]));
    let cache = || OperandSpec::hbm(numerics.spec([cache_rows, kv_width]));
    let mut def = Kernel::builder(name)
        .vmem_limit(CHUNK_VMEM_LIMIT)
        .scalar_prefetch(spec::s32([prefetch]))
        .input(OperandSpec::vmem(numerics.spec([c, heads.query_width()])))
        .input(OperandSpec::vmem(numerics.spec([c, kv_width])))
        .input(OperandSpec::vmem(numerics.spec([c, kv_width])))
        .input(OperandSpec::vmem(spec::f32([1, HEAD_DIM])))
        .input(OperandSpec::vmem(spec::f32([1, HEAD_DIM])))
        .input(rotation())
        .input(rotation())
        .input(rotation())
        .input(cache())
        .input(cache())
        .output(OperandSpec::vmem(numerics.spec([c, heads.attention_width()])))
        .output(cache())
        .output(cache())
        .alias(8, 1)
        .alias(9, 2);
    for scratch in attention_scratch(heads, c, numerics) {
        def = def.scratch(scratch);
    }
    def
}

/// The scratch of an attention step on `c` rows, in the order
/// [`take_parts`] takes it.
pub(super) fn attention_scratch(heads: Heads, c: i64, numerics: Numerics) -> Vec<ScratchSpec> {
    let kv_width = heads.kv_width();
    let (width, statistics) = (heads.attention_width(), heads.attention * LANES);
    let vmem = |rows: i64, cols: i64| ScratchSpec::Vmem(spec::f32([rows, cols]));
    let typed = |rows: i64, cols: i64| ScratchSpec::Vmem(numerics.spec([rows, cols]));
    vec![
        // A tile of keys and of values on its way to the cache.
        typed(WRITE_BLOCK, kv_width),
        typed(WRITE_BLOCK, kv_width),
        // A block of the cache.
        typed(CACHE_BLOCK, kv_width),
        typed(CACHE_BLOCK, kv_width),
        // Normalized, rotated queries; running max, sum and output.
        typed(c, width),
        vmem(c, statistics),
        vmem(c, statistics),
        vmem(c, width),
        ScratchSpec::DmaSemaphore,
        ScratchSpec::DmaSemaphore,
        ScratchSpec::DmaSemaphore,
        ScratchSpec::DmaSemaphore,
    ]
}

/// The caches and the statistics buffers of an attention kernel, which its
/// loops borrow.
struct Kept {
    caches: (HbmRef, HbmRef),
    q: VmemBuffer,
    m: VmemBuffer,
    l: VmemBuffer,
    acc: VmemBuffer,
}

/// The buffers and semaphores of the DMAs of an attention kernel, which its
/// loops own: a tile on its way to each cache, and a block of each.
struct Moved {
    k_tile: (VmemBuffer, DmaSemaphore),
    v_tile: (VmemBuffer, DmaSemaphore),
    blocks: (VmemBuffer, DmaSemaphore, VmemBuffer, DmaSemaphore),
}

/// The running statistics of an attention kernel.
#[derive(Clone, Copy)]
struct Stats<'a> {
    q: &'a VmemBuffer,
    m: &'a VmemBuffer,
    l: &'a VmemBuffer,
    acc: &'a VmemBuffer,
}

impl Kept {
    fn stats(&self) -> Stats<'_> {
        Stats { q: &self.q, m: &self.m, l: &self.l, acc: &self.acc }
    }
}

fn take_parts(
    scratch: &mut impl TakeScratch,
    caches: (HbmRef, HbmRef),
) -> Result<(Kept, Moved), KernelError> {
    let kept = Kept {
        caches,
        q: scratch.vmem(4)?,
        m: scratch.vmem(5)?,
        l: scratch.vmem(6)?,
        acc: scratch.vmem(7)?,
    };
    let moved = Moved {
        k_tile: (scratch.vmem(0)?, scratch.semaphore(8)?),
        v_tile: (scratch.vmem(1)?, scratch.semaphore(9)?),
        blocks: (
            scratch.vmem(2)?,
            scratch.semaphore(10)?,
            scratch.vmem(3)?,
            scratch.semaphore(11)?,
        ),
    };
    Ok((kept, moved))
}

/// Stores the normalized, rotated queries and empty statistics, and
/// returns the gates' source (`qg`, `f32`), the normalized, rotated keys and
/// the values (`f32[c, kv_width]`).
fn prepare(
    b: &mut KernelBuilder<'_>,
    inputs: &AttentionInputs,
    parts: &Kept,
    heads: Heads,
    eps: f32,
    numerics: Numerics,
) -> Result<(Tile, Tile, Tile), KernelError> {
    let dtype = numerics.dtype();
    let AttentionInputs { qg, k, v, q_norm, k_norm, .. } = *inputs;
    let c = b.dims(qg)[0];
    let rope = &inputs.rope;
    // Keys: norm over each head, rotate its first tile.
    let mut key_tiles = Vec::new();
    for g in 0..heads.attention_kv {
        let base = g * HEAD_DIM;
        let (ka, kb) = (window(b, k, c, base)?, window(b, k, c, base + LANES)?);
        let (ka, kb) = rms_norm(b, ka, kb, k_norm, c, eps)?;
        key_tiles.push(rope.apply(b, ka)?);
        key_tiles.push(kb);
    }
    let keys = b.concatenate(&key_tiles, 1)?;
    for h in 0..heads.attention {
        let head = h * 2 * HEAD_DIM;
        let (qa, qb) = (window(b, qg, c, head)?, window(b, qg, c, head + LANES)?);
        let (qa, qb) = rms_norm(b, qa, qb, q_norm, c, eps)?;
        let qa = rope.apply(b, qa)?;
        let column = h * HEAD_DIM;
        let (qa, qb) = (b.cast(qa, dtype)?, b.cast(qb, dtype)?);
        b.store(&parts.q.at([Ix::All, Ix::ds(column as i32, LANES)]), qa)?;
        b.store(&parts.q.at([Ix::All, Ix::ds((column + LANES) as i32, LANES)]), qb)?;
    }
    let floor = b.full(&[c, heads.attention * LANES], DType::F32, -1e30)?;
    b.store(&parts.m, floor)?;
    let zeros = b.zeros_like(&parts.l)?;
    b.store(&parts.l, zeros)?;
    let zeros = b.zeros_like(&parts.acc)?;
    b.store(&parts.acc, zeros)?;
    Ok((qg, keys, v))
}

/// Attends from the queries in `stats` to cache blocks `first..last` (in
/// [`CACHE_BLOCK`]s), with a running softmax; `mask` tells, from the cache
/// row of each `[c, CACHE_BLOCK]` score, which scores to drop.
#[allow(clippy::too_many_arguments)]
fn attend_blocks(
    b: &mut KernelBuilder<'_>,
    (k_cache, v_cache): &(HbmRef, HbmRef),
    (k_block, k_sem, v_block, v_sem): (VmemBuffer, DmaSemaphore, VmemBuffer, DmaSemaphore),
    stats: Stats<'_>,
    (first, last): (Scalar, Scalar),
    mask: &impl Fn(&mut KernelBuilder<'_>, Tile) -> Result<Mask, KernelError>,
    (heads, c): (Heads, i64),
    numerics: Numerics,
) -> Result<(), KernelError> {
    let dtype = numerics.dtype();
    let block = CACHE_BLOCK;
    let key_columns = b.iota(&[c, block], 1)?;
    b.fori_loop_dynamic(first, last, 1, (), move |b, i, ()| {
        let first = b.imul(i, block as i32);
        let first = b.multiple_of(first, block as i32);
        let rows = [Ix::ds(first, block), Ix::All];
        let k_dma = b.copy_in(k_cache.at(rows), k_block, k_sem)?;
        let v_dma = b.copy_in(v_cache.at(rows), v_block, v_sem)?;
        let (k_block, _) = b.wait(k_dma);
        let (v_block, _) = b.wait(v_dma);
        let key_block = b.load(&k_block)?;
        let value_block = b.load(&v_block)?;
        let key_first = b.broadcast(first, key_columns)?;
        let key_index = b.add(key_columns, key_first)?;
        let masked = mask(b, key_index)?;
        let precise = DotOptions {
            transpose_rhs: true,
            precision: numerics.precision(),
            ..DotOptions::default()
        };
        let plain = DotOptions { precision: numerics.precision(), ..DotOptions::default() };
        for h in 0..heads.attention {
            let g = h / (heads.attention / heads.attention_kv);
            let base = g * HEAD_DIM;
            let column = h * HEAD_DIM;
            let stat = [Ix::All, Ix::ds((h * LANES) as i32, LANES)];
            let (low, high) = (
                [Ix::All, Ix::ds(column as i32, LANES)],
                [Ix::All, Ix::ds((column + LANES) as i32, LANES)],
            );
            let qa = b.load(&stats.q.at(low))?;
            let qb = b.load(&stats.q.at(high))?;
            let ka = window(b, key_block, block, base)?;
            let kb = window(b, key_block, block, base + LANES)?;
            let sa = b.dot_with(qa, ka, precise)?;
            let sb = b.dot_with(qb, kb, precise)?;
            let scores = b.add(sa, sb)?;
            let scale = b.splat(1.0 / (HEAD_DIM as f64).sqrt(), scores)?;
            let scores = b.mul(scores, scale)?;
            let floor = b.splat(-1e30, scores)?;
            let scores = b.select_tiles(masked, floor, scores)?;

            let old_max = b.load(&stats.m.at(stat))?;
            let row_max = b.reduce_max(scores, 1)?;
            let row_max = b.broadcast_to(row_max, &[c, LANES])?;
            let new_max = b.max(old_max, row_max)?;
            // `block` is the width of a tile, so the row statistics and the
            // scores have the same shape.
            let shifted = b.sub(scores, new_max)?;
            let p = b.exp(shifted)?;
            let drift = b.sub(old_max, new_max)?;
            let correction = b.exp(drift)?;
            let old_sum = b.load(&stats.l.at(stat))?;
            let scaled_sum = b.mul(old_sum, correction)?;
            let row_sum = b.reduce_sum(p, 1)?;
            let row_sum = b.broadcast_to(row_sum, &[c, LANES])?;
            let new_sum = b.add(scaled_sum, row_sum)?;
            b.store(&stats.m.at(stat), new_max)?;
            b.store(&stats.l.at(stat), new_sum)?;

            let va = window(b, value_block, block, base)?;
            let vb = window(b, value_block, block, base + LANES)?;
            for (part, values) in [(low, va), (high, vb)] {
                let old = b.load(&stats.acc.at(part))?;
                let old = b.mul(old, correction)?;
                let weights = b.cast(p, dtype)?;
                let added = b.dot_with(weights, values, plain)?;
                let new = b.add(old, added)?;
                b.store(&stats.acc.at(part), new)?;
            }
        }
        Ok(())
    })
}

/// Normalizes the attention output, gates it, and stores it in `out`.
fn finish(
    b: &mut KernelBuilder<'_>,
    stats: Stats<'_>,
    qg: Tile,
    out: &impl Window,
    (heads, c): (Heads, i64),
    numerics: Numerics,
) -> Result<(), KernelError> {
    for h in 0..heads.attention {
        let head = h * 2 * HEAD_DIM;
        let column = h * HEAD_DIM;
        let sum = b.load(&stats.l.at([Ix::All, Ix::ds((h * LANES) as i32, LANES)]))?;
        // A row that attended to nothing (a batch row without a sequence)
        // has a zero sum and a zero output, not 0 / 0.
        let zero = b.splat(0.0, sum)?;
        let empty = b.compare_tiles(sum, Comparison::Le, zero)?;
        let one = b.splat(1.0, sum)?;
        let sum = b.select_tiles(empty, one, sum)?;
        for half in 0..2 {
            let part = [Ix::All, Ix::ds((column + half * LANES) as i32, LANES)];
            let acc = b.load(&stats.acc.at(part))?;
            let attended = b.div(acc, sum)?;
            let gate = window(b, qg, c, head + HEAD_DIM + half * LANES)?;
            let gate = sigmoid(b, gate)?;
            let gated = b.mul(attended, gate)?;
            let gated = b.cast(gated, numerics.dtype())?;
            b.store(&out.window(part), gated)?;
        }
    }
    Ok(())
}

/// Writes rows `first_row..first_row + count` of `rows` (`f32[c, width]`)
/// into rows `start..start + count` of `cache`, one aligned [`WRITE_BLOCK`]
/// at a time: each block the rows touch is read into `tile`, given its new
/// rows, picked from `rows` by a product with a 0/1 matrix (exact: one
/// `bf16` pass on `bf16` values, or `f32` precision), and written back. A
/// `bf16` row is half of a packed sublane, so it is never moved alone.
#[allow(clippy::too_many_arguments)]
fn write_rows(
    b: &mut KernelBuilder<'_>,
    cache: &HbmRef,
    rows: Tile,
    (tile, semaphore): (VmemBuffer, DmaSemaphore),
    (start, count): (Scalar, Scalar),
    first_row: Scalar,
    c: i64,
    numerics: Numerics,
) -> Result<(), KernelError> {
    let dtype = numerics.dtype();
    let width = b.dims(rows)[1];
    let source = b.cast(rows, dtype)?;
    let end = b.iadd(start, count);
    let first = b.idiv(start, WRITE_BLOCK as i32);
    let last = b.isub(end, 1);
    let last = b.idiv(last, WRITE_BLOCK as i32);
    let last = b.iadd(last, 1);
    let picks_rows = b.iota(&[WRITE_BLOCK, c], 0)?;
    let picks_columns = b.iota(&[WRITE_BLOCK, c], 1)?;
    let one = b.full(&[WRITE_BLOCK, c], dtype, 1.0)?;
    let zero = b.full(&[WRITE_BLOCK, c], dtype, 0.0)?;
    let block_rows = b.iota(&[WRITE_BLOCK, width], 0)?;
    let starts = b.broadcast(start, block_rows)?;
    let ends = b.broadcast(end, block_rows)?;
    let exact = DotOptions { precision: numerics.precision(), ..DotOptions::default() };
    b.fori_loop_dynamic(first, last, 1, (), move |b, i, ()| {
        let block_start = b.imul(i, WRITE_BLOCK as i32);
        let block_start = b.multiple_of(block_start, WRITE_BLOCK as i32);
        let window = [Ix::ds(block_start, WRITE_BLOCK), Ix::All];
        let dma = b.copy_in(cache.at(window), tile, semaphore)?;
        let (tile, semaphore) = b.wait(dma);
        let old = b.load(&tile)?;
        let old = b.cast(old, DType::F32)?;
        // Row i of the block is row block_start + i - start + first_row of
        // `rows`.
        let shift = b.isub(block_start, start);
        let shift = b.iadd(shift, first_row);
        let shift = b.broadcast(shift, picks_rows)?;
        let wanted = b.add(picks_rows, shift)?;
        let picks = b.compare_tiles(picks_columns, Comparison::Eq, wanted)?;
        let selection = b.select_tiles(picks, one, zero)?;
        let new = b.dot_with(selection, source, exact)?;
        let offset = b.broadcast(block_start, block_rows)?;
        let row = b.add(block_rows, offset)?;
        let from_start = b.compare_tiles(row, Comparison::Ge, starts)?;
        let before_end = b.compare_tiles(row, Comparison::Lt, ends)?;
        let written = b.mask_and(from_start, before_end)?;
        let updated = b.select_tiles(written, new, old)?;
        let updated = b.cast(updated, dtype)?;
        b.store(&tile, updated)?;
        let dma = b.copy_out(tile, cache.at(window), semaphore)?;
        let _ = b.wait(dma);
        Ok(())
    })
}

/// The `[rows, LANES]` window of `x` starting at `column`.
fn window(b: &mut KernelBuilder<'_>, x: Tile, rows: i64, column: i64) -> Result<Tile, KernelError> {
    b.slice(x, &[0, column], &[rows, LANES])
}

/// The rotation of one position on the first lane tile of a head.
#[derive(Clone, Copy)]
pub(crate) struct Rotation {
    pub(crate) cos: Tile,
    pub(crate) sin_lo: Tile,
    pub(crate) sin_hi: Tile,
}

impl Rotation {
    /// `x * cos + roll(x, 96) * sin_lo + roll(x, 32) * sin_hi`, which is
    /// `x * cos + rotate_half(x) * sin` on the rotated lanes and `x`
    /// elsewhere.
    pub(crate) fn apply(&self, b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
        let from_above = b.roll(x, 96, 1)?;
        let from_below = b.roll(x, 32, 1)?;
        let plain = b.mul(x, self.cos)?;
        let low = b.mul(from_above, self.sin_lo)?;
        let high = b.mul(from_below, self.sin_hi)?;
        let sum = b.add(plain, low)?;
        b.add(sum, high)
    }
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

/// Whether the kernels can run `heads`: query heads a multiple of the
/// key-value heads.
fn check_heads(heads: Heads) -> Result<(), KernelError> {
    if heads.attention_kv > 0 && heads.attention % heads.attention_kv == 0 {
        Ok(())
    } else {
        Err(KernelError::Shape(format!(
            "{} attention heads for {} key-value heads",
            heads.attention, heads.attention_kv
        )))
    }
}
