//! Gated softmax attention over a key-value cache.

use tpu_kernel::{
    DType, DotOptions, HbmRef, Ix, Kernel, KernelBuilder, KernelError, OperandSpec, ScratchSpec,
    SmemRef, Tile, VmemBuffer,
};
use tpu_kiln::{
    Dim, DmaSem, Float, FloatDType, Hbm, Int, KilnError, Kx, Mask, Scalar, Tile as TypedTile,
    VmemBuf, with_builder,
};
use tpu_types::spec;

use super::linear::sigmoid_tile;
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
        let out = args.output(0)?;
        Ok(with_builder(b, |kx| -> Result<(), KilnError> {
            let inputs = inputs.typed(kx);
            let (start, count) = (kx.scalar::<Int>(start), kx.scalar::<Int>(count));
            let (kept, moved) = take_parts(kx, args, caches)?;
            let (qg, keys, v) = prepare(kx, &inputs, &kept, heads, eps, numerics);

            // Write the tokens into the cache.
            let span = (start, count);
            let first_row = kx.constant(0);
            let Moved { mut k_tile, mut v_tile, blocks } = moved;
            write_rows(kx, &kept.caches.0, keys, &mut k_tile, span, first_row, c, numerics);
            write_rows(kx, &kept.caches.1, v, &mut v_tile, span, first_row, c, numerics);

            // Row r attends up to start + r, and not past the last token.
            let end = start + count;
            let end_block = end + (CACHE_BLOCK - 1) as i32;
            let end_block = end_block / CACHE_BLOCK as i32;
            let query_rows = kx.iota([c, CACHE_BLOCK], 0);
            let query_start = start.broadcast_like(query_rows);
            let query_index = query_rows + query_start;
            let ends = end.broadcast_like(query_rows);
            let mask = chunk_mask(query_index, ends);
            let zero = kx.constant(0);
            let blocks_read = (zero, end_block);
            attend_blocks(kx, &kept, blocks, blocks_read, &mask, (heads, c), numerics);
            finish(kx, &kept, qg, &out, (heads, c), numerics);
            Ok(())
        })??)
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

impl AttentionInputs {
    /// The same tiles, typed.
    fn typed<'c>(&self, kx: Kx<'c>) -> Inputs<'c> {
        let wrap = |tile: Tile| kx.wrap::<2, Float>(tile);
        Inputs {
            qg: wrap(self.qg),
            k: wrap(self.k),
            v: wrap(self.v),
            q_norm: wrap(self.q_norm),
            k_norm: wrap(self.k_norm),
            rope: Rope {
                cos: wrap(self.rope.cos),
                sin_lo: wrap(self.rope.sin_lo),
                sin_hi: wrap(self.rope.sin_hi),
            },
        }
    }
}

/// [`AttentionInputs`] as typed tiles.
struct Inputs<'c> {
    qg: TypedTile<'c, 2, Float>,
    k: TypedTile<'c, 2, Float>,
    v: TypedTile<'c, 2, Float>,
    q_norm: TypedTile<'c, 2, Float>,
    k_norm: TypedTile<'c, 2, Float>,
    rope: Rope<'c>,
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
    Ok(with_builder(b, |kx| -> Result<(), KilnError> {
        let inputs = inputs.typed(kx);
        let c = inputs.qg.dims()[0];
        let (kept, moved) = take_parts(kx, scratch, caches)?;
        let (qg, keys, v) = prepare(kx, &inputs, &kept, heads, eps, numerics);
        let query_rows = kx.iota([c, CACHE_BLOCK], 0);
        let one = kx.constant(1);
        let Moved { mut k_tile, mut v_tile, blocks } = moved;
        let RowsOf { positions, first: offset, slots, cache_len } = rows;
        let positions = kx.wrap_smem::<1, Int>(positions);
        kx.for_range(0, slots as i32, (), |r, ()| {
            let at_position = r + offset;
            let position = positions.load([at_position.into()]);
            let base = r * cache_len as i32;
            let at = base + position;
            write_rows(kx, &kept.caches.0, keys, &mut k_tile, (at, one), r, c, numerics);
            write_rows(kx, &kept.caches.1, v, &mut v_tile, (at, one), r, c, numerics);
            let first = base / CACHE_BLOCK as i32;
            let last = at / CACHE_BLOCK as i32;
            let last = last + 1;
            let (bases, ats, own) = (
                base.broadcast_like(query_rows),
                at.broadcast_like(query_rows),
                r.broadcast_like(query_rows),
            );
            let mask = row_mask(query_rows, bases, ats, own);
            attend_blocks(kx, &kept, blocks, (first, last), &mask, (heads, c), numerics);
        });
        finish(kx, &kept, qg, out, (heads, c), numerics);
        Ok(())
    })??)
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
struct Kept<'c> {
    caches: (Hbm<'c, 2, Float>, Hbm<'c, 2, Float>),
    q: VmemBuf<'c, 2, Float>,
    m: VmemBuf<'c, 2, Float>,
    l: VmemBuf<'c, 2, Float>,
    acc: VmemBuf<'c, 2, Float>,
}

/// The buffers and semaphores of the DMAs of an attention kernel, which its
/// loops own: a tile on its way to each cache, and a block of each.
struct Moved<'c> {
    k_tile: (VmemBuf<'c, 2, Float>, DmaSem<'c>),
    v_tile: (VmemBuf<'c, 2, Float>, DmaSem<'c>),
    blocks: Blocks<'c>,
}

/// A block of each cache and the semaphores of their DMAs.
type Blocks<'c> = (VmemBuf<'c, 2, Float>, DmaSem<'c>, VmemBuf<'c, 2, Float>, DmaSem<'c>);

fn take_parts<'c>(
    kx: Kx<'c>,
    scratch: &mut impl TakeScratch,
    caches: (HbmRef, HbmRef),
) -> Result<(Kept<'c>, Moved<'c>), KernelError> {
    let buffer = |scratch: &mut dyn FnMut(usize) -> Result<VmemBuffer, KernelError>, i| {
        scratch(i).map(|buffer| kx.wrap_buffer::<2, Float>(buffer))
    };
    let mut vmem = |i: usize| scratch.vmem(i);
    let kept = Kept {
        caches: (kx.wrap_hbm(caches.0), kx.wrap_hbm(caches.1)),
        q: buffer(&mut vmem, 4)?,
        m: buffer(&mut vmem, 5)?,
        l: buffer(&mut vmem, 6)?,
        acc: buffer(&mut vmem, 7)?,
    };
    let k_tile = buffer(&mut vmem, 0)?;
    let v_tile = buffer(&mut vmem, 1)?;
    let k_block = buffer(&mut vmem, 2)?;
    let v_block = buffer(&mut vmem, 3)?;
    let mut semaphore = |i: usize| scratch.semaphore(i).map(|s| kx.wrap_semaphore(s));
    let moved = Moved {
        k_tile: (k_tile, semaphore(8)?),
        v_tile: (v_tile, semaphore(9)?),
        blocks: (k_block, semaphore(10)?, v_block, semaphore(11)?),
    };
    Ok((kept, moved))
}

/// Stores the normalized, rotated queries and empty statistics, and
/// returns the gates' source (`qg`, `f32`), the normalized, rotated keys and
/// the values (`f32[c, kv_width]`).
fn prepare<'c>(
    kx: Kx<'c>,
    inputs: &Inputs<'c>,
    parts: &Kept<'c>,
    heads: Heads,
    eps: f32,
    numerics: Numerics,
) -> (TypedTile<'c, 2, Float>, TypedTile<'c, 2, Float>, TypedTile<'c, 2, Float>) {
    let dtype = numerics.float_dtype();
    let Inputs { qg, k, v, q_norm, k_norm, .. } = *inputs;
    let c = qg.dims()[0];
    let rope = &inputs.rope;
    // Keys: norm over each head, rotate its first tile.
    let mut key_tiles = Vec::new();
    for g in 0..heads.attention_kv {
        let base = g * HEAD_DIM;
        let (ka, kb) = (window(k, c, base), window(k, c, base + LANES));
        let (ka, kb) = rms_norm(ka, kb, k_norm, c, eps);
        key_tiles.push(rope.apply(kx, ka));
        key_tiles.push(kb);
    }
    let keys = kx.concat(&key_tiles, 1);
    for h in 0..heads.attention {
        let head = h * 2 * HEAD_DIM;
        let (qa, qb) = (window(qg, c, head), window(qg, c, head + LANES));
        let (qa, qb) = rms_norm(qa, qb, q_norm, c, eps);
        let qa = rope.apply(kx, qa);
        let column = h * HEAD_DIM;
        let (qa, qb) = (qa.cast(dtype), qb.cast(dtype));
        parts.q.store_at([Dim::All, Dim::ds(column as i32, LANES)], qa);
        parts.q.store_at([Dim::All, Dim::ds((column + LANES) as i32, LANES)], qb);
    }
    let floor = kx.full([c, heads.attention * LANES], FloatDType::F32, -1e30);
    parts.m.store(floor);
    parts.l.store(parts.l.zeros());
    parts.acc.store(parts.acc.zeros());
    (qg, keys, v)
}

/// Which keys the query rows of a chunk do not attend to: those past the query's own position
/// and those past the last token.
fn chunk_mask<'c>(
    query_index: TypedTile<'c, 2, Int>,
    ends: TypedTile<'c, 2, Int>,
) -> impl Fn(TypedTile<'c, 2, Int>) -> TypedTile<'c, 2, Mask> {
    move |key_index| {
        let after_query = key_index.gt(query_index);
        let after_tokens = key_index.ge(ends);
        after_query | after_tokens
    }
}

/// Which keys row `own` of a batch does not attend to: those outside its slot or past its
/// position, and every key of the other rows.
fn row_mask<'c>(
    query_rows: TypedTile<'c, 2, Int>,
    bases: TypedTile<'c, 2, Int>,
    ats: TypedTile<'c, 2, Int>,
    own: TypedTile<'c, 2, Int>,
) -> impl Fn(TypedTile<'c, 2, Int>) -> TypedTile<'c, 2, Mask> {
    move |key_index| {
        let after = key_index.gt(ats);
        let before = key_index.lt(bases);
        let other = query_rows.ne_tile(own);
        let outside = after | before;
        outside | other
    }
}

/// Attends from the queries in `kept` to cache blocks `first..last` (in
/// [`CACHE_BLOCK`]s), with a running softmax; `mask` tells, from the cache
/// row of each `[c, CACHE_BLOCK]` score, which scores to drop.
#[allow(clippy::too_many_arguments)]
fn attend_blocks<'c>(
    kx: Kx<'c>,
    kept: &Kept<'c>,
    blocks: Blocks<'c>,
    (first, last): (Scalar<'c, Int>, Scalar<'c, Int>),
    mask: &impl Fn(TypedTile<'c, 2, Int>) -> TypedTile<'c, 2, Mask>,
    (heads, c): (Heads, i64),
    numerics: Numerics,
) {
    let dtype = numerics.float_dtype();
    let block = CACHE_BLOCK;
    let (mut k_block, mut k_sem, mut v_block, mut v_sem) = blocks;
    let (k_cache, v_cache) = &kept.caches;
    let key_columns = kx.iota([c, block], 1);
    kx.for_range(first, last, (), |i, ()| {
        let first = (i * block as i32).multiple_of(block as i32);
        let rows = [Dim::ds(first, block), Dim::All];
        let k_dma = k_block.copy_in(&k_cache.view::<2, _>(rows), &mut k_sem);
        let v_dma = v_block.copy_in(&v_cache.view::<2, _>(rows), &mut v_sem);
        k_dma.wait();
        v_dma.wait();
        let key_block = k_block.load();
        let value_block = v_block.load();
        let key_first = first.broadcast_like(key_columns);
        let key_index = key_columns + key_first;
        let masked = mask(key_index);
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
            let stat = [Dim::All, Dim::ds((h * LANES) as i32, LANES)];
            let (low, high) = (
                [Dim::All, Dim::ds(column as i32, LANES)],
                [Dim::All, Dim::ds((column + LANES) as i32, LANES)],
            );
            let qa = kept.q.load_at(low);
            let qb = kept.q.load_at(high);
            let ka = window(key_block, block, base);
            let kb = window(key_block, block, base + LANES);
            let sa = qa.dot_with(ka, precise);
            let sb = qb.dot_with(kb, precise);
            let scores = sa + sb;
            let scale = scores.splat(1.0 / (HEAD_DIM as f64).sqrt());
            let scores = scores * scale;
            let floor = scores.splat(-1e30);
            let scores = masked.select(floor, scores);

            let old_max = kept.m.load_at(stat);
            let row_max = scores.reduce_max(1).broadcast_to([c, LANES]);
            let new_max = old_max.max(row_max);
            // `block` is the width of a tile, so the row statistics and the
            // scores have the same shape.
            let shifted = scores - new_max;
            let p = shifted.exp();
            let drift = old_max - new_max;
            let correction = drift.exp();
            let old_sum = kept.l.load_at(stat);
            let scaled_sum = old_sum * correction;
            let row_sum = p.sum(1).broadcast_to([c, LANES]);
            let new_sum = scaled_sum + row_sum;
            kept.m.store_at(stat, new_max);
            kept.l.store_at(stat, new_sum);

            let va = window(value_block, block, base);
            let vb = window(value_block, block, base + LANES);
            for (part, values) in [(low, va), (high, vb)] {
                let old = kept.acc.load_at(part);
                let old = old * correction;
                let weights = p.cast(dtype);
                let added = weights.dot_with(values, plain);
                let new = old + added;
                kept.acc.store_at(part, new);
            }
        }
    });
}

/// Normalizes the attention output, gates it, and stores it in `out`.
fn finish<'c>(
    kx: Kx<'c>,
    kept: &Kept<'c>,
    qg: TypedTile<'c, 2, Float>,
    out: &impl Window,
    (heads, c): (Heads, i64),
    numerics: Numerics,
) {
    let dtype = numerics.float_dtype();
    for h in 0..heads.attention {
        let head = h * 2 * HEAD_DIM;
        let column = h * HEAD_DIM;
        let sum = kept.l.load_at([Dim::All, Dim::ds((h * LANES) as i32, LANES)]);
        // A row that attended to nothing (a batch row without a sequence)
        // has a zero sum and a zero output, not 0 / 0.
        let zero = sum.splat(0.0);
        let empty = sum.le(zero);
        let one = sum.splat(1.0);
        let sum = empty.select(one, sum);
        for half in 0..2 {
            let part = [Dim::All, Dim::ds((column + half * LANES) as i32, LANES)];
            let acc = kept.acc.load_at(part);
            let attended = acc / sum;
            let gate = window(qg, c, head + HEAD_DIM + half * LANES);
            let gate = sigmoid_tile(gate);
            let gated = (attended * gate).cast(dtype);
            if let Some(gated) = gated.into_raw() {
                let part = [Ix::All, Ix::ds((column + half * LANES) as i32, LANES)];
                kx.raw(|b| b.store(&out.window(part), gated));
            }
        }
    }
}

/// Writes rows `first_row..first_row + count` of `rows` (`f32[c, width]`)
/// into rows `start..start + count` of `cache`, one aligned [`WRITE_BLOCK`]
/// at a time: each block the rows touch is read into `tile`, given its new
/// rows, picked from `rows` by a product with a 0/1 matrix (exact: one
/// `bf16` pass on `bf16` values, or `f32` precision), and written back. A
/// `bf16` row is half of a packed sublane, so it is never moved alone.
#[allow(clippy::too_many_arguments)]
fn write_rows<'c>(
    kx: Kx<'c>,
    cache: &Hbm<'c, 2, Float>,
    rows: TypedTile<'c, 2, Float>,
    (tile, semaphore): &mut (VmemBuf<'c, 2, Float>, DmaSem<'c>),
    (start, count): (Scalar<'c, Int>, Scalar<'c, Int>),
    first_row: Scalar<'c, Int>,
    c: i64,
    numerics: Numerics,
) {
    let dtype = numerics.float_dtype();
    let width = rows.dims()[1];
    let source = rows.cast(dtype);
    let end = start + count;
    let first = start / WRITE_BLOCK as i32;
    let last = end - 1;
    let last = last / WRITE_BLOCK as i32;
    let last = last + 1;
    let picks_rows = kx.iota([WRITE_BLOCK, c], 0);
    let picks_columns = kx.iota([WRITE_BLOCK, c], 1);
    let one = kx.full([WRITE_BLOCK, c], dtype, 1.0);
    let zero = kx.full([WRITE_BLOCK, c], dtype, 0.0);
    let block_rows = kx.iota([WRITE_BLOCK, width], 0);
    let starts = start.broadcast_like(block_rows);
    let ends = end.broadcast_like(block_rows);
    let exact = DotOptions { precision: numerics.precision(), ..DotOptions::default() };
    kx.for_range(first, last, (), |i, ()| {
        let block_start = (i * WRITE_BLOCK as i32).multiple_of(WRITE_BLOCK as i32);
        let window = [Dim::ds(block_start, WRITE_BLOCK), Dim::All];
        tile.copy_in(&cache.view::<2, _>(window), semaphore).wait();
        let old = tile.load().cast(FloatDType::F32);
        // Row i of the block is row block_start + i - start + first_row of
        // `rows`.
        let shift = block_start - start;
        let shift = shift + first_row;
        let shift = shift.broadcast_like(picks_rows);
        let wanted = picks_rows + shift;
        let picks = picks_columns.eq_tile(wanted);
        let selection = picks.select(one, zero);
        let new = selection.dot_with(source, exact);
        let offset = block_start.broadcast_like(block_rows);
        let row = block_rows + offset;
        let from_start = row.ge(starts);
        let before_end = row.lt(ends);
        let written = from_start & before_end;
        let updated = written.select(new, old).cast(dtype);
        tile.store(updated);
        tile.copy_out(&cache.view::<2, _>(window), semaphore).wait();
    });
}

/// The `[rows, LANES]` window of `x` starting at `column`.
fn window<'c>(x: TypedTile<'c, 2, Float>, rows: i64, column: i64) -> TypedTile<'c, 2, Float> {
    x.slice([0, column], [rows, LANES])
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
        let rotated = with_builder(b, |kx| {
            let wrap = |tile: Tile| kx.wrap::<2, Float>(tile);
            let rope =
                Rope { cos: wrap(self.cos), sin_lo: wrap(self.sin_lo), sin_hi: wrap(self.sin_hi) };
            rope.apply(kx, wrap(x)).into_raw()
        })?;
        rotated.ok_or_else(|| KernelError::Shape("a tile was refused".to_owned()))
    }
}

/// [`Rotation`] as typed tiles.
#[derive(Clone, Copy)]
struct Rope<'c> {
    cos: TypedTile<'c, 2, Float>,
    sin_lo: TypedTile<'c, 2, Float>,
    sin_hi: TypedTile<'c, 2, Float>,
}

impl<'c> Rope<'c> {
    fn apply(&self, kx: Kx<'c>, x: TypedTile<'c, 2, Float>) -> TypedTile<'c, 2, Float> {
        let from_above = x.roll(kx.int(96), 1);
        let from_below = x.roll(kx.int(32), 1);
        let plain = x * self.cos;
        let low = from_above * self.sin_lo;
        let high = from_below * self.sin_hi;
        let sum = plain + low;
        sum + high
    }
}

/// RMS norm over a head given as two lane tiles of `rows` rows, scaled by
/// `scale` (`f32[1, HEAD_DIM]`).
fn rms_norm<'c>(
    low: TypedTile<'c, 2, Float>,
    high: TypedTile<'c, 2, Float>,
    scale: TypedTile<'c, 2, Float>,
    rows: i64,
    eps: f32,
) -> (TypedTile<'c, 2, Float>, TypedTile<'c, 2, Float>) {
    let (low_squares, high_squares) = (low * low, high * high);
    let (low_sum, high_sum) = (low_squares.sum(1), high_squares.sum(1));
    let sum = low_sum + high_sum;
    let width = sum.splat(HEAD_DIM as f64);
    let mean = sum / width;
    let eps = mean.splat(f64::from(eps));
    let variance = mean + eps;
    let inv_rms = variance.rsqrt().broadcast_to([rows, LANES]);
    let scale_low = scale.slice([0, 0], [1, LANES]);
    let scale_high = scale.slice([0, LANES], [1, LANES]);
    let scale_low = scale_low.broadcast_to([rows, LANES]);
    let scale_high = scale_high.broadcast_to([rows, LANES]);
    let low = low * inv_rms;
    let high = high * inv_rms;
    (low * scale_low, high * scale_high)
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
