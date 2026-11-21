//! Embedding lookup.

use tpu_kernel::{DType, IndexMap, Kernel, KernelError};
use tpu_kiln::{Dim, DmaSem, Float, FloatDType, Hbm, Int, IntDType, Kx, Smem, Target, Vmem};

use super::{Numerics, ROWS};

/// Rows of a `bf16` tile: the block the table is read in.
const TABLE_BLOCK: i64 = 16;

/// Row `token` of an embedding table `bf16[vocab, width]`, as `[ROWS,
/// width]` (of the `numerics` type) with every row equal to it.
///
/// `vocab` must be a multiple of 16. The scalar-prefetch input is
/// `s32[2] = [token / 16, token % 16]`: the table is fetched one aligned
/// block at a time, which keeps the DMA to whole tiles, and the body picks
/// the row out of it.
pub fn embed(vocab: i64, width: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    if vocab % TABLE_BLOCK != 0 {
        return Err(KernelError::Shape(format!("{vocab} embedding rows is not a multiple of 16")));
    }
    Ok(embed_row(vocab, width, numerics.float_dtype())?)
}

/// The aligned table block of the token, `s32[0]` of the prefetched position.
fn table_block_of_position() -> IndexMap {
    IndexMap::new(|ib, _| {
        let prefetch = ib.prefetch(0)?;
        Ok(vec![ib.smem_load(&prefetch, &[0.into()])?, ib.constant(0)])
    })
}

/// The aligned table block of token `grid[0]`, from the prefetched positions.
fn table_block_of_token() -> IndexMap {
    IndexMap::new(|ib, grid| {
        let prefetch = ib.prefetch(0)?;
        let at = ib.imul(grid[0], 2);
        Ok(vec![ib.smem_load(&prefetch, &[at.into()])?, ib.constant(0)])
    })
}

/// The block of `output_block` rows that token `grid[0]` is written in.
fn output_block_of_token(output_block: i64) -> IndexMap {
    IndexMap::new(move |ib, grid| Ok(vec![ib.idiv(grid[0], output_block as i32), ib.constant(0)]))
}

/// The whole array, at every step.
fn whole() -> IndexMap {
    IndexMap::new(|ib, _| Ok(vec![ib.constant(0), ib.constant(0)]))
}

/// [`embed`], its check made.
#[tpu_kiln::kernel(name = "embed", grid = [1])]
fn embed_row(
    kx: Kx,
    #[prefetch([2])] position: &Smem<1, Int>,
    #[blocked(FloatDType::BF16, [vocab, width], [TABLE_BLOCK, width], table_block_of_position())]
    table: &Vmem<2, Float>,
    #[blocked(dtype, [ROWS, width], [ROWS, width], whole())] out: &mut Vmem<2, Float>,
    vocab: i64,
    width: i64,
    dtype: FloatDType,
) {
    let row = position.load([1.into()]);
    let block = table.load().cast(FloatDType::F32);
    let rows = kx.iota([TABLE_BLOCK, width], 0);
    let wanted = row.broadcast_like(rows);
    let is_row = rows.eq_tile(wanted);
    let zero = block.splat(0.0);
    let picked = is_row.select(block, zero);
    let embedding = picked.sum(0).broadcast_to([ROWS, width]);
    out.store(embedding.cast(dtype));
}

/// The embeddings of `chunk` tokens, as `[chunk, width]` (of the
/// `numerics` type) with row `r` for token `r`.
///
/// The scalar-prefetch input is `s32[2 * chunk]`, `[token / 16, token % 16]`
/// for each token in order (padding rows can name any token). Grid step `i`
/// fetches the aligned table block of token `i` and writes its row into the
/// output block (one tile: 8 rows of `f32`, 16 of `bf16`), which stays in
/// VMEM while consecutive steps fill it.
pub fn embed_chunk(
    chunk: i64,
    vocab: i64,
    width: i64,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    let output_block = if numerics == Numerics::Bf16 { 16 } else { 8 };
    if vocab % TABLE_BLOCK != 0 || chunk % output_block != 0 {
        return Err(KernelError::Shape(format!(
            "{vocab} embedding rows, {chunk} tokens: need multiples of 16 and {output_block}"
        )));
    }
    Ok(embed_rows(chunk, vocab, width, output_block, numerics.float_dtype())?)
}

/// [`embed_chunk`], its check made: `output_block` rows of the output at a time.
#[tpu_kiln::kernel(name = "embed_chunk", grid = [chunk])]
fn embed_rows(
    kx: Kx,
    #[prefetch([2 * chunk])] positions: &Smem<1, Int>,
    #[blocked(FloatDType::BF16, [vocab, width], [TABLE_BLOCK, width], table_block_of_token())]
    table: &Vmem<2, Float>,
    #[blocked(dtype, [chunk, width], [output_block, width], output_block_of_token(output_block))]
    out: &mut Vmem<2, Float>,
    chunk: i64,
    vocab: i64,
    width: i64,
    output_block: i64,
    dtype: FloatDType,
) {
    let token = kx.program_id(0);
    let at = token * 2 + 1;
    let row = positions.load([at.into()]);
    let block = table.load().cast(FloatDType::F32);
    let rows = kx.iota([TABLE_BLOCK, width], 0);
    let wanted = row.broadcast_like(rows);
    let is_row = rows.eq_tile(wanted);
    let zero = block.splat(0.0);
    let picked = is_row.select(block, zero);
    let embedding = picked.sum(0).broadcast_to([output_block, width]);
    // Row `token % output_block` of the output block.
    let previous = out.load().cast(FloatDType::F32);
    let slot = token % output_block as i32;
    let slots = kx.iota([output_block, width], 0);
    let wanted = slot.broadcast_like(slots);
    let is_slot = slots.eq_tile(wanted);
    let updated = is_slot.select(embedding, previous);
    out.store(updated.cast(dtype));
}

/// Rows `first..first + ROWS` of a chunk `[chunk, width]` (wrapping past
/// its end), as `[ROWS, width]`: with `first` the last token of a prompt,
/// row 0 is that token, ready for the one-token kernels.
///
/// The scalar-prefetch input is `s32[1] = [first]`.
pub fn take_rows(chunk: i64, width: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    if chunk % ROWS != 0 {
        return Err(KernelError::Shape(format!("a chunk of {chunk} rows is not whole tiles")));
    }
    Ok(take_first(chunk, width, numerics.float_dtype())?)
}

/// [`take_rows`], its check made.
#[tpu_kiln::kernel(name = "take_rows")]
fn take_first(
    #[prefetch([1])] first: &Smem<1, Int>,
    #[vmem(dtype, [chunk, width])] x: &Vmem<2, Float>,
    #[vmem(dtype, [ROWS, width])] out: &mut Vmem<2, Float>,
    chunk: i64,
    width: i64,
    dtype: FloatDType,
) {
    let first = first.load([0.into()]);
    // Rolled as `f32`: `bf16` rows are packed in pairs.
    let x = x.load().cast(FloatDType::F32);
    // Rolling by `chunk - first` brings row `first` to row 0.
    let shift = chunk as i32 - first;
    let shift = shift % chunk as i32;
    let rolled = x.roll(shift, 0);
    let head = rolled.slice([0, 0], [ROWS, width]);
    out.store(head.cast(dtype));
}

/// Copies `source` (`[rows, width]` of `dtype`, in HBM) into rows `offset..
/// offset + rows` of `target` (`[total, width]`, in HBM), with one DMA: the
/// output is `target`, aliased to the input and updated in place. This puts
/// the state of one sequence into its slot of a batch.
///
/// The scalar-prefetch input is `s32[1] = [offset]`, a multiple of 16.
pub fn copy_into(rows: i64, width: i64, total: i64, dtype: DType) -> Result<Kernel, KernelError> {
    if rows % TABLE_BLOCK != 0 || total % rows != 0 {
        return Err(KernelError::Shape(format!(
            "{rows} rows into {total}: need slots of 16k rows"
        )));
    }
    Ok(match (FloatDType::new(dtype), IntDType::new(dtype)) {
        (Some(dtype), _) => copy_rows(dtype, rows, width, total)?,
        (_, Some(dtype)) => copy_rows(dtype, rows, width, total)?,
        _ => return Err(KernelError::UnsupportedDType { op: "copy_into", dtype }),
    })
}

/// [`copy_into`] for a dtype of one kind; `_slots` is the input `target` is aliased to.
#[tpu_kiln::kernel(name = "copy_into")]
fn copy_rows<T: Target>(
    #[prefetch([1])] offsets: &Smem<1, Int>,
    #[hbm(dtype, [rows, width])] source: &Hbm<2, T::Kind>,
    #[hbm(dtype, [total, width])] _slots: &Hbm<2, T::Kind>,
    #[hbm(dtype, [total, width])]
    #[alias(_slots)]
    target: &mut Hbm<2, T::Kind>,
    #[scratch] mut semaphore: DmaSem,
    dtype: T,
    rows: i64,
    width: i64,
    total: i64,
) {
    let offset = offsets.load([0.into()]).multiple_of(TABLE_BLOCK as i32);
    let window = target.view::<2, _>([Dim::ds(offset, rows), Dim::All]);
    source.all().copy_to(&window, &mut semaphore).wait();
}
