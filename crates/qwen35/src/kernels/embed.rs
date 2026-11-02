//! Embedding lookup.

use tpu_kernel::{Comparison, DType, Grid, IndexMap, Ix, Kernel, KernelError, OperandSpec};
use tpu_types::spec;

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
    Kernel::builder("embed")
        .grid(Grid::new([1]))
        .scalar_prefetch(spec::s32([2]))
        .input(OperandSpec::blocked(
            spec::bf16([vocab, width]),
            [TABLE_BLOCK, width],
            IndexMap::new(|ib, _| {
                let prefetch = ib.prefetch(0)?;
                Ok(vec![ib.smem_load(&prefetch, &[0.into()])?, ib.constant(0)])
            }),
        ))
        .output(OperandSpec::blocked(
            numerics.spec([ROWS, width]),
            [ROWS, width],
            IndexMap::new(|ib, _| Ok(vec![ib.constant(0), ib.constant(0)])),
        ))
        .build(move |b, args| {
            let position = args.prefetch(0)?;
            let row = b.smem_load(&position, &[1.into()])?;
            let block = b.load(&args.input(0)?)?;
            let block = b.cast(block, DType::F32)?;
            let rows = b.iota(&[TABLE_BLOCK, width], 0)?;
            let wanted = b.broadcast(row, rows)?;
            let is_row = b.compare_tiles(rows, Comparison::Eq, wanted)?;
            let zero = b.splat(0.0, block)?;
            let picked = b.select_tiles(is_row, block, zero)?;
            let embedding = b.reduce_sum(picked, 0)?;
            let embedding = b.broadcast_to(embedding, &[ROWS, width])?;
            let embedding = b.cast(embedding, numerics.dtype())?;
            b.store(&args.output(0)?, embedding)
        })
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
    Kernel::builder("embed_chunk")
        .grid(Grid::new([chunk]))
        .scalar_prefetch(spec::s32([2 * chunk]))
        .input(OperandSpec::blocked(
            spec::bf16([vocab, width]),
            [TABLE_BLOCK, width],
            IndexMap::new(|ib, grid| {
                let prefetch = ib.prefetch(0)?;
                let at = ib.imul(grid[0], 2);
                Ok(vec![ib.smem_load(&prefetch, &[at.into()])?, ib.constant(0)])
            }),
        ))
        .output(OperandSpec::blocked(
            numerics.spec([chunk, width]),
            [output_block, width],
            IndexMap::new(move |ib, grid| {
                Ok(vec![ib.idiv(grid[0], output_block as i32), ib.constant(0)])
            }),
        ))
        .build(move |b, args| {
            let token = b.program_id(0)?;
            let prefetch = args.prefetch(0)?;
            let at = b.imul(token, 2);
            let at = b.iadd(at, 1);
            let row = b.smem_load(&prefetch, &[at.into()])?;
            let block = b.load(&args.input(0)?)?;
            let block = b.cast(block, DType::F32)?;
            let rows = b.iota(&[TABLE_BLOCK, width], 0)?;
            let wanted = b.broadcast(row, rows)?;
            let is_row = b.compare_tiles(rows, Comparison::Eq, wanted)?;
            let zero = b.splat(0.0, block)?;
            let picked = b.select_tiles(is_row, block, zero)?;
            let embedding = b.reduce_sum(picked, 0)?;
            let embedding = b.broadcast_to(embedding, &[output_block, width])?;
            // Row `token % output_block` of the output block.
            let out = args.output(0)?;
            let previous = b.load(&out)?;
            let previous = b.cast(previous, DType::F32)?;
            let slot = b.irem(token, output_block as i32);
            let slots = b.iota(&[output_block, width], 0)?;
            let wanted = b.broadcast(slot, slots)?;
            let is_slot = b.compare_tiles(slots, Comparison::Eq, wanted)?;
            let updated = b.select_tiles(is_slot, embedding, previous)?;
            let updated = b.cast(updated, numerics.dtype())?;
            b.store(&out, updated)
        })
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
    Kernel::builder("take_rows")
        .scalar_prefetch(spec::s32([1]))
        .input(OperandSpec::vmem(numerics.spec([chunk, width])))
        .output(OperandSpec::vmem(numerics.spec([ROWS, width])))
        .build(move |b, args| {
            let prefetch = args.prefetch(0)?;
            let first = b.smem_load(&prefetch, &[0.into()])?;
            let x = b.load(&args.input(0)?)?;
            // Rolled as `f32`: `bf16` rows are packed in pairs.
            let x = b.cast(x, DType::F32)?;
            // Rolling by `chunk - first` brings row `first` to row 0.
            let shift = b.isub(chunk as i32, first);
            let shift = b.irem(shift, chunk as i32);
            let rolled = b.roll(x, shift, 0)?;
            let head = b.slice(rolled, &[0, 0], &[ROWS, width])?;
            let head = b.cast(head, numerics.dtype())?;
            b.store(&args.output(0)?, head)
        })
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
    let array = |rows: i64| OperandSpec::hbm(tpu_types::TensorSpec::new(dtype, vec![rows, width]));
    Kernel::builder("copy_into")
        .scalar_prefetch(spec::s32([1]))
        .input(array(rows))
        .input(array(total))
        .output(array(total))
        .alias(1, 0)
        .scratch(tpu_kernel::ScratchSpec::DmaSemaphore)
        .build(move |b, args| {
            let prefetch = args.prefetch(0)?;
            let offset = b.smem_load(&prefetch, &[0.into()])?;
            let offset = b.multiple_of(offset, TABLE_BLOCK as i32);
            let (source, target) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let semaphore = args.take_semaphore(0)?;
            let copy = b.copy_hbm(source, target.at([Ix::ds(offset, rows), Ix::All]), semaphore)?;
            let _ = b.wait_hbm(copy);
            Ok(())
        })
}
