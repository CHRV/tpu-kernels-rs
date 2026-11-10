//! Embedding lookup.

use tpu_kernel::{DType, Grid, IndexMap, Kernel, KernelError};
use tpu_kiln::{Dim, FloatDType, IntDType, Signature, Spec, Target};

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
    let dtype = numerics.float_dtype();
    let mut kernel = Signature::new("embed");
    kernel.grid(Grid::new([1]));
    let position = kernel.scalar_prefetch(Spec::new(IntDType::S32, [2]));
    let table = kernel.input_blocked(
        Spec::new(FloatDType::BF16, [vocab, width]),
        [TABLE_BLOCK, width],
        IndexMap::new(|ib, _| {
            let prefetch = ib.prefetch(0)?;
            Ok(vec![ib.smem_load(&prefetch, &[0.into()])?, ib.constant(0)])
        }),
    );
    let out = kernel.output_blocked(
        Spec::new(dtype, [ROWS, width]),
        [ROWS, width],
        IndexMap::new(|ib, _| Ok(vec![ib.constant(0), ib.constant(0)])),
    );
    Ok(kernel.build(move |kx, args| {
        let position = kx.open_prefetch(args, position)?;
        let row = position.load([1.into()]);
        let block = kx.open_in(args, table)?.load().cast(FloatDType::F32);
        let rows = kx.iota([TABLE_BLOCK, width], 0);
        let wanted = row.broadcast_like(rows);
        let is_row = rows.eq_tile(wanted);
        let zero = block.splat(0.0);
        let picked = is_row.select(block, zero);
        let embedding = picked.sum(0).broadcast_to([ROWS, width]);
        kx.open_out(args, out)?.store(embedding.cast(dtype));
        Ok(())
    })?)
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
    let dtype = numerics.float_dtype();
    let mut kernel = Signature::new("embed_chunk");
    kernel.grid(Grid::new([chunk]));
    let positions = kernel.scalar_prefetch(Spec::new(IntDType::S32, [2 * chunk]));
    let table = kernel.input_blocked(
        Spec::new(FloatDType::BF16, [vocab, width]),
        [TABLE_BLOCK, width],
        IndexMap::new(|ib, grid| {
            let prefetch = ib.prefetch(0)?;
            let at = ib.imul(grid[0], 2);
            Ok(vec![ib.smem_load(&prefetch, &[at.into()])?, ib.constant(0)])
        }),
    );
    let out = kernel.output_blocked(
        Spec::new(dtype, [chunk, width]),
        [output_block, width],
        IndexMap::new(move |ib, grid| {
            Ok(vec![ib.idiv(grid[0], output_block as i32), ib.constant(0)])
        }),
    );
    Ok(kernel.build(move |kx, args| {
        let token = kx.program_id(0);
        let positions = kx.open_prefetch(args, positions)?;
        let at = token * 2 + 1;
        let row = positions.load([at.into()]);
        let block = kx.open_in(args, table)?.load().cast(FloatDType::F32);
        let rows = kx.iota([TABLE_BLOCK, width], 0);
        let wanted = row.broadcast_like(rows);
        let is_row = rows.eq_tile(wanted);
        let zero = block.splat(0.0);
        let picked = is_row.select(block, zero);
        let embedding = picked.sum(0).broadcast_to([output_block, width]);
        // Row `token % output_block` of the output block.
        let out = kx.open_out(args, out)?;
        let previous = out.load().cast(FloatDType::F32);
        let slot = token % output_block as i32;
        let slots = kx.iota([output_block, width], 0);
        let wanted = slot.broadcast_like(slots);
        let is_slot = slots.eq_tile(wanted);
        let updated = is_slot.select(embedding, previous);
        out.store(updated.cast(dtype));
        Ok(())
    })?)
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
    let dtype = numerics.float_dtype();
    let mut kernel = Signature::new("take_rows");
    let first = kernel.scalar_prefetch(Spec::new(IntDType::S32, [1]));
    let x = kernel.input(Spec::new(dtype, [chunk, width]));
    let out = kernel.output(Spec::new(dtype, [ROWS, width]));
    Ok(kernel.build(move |kx, args| {
        let first = kx.open_prefetch(args, first)?.load([0.into()]);
        let x = kx.open_in(args, x)?.load();
        // Rolled as `f32`: `bf16` rows are packed in pairs.
        let x = x.cast(FloatDType::F32);
        // Rolling by `chunk - first` brings row `first` to row 0.
        let shift = chunk as i32 - first;
        let shift = shift % chunk as i32;
        let rolled = x.roll(shift, 0);
        let head = rolled.slice([0, 0], [ROWS, width]);
        kx.open_out(args, out)?.store(head.cast(dtype));
        Ok(())
    })?)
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
    match (FloatDType::new(dtype), IntDType::new(dtype)) {
        (Some(dtype), _) => copy_rows(dtype, rows, width, total),
        (_, Some(dtype)) => copy_rows(dtype, rows, width, total),
        _ => Err(KernelError::UnsupportedDType { op: "copy_into", dtype }),
    }
}

/// [`copy_into`] for a dtype of one kind.
fn copy_rows<T: Target>(
    dtype: T,
    rows: i64,
    width: i64,
    total: i64,
) -> Result<Kernel, KernelError> {
    let mut signature = Signature::new("copy_into");
    let offsets = signature.scalar_prefetch(Spec::new(IntDType::S32, [1]));
    let source = signature.input_hbm(Spec::new(dtype, [rows, width]));
    let slots = signature.input_hbm(Spec::new(dtype, [total, width]));
    let target = signature.output_hbm(Spec::new(dtype, [total, width]));
    signature.alias_hbm(slots, target);
    let semaphore = signature.scratch_dma_semaphore();
    Ok(signature.build(move |kx, args| {
        let offset = kx.open_prefetch(args, offsets)?.load([0.into()]);
        let offset = offset.multiple_of(TABLE_BLOCK as i32);
        let source = kx.open_hbm_in(args, source)?;
        let target = kx.open_hbm_out(args, target)?;
        let mut semaphore = kx.open_scratch_semaphore(args, semaphore)?;
        let window = target.view::<2, _>([Dim::ds(offset, rows), Dim::All]);
        source.all().copy_to(&window, &mut semaphore).wait();
        Ok(())
    })?)
}
