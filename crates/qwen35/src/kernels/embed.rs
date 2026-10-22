//! Embedding lookup.

use tpu_kernel::{Comparison, DType, Grid, IndexMap, Kernel, KernelError, OperandSpec};
use tpu_types::spec;

use super::ROWS;

/// Rows of a `bf16` tile: the block the table is read in.
const TABLE_BLOCK: i64 = 16;

/// Row `token` of an embedding table `bf16[vocab, width]`, as `f32[ROWS,
/// width]` with every row equal to it.
///
/// `vocab` must be a multiple of 16. The scalar-prefetch input is
/// `s32[2] = [token / 16, token % 16]`: the table is fetched one aligned
/// block at a time, which keeps the DMA to whole tiles, and the body picks
/// the row out of it.
pub fn embed(vocab: i64, width: i64) -> Result<Kernel, KernelError> {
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
            spec::f32([ROWS, width]),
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
            b.store(&args.output(0)?, embedding)
        })
}
