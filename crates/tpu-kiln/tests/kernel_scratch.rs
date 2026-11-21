//! `#[scratch]` parameters of `#[tpu_kiln::kernel]`: two DMA kernels of
//! `tpu-transformer-kernels` (`copy_into`, `insert_rows`) declared by their signatures give the
//! Mosaic and the StableHLO call of the originals, byte for byte. Streams and remote copies are
//! checked next to their raw versions, in `streams.rs` and `extras.rs`.

use tpu_kernel::{DType, Kernel};
use tpu_transformer_kernels::Numerics;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The Mosaic and the StableHLO of `kernel`.
fn lowered(kernel: &Kernel) -> Result<(String, String)> {
    let lowered = tpu_runtime::lower(kernel, Default::default())?;
    Ok((lowered.mosaic, lowered.stablehlo))
}

fn assert_same(old: &Kernel, new: &Kernel, case: &str) -> Result {
    let (old, new) = (lowered(old)?, lowered(new)?);
    assert_eq!(new.0, old.0, "Mosaic of {case}");
    assert_eq!(new.1, old.1, "StableHLO of {case}");
    Ok(())
}

/// The ported kernels, under the names of the originals.
mod ported {
    use tpu_kernel::{ContractPrecision, DotOptions};
    use tpu_kiln::{
        Dim, DmaBuf, DmaSem, Float, FloatDType, Hbm, Int, KilnError, Kx, Smem, Target, Vmem,
        VmemBuf,
    };

    /// Rows of a `bf16` tile.
    const BLOCK: i64 = 16;

    /// `source` into the rows `[offset, offset + rows)` of `target`, aliased to `slots`: the
    /// original is generic over the kind, and so is this one.
    #[tpu_kiln::kernel(name = "copy_into")]
    pub fn copy_into<T: Target>(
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
        let offset = offsets.load([0.into()]).multiple_of(BLOCK as i32);
        let window = target.view::<2, _>([Dim::ds(offset, rows), Dim::All]);
        source.all().copy_to(&window, &mut semaphore).wait();
    }

    /// The original's check, which the signature cannot make.
    pub fn insert_rows(
        chunk: i64,
        width: i64,
        feature_rows: i64,
        dtype: FloatDType,
        precision: Option<ContractPrecision>,
        paired: bool,
    ) -> Result<tpu_kernel::Kernel, KilnError> {
        assert_eq!(feature_rows % BLOCK, 0);
        if paired {
            insert_rows_paired(chunk, width, feature_rows, dtype, precision)
        } else {
            insert_rows_apart(chunk, width, feature_rows, dtype, precision)
        }
    }

    /// The body of `insert_rows`, given a way to fetch a block of feature rows into VMEM.
    #[allow(clippy::too_many_arguments)]
    fn insert_body<'c>(
        kx: Kx<'c>,
        prefetch: &Smem<'c, 1, Int>,
        x: &Vmem<'c, 2, Float>,
        features: &Hbm<'c, 2, Float>,
        out: &mut Vmem<'c, 2, Float>,
        chunk: i64,
        width: i64,
        dtype: FloatDType,
        precision: Option<ContractPrecision>,
        mut fetch: impl FnMut(&tpu_kiln::HbmView<'c, 2, Float>) -> tpu_kiln::Tile<'c, 2, Float>,
    ) {
        let to = prefetch.load([0.into()]);
        let from = prefetch.load([1.into()]);
        let count = prefetch.load([2.into()]);
        let x = x.load().cast(FloatDType::F32);
        let rows = kx.iota([chunk, width], 0);
        let shift = from - to;
        let shifts = shift.broadcast_like(rows);
        let source = rows + shifts;
        let tos = to.broadcast_like(rows);
        let end = to + count;
        let ends = end.broadcast_like(rows);
        let after_start = rows.ge(tos);
        let before_end = rows.lt(ends);
        let receiving = after_start & before_end;
        let pick_rows = kx.iota([chunk, BLOCK], 0);
        let pick_columns = kx.iota([chunk, BLOCK], 1);
        let pick_shifts = shift.broadcast_like(pick_rows);
        let wanted = pick_rows + pick_shifts;
        let one = kx.full([chunk, BLOCK], dtype, 1.0);
        let zero = kx.full([chunk, BLOCK], dtype, 0.0);
        let exact = DotOptions { precision, ..DotOptions::default() };
        let first = from / BLOCK as i32;
        let last = from + count;
        let last = last - 1;
        let last = last / BLOCK as i32;
        let last = last + 1;
        let x = kx.for_range(first, last, x, |i, x| {
            let block_start = (i * BLOCK as i32).multiple_of(BLOCK as i32);
            let rows_of_block = features.view::<2, _>([Dim::ds(block_start, BLOCK), Dim::All]);
            let block = fetch(&rows_of_block);
            let starts = block_start.broadcast_like(pick_columns);
            let feature = pick_columns + starts;
            let picks = feature.eq_tile(wanted);
            let selection = picks.select(one, zero);
            let placed = selection.dot_with(block, exact);
            let block_starts = block_start.broadcast_like(rows);
            let in_block = source.ge(block_starts);
            let block_end = block_start + BLOCK as i32;
            let block_ends = block_end.broadcast_like(rows);
            let below_end = source.lt(block_ends);
            let in_block = in_block & below_end;
            let taken = in_block & receiving;
            taken.select(placed, x)
        });
        out.store(x.cast(dtype));
    }

    /// `insert_rows` with its buffer and semaphore as two scratch parameters.
    #[tpu_kiln::kernel(name = "insert_rows")]
    fn insert_rows_apart(
        kx: Kx,
        #[prefetch([3])] prefetch: &Smem<1, Int>,
        #[vmem(dtype, [chunk, width])] x: &Vmem<2, Float>,
        #[hbm(dtype, [feature_rows, width])] features: &Hbm<2, Float>,
        #[vmem(dtype, [chunk, width])] out: &mut Vmem<2, Float>,
        #[scratch(dtype, [BLOCK, width])] mut buffer: VmemBuf<2, Float>,
        #[scratch] mut semaphore: DmaSem,
        chunk: i64,
        width: i64,
        feature_rows: i64,
        dtype: FloatDType,
        precision: Option<ContractPrecision>,
    ) {
        insert_body(kx, prefetch, x, features, out, chunk, width, dtype, precision, |rows| {
            buffer.fetch(rows, &mut semaphore);
            buffer.load()
        });
    }

    /// `insert_rows` with its buffer and semaphore as one `DmaBuf`, declared one after the
    /// other as in the original.
    #[tpu_kiln::kernel(name = "insert_rows")]
    fn insert_rows_paired(
        kx: Kx,
        #[prefetch([3])] prefetch: &Smem<1, Int>,
        #[vmem(dtype, [chunk, width])] x: &Vmem<2, Float>,
        #[hbm(dtype, [feature_rows, width])] features: &Hbm<2, Float>,
        #[vmem(dtype, [chunk, width])] out: &mut Vmem<2, Float>,
        #[scratch(dtype, [BLOCK, width])] mut block: DmaBuf<2, Float>,
        chunk: i64,
        width: i64,
        feature_rows: i64,
        dtype: FloatDType,
        precision: Option<ContractPrecision>,
    ) {
        insert_body(kx, prefetch, x, features, out, chunk, width, dtype, precision, |rows| {
            block.fetch(rows);
            block.load()
        });
    }
}

#[test]
fn copy_into_is_byte_identical() -> Result {
    use tpu_kiln::{FloatDType, IntDType};

    for (rows, width, total) in [(16, 128, 64), (32, 256, 128)] {
        let old = tpu_transformer_kernels::copy_into(rows, width, total, DType::BF16)?;
        let new = ported::copy_into(FloatDType::BF16, rows, width, total)?;
        assert_same(&old, &new, &format!("copy_into bf16 {rows} {width} {total}"))?;
        let old = tpu_transformer_kernels::copy_into(rows, width, total, DType::S32)?;
        let new = ported::copy_into(IntDType::S32, rows, width, total)?;
        assert_same(&old, &new, &format!("copy_into s32 {rows} {width} {total}"))?;
    }
    Ok(())
}

#[test]
fn insert_rows_is_byte_identical_with_its_scratch_apart_or_paired() -> Result {
    for numerics in [Numerics::Bf16, Numerics::F32] {
        for (chunk, width, features) in [(128, 256, 64), (128, 128, 640)] {
            let old = tpu_transformer_kernels::insert_rows(chunk, width, features, numerics)?;
            for paired in [false, true] {
                let new = ported::insert_rows(
                    chunk,
                    width,
                    features,
                    numerics.float_dtype(),
                    numerics.precision(),
                    paired,
                )?;
                let case = format!("insert_rows {numerics:?} {chunk} {width} {features} {paired}");
                assert_same(&old, &new, &case)?;
            }
        }
    }
    Ok(())
}
