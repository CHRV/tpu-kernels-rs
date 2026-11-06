//! Scatter only host-cache misses into bounded, donated hot KV arrays.
use tpu_kernel::{DType, Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{TensorSpec, spec};

/// Inputs: destination row offsets in scalar prefetch, packed miss keys and
/// values, hot keys and values. Outputs alias the hot arrays. All page offsets
/// must be valid, distinct and page-aligned (validated by the host backend).
pub fn kv_scatter(
    page_rows: i64,
    width: i64,
    capacity: i64,
    misses: i64,
    dtype: DType,
) -> Result<Kernel, KernelError> {
    if page_rows <= 0
        || (if dtype == DType::S32 { page_rows != 1 } else { page_rows % 16 != 0 })
        || width <= 0
        || width % 128 != 0
        || capacity <= 0
        || misses <= 0
        || misses > capacity
        || capacity.checked_mul(page_rows).is_none_or(|n| n > i32::MAX as i64)
        || !matches!(dtype, DType::BF16 | DType::F32 | DType::S32)
    {
        return Err(KernelError::Shape("invalid KV scatter dimensions or dtype".into()));
    }
    let array = |pages| OperandSpec::hbm(TensorSpec::new(dtype, vec![pages * page_rows, width]));
    Kernel::builder("kv_scatter")
        .scalar_prefetch(spec::s32([misses]))
        .input(array(misses))
        .input(array(misses))
        .input(array(capacity))
        .input(array(capacity))
        .output(array(capacity))
        .output(array(capacity))
        .alias(2, 0)
        .alias(3, 1)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |b, args| {
            let offsets = args.prefetch(0)?;
            let keys = args.hbm_input(0)?;
            let values = args.hbm_input(1)?;
            let hot_k = args.hbm_output(0)?;
            let hot_v = args.hbm_output(1)?;
            let sem = args.take_semaphore(0)?;
            b.fori_loop(0, misses as i32, (), |b, i, ()| {
                let source = b.imul(i, page_rows as i32);
                let source = b.multiple_of(source, if dtype == DType::S32 { 1 } else { 16 });
                let dest = b.smem_load(&offsets, &[i.into()])?;
                let dest = b.multiple_of(dest, if dtype == DType::S32 { 1 } else { 16 });
                let from = [Ix::ds(source, page_rows), Ix::All];
                let to = [Ix::ds(dest, page_rows), Ix::All];
                let dma = b.copy_hbm(keys.at(from), hot_k.at(to), sem)?;
                let sem = b.wait_hbm(dma);
                let dma = b.copy_hbm(values.at(from), hot_v.at(to), sem)?;
                let _ = b.wait_hbm(dma);
                Ok(())
            })
        })
}
