//! Scatter only host-cache misses into bounded, donated hot KV arrays.
use tpu_kernel::{DType, Kernel, KernelError};
use tpu_kiln::{Dim, FloatDType, IntDType, Signature, Spec, Target};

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
    match (FloatDType::new(dtype), IntDType::new(dtype)) {
        (Some(dtype), _) => scatter(dtype, page_rows, width, capacity, misses),
        (_, Some(dtype)) => scatter(dtype, page_rows, width, capacity, misses),
        _ => Err(KernelError::UnsupportedDType { op: "kv_scatter", dtype }),
    }
}

/// [`kv_scatter`] for a dtype of one kind.
fn scatter<T: Target>(
    dtype: T,
    page_rows: i64,
    width: i64,
    capacity: i64,
    misses: i64,
) -> Result<Kernel, KernelError> {
    let align = if dtype.dtype() == DType::S32 { 1 } else { 16 };
    let array = |pages| Spec::new(dtype, [pages * page_rows, width]);
    let mut signature = Signature::new("kv_scatter");
    let offsets = signature.scalar_prefetch(Spec::new(IntDType::S32, [misses]));
    let keys = signature.input_hbm(array(misses));
    let values = signature.input_hbm(array(misses));
    let hot_keys = signature.input_hbm(array(capacity));
    let hot_values = signature.input_hbm(array(capacity));
    let out_keys = signature.output_hbm(array(capacity));
    let out_values = signature.output_hbm(array(capacity));
    signature.alias_hbm(hot_keys, out_keys);
    signature.alias_hbm(hot_values, out_values);
    let semaphore = signature.scratch_dma_semaphore();
    Ok(signature.build(move |kx, args| {
        let offsets = kx.open_prefetch(args, offsets)?;
        let keys = kx.open_hbm_in(args, keys)?;
        let values = kx.open_hbm_in(args, values)?;
        let hot_k = kx.open_hbm_out(args, out_keys)?;
        let hot_v = kx.open_hbm_out(args, out_values)?;
        let mut sem = kx.open_scratch_semaphore(args, semaphore)?;
        kx.for_range(0, misses as i32, (), |i, ()| {
            let source = (i * page_rows as i32).multiple_of(align);
            let dest = offsets.load([i.into()]).multiple_of(align);
            let from = [Dim::ds(source, page_rows), Dim::All];
            let to = [Dim::ds(dest, page_rows), Dim::All];
            keys.view::<2, _>(from).copy_to(&hot_k.view::<2, _>(to), &mut sem).wait();
            values.view::<2, _>(from).copy_to(&hot_v.view::<2, _>(to), &mut sem).wait();
        });
        Ok(())
    })?)
}
