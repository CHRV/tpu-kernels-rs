//! The kernels that read selected KV rows out of HBM: gathers into staging arrays and the
//! attention over what was gathered. Written with `tpu-kiln` typed tiles, loops and DMAs.

use tpu_kernel::Kernel;
use tpu_kernel::{DotOptions, KernelError, ScratchSpec};
use tpu_kiln::{
    Dim, Float, FloatDType, IntDType, KilnError, Signature, Spec, Tile, VmemBuf, WaitAll,
};
use tpu_transformer_kernels::{Numerics, ROWS};

type KResult<T> = Result<T, KernelError>;

/// `1 / (1 + exp(-x))`.
fn sigmoid<'c, const D: usize>(x: Tile<'c, D, Float>) -> Tile<'c, D, Float> {
    let a = (-x).exp();
    let one = a.splat(1.);
    one / (a + one)
}

/// `x` rounded to the activations' type and back to `f32`.
fn rounded<'c, const D: usize>(x: Tile<'c, D, Float>, n: Numerics) -> Tile<'c, D, Float> {
    x.cast(n.float_dtype()).cast(FloatDType::F32)
}

/// Gathers contiguous QSA compression groups and a partial tail from hot
/// HBM into donated, initially-zero staging arrays. No RAM history is read.
pub fn kv_gather(
    width: i64,
    hot_rows: i64,
    limit: i64,
    ratio: i64,
    n: Numerics,
) -> KResult<Kernel> {
    let dtype = n.float_dtype();
    let mut signature = Signature::new("flash_kv_gather");
    let prefetch = signature.scalar_prefetch(Spec::new(IntDType::S32, [1 + limit / ratio]));
    let hot_keys = signature.input_hbm(Spec::new(dtype, [hot_rows, width]));
    let hot_values = signature.input_hbm(Spec::new(dtype, [hot_rows, width]));
    let staged_keys = signature.input_hbm(Spec::new(dtype, [limit, width]));
    let staged_values = signature.input_hbm(Spec::new(dtype, [limit, width]));
    let out_keys = signature.output_hbm(Spec::new(dtype, [limit, width]));
    let out_values = signature.output_hbm(Spec::new(dtype, [limit, width]));
    signature.alias_hbm(staged_keys, out_keys);
    signature.alias_hbm(staged_values, out_values);
    let semaphores: Vec<_> = (0..ratio).map(|_| signature.scratch_dma_semaphore()).collect();
    Ok(signature.build(move |kx, args| {
        let pref = kx.open_prefetch(args, prefetch)?;
        let count = pref.load([0.into()]);
        let groups = count / ratio as i32;
        let tail = count % ratio as i32;
        let keys = kx.open_hbm_in(args, hot_keys)?;
        let values = kx.open_hbm_in(args, hot_values)?;
        let outk = kx.open_hbm_out(args, out_keys)?;
        let outv = kx.open_hbm_out(args, out_values)?;
        let mut sem = kx.open_scratch_semaphore(args, semaphores[0])?;
        kx.for_range(0, groups, (), |i, ()| {
            let at = i + 1;
            let source = pref.load([at.into()]).multiple_of(1);
            let dest = (i * ratio as i32).multiple_of(1);
            let from = [Dim::ds(source, ratio), Dim::All];
            let to = [Dim::ds(dest, ratio), Dim::All];
            keys.view::<2, _>(from).copy_to(&outk.view::<2, _>(to), &mut sem).wait();
            values.view::<2, _>(from).copy_to(&outv.view::<2, _>(to), &mut sem).wait();
        });
        let at = groups + 1;
        let dest = groups * ratio as i32;
        for j in 0..ratio - 1 {
            let mut sem = kx.open_scratch_semaphore(args, semaphores[(j + 1) as usize])?;
            let yes = tail.gt(kx.int(j as i32));
            kx.when(yes, || {
                let source = pref.load([at.into()]);
                let src = (source + j as i32).multiple_of(1);
                let dst = (dest + j as i32).multiple_of(1);
                let from = [Dim::ds(src, 1), Dim::All];
                let to = [Dim::ds(dst, 1), Dim::All];
                keys.view::<2, _>(from).copy_to(&outk.view::<2, _>(to), &mut sem).wait();
                values.view::<2, _>(from).copy_to(&outv.view::<2, _>(to), &mut sem).wait();
            });
        }
        Ok(())
    })?)
}

/// Gathers selected int4 KV rows from page-packed HBM and dequantizes only
/// those rows into donated bf16 attention staging. Scale groups are 128
/// channels; page words contain packed row words followed by row scale bits.
pub fn kv_gather_int4(
    width: i64,
    pages: i64,
    page_rows: i64,
    page_words: i64,
    limit: i64,
) -> KResult<Kernel> {
    if width <= 0
        || width % 128 != 0
        || width > i32::MAX as i64
        || pages <= 0
        || page_rows <= 0
        || page_rows % 16 != 0
        || pages.checked_mul(page_rows).is_none_or(|n| n > i32::MAX as i64)
        || page_words > i32::MAX as i64
        || page_words < page_rows * (width / 8 + width / 128)
        || page_words % 128 != 0
        || limit <= 0
        || limit > i32::MAX as i64
        || limit % 128 != 0
    {
        return Err(KernelError::Shape("invalid int4 gather layout".into()));
    }
    let (s32, bf16) = (IntDType::S32, FloatDType::BF16);
    let mut signature = Signature::new("flash_kv_gather_int4");
    signature.configure(|def| def.vmem_limit(64 << 20));
    let prefetch = signature.scalar_prefetch(Spec::new(s32, [1 + limit]));
    let hot_keys = signature.input_hbm(Spec::new(s32, [pages, page_words]));
    let hot_values = signature.input_hbm(Spec::new(s32, [pages, page_words]));
    let staged_keys = signature.input_hbm(Spec::new(bf16, [limit, width]));
    let staged_values = signature.input_hbm(Spec::new(bf16, [limit, width]));
    let out_keys = signature.output_hbm(Spec::new(bf16, [limit, width]));
    let out_values = signature.output_hbm(Spec::new(bf16, [limit, width]));
    signature.alias_hbm(staged_keys, out_keys);
    signature.alias_hbm(staged_values, out_values);
    let packed_keys = signature.scratch_vmem(Spec::new(s32, [1, page_words]));
    let packed_values = signature.scratch_vmem(Spec::new(s32, [1, page_words]));
    let decoded = signature.scratch_vmem(Spec::new(bf16, [16, width]));
    Ok(signature.build(move |kx, args| {
        let pref = kx.open_prefetch(args, prefetch)?;
        let count = pref.load([0.into()]);
        let packed_k = kx.open_scratch_vmem(args, packed_keys)?;
        let packed_v = kx.open_scratch_vmem(args, packed_values)?;
        let decoded = kx.open_scratch_vmem(args, decoded)?;
        let hotk = kx.open_hbm_in(args, hot_keys)?;
        let hotv = kx.open_hbm_in(args, hot_values)?;
        let outk = kx.open_hbm_out(args, out_keys)?;
        let outv = kx.open_hbm_out(args, out_values)?;
        let previous = kx.constant(-1);
        kx.for_range(0, count, previous, |i, previous| {
            let at = i + 1;
            let physical = pref.load([at.into()]);
            let page = physical / page_rows as i32;
            let row = physical % page_rows as i32;
            let base = row * (width / 8 + width / 128) as i32;
            let lane = kx.iota([16, width], 1);
            let three = lane.splat(3.);
            let word = lane >> three;
            let base = base.broadcast_like(word);
            let word = word + base;
            let seven = lane.splat(7.);
            let nibble = lane & seven;
            let four = nibble.splat(4.);
            let shift = nibble * four;
            let seven = lane.splat(7.);
            let group = lane >> seven;
            let offset = group.splat((width / 8) as f64);
            let scale_index = group + offset;
            let scale_index = scale_index + base;
            let page = page.multiple_of(1);
            let dest = i.multiple_of(1);
            let changed = page.ne_scalar(previous);
            kx.when(changed, || {
                let rows = [Dim::ds(page, 1), Dim::All];
                packed_k.sync_copy_in(&hotk.view::<2, _>(rows));
                packed_v.sync_copy_in(&hotv.view::<2, _>(rows));
            });
            for (packed, dst) in [(&packed_k, &outk), (&packed_v, &outv)] {
                let data = packed.load().broadcast_to([16, page_words]);
                let q = data.gather(word, &[1]);
                let q = q >> shift;
                let mask = q.splat(15.);
                let q = q & mask;
                let amount = q.splat(28.);
                let q = q << amount;
                let q = q >> amount;
                let q = q.cast(FloatDType::F32);
                let scale = data.gather(scale_index, &[1]).bitcast(FloatDType::F32);
                let value = (q * scale).cast(FloatDType::BF16);
                decoded.store(value);
                decoded.sync_copy_out_part(
                    [Dim::ds(0, 1), Dim::All],
                    &dst.view::<2, _>([Dim::ds(dest, 1), Dim::All]),
                );
            }
            page
        });
        Ok(())
    })?)
}

/// Online softmax over only gathered selected KV, followed by the main
/// attention output gate. Original token positions were used before gather.
pub fn sparse_attention(heads: i64, kv: i64, hd: i64, limit: i64, n: Numerics) -> KResult<Kernel> {
    let dtype = n.float_dtype();
    let mut signature = Signature::new("flash_sparse_attention");
    signature.configure(|def| def.vmem_limit(64 << 20));
    let prefetch = signature.scalar_prefetch(Spec::new(IntDType::S32, [1]));
    let query = signature.input(Spec::new(dtype, [ROWS, heads * hd]));
    let gate = signature.input(Spec::new(dtype, [ROWS, heads * hd]));
    let key_cache = signature.input_hbm(Spec::new(dtype, [limit, kv * hd]));
    let value_cache = signature.input_hbm(Spec::new(dtype, [limit, kv * hd]));
    let output = signature.output(Spec::new(dtype, [ROWS, heads * hd]));
    Ok(signature.build(move |kx, args| {
        let q = kx.open_in(args, query)?.load();
        let gates = kx.open_in(args, gate)?.load().cast(FloatDType::F32);
        let keys = kx.open_hbm_in(args, key_cache)?;
        let vals = kx.open_hbm_in(args, value_cache)?;
        let count = kx.open_prefetch(args, prefetch)?.load([0.into()]);
        let end = count + 127;
        let end = end / 128;
        let output = kx.open_out(args, output)?;
        // Scoped scratch per head gives DMA handles a fresh lifetime for the loop.
        for head in 0..heads {
            let query = q.slice([0, head * hd], [ROWS, hd]);
            let m = kx.full([ROWS, 128], FloatDType::F32, -1e30);
            let l = kx.full([ROWS, 128], FloatDType::F32, 0.);
            let out = kx.full([ROWS, hd], FloatDType::F32, 0.);
            kx.run_scoped(
                &[
                    ScratchSpec::Vmem(n.spec([128, kv * hd])),
                    ScratchSpec::Vmem(n.spec([128, kv * hd])),
                    ScratchSpec::DmaSemaphore,
                    ScratchSpec::DmaSemaphore,
                ],
                |scratch| {
                    let taken = (|| -> Result<_, KernelError> {
                        Ok((
                            scratch.take_vmem(0)?,
                            scratch.take_vmem(1)?,
                            scratch.take_semaphore(2)?,
                            scratch.take_semaphore(3)?,
                        ))
                    })();
                    let (kb, vb, ks, vs) = match taken {
                        Ok(taken) => taken,
                        Err(error) => return kx.fail(KilnError::Kernel(error)),
                    };
                    let mut kb: VmemBuf<'_, 2, Float> = kx.wrap_buffer(kb);
                    let mut vb: VmemBuf<'_, 2, Float> = kx.wrap_buffer(vb);
                    let (mut ks, mut vs) = (kx.wrap_semaphore(ks), kx.wrap_semaphore(vs));
                    let (_, l, out) =
                        kx.for_range(0, end, (m, l, out), |i, (old_m, old_l, old_out)| {
                            let start = (i * 128).multiple_of(128);
                            let view = [Dim::ds(start, 128), Dim::All];
                            (
                                kb.copy_in(&keys.view::<2, _>(view), &mut ks),
                                vb.copy_in(&vals.view::<2, _>(view), &mut vs),
                            )
                                .wait();
                            let group = head / (heads / kv);
                            let key = kb.load().slice([0, group * hd], [128, hd]);
                            let value = vb.load().slice([0, group * hd], [128, hd]);
                            let scores = query.dot_with(
                                key,
                                DotOptions {
                                    transpose_rhs: true,
                                    precision: n.precision(),
                                    ..Default::default()
                                },
                            );
                            let scale = scores.splat((hd as f64).sqrt());
                            let scores = scores / scale;
                            let cols = kx.iota([ROWS, 128], 1);
                            let first = start.broadcast_like(cols);
                            let cols = cols + first;
                            let stop = count.broadcast_like(cols);
                            let valid = cols.lt(stop);
                            let floor = scores.splat(-1e30);
                            let scores = valid.select(scores, floor);
                            let rowmax = scores.reduce_max(1).broadcast_to([ROWS, 128]);
                            let m = old_m.max(rowmax);
                            let diff = old_m - m;
                            let corr = diff.exp();
                            let shifted = scores - m;
                            let p = shifted.exp();
                            let sum = p.sum(1).broadcast_to([ROWS, 128]);
                            let l = old_l * corr;
                            let l = l + sum;
                            let corr = corr.lanes(hd);
                            let out = old_out * corr;
                            let p = p.cast(dtype);
                            let weighted = p.dot_with(
                                value,
                                DotOptions { precision: n.precision(), ..Default::default() },
                            );
                            (m, l, out + weighted)
                        });
                    let l = l.lanes(hd);
                    let out = out / l;
                    let out = rounded(out, n);
                    let gate = gates.slice([0, head * hd], [ROWS, hd]);
                    let gate = rounded(sigmoid(gate), n);
                    let out = (out * gate).cast(dtype);
                    output.store_at([Dim::All, Dim::ds((head * hd) as i32, hd)], out);
                },
            );
        }
        Ok(())
    })?)
}
