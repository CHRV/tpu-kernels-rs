//! Choosing the next token on the device: the argmax of each row of logits,
//! or a sample from the softmax of `logits / temperature`.

use tpu_kernel::{Grid, IndexMap, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_kiln::{
    Float, FloatDType, Int, IntDType, KilnError, Kx, Scalar, Signature, Spec, Tile, UInt,
    UIntDType, VmemBuf, with_builder,
};
use tpu_types::spec;

use super::Numerics;

/// Largest block of logits, in bytes. Mosaic keeps two in flight.
const MAX_BLOCK_BYTES: i64 = 2 << 20;
/// Lanes of the result and of the running best.
const LANES: i64 = 128;

/// The widest block of `vocab` columns: a multiple of 128 that divides it,
/// keeping `[rows, block]` of `bytes`-byte logits under [`MAX_BLOCK_BYTES`].
fn block_width(rows: i64, vocab: i64, bytes: i64) -> Result<i64, KernelError> {
    (1..=vocab / LANES)
        .rev()
        .map(|m| m * LANES)
        .find(|&b| vocab % b == 0 && rows * b * bytes <= MAX_BLOCK_BYTES)
        .ok_or_else(|| KernelError::Shape(format!("no block for {rows} rows of {vocab} logits")))
}

/// For each row of `logits` (`[rows, vocab]`, of the `numerics` type), the
/// index of its largest value, the first one on ties, like `torch.argmax`.
///
/// With `sample`, row `r` is first scaled by `1 / temperature[r]` and given
/// Gumbel noise, which makes the argmax a sample of `softmax(logits /
/// temperature)` (the Gumbel-max trick). The noise of element `(r, i)` is
/// `-ln(-ln(u))`, with `u` from [`uniform`] of the vocabulary index `i`
/// and the row's key: the same key gives the same sample. Two extra inputs,
/// in SMEM: `s32[rows]` (the keys, as bits) and `f32[rows]` (`1 /
/// temperature`), one per row, so that each row can be its own request.
///
/// Output: `s32[rows, 128]`, the index of row `r` in every lane of row `r`.
pub fn pick(
    rows: i64,
    vocab: i64,
    sample: bool,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    let bytes = if numerics == Numerics::Bf16 { 2 } else { 4 };
    let bv = block_width(rows, vocab, bytes)?;
    let steps = vocab / bv;
    let mut builder = Kernel::builder(if sample { "sample" } else { "argmax" })
        .grid(Grid::new([steps]))
        .input(OperandSpec::blocked(
            numerics.spec([rows, vocab]),
            [rows, bv],
            IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]])),
        ));
    if sample {
        builder = builder
            .input(OperandSpec::smem(spec::s32([rows])))
            .input(OperandSpec::smem(spec::f32([rows])));
    }
    builder
        .output(OperandSpec::vmem(spec::s32([rows, LANES])))
        .scratch(ScratchSpec::Vmem(spec::f32([rows, LANES])))
        .scratch(ScratchSpec::Vmem(spec::s32([rows, LANES])))
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let step = kx.program_id(0);
                let x = kx.input::<2, Float>(args, 0)?.load();
                let mut x = x.cast(FloatDType::F32);
                let index = column_indices(kx, step, rows, bv);
                if sample {
                    let keys = kx.smem_input::<1, Int>(args, 1)?;
                    let inverses = kx.smem_input::<1, Float>(args, 2)?;
                    let row = kx.iota([rows, bv], 0);
                    // Each row's key and `1 / temperature`, on its row.
                    let mut key = kx.full([rows, bv], IntDType::S32, 0.0);
                    let mut scale = kx.full([rows, bv], FloatDType::F32, 0.0);
                    for r in 0..rows {
                        let row_key = keys.load([(r as i32).into()]);
                        let row_inverse = inverses.load([(r as i32).into()]);
                        let wanted = row.splat(r as f64);
                        let is_row = row.eq_tile(wanted);
                        let row_key = row_key.broadcast_like(row);
                        let row_inverse = row_inverse.broadcast_like(x);
                        key = is_row.select(row_key, key);
                        scale = is_row.select(row_inverse, scale);
                    }
                    let u = uniform(index, key);
                    let inner = u.ln();
                    let inner = -inner;
                    let outer = inner.ln();
                    let noise = -outer;
                    x *= scale;
                    x += noise;
                }
                let best = kx.scratch_vmem::<2, Float>(args, 0)?;
                let best_index = kx.scratch_vmem::<2, Int>(args, 1)?;
                let is_first = step.eq_scalar(kx.int(0));
                kx.when(is_first, || reset_tiles(kx, &best, &best_index, rows));
                let new_index = merge_tiles(x, index, &best, &best_index);
                let is_last = step.eq_scalar(kx.int((steps - 1) as i32));
                let out = kx.output::<2, Int>(args, 0)?;
                kx.when(is_last, || out.store(new_index));
                Ok(())
            })??)
        })
}

/// One core's part of the argmax of logits split over cores by vocabulary:
/// the best of each row of its `logits` (`[rows, width]`, of the `numerics`
/// type), for [`merge_picks`] to compare with the other cores' after a sum
/// over cores.
///
/// Second input, in SMEM: `s32[3]`, the core's first vocabulary index, how
/// many of its `width` columns are real tokens (the vocabulary is padded to
/// a multiple of 128 per core; the rest never wins), and the core's number.
/// Output: `f32[rows, 256]`, zero except lane `core` (the best value) and
/// lane `128 + core` (its vocabulary index, exact in `f32`), so that the sum
/// over cores holds every core's best.
pub fn pick_shard(rows: i64, width: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    let bytes = if numerics == Numerics::Bf16 { 2 } else { 4 };
    let bv = block_width(rows, width, bytes)?;
    let steps = width / bv;
    Kernel::builder("pick_shard")
        .grid(Grid::new([steps]))
        .input(OperandSpec::blocked(
            numerics.spec([rows, width]),
            [rows, bv],
            IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]])),
        ))
        .input(OperandSpec::smem(spec::s32([3])))
        .output(OperandSpec::vmem(spec::f32([rows, 2 * LANES])))
        .scratch(ScratchSpec::Vmem(spec::f32([rows, LANES])))
        .scratch(ScratchSpec::Vmem(spec::s32([rows, LANES])))
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let step = kx.program_id(0);
                let shard = kx.smem_input::<1, Int>(args, 1)?;
                let first = shard.load([0.into()]);
                let valid = shard.load([1.into()]);
                let core = shard.load([2.into()]);
                let x = kx.input::<2, Float>(args, 0)?.load();
                let x = x.cast(FloatDType::F32);
                let index = column_indices(kx, step, rows, bv);
                let limit = valid.broadcast_like(index);
                let real = index.lt(limit);
                let lowest = kx.neg_inf([rows, bv], FloatDType::F32);
                let x = real.select(x, lowest);
                let best = kx.scratch_vmem::<2, Float>(args, 0)?;
                let best_index = kx.scratch_vmem::<2, Int>(args, 1)?;
                let is_first = step.eq_scalar(kx.int(0));
                kx.when(is_first, || reset_tiles(kx, &best, &best_index, rows));
                let new_index = merge_tiles(x, index, &best, &best_index);
                let is_last = step.eq_scalar(kx.int((steps - 1) as i32));
                let out = kx.output::<2, Float>(args, 0)?;
                kx.when(is_last, || {
                    let value = best.load();
                    let start = first.broadcast_like(new_index);
                    let index = (new_index + start).cast(FloatDType::F32);
                    let lane = kx.iota([rows, LANES], 1);
                    let mine = core.broadcast_like(lane);
                    let is_mine = lane.eq_tile(mine);
                    let zero = kx.full([rows, LANES], FloatDType::F32, 0.0);
                    let value = is_mine.select(value, zero);
                    let index = is_mine.select(index, zero);
                    out.store(kx.concat(&[value, index], 1));
                });
                Ok(())
            })??)
        })
}

/// The argmax over `cores` cores from the sum over cores of their
/// [`pick_shard`] outputs (`f32[rows, 256]`): the best value of each row,
/// the lowest index on ties, like [`pick`] over the whole vocabulary.
/// Output: [`pick`]'s, `s32[rows, 128]`.
pub fn merge_picks(rows: i64, cores: i64) -> Result<Kernel, KernelError> {
    if cores > LANES {
        return Err(KernelError::Shape(format!("{cores} cores do not fit {LANES} lanes")));
    }
    let mut signature = Signature::new("merge_picks");
    let input = signature.input(Spec::new(FloatDType::F32, [rows, 2 * LANES]));
    let output = signature.output(Spec::new(IntDType::S32, [rows, LANES]));
    Ok(signature.build(move |kx, args| {
        let both = kx.open_in(args, input)?.load();
        let values = both.slice([0, 0], [rows, LANES]);
        let indices = both.slice([0, LANES], [rows, LANES]);
        let lane = kx.iota([rows, LANES], 1);
        let count = lane.splat(cores as f64);
        let real = lane.lt(count);
        let lowest = kx.neg_inf([rows, LANES], FloatDType::F32);
        let values = real.select(values, lowest);
        let best = values.reduce_max(1);
        let best = best.broadcast_to([rows, LANES]);
        let is_best = values.eq_tile(best);
        let is_best = is_best & real;
        let past_end = indices.splat(f64::from(1u32 << 30));
        let candidates = is_best.select(indices, past_end);
        let index = candidates.reduce_min(1);
        let index = index.cast(IntDType::S32);
        let index = index.broadcast_to([rows, LANES]);
        kx.open_out(args, output)?.store(index);
        Ok(())
    })?)
}

/// The vocabulary index of every element of the block of grid point `step`.
fn column_indices<'c>(
    kx: Kx<'c>,
    step: Scalar<'c, Int>,
    rows: i64,
    width: i64,
) -> Tile<'c, 2, Int> {
    let first_column = step * width as i32;
    let columns = kx.iota([rows, width], 1);
    let offset = first_column.broadcast_like(columns);
    columns + offset
}

/// Empties a running argmax of `rows` rows: `-inf` in `best` (`f32[rows, 128]`), index 0 in
/// `best_index` (`s32[rows, 128]`).
#[track_caller]
pub(super) fn reset_tiles<'c>(
    kx: Kx<'c>,
    best: &VmemBuf<'c, 2, Float>,
    best_index: &VmemBuf<'c, 2, Int>,
    rows: i64,
) {
    let lowest = kx.neg_inf([rows, LANES], FloatDType::F32);
    best.store(lowest);
    let zero = kx.full([rows, LANES], IntDType::S32, 0.0);
    best_index.store(zero);
}

/// Folds a block of values `x` (`f32[rows, width]`) with their column indices `index` (`s32`,
/// same shape) into the running argmax `best` / `best_index`: the largest value of each row,
/// the first one on ties, blocks seen first winning ties too. Returns the new indices.
#[track_caller]
pub(super) fn merge_tiles<'c>(
    x: Tile<'c, 2, Float>,
    index: Tile<'c, 2, Int>,
    best: &VmemBuf<'c, 2, Float>,
    best_index: &VmemBuf<'c, 2, Int>,
) -> Tile<'c, 2, Int> {
    let dims = x.dims();
    let rows = dims[0];
    let block_max = x.reduce_max(1);
    let spread = block_max.broadcast_to(dims);
    let is_max = x.eq_tile(spread);
    let past_end = index.splat(f64::from(i32::MAX));
    let candidates = is_max.select(index, past_end);
    let block_index = candidates.reduce_min(1);
    let block_max = block_max.broadcast_to([rows, LANES]);
    let block_index = block_index.broadcast_to([rows, LANES]);
    let old = best.load();
    let old_index = best_index.load();
    // Strictly greater: an earlier block wins a tie.
    let better = block_max.gt(old);
    let new = better.select(block_max, old);
    let new_index = better.select(block_index, old_index);
    best.store(new);
    best_index.store(new_index);
    new_index
}

/// A uniform value in `(0, 1)` for each counter (`s32`), given a key of the
/// same shape: 24 bits of `fmix32(fmix32(counter ^ key) + key)`, MurmurHash3's
/// finalizer, plus half a step. [`uniform_host`] computes the same values.
fn uniform<'c>(counter: Tile<'c, 2, Int>, key: Tile<'c, 2, Int>) -> Tile<'c, 2, Float> {
    let counter = counter.bitcast(UIntDType::U32);
    let key = key.bitcast(UIntDType::U32);
    let mixed = fmix32(counter ^ key);
    let mixed = fmix32(mixed + key);
    let top = (mixed >> mixed.splat(8.0)).cast(FloatDType::F32);
    let top = top + 0.5;
    let value = top * (1.0 / (1u32 << 24) as f32);
    value.min(value.splat(f64::from(f32::from_bits(0x3f7f_ffff))))
}

/// MurmurHash3's 32-bit finalizer on a `u32` tile.
fn fmix32<'c>(h: Tile<'c, 2, UInt>) -> Tile<'c, 2, UInt> {
    let mut h = h;
    for (shift, multiplier) in
        [(16.0, Some(0x85EB_CA6Bu32)), (13.0, Some(0xC2B2_AE35)), (16.0, None)]
    {
        h = h ^ (h >> h.splat(shift));
        if let Some(multiplier) = multiplier {
            h *= multiplier;
        }
    }
    h
}

/// MurmurHash3's 32-bit finalizer.
fn fmix32_host(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}

/// The value [`pick`] draws for `counter` with `key`, on the host.
pub fn uniform_host(counter: u32, key: u32) -> f32 {
    let mixed = fmix32_host(fmix32_host(counter ^ key).wrapping_add(key));
    (((mixed >> 8) as f32 + 0.5) * (1.0 / (1u32 << 24) as f32)).min(f32::from_bits(0x3f7f_ffff))
}

/// The key of draw `step` of a generation seeded with `seed`.
pub fn sample_key(seed: u64, step: u64) -> u32 {
    let folded = (seed ^ (seed >> 32)) as u32;
    fmix32_host(folded ^ fmix32_host(step as u32 ^ ((step >> 32) as u32).rotate_left(16)))
}

#[cfg(test)]
mod tests {
    use super::uniform_host;

    #[test]
    fn uniform_excludes_rounded_upper_endpoint() {
        // This counter hashes to 0xffffff00 with key zero.
        assert_eq!(uniform_host(2_522_823_171, 0), f32::from_bits(0x3f7f_ffff));
        assert!(uniform_host(0, 0) > 0.0);
    }
}
