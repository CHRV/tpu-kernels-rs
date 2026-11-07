//! Choosing the next token on the device: the argmax of each row of logits,
//! or a sample from the softmax of `logits / temperature`.

use tpu_kernel::{
    Comparison, DType, Grid, IndexMap, Kernel, KernelBuilder, KernelError, OperandSpec,
    ScratchSpec, Tile, VmemBuffer,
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
            let step = b.program_id(0)?;
            let x = b.load(&args.input(0)?)?;
            let mut x = b.cast(x, DType::F32)?;
            let first_column = b.imul(step, bv as i32);
            let columns = b.iota(&[rows, bv], 1)?;
            let offset = b.broadcast(first_column, columns)?;
            let index = b.add(columns, offset)?;
            if sample {
                let (keys, inverses) = (args.smem_input(1)?, args.smem_input(2)?);
                let row = b.iota(&[rows, bv], 0)?;
                // Each row's key and `1 / temperature`, on its row.
                let mut key = b.full(&[rows, bv], DType::S32, 0.0)?;
                let mut scale = b.full(&[rows, bv], DType::F32, 0.0)?;
                for r in 0..rows {
                    let row_key = b.smem_load(&keys, &[(r as i32).into()])?;
                    let row_inverse = b.smem_load_f32(&inverses, &[(r as i32).into()])?;
                    let wanted = b.splat(r as f64, row)?;
                    let is_row = b.compare_tiles(row, Comparison::Eq, wanted)?;
                    let row_key = b.broadcast(row_key, row)?;
                    let row_inverse = b.broadcast_float(row_inverse, x)?;
                    key = b.select_tiles(is_row, row_key, key)?;
                    scale = b.select_tiles(is_row, row_inverse, scale)?;
                }
                let u = uniform(b, index, key)?;
                let inner = b.log(u)?;
                let inner = b.neg(inner)?;
                let outer = b.log(inner)?;
                let noise = b.neg(outer)?;
                x = b.mul(x, scale)?;
                x = b.add(x, noise)?;
            }
            let (best, best_index) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let is_first = b.compare(step, tpu_kernel::CmpIPredicate::Eq, 0);
            b.when(is_first, |b| reset_best(b, &best, &best_index, rows))?;
            let new_index = merge_best(b, x, index, &best, &best_index)?;
            let is_last = b.compare(step, tpu_kernel::CmpIPredicate::Eq, (steps - 1) as i32);
            let out = args.output(0)?;
            b.when(is_last, |b| b.store(&out, new_index))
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
            let step = b.program_id(0)?;
            let shard = args.smem_input(1)?;
            let first = b.smem_load(&shard, &[0.into()])?;
            let valid = b.smem_load(&shard, &[1.into()])?;
            let core = b.smem_load(&shard, &[2.into()])?;
            let x = b.load(&args.input(0)?)?;
            let x = b.cast(x, DType::F32)?;
            let first_column = b.imul(step, bv as i32);
            let columns = b.iota(&[rows, bv], 1)?;
            let offset = b.broadcast(first_column, columns)?;
            let index = b.add(columns, offset)?;
            let limit = b.broadcast(valid, index)?;
            let real = b.compare_tiles(index, Comparison::Lt, limit)?;
            let lowest = b.neg_inf(&[rows, bv], DType::F32)?;
            let x = b.select_tiles(real, x, lowest)?;
            let (best, best_index) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let is_first = b.compare(step, tpu_kernel::CmpIPredicate::Eq, 0);
            b.when(is_first, |b| reset_best(b, &best, &best_index, rows))?;
            let new_index = merge_best(b, x, index, &best, &best_index)?;
            let is_last = b.compare(step, tpu_kernel::CmpIPredicate::Eq, (steps - 1) as i32);
            let out = args.output(0)?;
            b.when(is_last, |b| {
                let value = b.load(&best)?;
                let start = b.broadcast(first, new_index)?;
                let index = b.add(new_index, start)?;
                let index = b.cast(index, DType::F32)?;
                let lane = b.iota(&[rows, LANES], 1)?;
                let mine = b.broadcast(core, lane)?;
                let is_mine = b.compare_tiles(lane, Comparison::Eq, mine)?;
                let zero = b.full(&[rows, LANES], DType::F32, 0.0)?;
                let value = b.select_tiles(is_mine, value, zero)?;
                let index = b.select_tiles(is_mine, index, zero)?;
                let both = b.concatenate(&[value, index], 1)?;
                b.store(&out, both)
            })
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
    Kernel::builder("merge_picks")
        .input(OperandSpec::vmem(spec::f32([rows, 2 * LANES])))
        .output(OperandSpec::vmem(spec::s32([rows, LANES])))
        .build(move |b, args| {
            let both = b.load(&args.input(0)?)?;
            let values = b.slice(both, &[0, 0], &[rows, LANES])?;
            let indices = b.slice(both, &[0, LANES], &[rows, LANES])?;
            let lane = b.iota(&[rows, LANES], 1)?;
            let count = b.splat(cores as f64, lane)?;
            let real = b.compare_tiles(lane, Comparison::Lt, count)?;
            let lowest = b.neg_inf(&[rows, LANES], DType::F32)?;
            let values = b.select_tiles(real, values, lowest)?;
            let best = b.reduce_max(values, 1)?;
            let best = b.broadcast_to(best, &[rows, LANES])?;
            let is_best = b.compare_tiles(values, Comparison::Eq, best)?;
            let is_best = b.mask_and(is_best, real)?;
            let past_end = b.splat(f64::from(1u32 << 30), indices)?;
            let candidates = b.select_tiles(is_best, indices, past_end)?;
            let index = b.reduce_min(candidates, 1)?;
            let index = b.cast(index, DType::S32)?;
            let index = b.broadcast_to(index, &[rows, LANES])?;
            b.store(&args.output(0)?, index)
        })
}

/// Empties a running argmax of `rows` rows: `-inf` in `best` (`f32[rows,
/// 128]`), index 0 in `best_index` (`s32[rows, 128]`).
pub(super) fn reset_best(
    b: &mut KernelBuilder<'_>,
    best: &VmemBuffer,
    best_index: &VmemBuffer,
    rows: i64,
) -> Result<(), KernelError> {
    let lowest = b.neg_inf(&[rows, LANES], DType::F32)?;
    b.store(best, lowest)?;
    let zero = b.full(&[rows, LANES], DType::S32, 0.0)?;
    b.store(best_index, zero)
}

/// Folds a block of values `x` (`f32[rows, width]`) with their column
/// indices `index` (`s32`, same shape) into the running argmax `best` /
/// `best_index`: the largest value of each row, the first one on ties,
/// blocks seen first winning ties too. Returns the new indices.
pub(super) fn merge_best(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    index: Tile,
    best: &VmemBuffer,
    best_index: &VmemBuffer,
) -> Result<Tile, KernelError> {
    let dims = b.dims(x);
    let rows = dims[0];
    let block_max = b.reduce_max(x, 1)?;
    let spread = b.broadcast_to(block_max, &dims)?;
    let is_max = b.compare_tiles(x, Comparison::Eq, spread)?;
    let past_end = b.splat(f64::from(i32::MAX), index)?;
    let candidates = b.select_tiles(is_max, index, past_end)?;
    let block_index = b.reduce_min(candidates, 1)?;
    let block_max = b.broadcast_to(block_max, &[rows, LANES])?;
    let block_index = b.broadcast_to(block_index, &[rows, LANES])?;
    let old = b.load(best)?;
    let old_index = b.load(best_index)?;
    // Strictly greater: an earlier block wins a tie.
    let better = b.compare_tiles(block_max, Comparison::Gt, old)?;
    let new = b.select_tiles(better, block_max, old)?;
    let new_index = b.select_tiles(better, block_index, old_index)?;
    b.store(best, new)?;
    b.store(best_index, new_index)?;
    Ok(new_index)
}

/// A uniform value in `(0, 1)` for each counter (`s32`), given a key of the
/// same shape: 24 bits of `fmix32(fmix32(counter ^ key) + key)`, MurmurHash3's
/// finalizer, plus half a step. [`uniform_host`] computes the same values.
fn uniform(b: &mut KernelBuilder<'_>, counter: Tile, key: Tile) -> Result<Tile, KernelError> {
    let counter = b.bitcast(counter, DType::U32)?;
    let key = b.bitcast(key, DType::U32)?;
    let mixed = b.bit_xor(counter, key)?;
    let mixed = fmix32(b, mixed)?;
    let mixed = b.add(mixed, key)?;
    let mixed = fmix32(b, mixed)?;
    let eight = b.splat(8.0, mixed)?;
    let top = b.shift_right(mixed, eight)?;
    let top = b.cast(top, DType::F32)?;
    let half = b.splat(0.5, top)?;
    let top = b.add(top, half)?;
    let step = b.splat(1.0 / f64::from(1u32 << 24), top)?;
    let value = b.mul(top, step)?;
    let upper = b.splat(f64::from(f32::from_bits(0x3f7f_ffff)), value)?;
    b.min(value, upper)
}

/// MurmurHash3's 32-bit finalizer on a `u32` tile.
fn fmix32(b: &mut KernelBuilder<'_>, h: Tile) -> Result<Tile, KernelError> {
    let mut h = h;
    for (shift, multiplier) in
        [(16.0, Some(0x85EB_CA6Bu32)), (13.0, Some(0xC2B2_AE35)), (16.0, None)]
    {
        let amount = b.splat(shift, h)?;
        let shifted = b.shift_right(h, amount)?;
        h = b.bit_xor(h, shifted)?;
        if let Some(multiplier) = multiplier {
            let multiplier = b.splat(f64::from(multiplier), h)?;
            h = b.mul(h, multiplier)?;
        }
    }
    Ok(h)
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
