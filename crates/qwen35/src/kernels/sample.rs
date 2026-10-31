//! Choosing the next token on the device: the argmax of each row of logits,
//! or a sample from the softmax of `logits / temperature`.

use tpu_kernel::{
    Comparison, DType, Grid, IndexMap, Kernel, KernelBuilder, KernelError, OperandSpec,
    ScratchSpec, Tile,
};
use tpu_types::spec;

/// Largest block of logits, in bytes. Mosaic keeps two in flight.
const MAX_BLOCK_BYTES: i64 = 2 << 20;
/// Lanes of the result and of the running best.
const LANES: i64 = 128;

/// The widest block of `vocab` columns: a multiple of 128 that divides it,
/// keeping `[rows, block]` under [`MAX_BLOCK_BYTES`].
fn block_width(rows: i64, vocab: i64) -> Result<i64, KernelError> {
    (1..=vocab / LANES)
        .rev()
        .map(|m| m * LANES)
        .find(|&b| vocab % b == 0 && rows * b * 4 <= MAX_BLOCK_BYTES)
        .ok_or_else(|| KernelError::Shape(format!("no block for {rows} rows of {vocab} logits")))
}

/// For each row of `logits` (`f32[rows, vocab]`), the index of its largest
/// value, the first one on ties, like `torch.argmax`.
///
/// With `sample`, the row is first scaled by `1 / temperature` and given
/// Gumbel noise, which makes the argmax a sample of `softmax(logits /
/// temperature)` (the Gumbel-max trick). The noise of element `(r, i)` is
/// `-ln(-ln(u))`, with `u` from [`uniform`] of the counter `r * vocab + i`
/// and a key: the same key gives the same sample. Two extra inputs, in SMEM:
/// `s32[1]` (the key, as bits) and `f32[1]` (`1 / temperature`).
///
/// Output: `s32[rows, 128]`, the index of row `r` in every lane of row `r`.
pub fn pick(rows: i64, vocab: i64, sample: bool) -> Result<Kernel, KernelError> {
    let bv = block_width(rows, vocab)?;
    let steps = vocab / bv;
    let mut builder = Kernel::builder(if sample { "sample" } else { "argmax" })
        .grid(Grid::new([steps]))
        .input(OperandSpec::blocked(
            spec::f32([rows, vocab]),
            [rows, bv],
            IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]])),
        ));
    if sample {
        builder = builder
            .input(OperandSpec::smem(spec::s32([1])))
            .input(OperandSpec::smem(spec::f32([1])));
    }
    builder
        .output(OperandSpec::vmem(spec::s32([rows, LANES])))
        .scratch(ScratchSpec::Vmem(spec::f32([rows, LANES])))
        .scratch(ScratchSpec::Vmem(spec::s32([rows, LANES])))
        .build(move |b, args| {
            let step = b.program_id(0)?;
            let mut x = b.load(&args.input(0)?)?;
            let first_column = b.imul(step, bv as i32);
            let columns = b.iota(&[rows, bv], 1)?;
            let offset = b.broadcast(first_column, columns)?;
            let index = b.add(columns, offset)?;
            if sample {
                let key = b.smem_load(&args.smem_input(1)?, &[0.into()])?;
                let inverse_temperature = b.smem_load_f32(&args.smem_input(2)?, &[0.into()])?;
                let row = b.iota(&[rows, bv], 0)?;
                let width = b.splat(vocab as f64, row)?;
                let counter = b.mul(row, width)?;
                let counter = b.add(counter, index)?;
                let key = b.broadcast(key, counter)?;
                let u = uniform(b, counter, key)?;
                let inner = b.log(u)?;
                let inner = b.neg(inner)?;
                let outer = b.log(inner)?;
                let noise = b.neg(outer)?;
                let scale = b.broadcast_float(inverse_temperature, x)?;
                x = b.mul(x, scale)?;
                x = b.add(x, noise)?;
            }
            let block_max = b.reduce_max(x, 1)?;
            let spread = b.broadcast_to(block_max, &[rows, bv])?;
            let is_max = b.compare_tiles(x, Comparison::Eq, spread)?;
            let past_end = b.splat(f64::from(i32::MAX), index)?;
            let candidates = b.select_tiles(is_max, index, past_end)?;
            let block_index = b.reduce_min(candidates, 1)?;
            let block_max = b.broadcast_to(block_max, &[rows, LANES])?;
            let block_index = b.broadcast_to(block_index, &[rows, LANES])?;

            let (best, best_index) = (args.take_vmem(0)?, args.take_vmem(1)?);
            let is_first = b.compare(step, tpu_kernel::CmpIPredicate::Eq, 0);
            b.when(is_first, |b| {
                let lowest = b.neg_inf(&[rows, LANES], DType::F32)?;
                b.store(&best, lowest)?;
                let zero = b.full(&[rows, LANES], DType::S32, 0.0)?;
                b.store(&best_index, zero)
            })?;
            let old = b.load(&best)?;
            let old_index = b.load(&best_index)?;
            // Strictly greater: an earlier block wins a tie.
            let better = b.compare_tiles(block_max, Comparison::Gt, old)?;
            let new = b.select_tiles(better, block_max, old)?;
            let new_index = b.select_tiles(better, block_index, old_index)?;
            b.store(&best, new)?;
            b.store(&best_index, new_index)?;
            let is_last = b.compare(step, tpu_kernel::CmpIPredicate::Eq, (steps - 1) as i32);
            let out = args.output(0)?;
            b.when(is_last, |b| b.store(&out, new_index))
        })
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
    b.mul(top, step)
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
    ((mixed >> 8) as f32 + 0.5) * (1.0 / (1u32 << 24) as f32)
}

/// The key of draw `step` of a generation seeded with `seed`.
pub fn sample_key(seed: u64, step: u64) -> u32 {
    let folded = (seed ^ (seed >> 32)) as u32;
    fmix32_host(folded ^ fmix32_host(step as u32 ^ ((step >> 32) as u32).rotate_left(16)))
}
