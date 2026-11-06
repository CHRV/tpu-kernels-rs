//! The end of a product split over cores by inputs: the cores' parts added
//! up in a fixed order.

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{DType, Grid, IndexMap, Kernel, KernelError, OperandSpec};
use tpu_types::spec;

use super::Numerics;

/// Largest block of parts, in bytes. Mosaic keeps two in flight.
const MAX_BLOCK_BYTES: i64 = 4 << 20;

/// `residual + parts[0] + parts[1] + ... + parts[cores - 1]`, added in that
/// order in `f32` and rounded once to the `numerics` type: the sum of a
/// projection split over `cores` cores by inputs, from every core's part
/// side by side (`all_gather` of the [`super::linear_partial`] outputs).
///
/// XLA's all-reduce adds the cores' values in an order that depends on where
/// they are in the array, so the same row sums differently in two places of
/// a batch; this order is the same for every element, so a row gives the
/// same result in any row of any batch.
///
/// Inputs: `parts` (`f32[cores * rows, width]`, core `c`'s part in rows `c *
/// rows..`), `residual` (`[rows, width]`). Output: `[rows, width]`.
pub fn sum_parts(
    cores: i64,
    rows: i64,
    width: i64,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    let fits = |b: i64| cores * rows * b * 4 <= MAX_BLOCK_BYTES;
    let block = (1..=width / 128)
        .rev()
        .map(|m| m * 128)
        .find(|&b| width % b == 0 && fits(b))
        .ok_or_else(|| KernelError::Shape(format!("no block for {cores} parts of {width}")))?;
    let columns = || IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]]));
    Kernel::builder("sum_parts")
        .grid(Grid::new([width / block]).semantics([Parallel]))
        .input(OperandSpec::blocked(
            spec::f32([cores * rows, width]),
            [cores * rows, block],
            columns(),
        ))
        .input(OperandSpec::blocked(numerics.spec([rows, width]), [rows, block], columns()))
        .output(OperandSpec::blocked(numerics.spec([rows, width]), [rows, block], columns()))
        .build(move |b, args| {
            let parts = b.load(&args.input(0)?)?;
            let mut sum = b.slice(parts, &[0, 0], &[rows, block])?;
            for core in 1..cores {
                let part = b.slice(parts, &[core * rows, 0], &[rows, block])?;
                sum = b.add(sum, part)?;
            }
            let residual = b.load(&args.input(1)?)?;
            let residual = b.cast(residual, DType::F32)?;
            let sum = b.add(sum, residual)?;
            let sum = b.cast(sum, numerics.dtype())?;
            b.store(&args.output(0)?, sum)
        })
}
