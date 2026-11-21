//! The end of a product split over cores by inputs: the cores' parts added
//! up in a fixed order.

use tpu_kernel::{IndexMap, Kernel, KernelError};
use tpu_kiln::{Float, FloatDType, Vmem};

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
    Ok(add_parts(cores, rows, width, block, numerics.float_dtype())?)
}

/// Column block `grid[0]`.
fn columns() -> IndexMap {
    IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]]))
}

/// [`sum_parts`], `block` columns per grid step.
#[tpu_kiln::kernel(name = "sum_parts", grid = [width / block], parallel)]
fn add_parts(
    #[blocked(FloatDType::F32, [cores * rows, width], [cores * rows, block], columns())]
    parts: &Vmem<2, Float>,
    #[blocked(dtype, [rows, width], [rows, block], columns())] residual: &Vmem<2, Float>,
    #[blocked(dtype, [rows, width], [rows, block], columns())] out: &mut Vmem<2, Float>,
    cores: i64,
    rows: i64,
    width: i64,
    block: i64,
    dtype: FloatDType,
) {
    let parts = parts.load();
    let mut sum = parts.slice([0, 0], [rows, block]);
    for core in 1..cores {
        sum += parts.slice([core * rows, 0], [rows, block]);
    }
    let residual = residual.load().cast(FloatDType::F32);
    out.store((sum + residual).cast(dtype));
}
