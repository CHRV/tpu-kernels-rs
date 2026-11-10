//! The Kiln kernels operations lower to, and the layout that feeds them.
//!
//! Every kernel computes in a 32-bit type ([`Compute`]: `f32`, `s32`,
//! `u32`); the program converts the other types around it. Elementwise
//! kernels and reductions take `[rows, 128]` arrays cut into row blocks
//! ([`Lanes`]), matrix products `[batch, m, k]` arrays padded to whole
//! blocks: the program reshapes, pads and slices Burn's tensors to and from
//! these forms (`tpu_hlo::Graph`), the kernels only compute.

mod elementwise;
mod matmul;
mod reduce;

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use tpu_hlo::{Graph, MosaicCall, Value};
use tpu_kernel::Kernel;
use tpu_kiln::{Data, Float, FloatDType, Int, IntDType, KilnError, Target, UInt, UIntDType};
use tpu_runtime::ExportOptions;
use tpu_types::DType;

pub(crate) use elementwise::map;
pub(crate) use matmul::matmul;
pub(crate) use reduce::{Combine, Reducible, reduce};

use crate::Error;

/// A kind of tile a kernel computes with, and its 32-bit dtype.
pub(crate) trait Compute: Data {
    /// The dtype of the arrays the kernel takes and gives.
    const DTYPE: DType;
    /// The dtype as Kiln names it.
    type Name: Target<Kind = Self>;
    /// [`Compute::DTYPE`] as Kiln names it.
    fn name() -> Self::Name;
}

impl Compute for Float {
    const DTYPE: DType = DType::F32;
    type Name = FloatDType;
    fn name() -> FloatDType {
        FloatDType::F32
    }
}

impl Compute for Int {
    const DTYPE: DType = DType::S32;
    type Name = IntDType;
    fn name() -> IntDType {
        IntDType::S32
    }
}

impl Compute for UInt {
    const DTYPE: DType = DType::U32;
    type Name = UIntDType;
    fn name() -> UIntDType {
        UIntDType::U32
    }
}

/// Lanes of a vector register: the last dimension of every kernel block.
pub(crate) const LANES: i64 = 128;

/// `value` rounded up to a multiple of `step`.
pub(crate) fn round_up(value: i64, step: i64) -> i64 {
    (value + step - 1) / step * step
}

/// Kernels already lowered, by a key naming the kernel and its shapes.
static CALLS: Mutex<Option<HashMap<String, MosaicCall>>> = Mutex::new(None);

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The call of the kernel `key` names, built by `build` the first time.
/// `key` must tell apart every kernel `build` could make: its operation,
/// constants, dtypes and shapes.
pub(crate) fn cached(
    key: &str,
    build: impl FnOnce() -> Result<Kernel, KilnError>,
) -> Result<MosaicCall, Error> {
    if let Some(call) = lock(&CALLS).as_ref().and_then(|calls| calls.get(key)) {
        return Ok(call.clone());
    }
    let kernel = build()?;
    let call = tpu_runtime::lower_call(&kernel, ExportOptions::default())?;
    lock(&CALLS).get_or_insert_with(HashMap::new).insert(key.to_owned(), call.clone());
    Ok(call)
}

/// A kernel name made of `key`'s letters, digits and underscores.
pub(crate) fn kernel_name(key: &str) -> String {
    let name: String =
        key.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).take(48).collect();
    format!("burn_{name}")
}

/// How `count` elements are laid out for elementwise kernels and the
/// result rows of reductions: `[rows, 128]`, zero-padded, cut into blocks
/// of `block` rows (8 to 512, a multiple of 8, `rows` a multiple of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lanes {
    pub(crate) count: i64,
    pub(crate) rows: i64,
    pub(crate) block: i64,
}

/// Rows of the largest block: 256 KiB of 32-bit values.
const MAX_BLOCK: i64 = 512;

impl Lanes {
    /// The layout of `count` elements (at least one).
    pub(crate) fn new(count: i64) -> Self {
        let rows = round_up(round_up(count, LANES) / LANES, 8).max(8);
        let block = rows.min(MAX_BLOCK);
        Self { count, rows: round_up(rows, block), block }
    }

    /// `value` (any shape, `count` elements) as `[rows, 128]`.
    pub(crate) fn lay_out(&self, g: &mut Graph, value: Value) -> Result<Value, Error> {
        let flat = g.reshape(value, &[self.count])?;
        let total = self.rows * LANES;
        let padded =
            if total > self.count { g.pad(flat, &[0], &[total - self.count], 0.0)? } else { flat };
        Ok(g.reshape(padded, &[self.rows, LANES])?)
    }

    /// The first `count` elements of `value` (`[rows, 128]`) as `dims`.
    pub(crate) fn gather(&self, g: &mut Graph, value: Value, dims: &[i64]) -> Result<Value, Error> {
        let flat = g.reshape(value, &[self.rows * LANES])?;
        let first = if self.rows * LANES > self.count {
            g.slice(flat, &[0], &[self.count], &[1])?
        } else {
            flat
        };
        Ok(g.reshape(first, dims)?)
    }
}

/// A row of every block of a one-dimensional grid of row blocks.
pub(crate) fn rows_map() -> tpu_kernel::IndexMap {
    tpu_kernel::IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_pad_to_whole_blocks() {
        assert_eq!(Lanes::new(1), Lanes { count: 1, rows: 8, block: 8 });
        assert_eq!(Lanes::new(1024), Lanes { count: 1024, rows: 8, block: 8 });
        assert_eq!(Lanes::new(1025), Lanes { count: 1025, rows: 16, block: 16 });
        assert_eq!(Lanes::new(512 * 128), Lanes { count: 65536, rows: 512, block: 512 });
        assert_eq!(Lanes::new(512 * 128 + 1), Lanes { count: 65537, rows: 1024, block: 512 });
    }
}
