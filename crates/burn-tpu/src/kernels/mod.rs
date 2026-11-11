//! The Kiln kernels operations lower to, and the layout that feeds them.
//!
//! Every kernel computes in a 32-bit type ([`Compute`]: `f32`, `s32`,
//! `u32`). Its arrays are stored in their own dtype when the kernel takes it
//! ([`Compute::storage`]: `f32`, `bf16`, `s8`, `s16`, `s32`, `u8`, `u16`,
//! `u32`) and cast to the compute type in registers; other types are
//! converted by the program around the kernel. Elementwise kernels and
//! reductions take `[rows, 128]` arrays cut into row blocks ([`Lanes`]),
//! matrix products `[batch, m, k]` arrays padded to whole blocks: the program
//! reshapes, pads and slices Burn's tensors to and from these forms
//! (`tpu_hlo::Graph`), the kernels only compute.

mod elementwise;
mod matmul;
mod reduce;

use std::collections::HashMap;
use std::sync::Mutex;

use tpu_hlo::{Graph, MosaicCall, Value};
use tpu_kernel::Kernel;
use tpu_kiln::{Data, Float, FloatDType, Int, IntDType, KilnError, Target, Tile, UInt, UIntDType};
use tpu_runtime::ExportOptions;
use tpu_types::DType;

pub(crate) use elementwise::map;
pub(crate) use matmul::matmul;
pub(crate) use reduce::{Combine, Reducible, reduce};

use crate::{Error, lock};

/// A kind of tile a kernel computes with, and its 32-bit dtype.
pub(crate) trait Compute: Data {
    /// The 32-bit dtype the kernel computes in, and the one of the arrays a
    /// kernel gives when it does not store another one.
    const DTYPE: DType;
    /// The dtype as Kiln names it.
    type Name: Target<Kind = Self>;
    /// [`Compute::DTYPE`] as Kiln names it.
    fn name() -> Self::Name;
    /// `dtype` as Kiln names it, when a kernel of this kind takes and gives
    /// arrays stored in it. `f16` is not one (a v5e cannot load `f16`
    /// vectors), nor are the 64-bit types, which the program converts.
    fn storage(dtype: DType) -> Option<Self::Name>;
    /// `tile` cast to the dtype `to`: from a storage type to the compute type
    /// after a load, and back before a store.
    fn cast_tile<'c>(tile: Tile<'c, 2, Self>, to: Self::Name) -> Tile<'c, 2, Self>;
}

impl Compute for Float {
    const DTYPE: DType = DType::F32;
    type Name = FloatDType;
    fn name() -> FloatDType {
        FloatDType::F32
    }
    fn storage(dtype: DType) -> Option<FloatDType> {
        match dtype {
            DType::F32 => Some(FloatDType::F32),
            DType::BF16 => Some(FloatDType::BF16),
            _ => None,
        }
    }
    fn cast_tile<'c>(tile: Tile<'c, 2, Float>, to: FloatDType) -> Tile<'c, 2, Float> {
        tile.cast(to)
    }
}

impl Compute for Int {
    const DTYPE: DType = DType::S32;
    type Name = IntDType;
    fn name() -> IntDType {
        IntDType::S32
    }
    fn storage(dtype: DType) -> Option<IntDType> {
        match dtype {
            DType::S8 => Some(IntDType::S8),
            DType::S16 => Some(IntDType::S16),
            DType::S32 => Some(IntDType::S32),
            _ => None,
        }
    }
    fn cast_tile<'c>(tile: Tile<'c, 2, Int>, to: IntDType) -> Tile<'c, 2, Int> {
        tile.cast(to)
    }
}

impl Compute for UInt {
    const DTYPE: DType = DType::U32;
    type Name = UIntDType;
    fn name() -> UIntDType {
        UIntDType::U32
    }
    fn storage(dtype: DType) -> Option<UIntDType> {
        match dtype {
            DType::U8 => Some(UIntDType::U8),
            DType::U16 => Some(UIntDType::U16),
            DType::U32 => Some(UIntDType::U32),
            _ => None,
        }
    }
    fn cast_tile<'c>(tile: Tile<'c, 2, UInt>, to: UIntDType) -> Tile<'c, 2, UInt> {
        tile.cast(to)
    }
}

/// Lanes of a vector register: the last dimension of every kernel block.
pub(crate) const LANES: i64 = 128;

/// Bytes of one block of an operand, at most: 256 KiB.
const MAX_BLOCK_BYTES: i64 = 256 * 1024;

/// `value` rounded up to a multiple of `step`.
pub(crate) fn round_up(value: i64, step: i64) -> i64 {
    (value + step - 1) / step * step
}

/// Rows of a sublane tile of `dtype`, which a block of arrays of it has a
/// whole number of: 8 for 32-bit types, 16 for 16-bit, 32 for 8-bit.
pub(crate) fn sublanes(dtype: DType) -> i64 {
    match dtype.size_in_bytes() {
        1 => 32,
        2 => 16,
        _ => 8,
    }
}

/// Kernels already lowered, by a key naming the kernel and its shapes.
static CALLS: Mutex<Option<HashMap<String, MosaicCall>>> = Mutex::new(None);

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
/// of `block` rows (`rows` a multiple of `block`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Lanes {
    pub(crate) count: i64,
    pub(crate) rows: i64,
    pub(crate) block: i64,
}

impl Lanes {
    /// The layout of `count` elements (at least one) for the arrays of
    /// `dtypes` (every operand and the result). A block has a whole number of
    /// the sublane tiles of the narrowest dtype ([`sublanes`]) and at most
    /// 256 KiB of the widest one.
    pub(crate) fn new(count: i64, dtypes: &[DType]) -> Self {
        let narrowest = dtypes.iter().copied().min_by_key(|d| d.size_in_bytes());
        let sub = sublanes(narrowest.unwrap_or(DType::F32));
        let widest = dtypes.iter().map(|d| d.size_in_bytes()).max().unwrap_or(4) as i64;
        let max_block = MAX_BLOCK_BYTES / (LANES * widest);
        let rows = round_up(round_up(count, LANES) / LANES, sub).max(sub);
        let block = rows.min(max_block);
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
        let f32s = [DType::F32, DType::F32];
        assert_eq!(Lanes::new(1, &f32s), Lanes { count: 1, rows: 8, block: 8 });
        assert_eq!(Lanes::new(1024, &f32s), Lanes { count: 1024, rows: 8, block: 8 });
        assert_eq!(Lanes::new(1025, &f32s), Lanes { count: 1025, rows: 16, block: 16 });
        assert_eq!(Lanes::new(512 * 128, &f32s), Lanes { count: 65536, rows: 512, block: 512 });
        assert_eq!(
            Lanes::new(512 * 128 + 1, &f32s),
            Lanes { count: 65537, rows: 1024, block: 512 }
        );
    }

    #[test]
    fn lanes_follow_the_narrowest_and_widest_dtypes() {
        // Sixteen rows for 16-bit operands, 32 for 8-bit ones.
        assert_eq!(
            Lanes::new(1, &[DType::BF16, DType::BF16]),
            Lanes { count: 1, rows: 16, block: 16 }
        );
        assert_eq!(
            Lanes::new(1, &[DType::S8, DType::F32]),
            Lanes { count: 1, rows: 32, block: 32 }
        );
        // A block of 256 KiB of the widest operand: 512 rows of 32 bits,
        // 1024 of 16 bits, 2048 of 8 bits.
        assert_eq!(
            Lanes::new(1 << 20, &[DType::BF16, DType::BF16]),
            Lanes { count: 1 << 20, rows: 8192, block: 1024 }
        );
        assert_eq!(
            Lanes::new(1 << 20, &[DType::S8]),
            Lanes { count: 1 << 20, rows: 8192, block: 2048 }
        );
        assert_eq!(
            Lanes::new(1 << 20, &[DType::BF16, DType::F32]),
            Lanes { count: 1 << 20, rows: 8192, block: 512 }
        );
    }
}
