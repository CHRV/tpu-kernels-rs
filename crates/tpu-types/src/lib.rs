//! Shared vocabulary types for the TPU crates.
//!
//! This crate is a leaf of the dependency graph: it must not depend on any
//! other crate of the workspace, so that every layer (IR, HLO, PJRT, runtime)
//! can agree on element types and shapes without depending on each other.

use std::fmt;

mod bf16;
mod host;

pub use bf16::Bf16;
pub use host::{HostArray, HostArrayError};

/// Element type of a tensor, a vector or a memref.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DType {
    /// Boolean predicate, one byte per element on the host.
    Pred,
    /// Signed 8-bit integer.
    S8,
    /// Signed 16-bit integer.
    S16,
    /// Signed 32-bit integer.
    S32,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 32-bit integer.
    U32,
    /// IEEE 754 half precision float.
    F16,
    /// bfloat16 float.
    BF16,
    /// IEEE 754 single precision float.
    F32,
}

impl DType {
    /// Size in bytes of one element in a dense host buffer.
    pub const fn size_in_bytes(self) -> usize {
        match self {
            DType::Pred | DType::S8 | DType::U8 => 1,
            DType::S16 | DType::F16 | DType::BF16 => 2,
            DType::S32 | DType::U32 | DType::F32 => 4,
        }
    }

    /// Spelling of the element type in MLIR builtin syntax (`f32`, `i32`...).
    ///
    /// Integers are signless in MLIR; signedness lives in the operations.
    pub const fn mlir_name(self) -> &'static str {
        match self {
            DType::Pred => "i1",
            DType::S8 | DType::U8 => "i8",
            DType::S16 => "i16",
            DType::S32 | DType::U32 => "i32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::F32 => "f32",
        }
    }

    /// Spelling of the element type in StableHLO tensor types.
    ///
    /// Unlike Mosaic, StableHLO tensors carry signedness (`ui32`).
    pub const fn stablehlo_name(self) -> &'static str {
        match self {
            DType::U8 => "ui8",
            DType::U32 => "ui32",
            other => other.mlir_name(),
        }
    }

    /// Whether the type is a floating point type.
    pub const fn is_float(self) -> bool {
        matches!(self, DType::F16 | DType::BF16 | DType::F32)
    }

    /// Whether the type is a signed integer type.
    pub const fn is_signed_integer(self) -> bool {
        matches!(self, DType::S8 | DType::S16 | DType::S32)
    }

    /// Whether the type is an integer type (`pred` excluded).
    pub const fn is_integer(self) -> bool {
        matches!(self, DType::S8 | DType::S16 | DType::S32 | DType::U8 | DType::U32)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mlir_name())
    }
}

/// Element type plus static dimensions of a dense array.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorSpec {
    /// Element type.
    pub dtype: DType,
    /// Static dimensions, outermost first (row-major).
    pub dims: Vec<i64>,
}

impl TensorSpec {
    /// Creates a spec from an element type and its dimensions.
    pub fn new(dtype: DType, dims: impl Into<Vec<i64>>) -> Self {
        Self { dtype, dims: dims.into() }
    }

    /// Number of elements, or `None` if a dimension is negative or the
    /// product overflows.
    pub fn num_elements(&self) -> Option<usize> {
        self.dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
    }

    /// Size in bytes of a dense row-major host buffer holding this tensor.
    pub fn size_in_bytes(&self) -> Option<usize> {
        self.num_elements()?.checked_mul(self.dtype.size_in_bytes())
    }

    /// Dimensions joined with `x`, as in `8x128` (empty for a scalar).
    pub fn dims_mlir(&self) -> String {
        self.dims.iter().map(i64::to_string).collect::<Vec<_>>().join("x")
    }
}

/// Convenience constructors mirroring Kiln's `f32(rows, cols)` helpers.
pub mod spec {
    use super::{DType, TensorSpec};

    /// `f32` tensor spec with the given dimensions.
    pub fn f32(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::F32, dims)
    }

    /// `bf16` tensor spec with the given dimensions.
    pub fn bf16(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::BF16, dims)
    }

    /// `s32` tensor spec with the given dimensions.
    pub fn s32(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::S32, dims)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_spec_sizes() {
        let spec = spec::f32([8, 128]);
        assert_eq!(spec.num_elements(), Some(1024));
        assert_eq!(spec.size_in_bytes(), Some(4096));
        assert_eq!(spec.dims_mlir(), "8x128");
    }

    #[test]
    fn negative_dimension_has_no_size() {
        assert_eq!(TensorSpec::new(DType::F32, [-1, 4]).num_elements(), None);
    }

    #[test]
    fn mlir_and_stablehlo_names() {
        assert_eq!(DType::U32.mlir_name(), "i32");
        assert_eq!(DType::U32.stablehlo_name(), "ui32");
        assert_eq!(DType::BF16.to_string(), "bf16");
    }
}
