//! Shared vocabulary types for the TPU crates.
//!
//! This crate is a leaf of the dependency graph: it must not depend on any
//! other crate of the workspace, so that every layer (IR, HLO, PJRT, runtime)
//! can agree on element types and shapes without depending on each other.

use std::fmt;

mod bf16;
mod f16;
mod host;

pub use bf16::Bf16;
pub use f16::F16;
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
    /// Signed 64-bit integer (host and PJRT only: Mosaic TPU has no 64-bit
    /// types).
    S64,
    /// Unsigned 8-bit integer.
    U8,
    /// Unsigned 16-bit integer.
    U16,
    /// Unsigned 32-bit integer.
    U32,
    /// Unsigned 64-bit integer (host and PJRT only, like [`DType::S64`]).
    U64,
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
            DType::S16 | DType::U16 | DType::F16 | DType::BF16 => 2,
            DType::S32 | DType::U32 | DType::F32 => 4,
            DType::S64 | DType::U64 => 8,
        }
    }

    /// Spelling of the element type in MLIR builtin syntax (`f32`, `i32`...).
    ///
    /// Integers are signless in MLIR; signedness lives in the operations.
    pub const fn mlir_name(self) -> &'static str {
        match self {
            DType::Pred => "i1",
            DType::S8 | DType::U8 => "i8",
            DType::S16 | DType::U16 => "i16",
            DType::S32 | DType::U32 => "i32",
            DType::S64 | DType::U64 => "i64",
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
            DType::U16 => "ui16",
            DType::U32 => "ui32",
            DType::U64 => "ui64",
            other => other.mlir_name(),
        }
    }

    /// Whether the type is a floating point type.
    pub const fn is_float(self) -> bool {
        matches!(self, DType::F16 | DType::BF16 | DType::F32)
    }

    /// Whether the type is a signed integer type.
    pub const fn is_signed_integer(self) -> bool {
        matches!(self, DType::S8 | DType::S16 | DType::S32 | DType::S64)
    }

    /// Whether the type is an unsigned integer type (`pred` excluded).
    pub const fn is_unsigned_integer(self) -> bool {
        matches!(self, DType::U8 | DType::U16 | DType::U32 | DType::U64)
    }

    /// Whether the type is an integer type (`pred` excluded).
    pub const fn is_integer(self) -> bool {
        self.is_signed_integer() || self.is_unsigned_integer()
    }

    /// Width of one element in bits.
    pub const fn bit_width(self) -> u32 {
        match self {
            DType::Pred => 1,
            other => 8 * other.size_in_bytes() as u32,
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.mlir_name())
    }
}

/// Size of a dimension known only when the kernel is compiled for concrete
/// operand shapes: `?` in MLIR, equal to `mlir::ShapedType::kDynamic`.
pub const DYNAMIC: i64 = i64::MIN;

/// Element type plus dimensions of a dense array. A kernel may declare some
/// dimensions [`DYNAMIC`]; arrays and compiled programs never do.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TensorSpec {
    /// Element type.
    pub dtype: DType,
    /// Dimensions, outermost first (row-major).
    pub dims: Vec<i64>,
}

impl TensorSpec {
    /// Creates a spec from an element type and its dimensions.
    pub fn new(dtype: DType, dims: impl Into<Vec<i64>>) -> Self {
        Self { dtype, dims: dims.into() }
    }

    /// Whether no dimension is [`DYNAMIC`].
    pub fn is_static(&self) -> bool {
        !self.dims.contains(&DYNAMIC)
    }

    /// Whether `concrete` is this spec with every [`DYNAMIC`] dimension
    /// given a positive size.
    pub fn accepts(&self, concrete: &TensorSpec) -> bool {
        self.dtype == concrete.dtype
            && self.dims.len() == concrete.dims.len()
            && self.dims.iter().zip(&concrete.dims).all(
                |(&d, &c)| {
                    if d == DYNAMIC { c > 0 } else { d == c }
                },
            )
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
        let dim = |d: &i64| if *d == DYNAMIC { "?".to_owned() } else { d.to_string() };
        self.dims.iter().map(dim).collect::<Vec<_>>().join("x")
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

    /// `f16` tensor spec with the given dimensions.
    pub fn f16(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::F16, dims)
    }

    /// `s8` tensor spec with the given dimensions.
    pub fn s8(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::S8, dims)
    }

    /// `u8` tensor spec with the given dimensions.
    pub fn u8(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::U8, dims)
    }

    /// `s16` tensor spec with the given dimensions.
    pub fn s16(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::S16, dims)
    }

    /// `u16` tensor spec with the given dimensions.
    pub fn u16(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::U16, dims)
    }

    /// `u32` tensor spec with the given dimensions.
    pub fn u32(dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(DType::U32, dims)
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
        assert_eq!(DType::U16.mlir_name(), "i16");
        assert_eq!(DType::U64.stablehlo_name(), "ui64");
    }

    #[test]
    fn widths_and_signedness() {
        assert_eq!(DType::S64.bit_width(), 64);
        assert_eq!(DType::Pred.bit_width(), 1);
        assert_eq!(DType::U16.bit_width(), 16);
        assert!(DType::U16.is_unsigned_integer() && !DType::U16.is_signed_integer());
        assert!(DType::S8.is_integer() && !DType::F16.is_integer());
    }
}
