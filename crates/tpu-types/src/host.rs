//! Dense arrays on the host, of any element type.

use crate::{Bf16, DType, TensorSpec};

/// Error building a [`HostArray`] or reading it back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostArrayError(pub String);

impl std::fmt::Display for HostArrayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for HostArrayError {}

/// A dense row-major array on the host: raw bytes plus their spec.
///
/// This is how arrays of different element types travel together, e.g. the
/// `bf16` inputs and the `f32` output of a matmul.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostArray {
    spec: TensorSpec,
    bytes: Vec<u8>,
}

impl HostArray {
    /// Wraps `bytes`, which must hold exactly one dense `spec` array in
    /// native byte order.
    pub fn from_bytes(spec: TensorSpec, bytes: Vec<u8>) -> Result<Self, HostArrayError> {
        match spec.size_in_bytes() {
            Some(size) if size == bytes.len() => Ok(Self { spec, bytes }),
            _ => Err(HostArrayError(format!(
                "{} bytes do not hold a {}x{} array",
                bytes.len(),
                spec.dims_mlir(),
                spec.dtype
            ))),
        }
    }

    /// An `f32` array.
    pub fn f32(dims: impl Into<Vec<i64>>, values: &[f32]) -> Result<Self, HostArrayError> {
        let bytes = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        Self::from_bytes(TensorSpec::new(DType::F32, dims), bytes)
    }

    /// A `bf16` array, rounding each `f32` to nearest even.
    pub fn bf16(dims: impl Into<Vec<i64>>, values: &[f32]) -> Result<Self, HostArrayError> {
        let bytes = values.iter().flat_map(|&v| Bf16::from_f32(v).0.to_ne_bytes()).collect();
        Self::from_bytes(TensorSpec::new(DType::BF16, dims), bytes)
    }

    /// An `s32` array.
    pub fn s32(dims: impl Into<Vec<i64>>, values: &[i32]) -> Result<Self, HostArrayError> {
        let bytes = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
        Self::from_bytes(TensorSpec::new(DType::S32, dims), bytes)
    }

    /// Element type and dimensions.
    pub fn spec(&self) -> &TensorSpec {
        &self.spec
    }

    /// Raw bytes, row-major, native byte order.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Values as `f32`; exact for `f32`, `bf16`, and `s32` values within
    /// ±2^24.
    pub fn to_f32(&self) -> Result<Vec<f32>, HostArrayError> {
        match self.spec.dtype {
            DType::F32 => Ok(self.chunks::<4>().map(f32::from_ne_bytes).collect()),
            DType::BF16 => {
                Ok(self.chunks::<2>().map(|b| Bf16(u16::from_ne_bytes(b)).to_f32()).collect())
            }
            DType::S32 => Ok(self.chunks::<4>().map(|b| i32::from_ne_bytes(b) as f32).collect()),
            other => Err(HostArrayError(format!("cannot read {other} as f32 yet"))),
        }
    }

    /// Values of an `s32` array.
    pub fn to_s32(&self) -> Result<Vec<i32>, HostArrayError> {
        match self.spec.dtype {
            DType::S32 => Ok(self.chunks::<4>().map(i32::from_ne_bytes).collect()),
            other => Err(HostArrayError(format!("{other} array read as s32"))),
        }
    }

    fn chunks<const N: usize>(&self) -> impl Iterator<Item = [u8; N]> + '_ {
        self.bytes.chunks_exact(N).map(|c| {
            let mut out = [0u8; N];
            out.copy_from_slice(c);
            out
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let a = HostArray::f32([2, 2], &[1.0, -2.5, 3.0, 0.0]).unwrap();
        assert_eq!(a.to_f32().unwrap(), [1.0, -2.5, 3.0, 0.0]);
        let b = HostArray::bf16([2], &[1.5, -2.0]).unwrap();
        assert_eq!(b.bytes().len(), 4);
        assert_eq!(b.to_f32().unwrap(), [1.5, -2.0]);
        let c = HostArray::s32([3], &[7, -1, 0]).unwrap();
        assert_eq!(c.to_s32().unwrap(), [7, -1, 0]);
    }

    #[test]
    fn size_is_checked() {
        assert!(HostArray::f32([3], &[1.0]).is_err());
    }
}
