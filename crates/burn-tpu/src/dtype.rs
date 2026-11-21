//! Burn's element types and data as the arrays of this repository.

use burn_backend::{BoolStore, DType, DTypeUsage, DTypeUsageSet, Shape, TensorData};
use tpu_types::{HostArray, TensorSpec};

use crate::Error;

/// The element type `dtype` is stored as, if the backend has it.
///
/// `Flex32` is stored as `f32`. There is no `f64` (the TPU has none), no
/// boolean stored as `u8` or `u32` (booleans are `i1`, one byte each on the
/// host) and no quantized type.
pub(crate) fn element(dtype: DType) -> Result<tpu_types::DType, Error> {
    use tpu_types::DType as T;
    Ok(match dtype {
        DType::F32 | DType::Flex32 => T::F32,
        DType::F16 => T::F16,
        DType::BF16 => T::BF16,
        DType::I64 => T::S64,
        DType::I32 => T::S32,
        DType::I16 => T::S16,
        DType::I8 => T::S8,
        DType::U64 => T::U64,
        DType::U32 => T::U32,
        DType::U16 => T::U16,
        DType::U8 => T::U8,
        DType::Bool(BoolStore::Native) => T::Pred,
        other => return Err(Error::Unsupported(format!("element type {other:?}"))),
    })
}

/// What the backend does with tensors of `dtype`: everything with the
/// element types of [`element`], except the 64-bit integers, which are
/// stored, moved (reshapes, slices, ...) and cast, but which no kernel
/// computes on, since the kernels compute in 32 bits at most
/// ([`is_wide_integer`]).
pub(crate) fn usage(dtype: DType) -> DTypeUsageSet {
    match element(dtype) {
        Ok(element) if is_wide_integer(element) => DTypeUsage::Storage.into(),
        Ok(_) => DTypeUsage::general(),
        Err(_) => DTypeUsageSet::empty(),
    }
}

/// Whether `dtype` is a 64-bit integer, which a kernel would compute on in
/// 32 bits, wrapping values out of their range.
pub(crate) fn is_wide_integer(dtype: tpu_types::DType) -> bool {
    matches!(dtype, tpu_types::DType::S64 | tpu_types::DType::U64)
}

/// The type of an array of shape `shape` and elements `dtype`.
pub(crate) fn spec(shape: &Shape, dtype: DType) -> Result<TensorSpec, Error> {
    let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    Ok(TensorSpec::new(element(dtype)?, dims))
}

/// `data` as a host array (the same bytes: both are row-major and
/// little-endian). Copies the bytes, since `data` stays on the host until its
/// upload has succeeded.
pub(crate) fn to_host(data: &TensorData) -> Result<HostArray, Error> {
    let spec = spec(data.shape(), data.dtype())?;
    HostArray::from_bytes(spec, data.as_bytes().to_vec()).map_err(|e| Error::Data(e.0))
}

/// `array` as Burn data of element type `dtype` (the one the tensor was
/// declared with, which `Flex32` makes differ from the array's).
pub(crate) fn from_host(array: HostArray, shape: Shape, dtype: DType) -> Result<TensorData, Error> {
    let expected = spec(&shape, dtype)?;
    if array.spec() != &expected {
        return Err(Error::Data(format!(
            "an array of {:?} cannot be a tensor of {expected:?}",
            array.spec()
        )));
    }
    // Burn copies a `Vec<u8>` into its own allocation (aligned for any element
    // type), so this is the one copy.
    TensorData::try_from_bytes_vec(array.into_bytes(), shape, dtype)
        .map_err(|e| Error::Data(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_round_trips_through_an_array() {
        let data = TensorData::new(vec![1.5f32, -2.0], [2]);
        let array = to_host(&data).unwrap();
        assert_eq!(array.bytes(), data.as_bytes());
        let back = from_host(array, Shape::from([2]), DType::F32).unwrap();
        assert_eq!(back, data);
    }
}
