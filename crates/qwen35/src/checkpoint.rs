//! Reading tensors from a safetensors checkpoint.

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::error::{Error, Result};

/// A memory-mapped `model.safetensors` file.
pub struct Checkpoint {
    map: Mmap,
}

impl Checkpoint {
    /// Maps `model.safetensors` of a checkpoint directory, or the single
    /// shard of `model.safetensors-00001-of-00001.safetensors`.
    pub fn open(dir: &Path) -> Result<Self> {
        let candidates = ["model.safetensors", "model.safetensors-00001-of-00001.safetensors"];
        let path =
            candidates.iter().map(|name| dir.join(name)).find(|path| path.exists()).ok_or_else(
                || Error::Checkpoint(format!("no safetensors file in {}", dir.display())),
            )?;
        let file = File::open(&path)
            .map_err(|source| Error::Io { path: path.display().to_string(), source })?;
        // SAFETY: the file is opened read-only and the map is only read
        // through `SafeTensors`, which bounds-checks every access. A
        // concurrent truncation by another process could fault, which is
        // the usual contract of a memory-mapped model file.
        let map = unsafe { Mmap::map(&file) }
            .map_err(|source| Error::Io { path: path.display().to_string(), source })?;
        Ok(Self { map })
    }

    fn tensors(&self) -> Result<SafeTensors<'_>> {
        SafeTensors::deserialize(&self.map).map_err(|e| Error::Checkpoint(e.to_string()))
    }

    /// Names of all tensors.
    pub fn names(&self) -> Result<Vec<String>> {
        Ok(self.tensors()?.names().into_iter().map(str::to_owned).collect())
    }

    /// Element type and dimensions of tensor `name`.
    pub fn spec(&self, name: &str) -> Result<TensorSpec> {
        let tensors = self.tensors()?;
        let view = tensors.tensor(name).map_err(|e| Error::Checkpoint(format!("{name}: {e}")))?;
        Ok(TensorSpec::new(dtype(view.dtype(), name)?, dims(view.shape())))
    }

    /// Copies tensor `name` out of the file.
    pub fn read(&self, name: &str) -> Result<HostArray> {
        let tensors = self.tensors()?;
        let view = tensors.tensor(name).map_err(|e| Error::Checkpoint(format!("{name}: {e}")))?;
        let spec = TensorSpec::new(dtype(view.dtype(), name)?, dims(view.shape()));
        HostArray::from_bytes(spec, view.data().to_vec())
            .map_err(|e| Error::Checkpoint(format!("{name}: {}", e.0)))
    }

    /// Like [`Checkpoint::read`], and checks the dimensions.
    pub fn read_shaped(&self, name: &str, expected: &[i64]) -> Result<HostArray> {
        let array = self.read(name)?;
        if array.spec().dims != expected {
            return Err(Error::Checkpoint(format!(
                "{name} has dimensions {:?}, expected {expected:?}",
                array.spec().dims
            )));
        }
        Ok(array)
    }
}

fn dims(shape: &[usize]) -> Vec<i64> {
    shape.iter().map(|&d| d as i64).collect()
}

fn dtype(dtype: Dtype, name: &str) -> Result<DType> {
    match dtype {
        Dtype::BF16 => Ok(DType::BF16),
        Dtype::F32 => Ok(DType::F32),
        Dtype::F16 => Ok(DType::F16),
        Dtype::I32 => Ok(DType::S32),
        other => Err(Error::Checkpoint(format!("{name} has unsupported type {other:?}"))),
    }
}
