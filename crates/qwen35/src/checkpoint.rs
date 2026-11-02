//! Reading tensors from a safetensors checkpoint.

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::error::{Error, Result};

/// The memory-mapped safetensors files of a checkpoint directory.
pub struct Checkpoint {
    files: Vec<Mmap>,
}

impl Checkpoint {
    /// Maps every `*.safetensors` file of a checkpoint directory (one file,
    /// shards, or a model file and an extra one, as quantized checkpoints
    /// store the multi-token head).
    pub fn open(dir: &Path) -> Result<Self> {
        let io = |source| Error::Io { path: dir.display().to_string(), source };
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .map_err(io)?
            .filter_map(|entry| entry.ok().map(|e| e.path()))
            .filter(|path| path.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Checkpoint(format!("no safetensors file in {}", dir.display())));
        }
        let mut files = Vec::new();
        for path in paths {
            let file = File::open(&path)
                .map_err(|source| Error::Io { path: path.display().to_string(), source })?;
            // SAFETY: the file is opened read-only and the map is only read
            // through `SafeTensors`, which bounds-checks every access. A
            // concurrent truncation by another process could fault, which is
            // the usual contract of a memory-mapped model file.
            let map = unsafe { Mmap::map(&file) }
                .map_err(|source| Error::Io { path: path.display().to_string(), source })?;
            files.push(map);
        }
        Ok(Self { files })
    }

    fn tensors(&self) -> Result<Vec<SafeTensors<'_>>> {
        self.files
            .iter()
            .map(|map| SafeTensors::deserialize(map).map_err(|e| Error::Checkpoint(e.to_string())))
            .collect()
    }

    /// Names of all tensors.
    pub fn names(&self) -> Result<Vec<String>> {
        let mut names = Vec::new();
        for tensors in self.tensors()? {
            names.extend(tensors.names().into_iter().map(str::to_owned));
        }
        Ok(names)
    }

    /// Calls `f` with tensor `name`, from whichever file holds it.
    fn with_tensor<T>(
        &self,
        name: &str,
        f: impl FnOnce(&safetensors::tensor::TensorView<'_>) -> Result<T>,
    ) -> Result<T> {
        for tensors in self.tensors()? {
            if let Ok(view) = tensors.tensor(name) {
                return f(&view);
            }
        }
        Err(Error::Checkpoint(format!("{name}: no such tensor")))
    }

    /// Whether the checkpoint has tensor `name`.
    pub fn has(&self, name: &str) -> Result<bool> {
        Ok(self.tensors()?.iter().any(|t| t.tensor(name).is_ok()))
    }

    /// Element type and dimensions of tensor `name`.
    pub fn spec(&self, name: &str) -> Result<TensorSpec> {
        self.with_tensor(name, |view| {
            Ok(TensorSpec::new(dtype(view.dtype(), name)?, dims(view.shape())))
        })
    }

    /// Copies tensor `name` out of the file.
    pub fn read(&self, name: &str) -> Result<HostArray> {
        self.with_tensor(name, |view| {
            let spec = TensorSpec::new(dtype(view.dtype(), name)?, dims(view.shape()));
            HostArray::from_bytes(spec, view.data().to_vec())
                .map_err(|e| Error::Checkpoint(format!("{name}: {}", e.0)))
        })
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
