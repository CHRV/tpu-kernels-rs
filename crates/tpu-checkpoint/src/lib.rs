//! Indexed memory-mapped safetensors and selected-row reading on the host.
//!
//! Depends only on shared tensor types, never on a model, IR, PJRT or libtpu.

use std::collections::BTreeMap;
use std::fs::File;
use std::ops::Range;
use std::path::Path;

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use tpu_types::{DType, HostArray, TensorSpec};

/// Failure to open or read an indexed safetensors checkpoint.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// A file operation failed.
    #[error("{path}: {source}")]
    Io {
        /// File path.
        path: String,
        /// Underlying I/O error.
        source: std::io::Error,
    },
    /// Invalid metadata, type or row selection.
    #[error("checkpoint: {0}")]
    Checkpoint(String),
}
/// Result from the shared checkpoint reader.
pub type Result<T> = std::result::Result<T, Error>;

/// The memory-mapped safetensors files of a checkpoint directory.
pub struct Checkpoint {
    files: Vec<Mmap>,
    index: BTreeMap<String, Location>,
}

struct Location {
    file: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Range<usize>,
}

impl Checkpoint {
    /// Maps every `*.safetensors` file of a checkpoint directory (one file,
    /// shards, or a model file and an extra one, as quantized checkpoints
    /// store the multi-token head).
    pub fn open(dir: &Path) -> Result<Self> {
        let io = |source| Error::Io { path: dir.display().to_string(), source };
        let mut paths = Vec::new();
        for entry in std::fs::read_dir(dir).map_err(io)? {
            let path = entry.map_err(io)?.path();
            if path.extension().is_some_and(|e| e == "safetensors") {
                paths.push(path);
            }
        }
        paths.sort();
        if paths.is_empty() {
            return Err(Error::Checkpoint(format!("no safetensors file in {}", dir.display())));
        }
        let mut files = Vec::new();
        let mut index = BTreeMap::new();
        for path in paths {
            let io = |source| Error::Io { path: path.display().to_string(), source };
            let file = File::open(&path).map_err(io)?;
            // SAFETY: the file is opened read-only and the map is only read
            // through `SafeTensors`, which bounds-checks every access. A
            // concurrent truncation by another process could fault, which is
            // the usual contract of a memory-mapped model file.
            let map = unsafe { Mmap::map(&file) }.map_err(io)?;
            {
                let tensors = SafeTensors::deserialize(&map)
                    .map_err(|e| Error::Checkpoint(format!("{}: {e}", path.display())))?;
                for name in tensors.names() {
                    let view =
                        tensors.tensor(name).map_err(|e| Error::Checkpoint(e.to_string()))?;
                    let start =
                        view.data().as_ptr().addr().checked_sub(map.as_ptr().addr()).ok_or_else(
                            || Error::Checkpoint(format!("{name}: invalid mapped offset")),
                        )?;
                    let end = start
                        .checked_add(view.data().len())
                        .filter(|&end| end <= map.len())
                        .ok_or_else(|| {
                            Error::Checkpoint(format!("{name}: mapped range overflow"))
                        })?;
                    let location = Location {
                        file: files.len(),
                        dtype: view.dtype(),
                        shape: view.shape().to_vec(),
                        bytes: start..end,
                    };
                    if index.insert(name.to_owned(), location).is_some() {
                        return Err(Error::Checkpoint(format!(
                            "{name}: duplicate tensor in checkpoint"
                        )));
                    }
                }
            }
            files.push(map);
        }
        Ok(Self { files, index })
    }

    /// Number of tensors, without allocating a list of names.
    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }

    /// Bytes mapped from files, not resident RAM usage. Tensor payloads are
    /// paged in by the OS only when read.
    pub fn mapped_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.len() as u64).sum()
    }

    /// Names of all tensors in stable lexical order.
    pub fn names(&self) -> Vec<String> {
        self.index.keys().cloned().collect()
    }

    /// Calls `f` with tensor `name`, using the index built once at open.
    fn with_tensor<T>(
        &self,
        name: &str,
        f: impl FnOnce(&safetensors::tensor::TensorView<'_>) -> Result<T>,
    ) -> Result<T> {
        let entry = self
            .index
            .get(name)
            .ok_or_else(|| Error::Checkpoint(format!("{name}: no such tensor")))?;
        let bytes = &self.files[entry.file][entry.bytes.clone()];
        let view = safetensors::tensor::TensorView::new(entry.dtype, entry.shape.clone(), bytes)
            .map_err(|e| Error::Checkpoint(format!("{name}: {e}")))?;
        f(&view)
    }

    /// Whether the checkpoint has tensor `name`.
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Element type and dimensions of tensor `name`.
    pub fn spec(&self, name: &str) -> Result<TensorSpec> {
        self.with_tensor(name, |view| view_spec(view, name))
    }

    /// Copies tensor `name` out of the file.
    pub fn read(&self, name: &str) -> Result<HostArray> {
        self.with_tensor(name, |view| {
            HostArray::from_bytes(view_spec(view, name)?, view.data().to_vec())
                .map_err(|e| Error::Checkpoint(format!("{name}: {}", e.0)))
        })
    }

    /// Copies selected first-axis rows in selection order, preserving
    /// duplicates. It never materializes the rest of a large embedding table.
    pub fn read_rows(&self, name: &str, rows: &[usize]) -> Result<HostArray> {
        self.with_tensor(name, |view| {
            let shape = view.shape();
            if shape.is_empty() || rows.iter().any(|&r| r >= shape[0]) {
                return Err(Error::Checkpoint(format!("{name}: invalid row selection")));
            }
            let dtype = dtype(view.dtype(), name)?;
            let stride = shape[1..]
                .iter()
                .try_fold(dtype.size_in_bytes(), |n, &d| n.checked_mul(d))
                .ok_or_else(|| Error::Checkpoint(format!("{name}: row size overflow")))?;
            let capacity = rows
                .len()
                .checked_mul(stride)
                .ok_or_else(|| Error::Checkpoint(format!("{name}: selected rows overflow")))?;
            let mut data = Vec::with_capacity(capacity);
            for &row in rows {
                data.extend_from_slice(&view.data()[row * stride..(row + 1) * stride]);
            }
            let mut dims = dims(shape);
            dims[0] = i64::try_from(rows.len())
                .map_err(|_| Error::Checkpoint("row count exceeds i64".into()))?;
            HostArray::from_bytes(TensorSpec::new(dtype, dims), data)
                .map_err(|e| Error::Checkpoint(e.to_string()))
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

/// Element type and dimensions of the tensor `view` holds (`name`).
fn view_spec(view: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<TensorSpec> {
    Ok(TensorSpec::new(dtype(view.dtype(), name)?, dims(view.shape())))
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
        Dtype::I64 => Ok(DType::S64),
        other => Err(Error::Checkpoint(format!("{name} has unsupported type {other:?}"))),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Directory(std::path::PathBuf);
    impl Directory {
        fn new() -> Self {
            let p = std::env::temp_dir().join(format!(
                "qwen-checkpoint-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&p).unwrap();
            Self(p)
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn save(path: &Path) {
        let header = serde_json::json!({"matrix":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]},"integers":{"dtype":"I64","shape":[3],"data_offsets":[24,48]}});
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend(h);
        for v in [1., 2., 3., 4., 5., 6.] {
            bytes.extend(f32::to_ne_bytes(v));
        }
        for v in [7i64, 8, 9] {
            bytes.extend(v.to_ne_bytes());
        }
        std::fs::write(path, bytes).unwrap();
    }
    #[test]
    fn indexed_rows_preserve_order_duplicates_empty_and_int64() {
        let dir = Directory::new();
        save(&dir.0.join("model.safetensors"));
        let c = Checkpoint::open(&dir.0).unwrap();
        assert_eq!(c.tensor_count(), 2);
        assert!(c.mapped_bytes() > 48);
        assert_eq!(c.names(), vec!["integers", "matrix"]);
        assert!(c.has("matrix"));
        assert!(!c.has("absent"));
        let a = c.read_rows("matrix", &[2, 0, 2]).unwrap();
        assert_eq!(a.to_f32().unwrap(), [5., 6., 1., 2., 5., 6.]);
        assert_eq!(c.read_rows("matrix", &[]).unwrap().spec().dims, [0, 2]);
        assert!(c.read_rows("matrix", &[3]).is_err());
        assert!(c.read("missing").is_err());
        let a = c.read_rows("integers", &[1, 0]).unwrap();
        assert_eq!(a.spec().dtype, DType::S64);
        assert_eq!(a.bytes(), [8i64.to_ne_bytes(), 7i64.to_ne_bytes()].concat());
        assert_eq!(c.read("matrix").unwrap().to_f32().unwrap(), [1., 2., 3., 4., 5., 6.]);
    }
    #[test]
    fn duplicate_tensor_names_are_rejected() {
        let dir = Directory::new();
        save(&dir.0.join("a.safetensors"));
        save(&dir.0.join("b.safetensors"));
        assert!(matches!(Checkpoint::open(&dir.0), Err(Error::Checkpoint(_))));
    }
}
