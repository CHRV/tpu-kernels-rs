use std::collections::BTreeMap;

use tpu_types::{DType, HostArray, TensorSpec};

use crate::{Checkpoint, Error, FlashConfig, Result};

/// Incremental token history for ONE request and PLE layer. Reset before
/// reusing a request slot; a table can serve multiple independent contexts.
#[derive(Clone, Debug, Default)]
pub struct NgramContext {
    history: Vec<u32>,
}
impl NgramContext {
    /// Starts a new sequence without leaking the previous request's history.
    pub fn reset(&mut self) {
        self.history.clear();
    }
}
struct Shard {
    name: String,
    first: usize,
    rows: usize,
}
/// Metadata for an N-gram table whose payload remains memory-mapped. Hash
/// multipliers/vocabularies are read from the checkpoint, not guessed from
/// a library version's prime-generation defaults.
pub struct NgramTable {
    shards: Vec<Shard>,
    multipliers: Vec<u64>,
    vocabularies: Vec<u64>,
    offsets: Vec<usize>,
    order: usize,
    heads: usize,
    unigram_vocab: usize,
    eos: u32,
    width: usize,
    dtype: DType,
    total_rows: usize,
}
fn bad(s: &str) -> Error {
    Error::Checkpoint(s.into())
}
fn integers(checkpoint: &Checkpoint, name: &str, count: usize) -> Result<Vec<i64>> {
    let a = checkpoint.read(name)?;
    if a.spec() != &TensorSpec::new(DType::S64, vec![count as i64]) {
        return Err(bad("invalid N-gram integer metadata"));
    }
    Ok(a.bytes().as_chunks::<8>().0.iter().map(|&x| i64::from_ne_bytes(x)).collect())
}
impl NgramTable {
    /// Reads only table metadata and shard shapes. `layer` is zero-indexed.
    pub fn open(checkpoint: &Checkpoint, c: &FlashConfig, layer: usize) -> Result<Self> {
        if !c.ple_layers.contains(&(layer + 1)) {
            return Err(bad("layer has no configured PLE"));
        }
        let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding");
        let multipliers =
            integers(checkpoint, &format!("{prefix}.layer_multipliers"), c.ngram_size)?;
        if multipliers.iter().any(|&m| {
            m <= 0
                || (m as u64).checked_mul((c.vocab - 1) as u64).is_none_or(|v| v > i64::MAX as u64)
        }) {
            return Err(bad("N-gram multiplier overflows signed token product"));
        }
        let count = (c.ngram_size - 1) * c.ngram_heads;
        let vocabularies =
            integers(checkpoint, &format!("{prefix}.ngram_heads_vocab_sizes"), count)?;
        let offsets = integers(checkpoint, &format!("{prefix}.ngram_heads_offsets"), count)?;
        let width = c.ple_dim / count;
        let mut shards = Vec::new();
        let mut total_rows = 0usize;
        let mut dtype = None;
        for part in 0..c.ngram_parts {
            let name = format!("{prefix}.ngram_embedding.shard_{part}.weight");
            let spec = checkpoint.spec(&name)?;
            if spec.dims.len() != 2
                || spec.dims[0] <= 0
                || spec.dims[1] != width as i64
                || !matches!(spec.dtype, DType::BF16 | DType::F32)
                || dtype.is_some_and(|d| d != spec.dtype)
            {
                return Err(bad("invalid N-gram shard shape or dtype"));
            }
            dtype = Some(spec.dtype);
            let rows = spec.dims[0] as usize;
            shards.push(Shard { name, first: total_rows, rows });
            total_rows =
                total_rows.checked_add(rows).ok_or_else(|| bad("N-gram vocabulary overflow"))?;
        }
        let mut end = 0usize;
        for (&v, &offset) in vocabularies.iter().zip(&offsets) {
            if v <= 0 || offset < 0 || offset as usize != end {
                return Err(bad("invalid N-gram vocabulary offsets"));
            }
            end = end.checked_add(v as usize).ok_or_else(|| bad("N-gram offsets overflow"))?;
        }
        if end > total_rows {
            return Err(bad("N-gram shards do not cover head vocabularies"));
        }
        Ok(Self {
            shards,
            multipliers: multipliers.into_iter().map(|m| m as u64).collect(),
            vocabularies: vocabularies.into_iter().map(|v| v as u64).collect(),
            offsets: offsets.into_iter().map(|v| v as usize).collect(),
            order: c.ngram_size,
            heads: c.ngram_heads,
            unigram_vocab: c.vocab,
            eos: c.eos,
            width,
            dtype: dtype.ok_or_else(|| bad("missing N-gram shards"))?,
            total_rows,
        })
    }
    /// Logical payload bytes mapped for this table, not allocated resident RAM.
    pub fn mapped_payload_bytes(&self) -> u64 {
        self.total_rows as u64 * self.width as u64 * self.dtype.size_in_bytes() as u64
    }
    /// Number of saved embedding shards.
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
    /// Hash rows for an incremental token batch. On invalid input the context
    /// is unchanged. End-of-sequence resets context AFTER hashing that token.
    pub fn rows(&self, tokens: &[u32], context: &mut NgramContext) -> Result<Vec<usize>> {
        if tokens.iter().any(|&t| t as usize >= self.unigram_vocab) {
            return Err(bad("N-gram token outside vocabulary"));
        }
        let count = self.vocabularies.len();
        let mut rows = Vec::with_capacity(
            tokens.len().checked_mul(count).ok_or_else(|| bad("N-gram output overflow"))?,
        );
        let mut history = context.history.clone();
        for &token in tokens {
            let mut mixed = u64::from(token) * self.multipliers[0];
            for order in 2..=self.order {
                let previous =
                    history.get(history.len().wrapping_sub(order - 1)).copied().unwrap_or(self.eos);
                mixed ^= u64::from(previous) * self.multipliers[order - 1];
                let first = (order - 2) * self.heads;
                for h in first..first + self.heads {
                    rows.push((mixed % self.vocabularies[h]) as usize + self.offsets[h]);
                }
            }
            if token == self.eos {
                history.clear();
            } else {
                history.push(token);
                if history.len() >= self.order {
                    history.remove(0);
                }
            }
        }
        context.history = history;
        Ok(rows)
    }
    /// Gathers already-computed absolute dictionary rows. Only selected row
    /// bytes are copied; duplicate/out-of-order selections retain their order.
    pub fn read_rows(&self, checkpoint: &Checkpoint, rows: &[usize]) -> Result<HostArray> {
        if rows.iter().any(|&r| r >= self.total_rows) {
            return Err(bad("N-gram row outside table"));
        }
        let stride = self.width * self.dtype.size_in_bytes();
        let mut bytes =
            vec![0; rows.len().checked_mul(stride).ok_or_else(|| bad("N-gram gather overflow"))?];
        let mut groups: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for (out, &row) in rows.iter().enumerate() {
            let part = self.shards.partition_point(|s| s.first <= row) - 1;
            let s = &self.shards[part];
            if row - s.first >= s.rows {
                return Err(bad("N-gram shard gap"));
            }
            groups.entry(part).or_default().push((out, row - s.first));
        }
        for (part, requests) in groups {
            let local: Vec<_> = requests.iter().map(|&(_, row)| row).collect();
            let data = checkpoint.read_rows(&self.shards[part].name, &local)?;
            for (i, &(out, _)) in requests.iter().enumerate() {
                bytes[out * stride..(out + 1) * stride]
                    .copy_from_slice(&data.bytes()[i * stride..(i + 1) * stride]);
            }
        }
        HostArray::from_bytes(
            TensorSpec::new(self.dtype, vec![rows.len() as i64, self.width as i64]),
            bytes,
        )
        .map_err(|e| bad(&e.to_string()))
    }
    /// Returns raw concatenated N-gram embeddings, one row per token. Context
    /// advances only after all requested shard reads complete successfully.
    pub fn lookup(
        &self,
        checkpoint: &Checkpoint,
        tokens: &[u32],
        context: &mut NgramContext,
    ) -> Result<HostArray> {
        let mut next = context.clone();
        let rows = self.rows(tokens, &mut next)?;
        let data = self.read_rows(checkpoint, &rows)?;
        let width = self.width * self.vocabularies.len();
        let array = HostArray::from_bytes(
            TensorSpec::new(self.dtype, vec![tokens.len() as i64, width as i64]),
            data.bytes().to_vec(),
        )
        .map_err(|e| bad(&e.to_string()))?;
        *context = next;
        Ok(array)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    fn table() -> NgramTable {
        NgramTable {
            shards: Vec::new(),
            multipliers: vec![3, 5, 7],
            vocabularies: vec![11, 13, 17, 19],
            offsets: vec![0, 11, 24, 41],
            order: 3,
            heads: 2,
            unigram_vocab: 100,
            eos: 0,
            width: 1,
            dtype: DType::F32,
            total_rows: 60,
        }
    }
    #[test]
    fn hash_matches_manual_values_and_streaming_resets_after_eos() {
        let t = table();
        let mut all = NgramContext::default();
        let expected = t.rows(&[2, 3, 0, 4, 5], &mut all).unwrap();
        assert_eq!(&expected[..8], &[6, 17, 30, 47, 3, 14, 27, 44]);
        let fresh = t.rows(&[4], &mut NgramContext::default()).unwrap();
        assert_eq!(&expected[12..16], fresh);
        let mut streaming = NgramContext::default();
        let mut rows = Vec::new();
        for token in [2, 3, 0, 4, 5] {
            rows.extend(t.rows(&[token], &mut streaming).unwrap());
        }
        assert_eq!(rows, expected);
        assert_eq!(streaming.history, all.history);
        let before = streaming.history.clone();
        assert!(t.rows(&[100], &mut streaming).is_err());
        assert_eq!(streaming.history, before);
        streaming.reset();
        assert!(streaming.history.is_empty());
    }
    #[test]
    fn gathers_across_shards_with_duplicates_and_out_of_range_errors() {
        let dir = std::env::temp_dir().join(format!("flash-ngram-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let header = serde_json::json!({"part0":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"part1":{"dtype":"F32","shape":[2,2],"data_offsets":[16,32]}});
        let mut h = serde_json::to_vec(&header).unwrap();
        h.resize(h.len().next_multiple_of(8), b' ');
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend(h);
        for x in [1., 2., 3., 4., 5., 6., 7., 8.] {
            bytes.extend(f32::to_ne_bytes(x));
        }
        std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
        let checkpoint = Checkpoint::open(&dir).unwrap();
        let t = NgramTable {
            shards: vec![
                Shard { name: "part0".into(), first: 0, rows: 2 },
                Shard { name: "part1".into(), first: 2, rows: 2 },
            ],
            multipliers: vec![1, 1],
            vocabularies: vec![4],
            offsets: vec![0],
            order: 2,
            heads: 1,
            unigram_vocab: 10,
            eos: 0,
            width: 2,
            dtype: DType::F32,
            total_rows: 4,
        };
        assert_eq!(
            t.read_rows(&checkpoint, &[3, 0, 3, 2]).unwrap().to_f32().unwrap(),
            [7., 8., 1., 2., 7., 8., 5., 6.]
        );
        assert!(t.read_rows(&checkpoint, &[4]).is_err());
        assert!(t.read_rows(&checkpoint, &[]).unwrap().bytes().is_empty());
        let _ = std::fs::remove_dir_all(dir);
    }
}
