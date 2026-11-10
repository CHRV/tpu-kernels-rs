//! Tensor parallelism: how the model is shared out among the cores of a
//! runtime ([`tpu_runtime::Runtime::with_cores`]).
//!
//! Every core runs the same passes on its own part of each layer, Megatron
//! style: the projections into a layer's heads or MLP width are split by
//! outputs (each core computes its heads), the projections out of them by
//! inputs (each core's part of the sum, added up over the cores in `f32` by
//! an all-reduce before the residual). The norms and the embedding are on
//! every core, the output projection split by vocabulary, and the argmax
//! taken over the cores' best tokens. Between layers, every core holds the
//! whole activation.

use std::ops::Range;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::kernels::{DELTA_HEAD_DIM, HEAD_DIM, Heads, INT4_OUTPUT_BLOCK};
use crate::model::LANES;

/// How a model split over cores adds up the parts of a projection split by
/// inputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoreSum {
    /// A kernel adding the parts and the residual by remote DMAs
    /// (`tpu_kernel::AllReduce`): two shots (a reduce-scatter then an
    /// all-gather of column blocks, in core order) for a step's 16 rows, the
    /// ring (neighbours only, pipelined, each column block in its own order
    /// of the cores) for a chunk's 128. The order is the same for every
    /// row, so a request gives the same tokens in any row of a batch. It
    /// needs a model width that is a multiple of 128 per core; for other
    /// widths the parts are added as [`CoreSum::Ordered`] does.
    #[default]
    Rdma,
    /// Every core's part gathered on each core (`all_gather`), then added up
    /// in core order (`kernels::sum_parts`): the same rounding for every
    /// row, as with [`CoreSum::Rdma`], but slower.
    Ordered,
    /// XLA's all-reduce, which rounds each part of the array in its own
    /// order.
    AllReduce,
}

/// How each layer is shared out among `cores` cores; with one core, the
/// whole model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Split {
    pub(crate) cores: i64,
    /// The model's heads.
    pub(crate) all: Heads,
    /// The heads of each core.
    pub(crate) heads: Heads,
    /// Each core's share of the MLP width.
    pub(crate) intermediate: i64,
    /// Each core's rows of the output projection: the vocabulary, padded to
    /// a multiple of 128 per core.
    pub(crate) vocab: i64,
    /// How the parts of the projections split by inputs are added up.
    pub(crate) sum: CoreSum,
}

impl Split {
    /// `c` shared out among `cores` cores, the parts of split sums added up
    /// as `sum` says.
    pub(crate) fn new(c: &Config, cores: usize, sum: CoreSum) -> Result<Self> {
        if cores == 0 {
            return Err(Error::Config("a model needs at least one core".into()));
        }
        let cores = cores as i64;
        let all = c.heads();
        let (h, m, v) = (c.hidden_size as i64, c.intermediate_size as i64, c.vocab_size as i64);
        let sum = match sum {
            CoreSum::Rdma if h % (128 * cores) != 0 => CoreSum::Ordered,
            sum => sum,
        };
        if cores == 1 {
            return Ok(Self { cores, all, heads: all, intermediate: m, vocab: v, sum });
        }
        let heads = all.split(cores).ok_or_else(|| {
            Error::Config(format!("the heads of {all:?} do not split over {cores} cores"))
        })?;
        let lanes = LANES as i64;
        // The products split by inputs make outputs in blocks of
        // `INT4_OUTPUT_BLOCK`, and read their inputs in whole lane tiles.
        if m % (cores * lanes) != 0 || h % INT4_OUTPUT_BLOCK != 0 {
            return Err(Error::Config(format!(
                "an MLP of {m} and a width of {h} do not split over {cores} cores"
            )));
        }
        let per_core = (v + cores - 1) / cores;
        let vocab = (per_core + lanes - 1) / lanes * lanes;
        Ok(Self { cores, all, heads, intermediate: m / cores, vocab, sum })
    }

    /// Whether the layers are split over several cores.
    pub(crate) fn is_split(&self) -> bool {
        self.cores > 1
    }

    /// The outputs of `in_proj_qkv` (and channels of the convolution) core
    /// `core` computes: its key heads' queries and keys, its value heads'
    /// values.
    pub(crate) fn qkv_outputs(&self, core: usize) -> Vec<Range<usize>> {
        let keys = self.heads.delta_key_width() as usize;
        let all_keys = self.all.delta_key_width() as usize;
        let values = self.value_outputs(core);
        vec![
            core * keys..(core + 1) * keys,
            all_keys + core * keys..all_keys + (core + 1) * keys,
            2 * all_keys + values.start..2 * all_keys + values.end,
        ]
    }

    /// Core `core`'s DeltaNet value heads.
    pub(crate) fn value_heads(&self, core: usize) -> Range<usize> {
        let n = self.heads.delta_values as usize;
        core * n..(core + 1) * n
    }

    /// The outputs of `in_proj_z` (and inputs of `out_proj`) of core
    /// `core`'s value heads.
    pub(crate) fn value_outputs(&self, core: usize) -> Range<usize> {
        let heads = self.value_heads(core);
        let width = DELTA_HEAD_DIM as usize;
        heads.start * width..heads.end * width
    }

    /// The outputs of `q_proj` of core `core`'s query heads (a query and a
    /// gate each).
    pub(crate) fn query_outputs(&self, core: usize) -> Range<usize> {
        let width = self.heads.query_width() as usize;
        core * width..(core + 1) * width
    }

    /// The inputs of `o_proj` from core `core`'s query heads.
    pub(crate) fn attention_inputs(&self, core: usize) -> Range<usize> {
        let width = self.heads.attention_width() as usize;
        core * width..(core + 1) * width
    }

    /// The outputs of `k_proj` and `v_proj` core `core` computes: those of
    /// the key-value heads its query heads read.
    pub(crate) fn kv_outputs(&self, core: usize) -> Range<usize> {
        let group = (self.all.attention / self.all.attention_kv) as usize;
        let first = core * self.heads.attention as usize / group;
        let width = HEAD_DIM as usize;
        first * width..(first + self.heads.attention_kv as usize) * width
    }

    /// Core `core`'s share of the MLP width.
    pub(crate) fn mlp_outputs(&self, core: usize) -> Range<usize> {
        let n = self.intermediate as usize;
        core * n..(core + 1) * n
    }

    /// Core `core`'s rows of the output projection, some past the end of a
    /// vocabulary of `vocab` tokens on the last core.
    pub(crate) fn vocab_rows(&self, core: usize) -> Range<usize> {
        let n = self.vocab as usize;
        core * n..(core + 1) * n
    }

    /// What [`crate::kernels::pick_shard`] is told on core `core`: its first
    /// token, how many of its rows are real tokens of a vocabulary of
    /// `vocab`, and its number.
    pub(crate) fn vocab_shard(&self, core: usize, vocab: usize) -> [i32; 3] {
        let rows = self.vocab_rows(core);
        let real = vocab.saturating_sub(rows.start).min(rows.len());
        [rows.start as i32, real as i32, core as i32]
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn qwen35_2b_splits_over_eight_cores() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
        let c = Config::from_dir(&dir).unwrap();
        assert_eq!(Split::new(&c, 1, CoreSum::default()).unwrap().heads, c.heads());
        let split = Split::new(&c, 8, CoreSum::default()).unwrap();
        assert_eq!(
            split.heads,
            Heads { delta_keys: 2, delta_values: 2, attention: 1, attention_kv: 1 }
        );
        assert_eq!((split.intermediate, split.vocab), (768, 31_104));
        // Queries, keys and values of DeltaNet heads 6 and 7 of 16.
        assert_eq!(split.qkv_outputs(3), [768..1024, 2816..3072, 4864..5120]);
        // Query head 5 of 8 reads key-value head 1 of 2.
        assert_eq!(split.kv_outputs(5), 256..512);
        assert_eq!(split.query_outputs(5), 2560..3072);
        assert_eq!(split.vocab_shard(7, 248_320), [217_728, 30_592, 7]);
        assert!(Split::new(&c, 3, CoreSum::default()).is_err());
    }
}
