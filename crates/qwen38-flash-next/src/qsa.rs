use tpu_kv_cache::{KvScope, KvToken};

use crate::{Error, Result};

/// Native QSA selection dimensions. Projection, RMS normalization and rotary
/// encoding precede selection; the input block keys are already mean-pooled,
/// normalized and rotated at the first token position of each complete block.
#[derive(Clone, Copy, Debug)]
pub struct QsaConfig {
    heads: usize,
    dim: usize,
    ratio: usize,
    budget: usize,
}
/// Logical attention tokens, in chronological order. Incomplete final blocks
/// are always retained, so this can contain budget + ratio - 1 tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QsaSelection {
    /// Absolute token positions, not physical hot-pool rows.
    pub positions: Vec<usize>,
}
impl QsaSelection {
    /// Converts the native selection to the hierarchical cache's input.
    pub fn kv_tokens(&self, scope: KvScope) -> Vec<KvToken> {
        self.positions.iter().map(|&position| KvToken { scope, position }).collect()
    }
}
impl QsaConfig {
    /// Checks positive dimensions and a budget of complete compressed blocks.
    pub fn new(heads: usize, dim: usize, ratio: usize, budget: usize) -> Result<Self> {
        if [heads, dim, ratio, budget].iter().any(|&v| v > i32::MAX as usize)
            || heads == 0
            || dim == 0
            || ratio == 0
            || budget == 0
            || !budget.is_multiple_of(ratio)
            || heads.checked_mul(dim).is_none()
            || budget.checked_add(ratio - 1).is_none()
        {
            return Err(Error::Config("invalid QSA dimensions or budget".into()));
        }
        Ok(Self { heads, dim, ratio, budget })
    }
    /// Number of query heads of the indexer.
    pub fn heads(self) -> usize {
        self.heads
    }
    /// Indexer head width.
    pub fn head_dim(self) -> usize {
        self.dim
    }
    /// Tokens averaged into a compressed index key.
    pub fn compress_ratio(self) -> usize {
        self.ratio
    }
    /// Token budget from complete blocks, excluding the causal tail.
    pub fn token_budget(self) -> usize {
        self.budget
    }
    /// Safe page budget for one query. Each page must contain whole
    /// compression groups. The union across queries may need
    /// more pages and must be validated separately by the placement cache.
    pub fn hot_page_bound(self, page_rows: usize, context: usize) -> Result<usize> {
        if page_rows == 0 || !page_rows.is_multiple_of(self.ratio) {
            return Err(Error::Config("hot pages must contain whole QSA blocks".into()));
        }
        Ok(context.div_ceil(page_rows).min(self.budget / self.ratio + 1))
    }
    /// CPU reference for a single query over a contiguous visible prefix.
    /// scores[b] = sum_h relu(dot(q[h], key[b])) / sqrt(head_dim).
    /// Real TPU indexer kernels can replace this selector without changing
    /// the cache API. Equal scores break ties by ascending logical block ID.
    pub fn select(
        self,
        queries: &[f32],
        block_keys: &[f32],
        visible_tokens: usize,
    ) -> Result<QsaSelection> {
        if visible_tokens > i32::MAX as usize {
            return Err(Error::Request("QSA context exceeds index range".into()));
        }
        let blocks = visible_tokens / self.ratio;
        if queries.len() != self.heads * self.dim
            || blocks.checked_mul(self.dim) != Some(block_keys.len())
            || queries.iter().chain(block_keys).any(|v| !v.is_finite())
        {
            return Err(Error::Request(
                "invalid QSA projected query or compressed-key array".into(),
            ));
        }
        let mut scores = Vec::with_capacity(blocks);
        for (block, key) in block_keys.chunks_exact(self.dim).enumerate() {
            let mut score = 0.;
            for q in queries.chunks_exact(self.dim) {
                let dot: f32 = q.iter().zip(key).map(|(a, b)| a * b).sum();
                score += dot.max(0.);
            }
            score /= (self.dim as f32).sqrt();
            if !score.is_finite() {
                return Err(Error::Request("QSA score overflow".into()));
            }
            scores.push((block, score));
        }
        self.select_scores(&scores.iter().map(|(_, s)| *s).collect::<Vec<_>>(), visible_tokens)
    }

    /// Ranks scores produced on the TPU. Only complete visible blocks may
    /// be supplied; the incomplete causal tail is included automatically.
    pub fn select_scores(self, values: &[f32], visible_tokens: usize) -> Result<QsaSelection> {
        let blocks = visible_tokens / self.ratio;
        if values.len() != blocks || values.iter().any(|v| !v.is_finite()) {
            return Err(Error::Request("invalid QSA device scores".into()));
        }
        let mut scores: Vec<_> = values.iter().copied().enumerate().collect();
        let count = blocks.min(self.budget / self.ratio);
        scores.sort_unstable_by(|(ia, a), (ib, b)| b.total_cmp(a).then(ia.cmp(ib)));
        let mut kept: Vec<_> = scores[..count].iter().map(|(i, _)| *i).collect();
        kept.sort_unstable();
        let mut positions = Vec::with_capacity(count * self.ratio + visible_tokens % self.ratio);
        for block in kept {
            positions.extend(block * self.ratio..(block + 1) * self.ratio);
        }
        positions.extend(blocks * self.ratio..visible_tokens);
        Ok(QsaSelection { positions })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[test]
    fn selects_by_relu_sum_and_retains_tail_not_just_best_individual_head() {
        let c = QsaConfig::new(2, 2, 4, 4).unwrap();
        let s = c.select(&[1., 0., 0., 1.], &[9., -100., 6., 6., -1., -1.], 13).unwrap();
        assert_eq!(s.positions, [4, 5, 6, 7, 12]);
        let t = s.kv_tokens(KvScope { request: 8, layer: 3 });
        assert_eq!(t[0], KvToken { scope: KvScope { request: 8, layer: 3 }, position: 4 });
    }
    #[test]
    fn shorter_than_budget_causal_prefix_empty_context_and_stable_ties() {
        let c = QsaConfig::new(1, 2, 4, 8).unwrap();
        assert_eq!(
            c.select(&[1., 0.], &[1., 0., 2., 0.], 11).unwrap().positions,
            (0..11).collect::<Vec<_>>()
        );
        assert!(c.select(&[1., 0.], &[], 0).unwrap().positions.is_empty());
        assert_eq!(
            c.select(&[0., 0.], &[0.; 8], 17).unwrap().positions,
            [0, 1, 2, 3, 4, 5, 6, 7, 16]
        );
        assert!(c.select(&[f32::NAN, 0.], &[], 0).is_err());
        assert!(c.select(&[1., 0.], &[], 4).is_err());
        assert!(QsaConfig::new(0, 2, 4, 8).is_err());
        assert!(c.hot_page_bound(3, 10).is_err());
    }
}
