//! Contiguous layer partitioning without replicating model weights or states.
use std::ops::Range;

use crate::{Error, Result};

/// Layer ownership for model parallel execution. An activation crosses the
/// device boundary once between consecutive stages; a token visits them in order.
#[derive(Clone, Debug)]
pub struct LayerPartition {
    ranges: Vec<Range<usize>>,
}
impl LayerPartition {
    /// Balances whole layers over the requested devices, with no empty stage.
    pub fn new(layers: usize, cores: usize) -> Result<Self> {
        if cores == 0 || cores > layers {
            return Err(Error::Config("parallel execution needs 1..=layers cores".into()));
        }
        let mut at = 0;
        let ranges = (0..cores)
            .map(|i| {
                let count = layers / cores + usize::from(i < layers % cores);
                let range = at..at + count;
                at += count;
                range
            })
            .collect();
        Ok(Self { ranges })
    }
    /// Contiguous global layer ranges, in device execution order.
    pub fn ranges(&self) -> &[Range<usize>] {
        &self.ranges
    }
    /// Owner of a global layer; invalid layer IDs return an error.
    pub fn owner(&self, layer: usize) -> Result<usize> {
        self.ranges
            .iter()
            .position(|r| r.contains(&layer))
            .ok_or_else(|| Error::Request("layer outside parallel partition".into()))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    #[test]
    fn every_layer_has_exactly_one_owner_even_for_uneven_splits() {
        for cores in 1..=48 {
            let plan = LayerPartition::new(48, cores).unwrap();
            assert_eq!(
                plan.ranges().iter().cloned().flatten().collect::<Vec<_>>(),
                (0..48).collect::<Vec<_>>()
            );
            let sizes: Vec<_> = plan.ranges().iter().map(|r| r.len()).collect();
            assert!(sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1);
            for layer in 0..48 {
                assert!(plan.ranges()[plan.owner(layer).unwrap()].contains(&layer));
            }
            assert!(plan.owner(48).is_err());
        }
        assert!(LayerPartition::new(48, 0).is_err());
        assert!(LayerPartition::new(48, 49).is_err());
        assert_eq!(
            LayerPartition::new(48, 8).unwrap().ranges(),
            &[0..6, 6..12, 12..18, 18..24, 24..30, 30..36, 36..42, 42..48]
        );
    }
}
