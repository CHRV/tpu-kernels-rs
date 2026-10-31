//! How the next token is chosen from the logits.

use crate::kernels::{sample_key, uniform_host};

/// How [`crate::Model::generate`] chooses each new token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    /// Divides the logits before the softmax; 0 always takes the most
    /// likely token.
    pub temperature: f32,
    /// Keeps only the `top_k` most likely tokens; 0 keeps them all.
    pub top_k: usize,
    /// Keeps the most likely tokens until their probabilities add up to
    /// `top_p` (nucleus sampling); 1 keeps them all.
    pub top_p: f32,
    /// Seed of the draws: the same seed gives the same text.
    pub seed: u64,
}

impl Sampling {
    /// Always the most likely token.
    pub fn greedy() -> Self {
        Self { temperature: 0.0, top_k: 0, top_p: 1.0, seed: 0 }
    }

    /// A sample of `softmax(logits / temperature)` over the whole
    /// vocabulary.
    pub fn with_temperature(temperature: f32, seed: u64) -> Self {
        Self { temperature, top_k: 0, top_p: 1.0, seed }
    }

    /// Whether the token is the argmax.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Whether the whole vocabulary takes part, so that the device can
    /// draw the sample without the logits leaving it.
    pub fn is_unrestricted(&self) -> bool {
        self.top_k == 0 && self.top_p >= 1.0
    }

    /// Draw number `draw` from `logits` on the host, with the
    /// restrictions of `top_k` and `top_p`.
    pub fn draw(&self, logits: &[f32], draw: u64) -> u32 {
        if self.is_greedy() || logits.is_empty() {
            return argmax(logits);
        }
        let mut order: Vec<usize> = (0..logits.len()).collect();
        // Most likely first; the lower index first on ties.
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
        if self.top_k > 0 {
            order.truncate(self.top_k);
        }
        let inverse = 1.0 / f64::from(self.temperature);
        let top = f64::from(logits[order[0]]) * inverse;
        let weights: Vec<f64> =
            order.iter().map(|&i| (f64::from(logits[i]) * inverse - top).exp()).collect();
        let total: f64 = weights.iter().sum();
        let mut kept = weights.len();
        if self.top_p < 1.0 {
            let mut sum = 0.0;
            for (n, w) in weights.iter().enumerate() {
                sum += w / total;
                if sum >= f64::from(self.top_p) {
                    kept = n + 1;
                    break;
                }
            }
        }
        let kept_total: f64 = weights[..kept].iter().sum();
        let u = f64::from(uniform_host(0, sample_key(self.seed, draw))) * kept_total;
        let mut sum = 0.0;
        for (n, w) in weights[..kept].iter().enumerate() {
            sum += w;
            if u < sum {
                return order[n] as u32;
            }
        }
        order[kept - 1] as u32
    }
}

/// The index of the largest value, the first one on ties.
pub(crate) fn argmax(values: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_takes_the_first_maximum() {
        assert_eq!(Sampling::greedy().draw(&[1.0, 3.0, 3.0, 2.0], 0), 1);
    }

    #[test]
    fn top_k_one_is_greedy() {
        let sampling = Sampling { temperature: 2.0, top_k: 1, top_p: 1.0, seed: 9 };
        for draw in 0..20 {
            assert_eq!(sampling.draw(&[0.5, 0.1, 4.0, 3.9], draw), 2);
        }
    }

    #[test]
    fn top_p_drops_the_tail() {
        // Probabilities about 0.88, 0.12, 4e-5: top_p = 0.9 keeps two.
        let logits = [5.0, 3.0, -5.0];
        let sampling = Sampling { temperature: 1.0, top_k: 0, top_p: 0.9, seed: 1 };
        let drawn: Vec<u32> = (0..2000).map(|d| sampling.draw(&logits, d)).collect();
        assert!(drawn.iter().all(|&t| t < 2));
        assert!(drawn.contains(&1));
    }

    #[test]
    fn draws_follow_the_softmax() {
        let logits = [0.0f32, (2.0f32).ln(), (5.0f32).ln()];
        let sampling = Sampling::with_temperature(1.0, 42);
        let n = 20_000;
        let mut counts = [0usize; 3];
        for d in 0..n {
            counts[sampling.draw(&logits, d) as usize] += 1;
        }
        for (count, expected) in counts.iter().zip([0.125, 0.25, 0.625]) {
            let share = *count as f64 / n as f64;
            assert!((share - expected).abs() < 0.015, "{counts:?}");
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_draws() {
        let logits: Vec<f32> = (0..50).map(|i| (i % 7) as f32 * 0.3).collect();
        let a = Sampling::with_temperature(0.7, 5);
        let b = Sampling::with_temperature(0.7, 5);
        let c = Sampling::with_temperature(0.7, 6);
        let draws = |s: &Sampling| (0..30).map(|d| s.draw(&logits, d)).collect::<Vec<_>>();
        assert_eq!(draws(&a), draws(&b));
        assert_ne!(draws(&a), draws(&c));
    }
}
