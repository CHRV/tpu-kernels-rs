//! Choosing the next token from the logits: the argmax of each row, or a
//! Gumbel-max sample of `softmax(logits / temperature)` with noise from a
//! hash of `(key, index)`, the key of each row that [`uniform_host`](kernels::uniform_host)
//! reproduces.
use tpu_transformer_kernels::{self as kernels, Numerics, ROWS};
use tpu_types::HostArray;

use crate::Result;
use crate::check::{Fault, generic_faults};
use crate::data::{act_array, as_read, pseudo_random, suffix};
use crate::op::{Case, Op, Phase, Spec};

/// The pick of one token per row.
pub struct Pick {
    /// Rows of logits.
    pub rows: usize,
    /// Vocabulary size.
    pub vocab: usize,
    /// `None` for the argmax; `Some((key, temperature))` to sample.
    pub sample: Option<(u32, f32)>,
    /// Format of the logits.
    pub numerics: Numerics,
}

impl Pick {
    /// Random logits with a tie for the maximum in every row, across blocks.
    fn logits(&self) -> Vec<f32> {
        let (rows, vocab) = (self.rows, self.vocab);
        let mut logits = as_read(pseudo_random(rows * vocab, 80 + rows as u64, 8.0), self.numerics);
        for r in 0..rows {
            let (first, second) = ((r * 7919) % vocab, (r * 104_729 + vocab / 2) % vocab);
            logits[r * vocab + first] = 9.0;
            logits[r * vocab + second] = 9.0;
        }
        logits
    }

    /// The index chosen in each row, repeated on 128 lanes as the kernel
    /// writes it. `tie_last` breaks ties to the last index instead of the
    /// first, which a correct pick never does.
    fn expected(&self, logits: &[f32], tie_last: bool) -> Vec<f32> {
        let vocab = self.vocab;
        let mut expected = Vec::with_capacity(self.rows * 128);
        for r in 0..self.rows {
            let row = &logits[r * vocab..(r + 1) * vocab];
            let score = |i: usize| -> f64 {
                match self.sample {
                    None => f64::from(row[i]),
                    Some((key, temperature)) => {
                        let u = kernels::uniform_host(i as u32, key);
                        f64::from(row[i]) / f64::from(temperature) - (-f64::from(u).ln()).ln()
                    }
                }
            };
            let mut best = 0;
            for i in 1..vocab {
                if score(i) > score(best) || (tie_last && score(i) == score(best)) {
                    best = i;
                }
            }
            expected.extend(std::iter::repeat_n(best as f32, 128));
        }
        expected
    }
}

impl Op for Pick {
    fn case(&self) -> Result<Case> {
        let logits = self.logits();
        let mut inputs =
            vec![act_array([self.rows as i64, self.vocab as i64], &logits, self.numerics)?];
        if let Some((key, temperature)) = self.sample {
            inputs.push(HostArray::s32([self.rows as i64], &vec![key as i32; self.rows])?);
            inputs.push(HostArray::f32([self.rows as i64], &vec![1.0 / temperature; self.rows])?);
        }
        Ok(Case {
            kernel: kernels::pick(
                self.rows as i64,
                self.vocab as i64,
                self.sample.is_some(),
                self.numerics,
            )?,
            inputs,
            expected: vec![self.expected(&logits, false)],
            tolerance: 0.0,
        })
    }

    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        let mut faults = generic_faults(case);
        // Sampled scores do not tie.
        if self.sample.is_none() {
            faults.push(Fault::new(
                "ties go to the last index",
                vec![self.expected(&self.logits(), true)],
            ));
        }
        Ok(faults)
    }
}

/// The pick specs of Qwen3.5-2B (vocabulary 248320).
pub fn specs() -> Vec<Spec> {
    let key = kernels::sample_key(7, 3);
    let rows = ROWS as usize;
    let mut specs = Vec::new();
    for numerics in [Numerics::F32, Numerics::Bf16] {
        let s = suffix(numerics);
        let pick = |rows, vocab, sample| Pick { rows, vocab, sample, numerics };
        specs.push(Spec::new(
            format!("argmax/decode/{s}"),
            Phase::Decode,
            numerics,
            pick(rows, 248_320, None),
        ));
        specs.push(Spec::new(
            format!("sample/decode/{s}"),
            Phase::Decode,
            numerics,
            pick(rows, 248_320, Some((key, 0.8))),
        ));
        if numerics == Numerics::F32 {
            specs.push(Spec::new(
                format!("argmax/chunk/{s}"),
                Phase::Chunk,
                numerics,
                pick(128, 24_832, None),
            ));
        } else {
            specs.push(Spec::new(
                format!("argmax/batch/{s}"),
                Phase::Batch,
                numerics,
                pick(32, 248_320, None),
            ));
            specs.push(Spec::new(
                format!("sample/batch/{s}"),
                Phase::Batch,
                numerics,
                pick(32, 248_320, Some((key, 0.8))),
            ));
        }
    }
    specs
}
