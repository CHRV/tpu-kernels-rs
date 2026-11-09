//! RMS normalization: `x / sqrt(mean(x²) + eps) * scale` along each row.
use tpu_transformer_kernels::{self as kernels, Numerics, ROWS};
use tpu_types::HostArray;

use crate::Result;
use crate::check::Fault;
use crate::data::{activation, by_numerics, pseudo_random, suffix};
use crate::op::{Case, Op, Phase, Spec};

/// Qwen3.5-2B's hidden size.
const WIDTH: usize = 2048;
/// Qwen3.5-2B's `rms_norm_eps`.
const EPS: f32 = 1e-6;

/// RMS norm of `rows` activations with a `scale` row.
pub struct RmsNorm {
    /// Rows of the activation.
    pub rows: usize,
    /// Activation format.
    pub numerics: Numerics,
}

/// The reference, with `divisor` values averaged (`WIDTH` is the right one).
fn reference(x: &[f32], scale: &[f32], divisor: f64, use_scale: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(WIDTH) {
        let mean = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / divisor;
        let inv = 1.0 / (mean + f64::from(EPS)).sqrt();
        out.extend(row.iter().zip(scale).map(|(&v, &s)| {
            let s = if use_scale { f64::from(s) } else { 1.0 };
            (f64::from(v) * inv * s) as f32
        }));
    }
    out
}

impl RmsNorm {
    fn data(&self) -> Result<(HostArray, Vec<f32>, Vec<f32>)> {
        let (array, x) = activation(
            [self.rows as i64, WIDTH as i64],
            pseudo_random(self.rows * WIDTH, 7, 3.0),
            self.numerics,
        )?;
        let scale = pseudo_random(WIDTH, 8, 1.0).iter().map(|v| 1.0 + v).collect();
        Ok((array, x, scale))
    }
}

impl Op for RmsNorm {
    fn case(&self) -> Result<Case> {
        let (array, x, scale) = self.data()?;
        Ok(Case {
            kernel: kernels::rmsnorm(self.rows as i64, WIDTH as i64, EPS, self.numerics)?,
            inputs: vec![array, HostArray::f32([1, WIDTH as i64], &scale)?],
            expected: vec![reference(&x, &scale, WIDTH as f64, true)],
            tolerance: by_numerics(self.numerics, 1e-5, 3e-2),
        })
    }

    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        let (_, x, scale) = self.data()?;
        let mut faults = crate::check::generic_faults(case);
        faults.push(Fault::new("scale ignored", vec![reference(&x, &scale, WIDTH as f64, false)]));
        faults.push(Fault::new(
            // One lane too many (a 0.05% error) is below the `bf16` tolerance
            // and no check at that tolerance could see it; half the lanes is
            // the mistake of dividing by the wrong axis.
            "mean over half the width",
            vec![reference(&x, &scale, WIDTH as f64 / 2.0, true)],
        ));
        Ok(faults)
    }
}

/// The norm specs of Qwen3.5-2B: one token and a chunk, in both formats.
pub fn specs() -> Vec<Spec> {
    let mut specs = Vec::new();
    for numerics in [Numerics::F32, Numerics::Bf16] {
        let s = suffix(numerics);
        specs.push(Spec::new(
            format!("rmsnorm/decode/{s}"),
            Phase::Decode,
            numerics,
            RmsNorm { rows: ROWS as usize, numerics },
        ));
        specs.push(Spec::new(
            format!("rmsnorm/chunk/{s}"),
            Phase::Chunk,
            numerics,
            RmsNorm { rows: 128, numerics },
        ));
    }
    specs
}
