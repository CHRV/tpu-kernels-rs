//! The projections: `x @ w.T` with `w` in the checkpoint's `[out, in]`
//! layout, optionally with a residual added before rounding, and the gated
//! MLP `silu(x @ gate.T) * (x @ up.T)`.
use tpu_transformer_kernels::{self as kernels, Numerics, ROWS};
use tpu_types::HostArray;

use crate::Result;
use crate::check::{Fault, generic_faults};
use crate::data::{activation, by_numerics, matmul_t, pseudo_random, round_bf16, silu, suffix};
use crate::op::{Case, Op, Phase, Spec};

/// A projection of `rows` activations from `k` to `n` features.
pub struct Linear {
    /// Rows of the activation.
    pub rows: usize,
    /// Input features.
    pub k: usize,
    /// Output features.
    pub n: usize,
    /// Whether a residual of `[rows, n]` is added to the product.
    pub residual: bool,
    /// Activation format.
    pub numerics: Numerics,
}

impl Op for Linear {
    fn case(&self) -> Result<Case> {
        let (rows, k, n) = (self.rows, self.k, self.n);
        let (x_array, x) =
            activation([rows as i64, k as i64], pseudo_random(rows * k, 1, 1.0), self.numerics)?;
        let w = round_bf16(&pseudo_random(n * k, 2, 0.05));
        let mut inputs = vec![x_array, HostArray::bf16([n as i64, k as i64], &w)?];
        let mut expected = matmul_t(&x, &w, rows, k, n);
        if self.residual {
            let (array, r) = activation(
                [rows as i64, n as i64],
                pseudo_random(rows * n, 3, 1.0),
                self.numerics,
            )?;
            for (e, r) in expected.iter_mut().zip(&r) {
                *e += f64::from(*r);
            }
            inputs.push(array);
        }
        Ok(Case {
            kernel: kernels::linear(rows as i64, k as i64, n as i64, self.residual, self.numerics)?,
            inputs,
            expected: vec![expected.iter().map(|&v| v as f32).collect()],
            tolerance: by_numerics(self.numerics, 2e-3, 2e-2),
        })
    }

    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        let mut faults = generic_faults(case);
        // The weights read as `[in, out]`, the same bytes in another layout.
        let (rows, k, n) = (self.rows, self.k, self.n);
        let (_, x) =
            activation([rows as i64, k as i64], pseudo_random(rows * k, 1, 1.0), self.numerics)?;
        let w = round_bf16(&pseudo_random(n * k, 2, 0.05));
        let x = round_bf16(&x);
        let mut wrong = vec![0.0f32; rows * n];
        for r in 0..rows {
            for c in 0..n {
                wrong[r * n + c] = (0..k)
                    .map(|i| f64::from(x[r * k + i]) * f64::from(w[i * n + c]))
                    .sum::<f64>() as f32;
            }
        }
        faults.push(Fault::new("weights read as [in, out]", vec![wrong]));
        Ok(faults)
    }
}

/// The kernel operands of [`SwiGlu`] and the two products the host computes.
struct Operands {
    x: HostArray,
    gate_product: Vec<f64>,
    up_product: Vec<f64>,
    gate: HostArray,
    up: HostArray,
}

/// The gated MLP of a layer, `rows` activations from 2048 to 6144 features.
pub struct SwiGlu {
    /// Rows of the activation.
    pub rows: usize,
    /// Activation format.
    pub numerics: Numerics,
}

impl SwiGlu {
    /// The input features and the intermediate size of Qwen3.5-2B.
    const K: usize = 2048;
    const N: usize = 6144;

    fn data(&self) -> Result<Operands> {
        let (rows, k, n) = (self.rows, Self::K, Self::N);
        let (x_array, x) =
            activation([rows as i64, k as i64], pseudo_random(rows * k, 4, 1.0), self.numerics)?;
        let gate = round_bf16(&pseudo_random(n * k, 5, 0.05));
        let up = round_bf16(&pseudo_random(n * k, 6, 0.05));
        Ok(Operands {
            x: x_array,
            gate_product: matmul_t(&x, &gate, rows, k, n),
            up_product: matmul_t(&x, &up, rows, k, n),
            gate: HostArray::bf16([n as i64, k as i64], &gate)?,
            up: HostArray::bf16([n as i64, k as i64], &up)?,
        })
    }
}

impl Op for SwiGlu {
    fn case(&self) -> Result<Case> {
        let Operands { x: x_array, gate_product: g, up_product: u, gate, up } = self.data()?;
        Ok(Case {
            kernel: kernels::swiglu(
                self.rows as i64,
                Self::K as i64,
                Self::N as i64,
                self.numerics,
            )?,
            inputs: vec![x_array, gate, up],
            expected: vec![g.iter().zip(&u).map(|(&g, &u)| (silu(g) * u) as f32).collect()],
            tolerance: by_numerics(self.numerics, 2e-3, 2e-2),
        })
    }

    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        let Operands { gate_product: g, up_product: u, .. } = self.data()?;
        let mut faults = generic_faults(case);
        let swap = g.iter().zip(&u).map(|(&g, &u)| (silu(u) * g) as f32).collect();
        faults.push(Fault::new("gate and up swapped", vec![swap]));
        let no_silu = g.iter().zip(&u).map(|(&g, &u)| (g * u) as f32).collect();
        faults.push(Fault::new("activation dropped", vec![no_silu]));
        Ok(faults)
    }
}

/// The projection and MLP specs of Qwen3.5-2B.
pub fn specs() -> Vec<Spec> {
    let mut specs = Vec::new();
    let rows = ROWS as usize;
    for numerics in [Numerics::F32, Numerics::Bf16] {
        let s = suffix(numerics);
        let bf16 = numerics == Numerics::Bf16;
        let mut linear = |name: &str, phase, rows, k, n, residual| {
            specs.push(Spec::new(
                format!("{name}/{s}"),
                phase,
                numerics,
                Linear { rows, k, n, residual, numerics },
            ));
        };
        linear("linear/decode", Phase::Decode, rows, 2048, 6144, false);
        linear("linear_residual/chunk", Phase::Chunk, 128, 6144, 2048, true);
        if !bf16 {
            linear("linear_residual/decode", Phase::Decode, rows, 6144, 2048, true);
            linear("linear_narrow/decode", Phase::Decode, rows, 2048, 128, false);
            linear("linear/chunk", Phase::Chunk, 128, 2048, 6144, false);
            specs.push(Spec::new(
                format!("swiglu/decode/{s}"),
                Phase::Decode,
                numerics,
                SwiGlu { rows, numerics },
            ));
        }
        specs.push(Spec::new(
            format!("swiglu/chunk/{s}"),
            Phase::Chunk,
            numerics,
            SwiGlu { rows: 128, numerics },
        ));
    }
    specs
}
