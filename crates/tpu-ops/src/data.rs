//! Deterministic inputs and the numerics shared by the references.
use tpu_transformer_kernels::Numerics;
use tpu_types::{Bf16, HostArray};

use crate::Result;

/// Deterministic values in `[-scale, scale)` from a linear congruential
/// generator, so every run (and the host reference) sees the same data.
pub fn pseudo_random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

/// `values` rounded to the nearest `bf16`, as a TPU reads a `bf16` array.
pub fn round_bf16(values: &[f32]) -> Vec<f32> {
    values.iter().map(|&v| Bf16::from_f32(v).to_f32()).collect()
}

/// `x[rows, k] @ w[n, k].T` in `f64`, with `x` rounded to `bf16`, the one
/// pass of the MXU the kernels do on activations.
pub fn matmul_t(x: &[f32], w: &[f32], rows: usize, k: usize, n: usize) -> Vec<f64> {
    let x = round_bf16(x);
    let mut out = vec![0.0; rows * n];
    for r in 0..rows {
        for c in 0..n {
            out[r * n + c] =
                (0..k).map(|i| f64::from(x[r * k + i]) * f64::from(w[c * k + i])).sum::<f64>();
        }
    }
    out
}

/// `values` as an activation of the `numerics` type, and the values the
/// kernel reads: rounded to `bf16` for [`Numerics::Bf16`].
pub fn activation(
    dims: impl Into<Vec<i64>>,
    values: Vec<f32>,
    numerics: Numerics,
) -> Result<(HostArray, Vec<f32>)> {
    let dims = dims.into();
    Ok(match numerics {
        Numerics::F32 => (HostArray::f32(dims, &values)?, values),
        Numerics::Bf16 => {
            let rounded = round_bf16(&values);
            (HostArray::bf16(dims, &rounded)?, rounded)
        }
    })
}

/// `values` as the kernel reads them: rounded to `bf16` for [`Numerics::Bf16`].
pub fn as_read(values: Vec<f32>, numerics: Numerics) -> Vec<f32> {
    if numerics == Numerics::Bf16 { round_bf16(&values) } else { values }
}

/// An activation input of values already rounded with [`as_read`].
pub fn act_array(
    dims: impl Into<Vec<i64>>,
    values: &[f32],
    numerics: Numerics,
) -> Result<HostArray> {
    Ok(match numerics {
        Numerics::F32 => HostArray::f32(dims.into(), values)?,
        Numerics::Bf16 => HostArray::bf16(dims.into(), values)?,
    })
}

/// `f32` or `bf16`, whichever `numerics` asks.
pub fn by_numerics(numerics: Numerics, f32: f32, bf16: f32) -> f32 {
    if numerics == Numerics::F32 { f32 } else { bf16 }
}

/// The logistic-weighted linear unit, `x * sigmoid(x)`.
pub fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, linear above 20 like `torch.nn.functional.softplus`.
pub fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// The suffix of a spec name for a numerics type.
pub fn suffix(numerics: Numerics) -> &'static str {
    match numerics {
        Numerics::F32 => "f32",
        Numerics::Bf16 => "bf16",
    }
}
