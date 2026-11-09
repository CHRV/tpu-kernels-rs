//! The Gated DeltaNet recurrence of a linear-attention layer, one token
//! (`delta_step`) or a chunk of 128 (`delta_chunk`), fused with its causal
//! convolution, gates and output norm.
//!
//! Per token: a depthwise causal convolution with 4 taps over the projected
//! `[q, k, v]` followed by SiLU; L2-normalised `q` and `k`; per value head a
//! decay `g = -exp(a_log) * softplus(a + dt_bias)` and a write strength
//! `beta = sigmoid(b)`; the memory `S` (`[128, 128]` per head, `f32`) decays by
//! `exp(g)`, recalls `k @ S`, is corrected by `beta * (v - recall)` and read
//! with `q`; the read is RMS-normalised, scaled and gated by `silu(z)`.
use tpu_transformer_kernels::{self as kernels, Heads, Numerics, ROWS};
use tpu_types::HostArray;

use crate::Result;
use crate::check::{Fault, generic_faults};
use crate::data::{act_array, as_read, by_numerics, pseudo_random, silu, softplus, suffix};
use crate::op::{Case, Op, Phase, Spec};

/// DeltaNet head size.
const HD: usize = 128;

/// A deliberately wrong reference, to show the check rejects it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wrong {
    /// The reference.
    Nothing,
    /// The memory does not decay.
    NoDecay,
    /// The write strength is 1.
    NoBeta,
    /// The convolution ignores the state of earlier tokens.
    NoConvState,
    /// The output is not gated by `silu(z)`.
    NoGate,
}

/// The inputs of one Gated DeltaNet token.
struct Token {
    x: Vec<f32>,
    z: Vec<f32>,
    b: Vec<f32>,
    a: Vec<f32>,
}

/// The parameters of a Gated DeltaNet layer.
struct Params {
    taps: Vec<Vec<f32>>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
}

impl Params {
    fn new(conv: usize) -> Self {
        Self {
            taps: (0..4).map(|j| pseudo_random(conv, 40 + j, 0.6)).collect(),
            a_log: pseudo_random(HD, 50, 1.5).iter().map(|v| v + 0.5).collect(),
            dt_bias: pseudo_random(HD, 51, 1.0),
            norm: pseudo_random(HD, 52, 0.5).iter().map(|v| 1.0 + v).collect(),
        }
    }
}

/// The recurrent delta rule, one token: updates the three last inputs of the
/// convolution and the memory, and returns the gated output.
fn token_step(
    token: &Token,
    params: &Params,
    conv_rows: &mut Vec<Vec<f32>>,
    state: &mut [f32],
    heads: Heads,
    wrong: Wrong,
) -> Vec<f32> {
    let (keys, values) = (heads.delta_keys as usize, heads.delta_values as usize);
    let (key_width, section) = (keys * HD, values * HD);
    let conv = 2 * key_width + section;
    let mut y = vec![0.0f64; conv];
    for c in 0..conv {
        let history = if wrong == Wrong::NoConvState {
            0.0
        } else {
            (0..3).map(|j| f64::from(params.taps[j][c]) * f64::from(conv_rows[j][c])).sum::<f64>()
        };
        y[c] = silu(history + f64::from(params.taps[3][c]) * f64::from(token.x[c]));
    }
    conv_rows.remove(0);
    conv_rows.push(token.x.clone());
    let l2 = |v: &[f64]| {
        let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
        v.iter().map(|x| x * inv).collect::<Vec<_>>()
    };
    let mut out = vec![0.0f32; section];
    for h in 0..values {
        // Value head `h` reads key head `h / ratio` (`repeat_interleave`).
        let kh = h / (values / keys);
        let q: Vec<f64> =
            l2(&y[kh * HD..(kh + 1) * HD]).iter().map(|v| v / (HD as f64).sqrt()).collect();
        let k = l2(&y[key_width + kh * HD..key_width + (kh + 1) * HD]);
        let v = &y[2 * key_width + h * HD..2 * key_width + (h + 1) * HD];
        let g = if wrong == Wrong::NoDecay {
            0.0
        } else {
            -f64::from(params.a_log[h]).exp()
                * softplus(f64::from(token.a[h]) + f64::from(params.dt_bias[h]))
        };
        let beta =
            if wrong == Wrong::NoBeta { 1.0 } else { 1.0 / (1.0 + (-f64::from(token.b[h])).exp()) };
        let s = &mut state[h * HD * HD..(h + 1) * HD * HD];
        for e in s.iter_mut() {
            *e = (f64::from(*e) * g.exp()) as f32;
        }
        let recalled: Vec<f64> =
            (0..HD).map(|j| (0..HD).map(|i| k[i] * f64::from(s[i * HD + j])).sum()).collect();
        let delta: Vec<f64> = (0..HD).map(|j| (v[j] - recalled[j]) * beta).collect();
        for i in 0..HD {
            for j in 0..HD {
                s[i * HD + j] = (f64::from(s[i * HD + j]) + k[i] * delta[j]) as f32;
            }
        }
        let attended: Vec<f64> =
            (0..HD).map(|j| (0..HD).map(|i| q[i] * f64::from(s[i * HD + j])).sum()).collect();
        let inv = 1.0 / (attended.iter().map(|x| x * x).sum::<f64>() / HD as f64 + 1e-6).sqrt();
        for j in 0..HD {
            let gate =
                if wrong == Wrong::NoGate { 1.0 } else { silu(f64::from(token.z[h * HD + j])) };
            out[h * HD + j] = (attended[j] * inv * f64::from(params.norm[j]) * gate) as f32;
        }
    }
    out
}

/// `delta_step`: one token, repeated on the [`ROWS`] rows.
pub struct DeltaStep {
    /// Head counts of the model.
    pub heads: Heads,
    /// Activation format.
    pub numerics: Numerics,
}

impl DeltaStep {
    fn build(&self, wrong: Wrong) -> Result<(Vec<HostArray>, Vec<Vec<f32>>)> {
        let heads = self.heads;
        let rows = ROWS as usize;
        let conv = heads.conv_width() as usize;
        let section = heads.delta_value_width() as usize;
        let read = |values| as_read(values, self.numerics);
        let repeat = |row: &[f32]| (0..rows).flat_map(|_| row.iter().copied()).collect::<Vec<_>>();
        let token = Token {
            x: read(pseudo_random(conv, 20, 2.0)),
            z: read(pseudo_random(section, 21, 2.0)),
            b: read(pseudo_random(HD, 22, 3.0)),
            a: read(pseudo_random(HD, 23, 3.0)),
        };
        let state_rows: Vec<Vec<f32>> =
            (0..3).map(|j| read(pseudo_random(conv, 30 + j, 2.0))).collect();
        let params = Params::new(conv);
        let memory_rows = heads.memory_rows() as usize;
        let state = pseudo_random(memory_rows * HD, 53, 0.3);
        let mut conv_rows = state_rows.clone();
        let mut new_state = state.clone();
        let out_row = token_step(&token, &params, &mut conv_rows, &mut new_state, heads, wrong);
        // The state keeps the two older inputs, then the current one below.
        let conv_state: Vec<f32> = (0..rows).flat_map(|r| conv_rows[r.min(2)].clone()).collect();
        let mut conv_weight = vec![0.0f32; rows * conv];
        for (j, tap) in params.taps.iter().enumerate() {
            conv_weight[j * conv..(j + 1) * conv].copy_from_slice(tap);
        }
        let mut old_state = vec![0.0f32; rows * conv];
        for (j, row) in state_rows.iter().enumerate() {
            old_state[j * conv..(j + 1) * conv].copy_from_slice(row);
        }
        let act = |dims: [i64; 2], values: &[f32]| act_array(dims, values, self.numerics);
        let r = ROWS;
        let inputs = vec![
            act([r, conv as i64], &repeat(&token.x))?,
            act([r, section as i64], &repeat(&token.z))?,
            act([r, 128], &repeat(&token.b))?,
            act([r, 128], &repeat(&token.a))?,
            act([r, conv as i64], &old_state)?,
            HostArray::f32([r, conv as i64], &conv_weight)?,
            HostArray::f32([1, 128], &params.a_log)?,
            HostArray::f32([1, 128], &params.dt_bias)?,
            HostArray::f32([1, 128], &params.norm)?,
            HostArray::f32([memory_rows as i64, HD as i64], &state)?,
        ];
        Ok((inputs, vec![repeat(&out_row), conv_state, new_state]))
    }
}

impl Op for DeltaStep {
    fn case(&self) -> Result<Case> {
        let (inputs, expected) = self.build(Wrong::Nothing)?;
        Ok(Case {
            kernel: kernels::delta_step(self.heads, 1e-6, self.numerics)?,
            inputs,
            expected,
            tolerance: by_numerics(self.numerics, 1e-3, 5e-2),
        })
    }

    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        let mut faults = generic_faults(case);
        for (name, wrong) in [
            ("memory does not decay", Wrong::NoDecay),
            ("write strength 1", Wrong::NoBeta),
            ("convolution without state", Wrong::NoConvState),
            ("output not gated", Wrong::NoGate),
        ] {
            faults.push(Fault::new(name, self.build(wrong)?.1));
        }
        Ok(faults)
    }
}

/// `delta_chunk`: `count` real tokens in a chunk of
/// [`DELTA_CHUNK`](kernels::DELTA_CHUNK), the rest padding.
pub struct DeltaChunk {
    /// Real tokens in the chunk.
    pub count: usize,
    /// Every token the same, with `beta` near 1: keys that repeat are where an
    /// unstable in-chunk inverse breaks down.
    pub repeated: bool,
    /// Head counts of the model.
    pub heads: Heads,
    /// Activation format.
    pub numerics: Numerics,
}

impl DeltaChunk {
    fn build(&self, wrong: Wrong) -> Result<(Vec<HostArray>, Vec<Vec<f32>>)> {
        let heads = self.heads;
        let chunk = kernels::DELTA_CHUNK as usize;
        let conv = heads.conv_width() as usize;
        let section = heads.delta_value_width() as usize;
        let read = |values| as_read(values, self.numerics);
        let tokens: Vec<Token> = (0..chunk as u64)
            .map(|t| {
                let seed = if self.repeated { 0 } else { t };
                Token {
                    x: read(pseudo_random(conv, 100 + seed, 2.0)),
                    z: read(pseudo_random(section, 300 + seed, 2.0)),
                    b: if self.repeated {
                        vec![4.0; HD]
                    } else {
                        read(pseudo_random(HD, 500 + t, 3.0))
                    },
                    a: if self.repeated {
                        vec![-6.0; HD]
                    } else {
                        read(pseudo_random(HD, 700 + t, 3.0))
                    },
                }
            })
            .collect();
        let params = Params::new(conv);
        let previous: Vec<Vec<f32>> =
            (0..3).map(|j| read(pseudo_random(conv, 30 + j, 2.0))).collect();
        let state = pseudo_random(heads.memory_rows() as usize * HD, 53, 0.3);

        let mut conv_rows = previous.clone();
        let mut new_state = state.clone();
        let mut out = Vec::new();
        for token in &tokens[..self.count] {
            out.extend(token_step(token, &params, &mut conv_rows, &mut new_state, heads, wrong));
        }
        let rows = ROWS as usize;
        let stack = |rows_of: &dyn Fn(usize) -> Vec<f32>, n: usize| -> Vec<f32> {
            (0..n).flat_map(rows_of).collect()
        };
        let conv_state = stack(&|r| conv_rows[r.min(2)].clone(), rows);
        let old_state = stack(&|r| if r < 3 { previous[r].clone() } else { vec![0.0; conv] }, rows);
        let conv_weight =
            stack(&|r| if r < 4 { params.taps[r].clone() } else { vec![0.0; conv] }, rows);
        let c = chunk as i64;
        let chunk_of = |f: &dyn Fn(&Token) -> &Vec<f32>| -> Vec<f32> {
            tokens.iter().flat_map(|t| f(t).iter().copied()).collect()
        };
        let act = |dims: [i64; 2], values: &[f32]| act_array(dims, values, self.numerics);
        let inputs = vec![
            HostArray::s32([1], &[self.count as i32])?,
            act([c, conv as i64], &chunk_of(&|t| &t.x))?,
            act([c, section as i64], &chunk_of(&|t| &t.z))?,
            act([c, 128], &chunk_of(&|t| &t.b))?,
            act([c, 128], &chunk_of(&|t| &t.a))?,
            act([ROWS, conv as i64], &old_state)?,
            HostArray::f32([ROWS, conv as i64], &conv_weight)?,
            HostArray::f32([1, 128], &params.a_log)?,
            HostArray::f32([1, 128], &params.dt_bias)?,
            HostArray::f32([1, 128], &params.norm)?,
            HostArray::f32([heads.memory_rows(), HD as i64], &state)?,
        ];
        Ok((inputs, vec![out, conv_state, new_state]))
    }
}

impl Op for DeltaChunk {
    fn case(&self) -> Result<Case> {
        let (inputs, expected) = self.build(Wrong::Nothing)?;
        Ok(Case {
            kernel: kernels::delta_chunk(self.heads, 1e-6, self.numerics)?,
            inputs,
            expected,
            tolerance: by_numerics(self.numerics, 2e-3, 5e-2),
        })
    }

    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        let mut faults = generic_faults(case);
        for (name, wrong) in [
            ("memory does not decay", Wrong::NoDecay),
            ("write strength 1", Wrong::NoBeta),
            ("convolution without state", Wrong::NoConvState),
            ("output not gated", Wrong::NoGate),
        ] {
            // The repeated chunk has `beta` near 1 and almost no decay, on
            // purpose: those two mistakes change it by less than the `bf16`
            // tolerance, so only the other cases can tell them.
            if self.repeated && matches!(wrong, Wrong::NoDecay | Wrong::NoBeta) {
                continue;
            }
            faults.push(Fault::new(name, self.build(wrong)?.1));
        }
        Ok(faults)
    }
}

/// The DeltaNet specs of Qwen3.5-2B.
pub fn specs() -> Vec<Spec> {
    let heads = Heads::QWEN35_2B;
    let mut specs = Vec::new();
    for numerics in [Numerics::F32, Numerics::Bf16] {
        let s = suffix(numerics);
        specs.push(Spec::new(
            format!("delta_step/decode/{s}"),
            Phase::Decode,
            numerics,
            DeltaStep { heads, numerics },
        ));
        let mut chunk = |name: &str, count, repeated| {
            specs.push(Spec::new(
                format!("delta_chunk/{name}/{s}"),
                Phase::Chunk,
                numerics,
                DeltaChunk { count, repeated, heads, numerics },
            ));
        };
        chunk("full", 128, false);
        chunk("partial", 37, false);
        chunk("repeated", 128, true);
        if numerics == Numerics::F32 {
            chunk("two", 2, false);
        }
    }
    specs
}
