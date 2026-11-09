//! Gated full attention over a key-value cache, as `attention_chunk` runs it:
//! per head a query norm and RoPE, keys normalized and rotated before they
//! enter the cache, softmax over the cache up to the token, and an output gate.
//!
//! `qg` holds, per query head, the query and its gate side by side
//! (`[chunk, heads * 2 * 256]`). A chunk has `count` real tokens at positions
//! `start..start + count`; the other rows are padding and attend as if they
//! were at their position, but never past the last real key.
use tpu_transformer_kernels::{self as kernels, Heads, Numerics, ROWS};
use tpu_types::HostArray;

use crate::Result;
use crate::check::{Fault, generic_faults};
use crate::data::{activation, by_numerics, pseudo_random, round_bf16, suffix};
use crate::op::{Case, Op, Phase, Spec};

/// Head size of the attention layers.
const HD: usize = 256;
/// RoPE base of Qwen3.5.
const THETA: f64 = 1e7;
/// `rms_norm_eps`.
const EPS: f32 = 1e-6;

/// A deliberately wrong reference, to show the check rejects it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Wrong {
    /// The reference.
    Nothing,
    /// Padding rows attend to keys past the last real token.
    PaddingSeesFuture,
    /// The output gate is dropped.
    NoGate,
    /// Scores are not divided by `sqrt(head_dim)`.
    NoScale,
}

/// `attention_chunk` of `count` tokens at `start`, in a chunk of `chunk` rows,
/// over caches of `cache_len` rows.
pub struct AttentionChunk {
    /// Rows of the chunk (16 for a decoding step, 128 for prefill).
    pub chunk: usize,
    /// Rows of each cache.
    pub cache_len: usize,
    /// Position of the first token.
    pub start: usize,
    /// Real tokens in the chunk.
    pub count: usize,
    /// Head counts of the model.
    pub heads: Heads,
    /// Activation and cache format.
    pub numerics: Numerics,
}

/// The cos / -sin / sin tables of `position` on the first 128 lanes of a
/// head, in the layout `attention_chunk` takes, one row of [`ROWS`] repeated.
fn rotation(position: usize) -> [Vec<f32>; 3] {
    let angle = |lane: usize| position as f64 * THETA.powf(-2.0 * (lane % 32) as f64 / 64.0);
    let mut cos = vec![1.0f32; 128];
    let mut sin_lo = vec![0.0f32; 128];
    let mut sin_hi = vec![0.0f32; 128];
    for lane in 0..64 {
        cos[lane] = angle(lane).cos() as f32;
        if lane < 32 {
            sin_lo[lane] = -angle(lane).sin() as f32;
        } else {
            sin_hi[lane] = angle(lane).sin() as f32;
        }
    }
    let rows = |v: &Vec<f32>| (0..ROWS).flat_map(|_| v.clone()).collect::<Vec<_>>();
    [rows(&cos), rows(&sin_lo), rows(&sin_hi)]
}

/// `x / rms(x) * scale` on a head.
fn head_norm(x: &[f32], scale: &[f32]) -> Vec<f64> {
    let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean + f64::from(EPS)).sqrt();
    x.iter().zip(scale).map(|(&v, &s)| f64::from(v) * inv * f64::from(s)).collect()
}

/// Rotates the first 64 values of a head: `rotate_half` RoPE.
fn rope(x: &mut [f64], position: usize) {
    let original = x[..64].to_vec();
    for i in 0..32 {
        let angle = position as f64 * THETA.powf(-2.0 * i as f64 / 64.0);
        let (sin, cos) = angle.sin_cos();
        x[i] = original[i] * cos - original[i + 32] * sin;
        x[i + 32] = original[i + 32] * cos + original[i] * sin;
    }
}

/// The random operands, and the values the kernel reads from them.
struct Data {
    qg: (HostArray, Vec<f32>),
    k: (HostArray, Vec<f32>),
    v: (HostArray, Vec<f32>),
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    k_cache: (HostArray, Vec<f32>),
    v_cache: (HostArray, Vec<f32>),
}

impl AttentionChunk {
    fn data(&self) -> Result<Data> {
        let (heads, kv_heads) = (self.heads.attention as usize, self.heads.attention_kv as usize);
        let width = kv_heads * HD;
        let seed = (self.start * 7 + self.count) as u64;
        let c = self.chunk as i64;
        let cache = [self.cache_len as i64, width as i64];
        let n = self.numerics;
        Ok(Data {
            qg: activation(
                [c, (heads * 2 * HD) as i64],
                pseudo_random(self.chunk * heads * 2 * HD, 60 + seed, 2.0),
                n,
            )?,
            k: activation([c, width as i64], pseudo_random(self.chunk * width, 61 + seed, 2.0), n)?,
            v: activation([c, width as i64], pseudo_random(self.chunk * width, 62 + seed, 1.0), n)?,
            q_norm: pseudo_random(HD, 63, 0.5).iter().map(|x| 1.0 + x).collect(),
            k_norm: pseudo_random(HD, 64, 0.5).iter().map(|x| 1.0 + x).collect(),
            k_cache: activation(cache, pseudo_random(self.cache_len * width, 65, 1.0), n)?,
            v_cache: activation(cache, pseudo_random(self.cache_len * width, 66, 1.0), n)?,
        })
    }

    /// The outputs: attention, the new key cache and the new value cache.
    fn reference(&self, data: &Data, wrong: Wrong) -> Vec<Vec<f32>> {
        let (heads, kv_heads) = (self.heads.attention as usize, self.heads.attention_kv as usize);
        let width = kv_heads * HD;
        let (qg, k, v) = (&data.qg.1, &data.k.1, &data.v.1);
        let mut new_k_cache = data.k_cache.1.clone();
        let mut new_v_cache = data.v_cache.1.clone();
        for r in 0..self.count {
            let position = self.start + r;
            for g in 0..kv_heads {
                let at = r * width + g * HD;
                let mut key = head_norm(&k[at..at + HD], &data.k_norm);
                rope(&mut key, position);
                for i in 0..HD {
                    new_k_cache[position * width + g * HD + i] = key[i] as f32;
                    new_v_cache[position * width + g * HD + i] = v[at + i];
                }
            }
        }
        if self.numerics == Numerics::Bf16 {
            // The kernel stores the keys rounded, and reads them back so.
            new_k_cache = round_bf16(&new_k_cache);
        }
        let last_key = self.start + self.count - 1;
        let mut out = vec![0.0f32; self.chunk * heads * HD];
        for r in 0..self.chunk {
            let position = self.start + r;
            let keys =
                if wrong == Wrong::PaddingSeesFuture { position } else { position.min(last_key) };
            for h in 0..heads {
                let g = h / (heads / kv_heads);
                let base = r * heads * 2 * HD + h * 2 * HD;
                let mut q = head_norm(&qg[base..base + HD], &data.q_norm);
                rope(&mut q, position);
                let gate = &qg[base + HD..base + 2 * HD];
                let scale = if wrong == Wrong::NoScale { 1.0 } else { (HD as f64).sqrt() };
                let scores: Vec<f64> = (0..=keys)
                    .map(|j| {
                        let key = &new_k_cache[j * width + g * HD..j * width + (g + 1) * HD];
                        q.iter().zip(key).map(|(a, &b)| a * f64::from(b)).sum::<f64>() / scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = weights.iter().sum();
                for i in 0..HD {
                    let value: f64 = (0..=keys)
                        .map(|j| {
                            weights[j] / total * f64::from(new_v_cache[j * width + g * HD + i])
                        })
                        .sum();
                    let sigmoid = if wrong == Wrong::NoGate {
                        1.0
                    } else {
                        1.0 / (1.0 + (-f64::from(gate[i])).exp())
                    };
                    out[r * heads * HD + h * HD + i] = (value * sigmoid) as f32;
                }
            }
        }
        vec![out, new_k_cache, new_v_cache]
    }
}

impl Op for AttentionChunk {
    fn case(&self) -> Result<Case> {
        let data = self.data()?;
        let c = self.chunk as i64;
        let positions: Vec<usize> = (self.start..self.start + self.chunk).collect();
        let mut tables = [Vec::new(), Vec::new(), Vec::new()];
        for &position in &positions {
            for (table, rows) in tables.iter_mut().zip(rotation(position)) {
                table.extend_from_slice(&rows[..128]);
            }
        }
        let [cos, sin_lo, sin_hi] = tables;
        let expected = self.reference(&data, Wrong::Nothing);
        Ok(Case {
            kernel: kernels::attention_chunk(
                self.heads,
                c,
                self.cache_len as i64,
                EPS,
                self.numerics,
            )?,
            inputs: vec![
                HostArray::s32([2], &[self.start as i32, self.count as i32])?,
                data.qg.0,
                data.k.0,
                data.v.0,
                HostArray::f32([1, HD as i64], &data.q_norm)?,
                HostArray::f32([1, HD as i64], &data.k_norm)?,
                HostArray::f32([c, 128], &cos)?,
                HostArray::f32([c, 128], &sin_lo)?,
                HostArray::f32([c, 128], &sin_hi)?,
                data.k_cache.0,
                data.v_cache.0,
            ],
            expected,
            tolerance: by_numerics(self.numerics, 1e-4, 5e-2),
        })
    }

    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        let data = self.data()?;
        let mut faults = generic_faults(case);
        for (name, wrong) in [
            ("padding rows see past the last token", Wrong::PaddingSeesFuture),
            ("output gate dropped", Wrong::NoGate),
            ("scores not scaled", Wrong::NoScale),
        ] {
            // A full chunk has no padding rows to leak into; and 15 extra
            // random keys among 300 move a `bf16` output by less than its
            // tolerance (5e-2), so only the `f32` specs can tell the leak.
            if wrong == Wrong::PaddingSeesFuture
                && (self.count == self.chunk || self.numerics == Numerics::Bf16)
            {
                continue;
            }
            faults.push(Fault::new(name, self.reference(&data, wrong)));
        }
        Ok(faults)
    }
}

/// The attention specs of Qwen3.5-2B: a decoding step, a prompt chunk and
/// chunks that end inside the chunk.
pub fn specs() -> Vec<Spec> {
    let heads = Heads::QWEN35_2B;
    let mut specs = Vec::new();
    for numerics in [Numerics::F32, Numerics::Bf16] {
        let s = suffix(numerics);
        let mut add = |name: &str, phase, chunk, start, count| {
            specs.push(Spec::new(
                format!("attention_chunk/{name}/{s}"),
                phase,
                numerics,
                AttentionChunk { chunk, cache_len: 512, start, count, heads, numerics },
            ));
        };
        add("decode", Phase::Decode, 16, 300, 1);
        add("prefill", Phase::Chunk, 128, 0, 128);
        add("partial", Phase::Chunk, 128, if numerics == Numerics::F32 { 128 } else { 133 }, 37);
        add("two", Phase::Decode, 16, 141, 2);
    }
    specs
}
