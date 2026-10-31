//! Runs each Qwen3.5 kernel on random data and compares it with a host
//! computation.
//!
//! ```text
//! kernel_check emit DIR          write DIR/NAME.mlir for every kernel (no TPU)
//! kernel_check run [NAME...]     run on the TPU named by TPU_LIBRARY_PATH
//! ```

use std::path::Path;
use std::process::ExitCode;

use mosaic_export::ExportOptions;
use qwen35::kernels::{self, ROWS};
use tpu_kernel::Kernel;
use tpu_runtime::{Runtime, lower};
use tpu_types::{Bf16, HostArray};

/// A kernel, its inputs, and the output it must produce.
struct Case {
    name: &'static str,
    kernel: Kernel,
    inputs: Vec<HostArray>,
    /// The leading values of each output; an output may be longer (padding
    /// rows whose values do not matter).
    expected: Vec<Vec<f32>>,
    tolerance: f32,
}

type Failure = Box<dyn std::error::Error>;

/// Deterministic values in `[-scale, scale)`.
fn pseudo_random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

fn round_bf16(values: &[f32]) -> Vec<f32> {
    values.iter().map(|&v| Bf16::from_f32(v).to_f32()).collect()
}

/// `x[rows, k] @ w[n, k].T` in `f64`, with `x` rounded to `bf16`.
fn matmul_t(x: &[f32], w: &[f32], rows: usize, k: usize, n: usize) -> Vec<f64> {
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

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn linear_case(
    name: &'static str,
    rows: usize,
    k: usize,
    n: usize,
    residual: bool,
) -> Result<Case, Failure> {
    let r = rows as i64;
    let x = pseudo_random(rows * k, 1, 1.0);
    let w = round_bf16(&pseudo_random(n * k, 2, 0.05));
    let mut inputs =
        vec![HostArray::f32([r, k as i64], &x)?, HostArray::bf16([n as i64, k as i64], &w)?];
    let mut expected = matmul_t(&x, &w, rows, k, n);
    if residual {
        let r = pseudo_random(rows * n, 3, 1.0);
        for (e, r) in expected.iter_mut().zip(&r) {
            *e += f64::from(*r);
        }
        inputs.push(HostArray::f32([rows as i64, n as i64], &r)?);
    }
    Ok(Case {
        name,
        kernel: kernels::linear(rows as i64, k as i64, n as i64, residual)?,
        inputs,
        expected: vec![expected.iter().map(|&v| v as f32).collect()],
        tolerance: 2e-3,
    })
}

fn swiglu_case(name: &'static str, rows: usize) -> Result<Case, Failure> {
    let (k, n) = (2048usize, 6144usize);
    let x = pseudo_random(rows * k, 4, 1.0);
    let gate = round_bf16(&pseudo_random(n * k, 5, 0.05));
    let up = round_bf16(&pseudo_random(n * k, 6, 0.05));
    let g = matmul_t(&x, &gate, rows, k, n);
    let u = matmul_t(&x, &up, rows, k, n);
    Ok(Case {
        name,
        kernel: kernels::swiglu(rows as i64, k as i64, n as i64)?,
        inputs: vec![
            HostArray::f32([rows as i64, k as i64], &x)?,
            HostArray::bf16([n as i64, k as i64], &gate)?,
            HostArray::bf16([n as i64, k as i64], &up)?,
        ],
        expected: vec![g.iter().zip(&u).map(|(&g, &u)| (silu(g) * u) as f32).collect()],
        tolerance: 2e-3,
    })
}

fn rmsnorm_case(name: &'static str, rows: usize) -> Result<Case, Failure> {
    let (width, eps) = (2048usize, 1e-6f32);
    let x = pseudo_random(rows * width, 7, 3.0);
    let scale = pseudo_random(width, 8, 1.0).iter().map(|v| 1.0 + v).collect::<Vec<_>>();
    let mut expected = Vec::with_capacity(x.len());
    for row in x.chunks(width) {
        let mean = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / width as f64;
        let inv = 1.0 / (mean + f64::from(eps)).sqrt();
        expected.extend(
            row.iter().zip(&scale).map(|(&v, &s)| (f64::from(v) * inv * f64::from(s)) as f32),
        );
    }
    Ok(Case {
        name,
        kernel: kernels::rmsnorm(rows as i64, width as i64, eps)?,
        inputs: vec![
            HostArray::f32([rows as i64, width as i64], &x)?,
            HostArray::f32([1, width as i64], &scale)?,
        ],
        expected: vec![expected],
        tolerance: 1e-5,
    })
}

fn embed_case() -> Result<Case, Failure> {
    let (vocab, width, token) = (4096usize, 2048usize, 1234usize);
    let table = round_bf16(&pseudo_random(vocab * width, 9, 1.0));
    let row = &table[token * width..(token + 1) * width];
    let expected: Vec<f32> = (0..ROWS as usize).flat_map(|_| row.iter().copied()).collect();
    Ok(Case {
        name: "embed",
        kernel: kernels::embed(vocab as i64, width as i64)?,
        inputs: vec![
            HostArray::s32([2], &[(token / 16) as i32, (token % 16) as i32])?,
            HostArray::bf16([vocab as i64, width as i64], &table)?,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

fn embed_chunk_case() -> Result<Case, Failure> {
    let (vocab, width, chunk) = (4096usize, 2048usize, 128usize);
    let table = round_bf16(&pseudo_random(vocab * width, 9, 1.0));
    let tokens: Vec<usize> = (0..chunk).map(|i| (i * 977 + 13) % vocab).collect();
    let expected: Vec<f32> =
        tokens.iter().flat_map(|&t| table[t * width..(t + 1) * width].iter().copied()).collect();
    let prefetch: Vec<i32> =
        tokens.iter().flat_map(|&t| [(t / 16) as i32, (t % 16) as i32]).collect();
    Ok(Case {
        name: "embed_chunk",
        kernel: kernels::embed_chunk(chunk as i64, vocab as i64, width as i64)?,
        inputs: vec![
            HostArray::s32([2 * chunk as i64], &prefetch)?,
            HostArray::bf16([vocab as i64, width as i64], &table)?,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

/// The rotation of `position` on the first 128 lanes of a head, in the
/// layout `attention_decode` takes: `cos`, `-sin` (lanes below 32), `sin`
/// (lanes 32 to 63).
fn rotation(position: usize, theta: f64) -> [Vec<f32>; 3] {
    let angle = |lane: usize| position as f64 * theta.powf(-2.0 * (lane % 32) as f64 / 64.0);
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

/// `x / rms(x) * scale` on a head of `scale.len()` values.
fn head_norm(x: &[f32], scale: &[f32], eps: f64) -> Vec<f64> {
    let mean = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (mean + eps).sqrt();
    x.iter().zip(scale).map(|(&v, &s)| f64::from(v) * inv * f64::from(s)).collect()
}

/// Rotates the first 64 values of a head: `rotate_half` RoPE.
fn rope(x: &mut [f64], position: usize, theta: f64) {
    let original = x[..64].to_vec();
    for i in 0..32 {
        let angle = position as f64 * theta.powf(-2.0 * i as f64 / 64.0);
        let (sin, cos) = angle.sin_cos();
        x[i] = original[i] * cos - original[i + 32] * sin;
        x[i + 32] = original[i + 32] * cos + original[i] * sin;
    }
}

fn attention_case() -> Result<Case, Failure> {
    let (cache_len, position, eps, theta) = (256usize, 37usize, 1e-6f32, 1e7f64);
    let (rows, heads, kv_heads, hd) = (ROWS as usize, 8usize, 2usize, 256usize);
    let qg = pseudo_random(rows * heads * 2 * hd, 10, 2.0);
    let k = pseudo_random(rows * kv_heads * hd, 11, 2.0);
    let v = pseudo_random(rows * kv_heads * hd, 12, 1.0);
    let q_norm: Vec<f32> = pseudo_random(hd, 13, 0.5).iter().map(|x| 1.0 + x).collect();
    let k_norm: Vec<f32> = pseudo_random(hd, 14, 0.5).iter().map(|x| 1.0 + x).collect();
    let k_cache = pseudo_random(cache_len * kv_heads * hd, 15, 1.0);
    let v_cache = pseudo_random(cache_len * kv_heads * hd, 16, 1.0);
    let width = kv_heads * hd;

    // The caches after the step: the current token (row 0 of `k`, `v`) at
    // `position`.
    let mut new_k_cache = k_cache.clone();
    let mut new_v_cache = v_cache.clone();
    for g in 0..kv_heads {
        let mut key = head_norm(&k[g * hd..(g + 1) * hd], &k_norm, f64::from(eps));
        rope(&mut key, position, theta);
        for i in 0..hd {
            new_k_cache[position * width + g * hd + i] = key[i] as f32;
            new_v_cache[position * width + g * hd + i] = v[g * hd + i];
        }
    }
    let mut out = vec![0.0f32; rows * heads * hd];
    for r in 0..rows {
        for h in 0..heads {
            let g = h / (heads / kv_heads);
            let base = r * heads * 2 * hd + h * 2 * hd;
            let mut q = head_norm(&qg[base..base + hd], &q_norm, f64::from(eps));
            rope(&mut q, position, theta);
            let gate = &qg[base + hd..base + 2 * hd];
            let scores: Vec<f64> = (0..=position)
                .map(|j| {
                    let key = &new_k_cache[j * width + g * hd..j * width + (g + 1) * hd];
                    q.iter().zip(key).map(|(a, &b)| a * f64::from(b)).sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for i in 0..hd {
                let value: f64 = (0..=position)
                    .map(|j| weights[j] / total * f64::from(new_v_cache[j * width + g * hd + i]))
                    .sum();
                let sigmoid = 1.0 / (1.0 + (-f64::from(gate[i])).exp());
                out[r * heads * hd + h * hd + i] = (value * sigmoid) as f32;
            }
        }
    }
    let [cos, sin_lo, sin_hi] = rotation(position, theta);
    let rotation = |values: &[f32]| HostArray::f32([ROWS, 128], values);
    Ok(Case {
        name: "attention_decode",
        kernel: kernels::attention_decode(cache_len as i64, eps)?,
        inputs: vec![
            HostArray::s32([1], &[position as i32])?,
            HostArray::f32([ROWS, (heads * 2 * hd) as i64], &qg)?,
            HostArray::f32([ROWS, width as i64], &k)?,
            HostArray::f32([ROWS, width as i64], &v)?,
            HostArray::f32([1, hd as i64], &q_norm)?,
            HostArray::f32([1, hd as i64], &k_norm)?,
            rotation(&cos)?,
            rotation(&sin_lo)?,
            rotation(&sin_hi)?,
            HostArray::f32([cache_len as i64, width as i64], &k_cache)?,
            HostArray::f32([cache_len as i64, width as i64], &v_cache)?,
        ],
        expected: vec![out, new_k_cache, new_v_cache],
        tolerance: 1e-4,
    })
}

/// [`rotation`] for each of `positions`, one row each.
fn rotation_rows(positions: &[usize], theta: f64) -> [Vec<f32>; 3] {
    let mut tables = [Vec::new(), Vec::new(), Vec::new()];
    for &position in positions {
        let rows = rotation(position, theta);
        for (table, rows) in tables.iter_mut().zip(rows) {
            table.extend_from_slice(&rows[..128]);
        }
    }
    tables
}

/// `attention_chunk` of `count` tokens at `start` (a chunk of `chunk` rows)
/// over caches of `cache_len` rows, against a host computation. Padding rows
/// are checked too: row `r` attends to the cache rows `0..=start + r` among
/// the blocks the kernel reads.
fn attention_chunk_case(
    name: &'static str,
    chunk: usize,
    cache_len: usize,
    start: usize,
    count: usize,
) -> Result<Case, Failure> {
    let (eps, theta) = (1e-6f32, 1e7f64);
    let (heads, kv_heads, hd) = (8usize, 2usize, 256usize);
    let block = kernels::CACHE_BLOCK as usize;
    let seed = (start * 7 + count) as u64;
    let qg = pseudo_random(chunk * heads * 2 * hd, 60 + seed, 2.0);
    let k = pseudo_random(chunk * kv_heads * hd, 61 + seed, 2.0);
    let v = pseudo_random(chunk * kv_heads * hd, 62 + seed, 1.0);
    let q_norm: Vec<f32> = pseudo_random(hd, 63, 0.5).iter().map(|x| 1.0 + x).collect();
    let k_norm: Vec<f32> = pseudo_random(hd, 64, 0.5).iter().map(|x| 1.0 + x).collect();
    let k_cache = pseudo_random(cache_len * kv_heads * hd, 65, 1.0);
    let v_cache = pseudo_random(cache_len * kv_heads * hd, 66, 1.0);
    let width = kv_heads * hd;

    let mut new_k_cache = k_cache.clone();
    let mut new_v_cache = v_cache.clone();
    for r in 0..count {
        let position = start + r;
        for g in 0..kv_heads {
            let at = r * width + g * hd;
            let mut key = head_norm(&k[at..at + hd], &k_norm, f64::from(eps));
            rope(&mut key, position, theta);
            for i in 0..hd {
                new_k_cache[position * width + g * hd + i] = key[i] as f32;
                new_v_cache[position * width + g * hd + i] = v[at + i];
            }
        }
    }
    let last_key = (start + count).div_ceil(block) * block - 1;
    let mut out = vec![0.0f32; chunk * heads * hd];
    for r in 0..chunk {
        let position = start + r;
        let keys = position.min(last_key);
        for h in 0..heads {
            let g = h / (heads / kv_heads);
            let base = r * heads * 2 * hd + h * 2 * hd;
            let mut q = head_norm(&qg[base..base + hd], &q_norm, f64::from(eps));
            rope(&mut q, position, theta);
            let gate = &qg[base + hd..base + 2 * hd];
            let scores: Vec<f64> = (0..=keys)
                .map(|j| {
                    let key = &new_k_cache[j * width + g * hd..j * width + (g + 1) * hd];
                    q.iter().zip(key).map(|(a, &b)| a * f64::from(b)).sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for i in 0..hd {
                let value: f64 = (0..=keys)
                    .map(|j| weights[j] / total * f64::from(new_v_cache[j * width + g * hd + i]))
                    .sum();
                let sigmoid = 1.0 / (1.0 + (-f64::from(gate[i])).exp());
                out[r * heads * hd + h * hd + i] = (value * sigmoid) as f32;
            }
        }
    }
    let positions: Vec<usize> = (start..start + chunk).collect();
    let [cos, sin_lo, sin_hi] = rotation_rows(&positions, theta);
    let c = chunk as i64;
    let rotation = |values: &[f32]| HostArray::f32([c, 128], values);
    Ok(Case {
        name,
        kernel: kernels::attention_chunk(c, cache_len as i64, eps)?,
        inputs: vec![
            HostArray::s32([2], &[start as i32, count as i32])?,
            HostArray::f32([c, (heads * 2 * hd) as i64], &qg)?,
            HostArray::f32([c, width as i64], &k)?,
            HostArray::f32([c, width as i64], &v)?,
            HostArray::f32([1, hd as i64], &q_norm)?,
            HostArray::f32([1, hd as i64], &k_norm)?,
            rotation(&cos)?,
            rotation(&sin_lo)?,
            rotation(&sin_hi)?,
            HostArray::f32([cache_len as i64, width as i64], &k_cache)?,
            HostArray::f32([cache_len as i64, width as i64], &v_cache)?,
        ],
        expected: vec![out, new_k_cache, new_v_cache],
        tolerance: 1e-4,
    })
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn delta_case() -> Result<Case, Failure> {
    let (rows, heads, hd, conv) = (ROWS as usize, 16usize, 128usize, 6144usize);
    let section = heads * hd;
    let one_row = |seed, scale| pseudo_random(conv, seed, scale);
    // The token's projections, repeated on every row.
    let repeat = |row: &[f32]| (0..rows).flat_map(|_| row.iter().copied()).collect::<Vec<_>>();
    let x = one_row(20, 2.0);
    let z = pseudo_random(section, 21, 2.0);
    let b_row = pseudo_random(128, 22, 3.0);
    let a_row = pseudo_random(128, 23, 3.0);
    let state_rows: Vec<Vec<f32>> = (0..3).map(|j| one_row(30 + j, 2.0)).collect();
    let taps: Vec<Vec<f32>> = (0..4).map(|j| one_row(40 + j, 0.6)).collect();
    let a_log: Vec<f32> = pseudo_random(128, 50, 1.5).iter().map(|v| v + 0.5).collect();
    let dt_bias = pseudo_random(128, 51, 1.0);
    let norm: Vec<f32> = pseudo_random(128, 52, 0.5).iter().map(|v| 1.0 + v).collect();
    let state = pseudo_random(heads * hd * hd, 53, 0.3);

    // Convolution.
    let mut y = vec![0.0f64; conv];
    for c in 0..conv {
        let sum = (0..3).map(|j| f64::from(taps[j][c]) * f64::from(state_rows[j][c])).sum::<f64>()
            + f64::from(taps[3][c]) * f64::from(x[c]);
        y[c] = silu(sum);
    }
    let mut conv_state = vec![0.0f32; rows * conv];
    for r in 0..rows {
        let source: &[f32] = match r {
            0 => &state_rows[1],
            1 => &state_rows[2],
            _ => &x,
        };
        conv_state[r * conv..(r + 1) * conv].copy_from_slice(source);
    }
    // Delta rule, head by head.
    let l2 = |v: &[f64]| {
        let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
        v.iter().map(|x| x * inv).collect::<Vec<_>>()
    };
    let mut out_row = vec![0.0f32; section];
    let mut new_state = state.clone();
    for h in 0..heads {
        let q: Vec<f64> =
            l2(&y[h * hd..(h + 1) * hd]).iter().map(|v| v / (hd as f64).sqrt()).collect();
        let k = l2(&y[section + h * hd..section + (h + 1) * hd]);
        let v = &y[2 * section + h * hd..2 * section + (h + 1) * hd];
        let g = -f64::from(a_log[h]).exp() * softplus(f64::from(a_row[h]) + f64::from(dt_bias[h]));
        let beta = 1.0 / (1.0 + (-f64::from(b_row[h])).exp());
        let s = &mut new_state[h * hd * hd..(h + 1) * hd * hd];
        for e in s.iter_mut() {
            *e = (f64::from(*e) * g.exp()) as f32;
        }
        let recalled: Vec<f64> =
            (0..hd).map(|j| (0..hd).map(|i| k[i] * f64::from(s[i * hd + j])).sum()).collect();
        let delta: Vec<f64> = (0..hd).map(|j| (v[j] - recalled[j]) * beta).collect();
        for i in 0..hd {
            for j in 0..hd {
                s[i * hd + j] = (f64::from(s[i * hd + j]) + k[i] * delta[j]) as f32;
            }
        }
        let attended: Vec<f64> =
            (0..hd).map(|j| (0..hd).map(|i| q[i] * f64::from(s[i * hd + j])).sum()).collect();
        let inv = 1.0 / (attended.iter().map(|x| x * x).sum::<f64>() / hd as f64 + 1e-6).sqrt();
        for j in 0..hd {
            out_row[h * hd + j] =
                (attended[j] * inv * f64::from(norm[j]) * silu(f64::from(z[h * hd + j]))) as f32;
        }
    }
    let wide = |values: &[f32]| HostArray::f32([ROWS, conv as i64], values);
    let mut conv_weight = vec![0.0f32; rows * conv];
    for (j, tap) in taps.iter().enumerate() {
        conv_weight[j * conv..(j + 1) * conv].copy_from_slice(tap);
    }
    let mut old_state = vec![0.0f32; rows * conv];
    for (j, row) in state_rows.iter().enumerate() {
        old_state[j * conv..(j + 1) * conv].copy_from_slice(row);
    }
    Ok(Case {
        name: "delta_step",
        kernel: kernels::delta_step(1e-6)?,
        inputs: vec![
            wide(&repeat(&x))?,
            HostArray::f32([ROWS, section as i64], &repeat(&z))?,
            HostArray::f32([ROWS, 128], &repeat(&b_row))?,
            HostArray::f32([ROWS, 128], &repeat(&a_row))?,
            wide(&old_state)?,
            wide(&conv_weight)?,
            HostArray::f32([1, 128], &a_log)?,
            HostArray::f32([1, 128], &dt_bias)?,
            HostArray::f32([1, 128], &norm)?,
            HostArray::f32([(heads * hd) as i64, hd as i64], &state)?,
        ],
        expected: vec![repeat(&out_row), conv_state, new_state],
        tolerance: 1e-3,
    })
}

/// The inputs of one Gated DeltaNet token, and the state around it.
struct DeltaInputs {
    x: Vec<f32>,
    z: Vec<f32>,
    b: Vec<f32>,
    a: Vec<f32>,
}

/// The parameters of a Gated DeltaNet layer.
struct DeltaParams {
    taps: Vec<Vec<f32>>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
}

/// The recurrent delta rule, one token: updates the three last inputs of
/// the convolution and the memory, and returns the gated output.
fn delta_token(
    token: &DeltaInputs,
    params: &DeltaParams,
    conv_rows: &mut Vec<Vec<f32>>,
    state: &mut [f32],
) -> Vec<f32> {
    let (heads, hd, conv) = (16usize, 128usize, 6144usize);
    let section = heads * hd;
    let mut y = vec![0.0f64; conv];
    for c in 0..conv {
        let sum =
            (0..3).map(|j| f64::from(params.taps[j][c]) * f64::from(conv_rows[j][c])).sum::<f64>()
                + f64::from(params.taps[3][c]) * f64::from(token.x[c]);
        y[c] = silu(sum);
    }
    conv_rows.remove(0);
    conv_rows.push(token.x.clone());
    let l2 = |v: &[f64]| {
        let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
        v.iter().map(|x| x * inv).collect::<Vec<_>>()
    };
    let mut out = vec![0.0f32; section];
    for h in 0..heads {
        let q: Vec<f64> =
            l2(&y[h * hd..(h + 1) * hd]).iter().map(|v| v / (hd as f64).sqrt()).collect();
        let k = l2(&y[section + h * hd..section + (h + 1) * hd]);
        let v = &y[2 * section + h * hd..2 * section + (h + 1) * hd];
        let g = -f64::from(params.a_log[h]).exp()
            * softplus(f64::from(token.a[h]) + f64::from(params.dt_bias[h]));
        let beta = 1.0 / (1.0 + (-f64::from(token.b[h])).exp());
        let s = &mut state[h * hd * hd..(h + 1) * hd * hd];
        for e in s.iter_mut() {
            *e = (f64::from(*e) * g.exp()) as f32;
        }
        let recalled: Vec<f64> =
            (0..hd).map(|j| (0..hd).map(|i| k[i] * f64::from(s[i * hd + j])).sum()).collect();
        let delta: Vec<f64> = (0..hd).map(|j| (v[j] - recalled[j]) * beta).collect();
        for i in 0..hd {
            for j in 0..hd {
                s[i * hd + j] = (f64::from(s[i * hd + j]) + k[i] * delta[j]) as f32;
            }
        }
        let attended: Vec<f64> =
            (0..hd).map(|j| (0..hd).map(|i| q[i] * f64::from(s[i * hd + j])).sum()).collect();
        let inv = 1.0 / (attended.iter().map(|x| x * x).sum::<f64>() / hd as f64 + 1e-6).sqrt();
        for j in 0..hd {
            out[h * hd + j] = (attended[j]
                * inv
                * f64::from(params.norm[j])
                * silu(f64::from(token.z[h * hd + j]))) as f32;
        }
    }
    out
}

/// `delta_chunk` on `count` tokens (and padding rows), against the delta
/// rule applied token by token.
fn delta_chunk_case(name: &'static str, count: usize) -> Result<Case, Failure> {
    let (chunk, heads, hd, conv) = (kernels::DELTA_CHUNK as usize, 16usize, 128usize, 6144usize);
    let section = heads * hd;
    let tokens: Vec<DeltaInputs> = (0..chunk as u64)
        .map(|t| DeltaInputs {
            x: pseudo_random(conv, 100 + t, 2.0),
            z: pseudo_random(section, 300 + t, 2.0),
            b: pseudo_random(128, 500 + t, 3.0),
            a: pseudo_random(128, 700 + t, 3.0),
        })
        .collect();
    let params = DeltaParams {
        taps: (0..4).map(|j| pseudo_random(conv, 40 + j, 0.6)).collect(),
        a_log: pseudo_random(128, 50, 1.5).iter().map(|v| v + 0.5).collect(),
        dt_bias: pseudo_random(128, 51, 1.0),
        norm: pseudo_random(128, 52, 0.5).iter().map(|v| 1.0 + v).collect(),
    };
    let previous: Vec<Vec<f32>> = (0..3).map(|j| pseudo_random(conv, 30 + j, 2.0)).collect();
    let state = pseudo_random(heads * hd * hd, 53, 0.3);

    let mut conv_rows = previous.clone();
    let mut new_state = state.clone();
    let mut out = Vec::new();
    for token in &tokens[..count] {
        out.extend(delta_token(token, &params, &mut conv_rows, &mut new_state));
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
    let chunk_of = |f: &dyn Fn(&DeltaInputs) -> &Vec<f32>| -> Vec<f32> {
        tokens.iter().flat_map(|t| f(t).iter().copied()).collect()
    };
    Ok(Case {
        name,
        kernel: kernels::delta_chunk(1e-6)?,
        inputs: vec![
            HostArray::s32([1], &[count as i32])?,
            HostArray::f32([c, conv as i64], &chunk_of(&|t| &t.x))?,
            HostArray::f32([c, section as i64], &chunk_of(&|t| &t.z))?,
            HostArray::f32([c, 128], &chunk_of(&|t| &t.b))?,
            HostArray::f32([c, 128], &chunk_of(&|t| &t.a))?,
            HostArray::f32([ROWS, conv as i64], &old_state)?,
            HostArray::f32([ROWS, conv as i64], &conv_weight)?,
            HostArray::f32([1, 128], &params.a_log)?,
            HostArray::f32([1, 128], &params.dt_bias)?,
            HostArray::f32([1, 128], &params.norm)?,
            HostArray::f32([(heads * hd) as i64, hd as i64], &state)?,
        ],
        expected: vec![out, conv_state, new_state],
        tolerance: 2e-3,
    })
}

/// `pick` on random logits: the argmax of each row (with a tie the first
/// index must win), or the Gumbel-max sample the host draws the same way.
fn pick_case(
    name: &'static str,
    rows: usize,
    vocab: usize,
    sample: Option<(u32, f32)>,
) -> Result<Case, Failure> {
    let mut logits = pseudo_random(rows * vocab, 80 + rows as u64, 8.0);
    for r in 0..rows {
        // A tie for the maximum, across blocks.
        let (first, second) = ((r * 7919) % vocab, (r * 104_729 + vocab / 2) % vocab);
        logits[r * vocab + first] = 9.0;
        logits[r * vocab + second] = 9.0;
    }
    let mut inputs = vec![HostArray::f32([rows as i64, vocab as i64], &logits)?];
    let mut expected = Vec::with_capacity(rows * 128);
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let score = |i: usize| -> f64 {
            match sample {
                None => f64::from(row[i]),
                Some((key, temperature)) => {
                    let u = kernels::uniform_host((r * vocab + i) as u32, key);
                    f64::from(row[i]) / f64::from(temperature) - (-f64::from(u).ln()).ln()
                }
            }
        };
        let mut best = 0;
        for i in 1..vocab {
            if score(i) > score(best) {
                best = i;
            }
        }
        expected.extend(std::iter::repeat_n(best as f32, 128));
    }
    if let Some((key, temperature)) = sample {
        inputs.push(HostArray::s32([1], &[key as i32])?);
        inputs.push(HostArray::f32([1], &[1.0 / temperature])?);
    }
    Ok(Case {
        name,
        kernel: kernels::pick(rows as i64, vocab as i64, sample.is_some())?,
        inputs,
        expected: vec![expected],
        tolerance: 0.0,
    })
}

fn cases() -> Result<Vec<Case>, Failure> {
    Ok(vec![
        embed_case()?,
        embed_chunk_case()?,
        rmsnorm_case("rmsnorm", ROWS as usize)?,
        rmsnorm_case("rmsnorm_chunk", 128)?,
        linear_case("linear", ROWS as usize, 2048, 6144, false)?,
        linear_case("linear_residual", ROWS as usize, 6144, 2048, true)?,
        linear_case("linear_narrow", ROWS as usize, 2048, 128, false)?,
        linear_case("linear_chunk", 128, 2048, 6144, false)?,
        linear_case("linear_residual_chunk", 128, 6144, 2048, true)?,
        swiglu_case("swiglu", ROWS as usize)?,
        swiglu_case("swiglu_chunk", 128)?,
        attention_case()?,
        attention_chunk_case("attention_chunk_decode", 16, 512, 300, 1)?,
        attention_chunk_case("attention_chunk_prefill", 128, 512, 0, 128)?,
        attention_chunk_case("attention_chunk_partial", 128, 512, 128, 37)?,
        attention_chunk_case("attention_chunk_two", 16, 512, 141, 2)?,
        delta_case()?,
        delta_chunk_case("delta_chunk_full", 128)?,
        delta_chunk_case("delta_chunk_partial", 37)?,
        delta_chunk_case("delta_chunk_two", 2)?,
        pick_case("argmax", ROWS as usize, 248_320, None)?,
        pick_case("argmax_chunk", 128, 24_832, None)?,
        pick_case("sample", ROWS as usize, 248_320, Some((kernels::sample_key(7, 3), 0.8)))?,
    ])
}

fn run_case(runtime: &Runtime, case: &Case) -> Result<bool, Failure> {
    let compiled = runtime.compile(&case.kernel)?;
    let outputs = compiled.run(&case.inputs)?;
    let mut max_error = 0.0f32;
    for (output, expected) in outputs.iter().zip(&case.expected) {
        let got = output.to_f32()?;
        let error = got
            .iter()
            .zip(expected)
            .map(|(&g, &w)| if g == w { 0.0 } else { (g - w).abs() / w.abs().max(1.0) })
            .fold(0.0f32, f32::max);
        max_error = max_error.max(error);
    }
    println!("{}: max error {max_error:e} (tolerance {:e})", case.name, case.tolerance);
    Ok(max_error <= case.tolerance)
}

fn main() -> Result<ExitCode, Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cases = cases()?;
    match args.first().map(String::as_str) {
        Some("emit") => {
            let dir = Path::new(args.get(1).ok_or("emit needs a directory")?);
            for case in &cases {
                let lowered = lower(&case.kernel, ExportOptions::default())?;
                std::fs::write(dir.join(format!("{}.mlir", case.name)), lowered.mosaic)?;
            }
            Ok(ExitCode::SUCCESS)
        }
        Some("run") => {
            let runtime = Runtime::from_env()?;
            let wanted = &args[1..];
            let mut passed = true;
            for case in
                cases.iter().filter(|c| wanted.is_empty() || wanted.iter().any(|w| w == c.name))
            {
                passed &= run_case(&runtime, case).unwrap_or_else(|e| {
                    println!("{}: error: {e}", case.name);
                    false
                });
            }
            Ok(if passed { ExitCode::SUCCESS } else { ExitCode::FAILURE })
        }
        _ => Err("usage: kernel_check emit DIR | run [NAME...]".into()),
    }
}
