//! Runs each Qwen3.5 kernel on random data and compares it with a host
//! computation.
//!
//! ```text
//! kernel_check emit DIR          write DIR/NAME.mlir for every kernel (no TPU)
//! kernel_check emit-passes CONFIG_DIR DIR
//!                                write DIR/NAME.hlo.mlir for every pass of the
//!                                model described by CONFIG_DIR/config.json (no TPU)
//! kernel_check run [NAME...]     run on the TPU named by TPU_LIBRARY_PATH
//! kernel_check bench [--reps N] NAME...
//!                                time each kernel: N runs (default 200) chained
//!                                on arrays that stay on the device
//! ```

use std::path::Path;
use std::process::ExitCode;

use mosaic_export::ExportOptions;
use qwen35::Config;
use qwen35::CoreSum;
use qwen35::kernels::{self, Heads, Numerics, ROWS};
use tpu_kernel::{DType, Kernel};
use tpu_runtime::{Runtime, lower};
use tpu_types::{Bf16, HostArray};

/// Qwen3.5-2B's heads.
const Q2B: Heads = Heads::QWEN35_2B;
/// Qwen3.8-27B's heads: three DeltaNet value heads per key head, six
/// attention heads per key-value head.
const Q27B: Heads = Heads { delta_keys: 16, delta_values: 48, attention: 24, attention_kv: 4 };
/// One eighth of Qwen3.8-27B's heads, as each of eight devices holds them
/// (the key-value head is shared by two devices).
const Q27B_SHARD: Heads = Heads { delta_keys: 2, delta_values: 6, attention: 3, attention_kv: 1 };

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

/// `values` as an activation of the `numerics` type, and the values the
/// kernel reads: rounded to `bf16` for [`Numerics::Bf16`].
fn activation(
    dims: impl Into<Vec<i64>>,
    values: Vec<f32>,
    numerics: Numerics,
) -> Result<(HostArray, Vec<f32>), Failure> {
    let dims = dims.into();
    Ok(match numerics {
        Numerics::F32 => (HostArray::f32(dims, &values)?, values),
        Numerics::Bf16 => {
            let rounded = round_bf16(&values);
            (HostArray::bf16(dims, &rounded)?, rounded)
        }
    })
}

/// `values` as the kernel reads them: rounded to `bf16` for
/// [`Numerics::Bf16`].
fn as_read(values: Vec<f32>, numerics: Numerics) -> Vec<f32> {
    if numerics == Numerics::Bf16 { round_bf16(&values) } else { values }
}

/// An activation input of values already rounded with [`as_read`].
fn act_array(
    dims: impl Into<Vec<i64>>,
    values: &[f32],
    numerics: Numerics,
) -> Result<HostArray, Failure> {
    Ok(match numerics {
        Numerics::F32 => HostArray::f32(dims.into(), values)?,
        Numerics::Bf16 => HostArray::bf16(dims.into(), values)?,
    })
}

/// `f32` or `bf16`, whichever `numerics` asks.
fn pick_tolerance(numerics: Numerics, f32: f32, bf16: f32) -> f32 {
    if numerics == Numerics::F32 { f32 } else { bf16 }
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
    numerics: Numerics,
) -> Result<Case, Failure> {
    let r = rows as i64;
    let (x_array, x) = activation([r, k as i64], pseudo_random(rows * k, 1, 1.0), numerics)?;
    let w = round_bf16(&pseudo_random(n * k, 2, 0.05));
    let mut inputs = vec![x_array, HostArray::bf16([n as i64, k as i64], &w)?];
    let mut expected = matmul_t(&x, &w, rows, k, n);
    if residual {
        let (array, r) = activation([r, n as i64], pseudo_random(rows * n, 3, 1.0), numerics)?;
        for (e, r) in expected.iter_mut().zip(&r) {
            *e += f64::from(*r);
        }
        inputs.push(array);
    }
    Ok(Case {
        name,
        kernel: kernels::linear(rows as i64, k as i64, n as i64, residual, numerics)?,
        inputs,
        expected: vec![expected.iter().map(|&v| v as f32).collect()],
        tolerance: pick_tolerance(numerics, 2e-3, 2e-2),
    })
}

fn swiglu_case(name: &'static str, rows: usize, numerics: Numerics) -> Result<Case, Failure> {
    let (k, n) = (2048usize, 6144usize);
    let (x_array, x) =
        activation([rows as i64, k as i64], pseudo_random(rows * k, 4, 1.0), numerics)?;
    let gate = round_bf16(&pseudo_random(n * k, 5, 0.05));
    let up = round_bf16(&pseudo_random(n * k, 6, 0.05));
    let g = matmul_t(&x, &gate, rows, k, n);
    let u = matmul_t(&x, &up, rows, k, n);
    Ok(Case {
        name,
        kernel: kernels::swiglu(rows as i64, k as i64, n as i64, numerics)?,
        inputs: vec![
            x_array,
            HostArray::bf16([n as i64, k as i64], &gate)?,
            HostArray::bf16([n as i64, k as i64], &up)?,
        ],
        expected: vec![g.iter().zip(&u).map(|(&g, &u)| (silu(g) * u) as f32).collect()],
        tolerance: pick_tolerance(numerics, 2e-3, 2e-2),
    })
}

/// Random int4 weights of a `[k, n]` matrix in groups of `group` inputs,
/// with scales of the `scales` type: the packed weights and scales
/// `linear_int4` takes, and the matrix they stand for in `[n, k]` layout,
/// each weight `q * scale` rounded to `bf16` as the kernel rounds it (not
/// rounded with groups of 128 or more, whose scales multiply the product).
fn int4_matrix(
    k: usize,
    n: usize,
    format: (usize, DType),
    seed: u64,
) -> Result<(HostArray, HostArray, Vec<f32>), Failure> {
    int4_matrix_packed(k, n, format, seed, false)
}

/// [`int4_matrix`], packed by outputs (`linear_int4_partial`) if
/// `by_outputs`.
fn int4_matrix_packed(
    k: usize,
    n: usize,
    (group, scales_dtype): (usize, DType),
    seed: u64,
    by_outputs: bool,
) -> Result<(HostArray, HostArray, Vec<f32>), Failure> {
    let q: Vec<i8> =
        pseudo_random(k * n, seed, 8.0).iter().map(|v| v.floor().clamp(-8.0, 7.0) as i8).collect();
    let scales: Vec<f32> = pseudo_random(k / group * n, seed + 1, 1.0)
        .iter()
        .map(|v| 0.004 + 0.004 * v.abs())
        .collect();
    let scales = if scales_dtype == DType::BF16 { round_bf16(&scales) } else { scales };
    let mut w = vec![0.0f32; n * k];
    for i in 0..k {
        for o in 0..n {
            let value = f32::from(q[i * n + o]) * scales[(i / group) * n + o];
            // Groups of 128 or more scale the product, not the weights.
            w[o * k + i] = if group >= 128 { value } else { Bf16::from_f32(value).to_f32() };
        }
    }
    let packed = if by_outputs {
        HostArray::s32([k as i64, (n / 8) as i64], &kernels::pack_int4_outputs(&q, k, n))?
    } else {
        HostArray::s32([(k / 8) as i64, n as i64], &kernels::pack_int4(&q, k, n))?
    };
    let dims = [(k / group) as i64, n as i64];
    let scales = match scales_dtype {
        DType::BF16 => HostArray::bf16(dims, &scales)?,
        _ => HostArray::f32(dims, &scales)?,
    };
    Ok((packed, scales, w))
}

#[allow(clippy::too_many_arguments)]
fn linear_int4_case(
    name: &'static str,
    rows: usize,
    k: usize,
    n: usize,
    (group, scales_dtype): (usize, DType),
    residual: bool,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let r = rows as i64;
    let (x_array, x) = activation([r, k as i64], pseudo_random(rows * k, 11, 1.0), numerics)?;
    let (packed, scales, w) = int4_matrix(k, n, (group, scales_dtype), 12)?;
    let mut inputs = vec![x_array, packed, scales];
    let mut expected = matmul_t(&x, &w, rows, k, n);
    if residual {
        let (array, r) = activation([r, n as i64], pseudo_random(rows * n, 13, 1.0), numerics)?;
        for (e, r) in expected.iter_mut().zip(&r) {
            *e += f64::from(*r);
        }
        inputs.push(array);
    }
    Ok(Case {
        name,
        kernel: kernels::linear_int4(
            r,
            k as i64,
            n as i64,
            (group as i64, scales_dtype),
            residual,
            numerics,
        )?,
        inputs,
        expected: vec![expected.iter().map(|&v| v as f32).collect()],
        tolerance: pick_tolerance(numerics, 2e-3, 2e-2),
    })
}

/// One core's part of a product split by inputs: `linear_partial`, or
/// `linear_int4_partial` with int4 weights of the format `int4`.
fn partial_case(
    name: &'static str,
    rows: usize,
    k: usize,
    n: usize,
    int4: Option<(usize, DType)>,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let r = rows as i64;
    let (x_array, x) = activation([r, k as i64], pseudo_random(rows * k, 21, 1.0), numerics)?;
    let (kernel, inputs, w) = match int4 {
        Some((group, scales)) => {
            let (packed, scale_array, w) = int4_matrix_packed(k, n, (group, scales), 22, true)?;
            let format = (group as i64, scales);
            let kernel = kernels::linear_int4_partial(r, k as i64, n as i64, format, numerics)?;
            (kernel, vec![x_array, packed, scale_array], w)
        }
        None => {
            let w = round_bf16(&pseudo_random(n * k, 22, 0.05));
            let kernel = kernels::linear_partial(r, k as i64, n as i64, numerics)?;
            (kernel, vec![x_array, HostArray::bf16([n as i64, k as i64], &w)?], w)
        }
    };
    let expected = matmul_t(&x, &w, rows, k, n);
    Ok(Case {
        name,
        kernel,
        inputs,
        expected: vec![expected.iter().map(|&v| v as f32).collect()],
        // An `f32` output: only the order of the sums differs.
        tolerance: 1e-4,
    })
}

/// `sum_parts` of `cores` parts of `f32[rows, width]` and a residual: the
/// host adds them in the same order, so the result is exact.
fn sum_parts_case(
    name: &'static str,
    cores: usize,
    rows: usize,
    width: usize,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let parts = pseudo_random(cores * rows * width, 97, 4.0);
    let (residual_array, residual) =
        activation([rows as i64, width as i64], pseudo_random(rows * width, 98, 2.0), numerics)?;
    let mut expected = Vec::with_capacity(rows * width);
    for i in 0..rows * width {
        let mut sum = parts[i];
        for core in 1..cores {
            sum += parts[core * rows * width + i];
        }
        expected.push(sum + residual[i]);
    }
    let expected = as_read(expected, numerics);
    Ok(Case {
        name,
        kernel: kernels::sum_parts(cores as i64, rows as i64, width as i64, numerics)?,
        inputs: vec![
            HostArray::f32([(cores * rows) as i64, width as i64], &parts)?,
            residual_array,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

/// `pick_shard` on the logits of core `core` of a vocabulary split in
/// shares of `width`, the last `width - valid` of which are padding.
fn pick_shard_case(
    name: &'static str,
    rows: usize,
    width: usize,
    valid: usize,
    core: usize,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let mut logits = as_read(pseudo_random(rows * width, 90 + rows as u64, 8.0), numerics);
    for r in 0..rows {
        // A tie across blocks, and padding that would win.
        let (first, second) = ((r * 7919) % valid, (r * 104_729 + valid / 2) % valid);
        logits[r * width + first] = 9.0;
        logits[r * width + second] = 9.0;
        if valid < width {
            logits[r * width + valid + r % (width - valid)] = 20.0;
        }
    }
    let start = core * width;
    let mut expected = vec![0.0f32; rows * 256];
    for r in 0..rows {
        let row = &logits[r * width..r * width + valid];
        let mut best = 0;
        for i in 1..valid {
            if row[i] > row[best] {
                best = i;
            }
        }
        expected[r * 256 + core] = row[best];
        expected[r * 256 + 128 + core] = (start + best) as f32;
    }
    let shard = [start as i32, valid as i32, core as i32];
    Ok(Case {
        name,
        kernel: kernels::pick_shard(rows as i64, width as i64, numerics)?,
        inputs: vec![
            act_array([rows as i64, width as i64], &logits, numerics)?,
            HostArray::s32([3], &shard)?,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

/// `merge_picks` on the sum of `cores` cores' `pick_shard` outputs, with
/// ties between cores.
fn merge_picks_case(name: &'static str, rows: usize, cores: usize) -> Result<Case, Failure> {
    let values = pseudo_random(rows * cores, 95, 8.0);
    let mut both = vec![0.0f32; rows * 256];
    let mut expected = Vec::with_capacity(rows * 128);
    for r in 0..rows {
        let mut row: Vec<f32> = values[r * cores..(r + 1) * cores].to_vec();
        if r % 2 == 0 {
            // The same best on two cores: the first core's index wins.
            row[cores - 1] = 9.0;
            row[r % (cores - 1)] = 9.0;
        }
        let mut best = 0;
        for (c, &v) in row.iter().enumerate() {
            both[r * 256 + c] = v;
            both[r * 256 + 128 + c] = (c * 31_104 + (r * 977) % 31_104) as f32;
            if v > row[best] {
                best = c;
            }
        }
        expected.extend(std::iter::repeat_n(both[r * 256 + 128 + best], 128));
    }
    Ok(Case {
        name,
        kernel: kernels::merge_picks(rows as i64, cores as i64)?,
        inputs: vec![HostArray::f32([rows as i64, 256], &both)?],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

fn swiglu_int4_case(name: &'static str, rows: usize, numerics: Numerics) -> Result<Case, Failure> {
    let (k, n, group) = (2048usize, 6144usize, 32usize);
    let (x_array, x) =
        activation([rows as i64, k as i64], pseudo_random(rows * k, 14, 1.0), numerics)?;
    let (gate_packed, gate_scales, gate) = int4_matrix(k, n, (group, DType::F32), 15)?;
    let (up_packed, up_scales, up) = int4_matrix(k, n, (group, DType::F32), 17)?;
    let g = matmul_t(&x, &gate, rows, k, n);
    let u = matmul_t(&x, &up, rows, k, n);
    Ok(Case {
        name,
        kernel: kernels::swiglu_int4(
            rows as i64,
            k as i64,
            n as i64,
            (group as i64, DType::F32),
            numerics,
        )?,
        inputs: vec![x_array, gate_packed, gate_scales, up_packed, up_scales],
        expected: vec![g.iter().zip(&u).map(|(&g, &u)| (silu(g) * u) as f32).collect()],
        tolerance: pick_tolerance(numerics, 2e-3, 2e-2),
    })
}

fn rmsnorm_case(name: &'static str, rows: usize, numerics: Numerics) -> Result<Case, Failure> {
    let (width, eps) = (2048usize, 1e-6f32);
    let (x_array, x) =
        activation([rows as i64, width as i64], pseudo_random(rows * width, 7, 3.0), numerics)?;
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
        kernel: kernels::rmsnorm(rows as i64, width as i64, eps, numerics)?,
        inputs: vec![x_array, HostArray::f32([1, width as i64], &scale)?],
        expected: vec![expected],
        tolerance: pick_tolerance(numerics, 1e-5, 3e-2),
    })
}

fn embed_case(name: &'static str, numerics: Numerics) -> Result<Case, Failure> {
    let (vocab, width, token) = (4096usize, 2048usize, 1234usize);
    let table = round_bf16(&pseudo_random(vocab * width, 9, 1.0));
    let row = &table[token * width..(token + 1) * width];
    let expected: Vec<f32> = (0..ROWS as usize).flat_map(|_| row.iter().copied()).collect();
    Ok(Case {
        name,
        kernel: kernels::embed(vocab as i64, width as i64, numerics)?,
        inputs: vec![
            HostArray::s32([2], &[(token / 16) as i32, (token % 16) as i32])?,
            HostArray::bf16([vocab as i64, width as i64], &table)?,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

fn embed_chunk_case(name: &'static str, numerics: Numerics) -> Result<Case, Failure> {
    let (vocab, width, chunk) = (4096usize, 2048usize, 128usize);
    let table = round_bf16(&pseudo_random(vocab * width, 9, 1.0));
    let tokens: Vec<usize> = (0..chunk).map(|i| (i * 977 + 13) % vocab).collect();
    let expected: Vec<f32> =
        tokens.iter().flat_map(|&t| table[t * width..(t + 1) * width].iter().copied()).collect();
    let prefetch: Vec<i32> =
        tokens.iter().flat_map(|&t| [(t / 16) as i32, (t % 16) as i32]).collect();
    Ok(Case {
        name,
        kernel: kernels::embed_chunk(chunk as i64, vocab as i64, width as i64, numerics)?,
        inputs: vec![
            HostArray::s32([2 * chunk as i64], &prefetch)?,
            HostArray::bf16([vocab as i64, width as i64], &table)?,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

/// The rotation of `position` on the first 128 lanes of a head, in the
/// layout `attention_chunk` takes: `cos`, `-sin` (lanes below 32), `sin`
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
/// are checked too: row `r` attends to the cache rows up to `start + r`, and
/// not past the last token.
#[allow(clippy::too_many_arguments)]
fn attention_chunk_case(
    name: &'static str,
    chunk: usize,
    cache_len: usize,
    start: usize,
    count: usize,
    shape: Heads,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let (eps, theta) = (1e-6f32, 1e7f64);
    let (heads, kv_heads, hd) = (shape.attention as usize, shape.attention_kv as usize, 256usize);
    let seed = (start * 7 + count) as u64;
    let width = kv_heads * hd;
    let c = chunk as i64;
    let (qg_array, qg) = activation(
        [c, (heads * 2 * hd) as i64],
        pseudo_random(chunk * heads * 2 * hd, 60 + seed, 2.0),
        numerics,
    )?;
    let (k_array, k) =
        activation([c, width as i64], pseudo_random(chunk * width, 61 + seed, 2.0), numerics)?;
    let (v_array, v) =
        activation([c, width as i64], pseudo_random(chunk * width, 62 + seed, 1.0), numerics)?;
    let q_norm: Vec<f32> = pseudo_random(hd, 63, 0.5).iter().map(|x| 1.0 + x).collect();
    let k_norm: Vec<f32> = pseudo_random(hd, 64, 0.5).iter().map(|x| 1.0 + x).collect();
    let cache_dims = [cache_len as i64, width as i64];
    let (k_cache_array, k_cache) =
        activation(cache_dims, pseudo_random(cache_len * width, 65, 1.0), numerics)?;
    let (v_cache_array, v_cache) =
        activation(cache_dims, pseudo_random(cache_len * width, 66, 1.0), numerics)?;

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
    if numerics == Numerics::Bf16 {
        // The kernel stores the keys rounded, and reads them back so.
        new_k_cache = round_bf16(&new_k_cache);
    }
    let last_key = start + count - 1;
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
    let rotation = |values: &[f32]| HostArray::f32([c, 128], values);
    Ok(Case {
        name,
        kernel: kernels::attention_chunk(shape, c, cache_len as i64, eps, numerics)?,
        inputs: vec![
            HostArray::s32([2], &[start as i32, count as i32])?,
            qg_array,
            k_array,
            v_array,
            HostArray::f32([1, hd as i64], &q_norm)?,
            HostArray::f32([1, hd as i64], &k_norm)?,
            rotation(&cos)?,
            rotation(&sin_lo)?,
            rotation(&sin_hi)?,
            k_cache_array,
            v_cache_array,
        ],
        expected: vec![out, new_k_cache, new_v_cache],
        tolerance: pick_tolerance(numerics, 1e-4, 5e-2),
    })
}

fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

fn delta_case(name: &'static str, heads: Heads, numerics: Numerics) -> Result<Case, Failure> {
    let rows = ROWS as usize;
    let (hd, conv) = (128usize, heads.conv_width() as usize);
    let section = heads.delta_value_width() as usize;
    let read = |values| as_read(values, numerics);
    // The token's projections, repeated on every row.
    let repeat = |row: &[f32]| (0..rows).flat_map(|_| row.iter().copied()).collect::<Vec<_>>();
    let token = DeltaInputs {
        x: read(pseudo_random(conv, 20, 2.0)),
        z: read(pseudo_random(section, 21, 2.0)),
        b: read(pseudo_random(128, 22, 3.0)),
        a: read(pseudo_random(128, 23, 3.0)),
    };
    let state_rows: Vec<Vec<f32>> =
        (0..3).map(|j| read(pseudo_random(conv, 30 + j, 2.0))).collect();
    let params = DeltaParams {
        taps: (0..4).map(|j| pseudo_random(conv, 40 + j, 0.6)).collect(),
        a_log: pseudo_random(128, 50, 1.5).iter().map(|v| v + 0.5).collect(),
        dt_bias: pseudo_random(128, 51, 1.0),
        norm: pseudo_random(128, 52, 0.5).iter().map(|v| 1.0 + v).collect(),
    };
    let memory_rows = heads.memory_rows() as usize;
    let state = pseudo_random(memory_rows * hd, 53, 0.3);
    let mut conv_rows = state_rows.clone();
    let mut new_state = state.clone();
    let out_row = delta_token(&token, &params, &mut conv_rows, &mut new_state, heads);
    // The state keeps the two older inputs, then the current one below.
    let conv_state: Vec<f32> = (0..rows).flat_map(|r| conv_rows[r.min(2)].clone()).collect();
    let wide = |values: &[f32]| HostArray::f32([ROWS, conv as i64], values);
    let mut conv_weight = vec![0.0f32; rows * conv];
    for (j, tap) in params.taps.iter().enumerate() {
        conv_weight[j * conv..(j + 1) * conv].copy_from_slice(tap);
    }
    let mut old_state = vec![0.0f32; rows * conv];
    for (j, row) in state_rows.iter().enumerate() {
        old_state[j * conv..(j + 1) * conv].copy_from_slice(row);
    }
    let act = |dims: [i64; 2], values: &[f32]| act_array(dims, values, numerics);
    Ok(Case {
        name,
        kernel: kernels::delta_step(heads, 1e-6, numerics)?,
        inputs: vec![
            act([ROWS, conv as i64], &repeat(&token.x))?,
            act([ROWS, section as i64], &repeat(&token.z))?,
            act([ROWS, 128], &repeat(&token.b))?,
            act([ROWS, 128], &repeat(&token.a))?,
            act([ROWS, conv as i64], &old_state)?,
            wide(&conv_weight)?,
            HostArray::f32([1, 128], &params.a_log)?,
            HostArray::f32([1, 128], &params.dt_bias)?,
            HostArray::f32([1, 128], &params.norm)?,
            HostArray::f32([memory_rows as i64, hd as i64], &state)?,
        ],
        expected: vec![repeat(&out_row), conv_state, new_state],
        tolerance: pick_tolerance(numerics, 1e-3, 5e-2),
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
    heads: Heads,
) -> Vec<f32> {
    let hd = 128usize;
    let (keys, values) = (heads.delta_keys as usize, heads.delta_values as usize);
    let (key_width, section) = (keys * hd, values * hd);
    let conv = 2 * key_width + section;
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
    for h in 0..values {
        // Value head `h` reads key head `h / ratio` (`repeat_interleave`).
        let kh = h / (values / keys);
        let q: Vec<f64> =
            l2(&y[kh * hd..(kh + 1) * hd]).iter().map(|v| v / (hd as f64).sqrt()).collect();
        let k = l2(&y[key_width + kh * hd..key_width + (kh + 1) * hd]);
        let v = &y[2 * key_width + h * hd..2 * key_width + (h + 1) * hd];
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
/// rule applied token by token. With `repeated`, every token is the same,
/// with `beta` near 1: keys that repeat are where an unstable in-chunk
/// inverse breaks down.
fn delta_chunk_case(
    name: &'static str,
    count: usize,
    repeated: bool,
    heads: Heads,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let (chunk, hd, conv) = (kernels::DELTA_CHUNK as usize, 128usize, heads.conv_width() as usize);
    let section = heads.delta_value_width() as usize;
    let read = |values| as_read(values, numerics);
    let tokens: Vec<DeltaInputs> = (0..chunk as u64)
        .map(|t| {
            let seed = if repeated { 0 } else { t };
            DeltaInputs {
                x: read(pseudo_random(conv, 100 + seed, 2.0)),
                z: read(pseudo_random(section, 300 + seed, 2.0)),
                b: if repeated { vec![4.0; 128] } else { read(pseudo_random(128, 500 + t, 3.0)) },
                a: if repeated { vec![-6.0; 128] } else { read(pseudo_random(128, 700 + t, 3.0)) },
            }
        })
        .collect();
    let params = DeltaParams {
        taps: (0..4).map(|j| pseudo_random(conv, 40 + j, 0.6)).collect(),
        a_log: pseudo_random(128, 50, 1.5).iter().map(|v| v + 0.5).collect(),
        dt_bias: pseudo_random(128, 51, 1.0),
        norm: pseudo_random(128, 52, 0.5).iter().map(|v| 1.0 + v).collect(),
    };
    let previous: Vec<Vec<f32>> = (0..3).map(|j| read(pseudo_random(conv, 30 + j, 2.0))).collect();
    let state = pseudo_random(heads.memory_rows() as usize * hd, 53, 0.3);

    let mut conv_rows = previous.clone();
    let mut new_state = state.clone();
    let mut out = Vec::new();
    for token in &tokens[..count] {
        out.extend(delta_token(token, &params, &mut conv_rows, &mut new_state, heads));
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
    let act = |dims: [i64; 2], values: &[f32]| act_array(dims, values, numerics);
    Ok(Case {
        name,
        kernel: kernels::delta_chunk(heads, 1e-6, numerics)?,
        inputs: vec![
            HostArray::s32([1], &[count as i32])?,
            act([c, conv as i64], &chunk_of(&|t| &t.x))?,
            act([c, section as i64], &chunk_of(&|t| &t.z))?,
            act([c, 128], &chunk_of(&|t| &t.b))?,
            act([c, 128], &chunk_of(&|t| &t.a))?,
            act([ROWS, conv as i64], &old_state)?,
            HostArray::f32([ROWS, conv as i64], &conv_weight)?,
            HostArray::f32([1, 128], &params.a_log)?,
            HostArray::f32([1, 128], &params.dt_bias)?,
            HostArray::f32([1, 128], &params.norm)?,
            HostArray::f32([heads.memory_rows(), hd as i64], &state)?,
        ],
        expected: vec![out, conv_state, new_state],
        tolerance: pick_tolerance(numerics, 2e-3, 5e-2),
    })
}

/// `pick` on random logits: the argmax of each row (with a tie the first
/// index must win), or the Gumbel-max sample the host draws the same way.
fn pick_case(
    name: &'static str,
    rows: usize,
    vocab: usize,
    sample: Option<(u32, f32)>,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let mut logits = as_read(pseudo_random(rows * vocab, 80 + rows as u64, 8.0), numerics);
    for r in 0..rows {
        // A tie for the maximum, across blocks.
        let (first, second) = ((r * 7919) % vocab, (r * 104_729 + vocab / 2) % vocab);
        logits[r * vocab + first] = 9.0;
        logits[r * vocab + second] = 9.0;
    }
    let mut inputs = vec![act_array([rows as i64, vocab as i64], &logits, numerics)?];
    let mut expected = Vec::with_capacity(rows * 128);
    for r in 0..rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let score = |i: usize| -> f64 {
            match sample {
                None => f64::from(row[i]),
                Some((key, temperature)) => {
                    let u = kernels::uniform_host(i as u32, key);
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
        inputs.push(HostArray::s32([rows as i64], &vec![key as i32; rows])?);
        inputs.push(HostArray::f32([rows as i64], &vec![1.0 / temperature; rows])?);
    }
    Ok(Case {
        name,
        kernel: kernels::pick(rows as i64, vocab as i64, sample.is_some(), numerics)?,
        inputs,
        expected: vec![expected],
        tolerance: 0.0,
    })
}

/// `erf` from Abramowitz and Stegun 7.1.26, as the kernels compute it.
fn erf_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    (1.0 - poly * (-z * z).exp()).copysign(x)
}

/// `linear_with` and its options against `f64`: `x` exact with `precise`,
/// rounded to `bf16` without.
fn linear_with_case(
    name: &'static str,
    rows: usize,
    k: usize,
    n: usize,
    options: kernels::LinearOptions,
) -> Result<Case, Failure> {
    let numerics = options.numerics;
    let x = as_read(pseudo_random(rows * k, 90, 1.0), numerics);
    let w = round_bf16(&pseudo_random(n * k, 91, 0.05));
    let bias = pseudo_random(n, 92, 0.5);
    let residual = as_read(pseudo_random(rows * n, 93, 1.0), numerics);
    let x_used = if options.precise { x.clone() } else { round_bf16(&x) };
    let mut inputs = vec![
        act_array([rows as i64, k as i64], &x, numerics)?,
        HostArray::bf16([n as i64, k as i64], &w)?,
    ];
    if options.bias {
        inputs.push(HostArray::f32([1, n as i64], &bias)?);
    }
    if options.residual {
        inputs.push(act_array([rows as i64, n as i64], &residual, numerics)?);
    }
    let mut expected = Vec::with_capacity(rows * n);
    for r in 0..rows {
        for c in 0..n {
            let mut y: f64 =
                (0..k).map(|i| f64::from(x_used[r * k + i]) * f64::from(w[c * k + i])).sum();
            if options.bias {
                y += f64::from(bias[c]);
            }
            y = match options.activation {
                kernels::Activation::Identity => y,
                kernels::Activation::Gelu => 0.5 * y * (1.0 + erf_approx(y / 2f64.sqrt())),
                kernels::Activation::GeluTanh => {
                    let inner = (2.0 / std::f64::consts::PI).sqrt() * (y + 0.044715 * y * y * y);
                    0.5 * y * (1.0 + inner.tanh())
                }
            };
            if options.residual {
                y += f64::from(residual[r * n + c]);
            }
            expected.push(y as f32);
        }
    }
    Ok(Case {
        name,
        kernel: kernels::linear_with(rows as i64, k as i64, n as i64, options)?,
        inputs,
        expected: vec![expected],
        // The TPU's `tanh` and `exp` are approximations: Pallas itself is off
        // by 4.4e-5 on `tanh` (reference/README.md).
        tolerance: match (numerics, options.precise, options.activation) {
            (Numerics::Bf16, _, _) => 2e-2,
            (_, false, _) => 2e-3,
            (_, true, kernels::Activation::Identity) => 1e-5,
            (_, true, _) => 1e-4,
        },
    })
}

fn layernorm_case(name: &'static str, numerics: Numerics) -> Result<Case, Failure> {
    let (rows, width, eps) = (256usize, 1024usize, 1e-6f32);
    let x = as_read(pseudo_random(rows * width, 94, 3.0), numerics);
    let weight = pseudo_random(width, 95, 1.0);
    let bias = pseudo_random(width, 96, 1.0);
    let mut expected = Vec::with_capacity(x.len());
    for row in x.chunks(width) {
        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / width as f64;
        let var = row.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / width as f64;
        let inv = 1.0 / (var + f64::from(eps)).sqrt();
        for (i, &v) in row.iter().enumerate() {
            expected.push(
                ((f64::from(v) - mean) * inv * f64::from(weight[i]) + f64::from(bias[i])) as f32,
            );
        }
    }
    Ok(Case {
        name,
        kernel: kernels::layernorm(rows as i64, width as i64, eps, numerics)?,
        inputs: vec![
            act_array([rows as i64, width as i64], &x, numerics)?,
            HostArray::f32([1, width as i64], &weight)?,
            HostArray::f32([1, width as i64], &bias)?,
        ],
        expected: vec![expected],
        tolerance: pick_tolerance(numerics, 1e-5, 3e-2),
    })
}

/// The vision rotation of patch `(h, w)` on a lane tile (two heads), in the
/// layout `vision_rope` takes.
fn vision_rotation(h: usize, w: usize) -> [Vec<f32>; 3] {
    let (mut cos, mut sin_lo, mut sin_hi) = (vec![0.0; 128], vec![0.0; 128], vec![0.0; 128]);
    for lane in 0..128 {
        let i = lane % 64;
        let slot = i % 32;
        let (position, f) = if slot < 16 { (h, slot) } else { (w, slot - 16) };
        let angle = position as f64 * 10000f64.powf(-2.0 * f as f64 / 32.0);
        cos[lane] = angle.cos() as f32;
        if i < 32 {
            sin_lo[lane] = -angle.sin() as f32;
        } else {
            sin_hi[lane] = angle.sin() as f32;
        }
    }
    [cos, sin_lo, sin_hi]
}

fn vision_rope_case(name: &'static str, numerics: Numerics) -> Result<Case, Failure> {
    let (rows, width) = (256usize, 1024usize);
    let qkv = as_read(pseudo_random(rows * 3 * width, 97, 2.0), numerics);
    let positions: Vec<(usize, usize)> = (0..rows).map(|r| (r / 16, r % 16)).collect();
    let mut tables = [Vec::new(), Vec::new(), Vec::new()];
    let mut expected = [Vec::new(), Vec::new()];
    for (r, &(h, w)) in positions.iter().enumerate() {
        let rotation = vision_rotation(h, w);
        for (table, part) in tables.iter_mut().zip(&rotation) {
            table.extend_from_slice(part);
        }
        for (which, out) in expected.iter_mut().enumerate() {
            let row = &qkv[r * 3 * width + which * width..r * 3 * width + (which + 1) * width];
            for head in row.chunks(64) {
                for i in 0..64 {
                    let rotated = if i < 32 { -head[i + 32] } else { head[i - 32] };
                    let slot = i % 32;
                    let (position, f) = if slot < 16 { (h, slot) } else { (w, slot - 16) };
                    let angle = position as f64 * 10000f64.powf(-2.0 * f as f64 / 32.0);
                    out.push(
                        (f64::from(head[i]) * angle.cos() + f64::from(rotated) * angle.sin())
                            as f32,
                    );
                }
            }
        }
    }
    let table = |values: &[f32]| HostArray::f32([rows as i64, 128], values);
    let [expected_q, expected_k] = expected;
    Ok(Case {
        name,
        kernel: kernels::vision_rope(rows as i64, width as i64, numerics)?,
        inputs: vec![
            act_array([rows as i64, 3 * width as i64], &qkv, numerics)?,
            table(&tables[0])?,
            table(&tables[1])?,
            table(&tables[2])?,
        ],
        expected: vec![expected_q, expected_k],
        tolerance: pick_tolerance(numerics, 1e-5, 2e-2),
    })
}

/// `vision_attention` with `count` real rows in segments of `segment`
/// rows: a row attends to the real rows of its own segment.
fn vision_attention_case(
    name: &'static str,
    segment: usize,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let (rows, width, count, hd) = (256usize, 1024usize, 200usize, 64usize);
    let q = as_read(pseudo_random(rows * width, 98, 2.0), numerics);
    let k = as_read(pseudo_random(rows * width, 99, 2.0), numerics);
    let qkv = as_read(pseudo_random(rows * 3 * width, 100, 1.0), numerics);
    let mut out = vec![0.0f32; rows * width];
    for r in 0..rows {
        for h in 0..width / hd {
            let at = |m: &[f32], row: usize, stride: usize, i: usize| {
                f64::from(m[row * stride + h * hd + i])
            };
            // The real rows of the row's segment.
            let keys: Vec<usize> = (0..count).filter(|&j| j / segment == r / segment).collect();
            let scores: Vec<f64> = keys
                .iter()
                .map(|&j| {
                    (0..hd).map(|i| at(&q, r, width, i) * at(&k, j, width, i)).sum::<f64>() / 8.0
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for i in 0..hd {
                let value: f64 = keys
                    .iter()
                    .zip(&weights)
                    .map(|(&j, w)| {
                        w / total * f64::from(qkv[j * 3 * width + 2 * width + h * hd + i])
                    })
                    .sum();
                out[r * width + h * hd + i] = value as f32;
            }
        }
    }
    // Rows past `count` attend to nothing real: only real rows are checked.
    out.truncate(count * width);
    Ok(Case {
        name,
        kernel: kernels::vision_attention(rows as i64, width as i64, numerics)?,
        inputs: vec![
            HostArray::s32([2], &[count as i32, segment as i32])?,
            act_array([rows as i64, width as i64], &q, numerics)?,
            act_array([rows as i64, width as i64], &k, numerics)?,
            act_array([rows as i64, 3 * width as i64], &qkv, numerics)?,
        ],
        expected: vec![out],
        tolerance: pick_tolerance(numerics, 1e-4, 3e-2),
    })
}

fn merge_rows_case(name: &'static str, numerics: Numerics) -> Result<Case, Failure> {
    let (rows, width) = (256usize, 1024usize);
    let x = as_read(pseudo_random(rows * width, 101, 3.0), numerics);
    Ok(Case {
        name,
        kernel: kernels::merge_rows(rows as i64, width as i64, numerics)?,
        inputs: vec![act_array([rows as i64, width as i64], &x, numerics)?],
        // Row-major `[rows, width]` is row-major `[rows / 4, 4 * width]`.
        expected: vec![x],
        tolerance: 0.0,
    })
}

fn insert_rows_case(name: &'static str, numerics: Numerics) -> Result<Case, Failure> {
    let (chunk, width, features) = (128usize, 2048usize, 96usize);
    let (to, from, count) = (40usize, 17usize, 50usize);
    let x = as_read(pseudo_random(chunk * width, 102, 1.0), numerics);
    let f = as_read(pseudo_random(features * width, 103, 1.0), numerics);
    let mut expected = x.clone();
    expected[to * width..(to + count) * width]
        .copy_from_slice(&f[from * width..(from + count) * width]);
    Ok(Case {
        name,
        kernel: kernels::insert_rows(chunk as i64, width as i64, features as i64, numerics)?,
        inputs: vec![
            HostArray::s32([3], &[to as i32, from as i32, count as i32])?,
            act_array([chunk as i64, width as i64], &x, numerics)?,
            act_array([features as i64, width as i64], &f, numerics)?,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

/// `attention_batch`: row `r` is a token at position `positions[r]` of slot
/// `r` of caches of `slot_len` rows per slot, against a host computation of
/// each row on its own.
fn attention_batch_case(
    name: &'static str,
    slots: usize,
    shape: Heads,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let (eps, theta) = (1e-6f32, 1e7f64);
    let (heads, kv_heads) = (shape.attention as usize, shape.attention_kv as usize);
    let (rows, slot_len, hd) = (slots.max(16).next_multiple_of(16), 256usize, 256usize);
    let width = kv_heads * hd;
    // Rows past the slots are padding, at position 0.
    let positions: Vec<usize> =
        (0..rows).map(|r| if r < slots { (r * 37 + 5) % 200 } else { 0 }).collect();
    let (qg_array, qg) = activation(
        [rows as i64, (heads * 2 * hd) as i64],
        pseudo_random(rows * heads * 2 * hd, 110, 2.0),
        numerics,
    )?;
    let (k_array, k) =
        activation([rows as i64, width as i64], pseudo_random(rows * width, 111, 2.0), numerics)?;
    let (v_array, v) =
        activation([rows as i64, width as i64], pseudo_random(rows * width, 112, 1.0), numerics)?;
    let q_norm: Vec<f32> = pseudo_random(hd, 63, 0.5).iter().map(|x| 1.0 + x).collect();
    let k_norm: Vec<f32> = pseudo_random(hd, 64, 0.5).iter().map(|x| 1.0 + x).collect();
    let total = slots * slot_len;
    let cache_dims = [total as i64, width as i64];
    let (k_cache_array, k_cache) =
        activation(cache_dims, pseudo_random(total * width, 113, 1.0), numerics)?;
    let (v_cache_array, v_cache) =
        activation(cache_dims, pseudo_random(total * width, 114, 1.0), numerics)?;
    let (mut new_k, mut new_v) = (k_cache.clone(), v_cache.clone());
    for (r, &position) in positions.iter().enumerate().take(slots) {
        let at = r * slot_len + position;
        for g in 0..kv_heads {
            let base = r * width + g * hd;
            let mut key = head_norm(&k[base..base + hd], &k_norm, f64::from(eps));
            rope(&mut key, position, theta);
            for i in 0..hd {
                new_k[at * width + g * hd + i] = key[i] as f32;
                new_v[at * width + g * hd + i] = v[base + i];
            }
        }
    }
    if numerics == Numerics::Bf16 {
        new_k = round_bf16(&new_k);
    }
    let mut out = vec![0.0f32; slots * heads * hd];
    for r in 0..slots {
        let first = r * slot_len;
        let keys = first..=first + positions[r];
        for h in 0..heads {
            let g = h / (heads / kv_heads);
            let base = r * heads * 2 * hd + h * 2 * hd;
            let mut q = head_norm(&qg[base..base + hd], &q_norm, f64::from(eps));
            rope(&mut q, positions[r], theta);
            let scores: Vec<f64> = keys
                .clone()
                .map(|j| {
                    let key = &new_k[j * width + g * hd..j * width + (g + 1) * hd];
                    q.iter().zip(key).map(|(a, &b)| a * f64::from(b)).sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for i in 0..hd {
                let value: f64 = keys
                    .clone()
                    .zip(&weights)
                    .map(|(j, w)| w / total * f64::from(new_v[j * width + g * hd + i]))
                    .sum();
                let gate = f64::from(qg[base + hd + i]);
                out[r * heads * hd + h * hd + i] = (value / (1.0 + (-gate).exp())) as f32;
            }
        }
    }
    let [cos, sin_lo, sin_hi] = rotation_rows(&positions, theta);
    let rotation = |values: &[f32]| HostArray::f32([rows as i64, 128], values);
    let positions: Vec<i32> = positions.iter().map(|&p| p as i32).collect();
    Ok(Case {
        name,
        kernel: kernels::attention_batch(
            shape,
            rows as i64,
            slots as i64,
            slot_len as i64,
            eps,
            numerics,
        )?,
        inputs: vec![
            HostArray::s32([rows as i64], &positions)?,
            qg_array,
            k_array,
            v_array,
            HostArray::f32([1, hd as i64], &q_norm)?,
            HostArray::f32([1, hd as i64], &k_norm)?,
            rotation(&cos)?,
            rotation(&sin_lo)?,
            rotation(&sin_hi)?,
            k_cache_array,
            v_cache_array,
        ],
        expected: vec![out, new_k, new_v],
        tolerance: pick_tolerance(numerics, 1e-4, 5e-2),
    })
}

/// `delta_batch`: row `r` is one token of the sequence in slot `r`, against
/// the delta rule applied to each row on its own.
fn delta_batch_case(
    name: &'static str,
    slots: usize,
    heads: Heads,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let (rows, hd, conv) =
        (slots.max(16).next_multiple_of(16), 128usize, heads.conv_width() as usize);
    let section = heads.delta_value_width() as usize;
    let read = |values| as_read(values, numerics);
    let tokens: Vec<DeltaInputs> = (0..rows as u64)
        .map(|t| DeltaInputs {
            x: read(pseudo_random(conv, 120 + t, 2.0)),
            z: read(pseudo_random(section, 140 + t, 2.0)),
            b: read(pseudo_random(128, 160 + t, 3.0)),
            a: read(pseudo_random(128, 180 + t, 3.0)),
        })
        .collect();
    let params = DeltaParams {
        taps: (0..4).map(|j| pseudo_random(conv, 40 + j, 0.6)).collect(),
        a_log: pseudo_random(128, 50, 1.5).iter().map(|v| v + 0.5).collect(),
        dt_bias: pseudo_random(128, 51, 1.0),
        norm: pseudo_random(128, 52, 0.5).iter().map(|v| 1.0 + v).collect(),
    };
    let slot_rows = ROWS as usize;
    let mut conv_states = Vec::new();
    let mut new_conv_states = Vec::new();
    let mut memories = Vec::new();
    let mut new_memories = Vec::new();
    let mut out = Vec::new();
    for (r, token) in tokens.iter().enumerate().take(slots) {
        let previous: Vec<Vec<f32>> =
            (0..3).map(|j| read(pseudo_random(conv, 200 + 3 * r as u64 + j, 2.0))).collect();
        let memory = pseudo_random(heads.memory_rows() as usize * hd, 260 + r as u64, 0.3);
        for row in 0..slot_rows {
            conv_states.extend(previous.get(row).cloned().unwrap_or_else(|| vec![0.0; conv]));
        }
        memories.extend_from_slice(&memory);
        let mut conv_rows = previous.clone();
        let mut new_memory = memory.clone();
        out.extend(delta_token(token, &params, &mut conv_rows, &mut new_memory, heads));
        // The step keeps the two older inputs, then the current one below.
        for row in 0..slot_rows {
            new_conv_states.extend(conv_rows[row.min(2)].clone());
        }
        new_memories.extend(new_memory);
    }
    let conv_weight: Vec<f32> = (0..slot_rows)
        .flat_map(|r| if r < 4 { params.taps[r].clone() } else { vec![0.0; conv] })
        .collect();
    let act = |dims: [i64; 2], values: &[f32]| act_array(dims, values, numerics);
    let stacked = |f: &dyn Fn(&DeltaInputs) -> &Vec<f32>| -> Vec<f32> {
        tokens.iter().flat_map(|t| f(t).iter().copied()).collect()
    };
    let (r, n) = (rows as i64, slots as i64);
    Ok(Case {
        name,
        kernel: kernels::delta_batch(heads, r, n, 1e-6, numerics)?,
        inputs: vec![
            act([r, conv as i64], &stacked(&|t| &t.x))?,
            act([r, section as i64], &stacked(&|t| &t.z))?,
            act([r, 128], &stacked(&|t| &t.b))?,
            act([r, 128], &stacked(&|t| &t.a))?,
            HostArray::f32([ROWS, conv as i64], &conv_weight)?,
            HostArray::f32([1, 128], &params.a_log)?,
            HostArray::f32([1, 128], &params.dt_bias)?,
            HostArray::f32([1, 128], &params.norm)?,
            act([n * ROWS, conv as i64], &conv_states)?,
            HostArray::f32([n * heads.memory_rows(), hd as i64], &memories)?,
        ],
        expected: vec![out, new_conv_states, new_memories],
        tolerance: pick_tolerance(numerics, 1e-3, 5e-2),
    })
}

fn copy_into_case(name: &'static str, numerics: Numerics) -> Result<Case, Failure> {
    let (rows, width, slots, slot) = (256usize, 512usize, 4usize, 2usize);
    let source = as_read(pseudo_random(rows * width, 130, 1.0), numerics);
    let target = as_read(pseudo_random(slots * rows * width, 131, 1.0), numerics);
    let mut expected = target.clone();
    expected[slot * rows * width..(slot + 1) * rows * width].copy_from_slice(&source);
    Ok(Case {
        name,
        kernel: kernels::copy_into(
            rows as i64,
            width as i64,
            (slots * rows) as i64,
            numerics.dtype(),
        )?,
        inputs: vec![
            HostArray::s32([1], &[(slot * rows) as i32])?,
            act_array([rows as i64, width as i64], &source, numerics)?,
            act_array([(slots * rows) as i64, width as i64], &target, numerics)?,
        ],
        expected: vec![expected],
        tolerance: 0.0,
    })
}

/// Every case in `f32`, then the `bf16` ones (names ending in `_bf16`).
fn cases() -> Result<Vec<Case>, Failure> {
    use Numerics::{Bf16, F32};
    let rows = ROWS as usize;
    let key = kernels::sample_key(7, 3);
    let gelu = |numerics| kernels::LinearOptions {
        bias: true,
        activation: kernels::Activation::Gelu,
        numerics,
        ..Default::default()
    };
    Ok(vec![
        embed_case("embed", F32)?,
        embed_chunk_case("embed_chunk", F32)?,
        rmsnorm_case("rmsnorm", rows, F32)?,
        rmsnorm_case("rmsnorm_chunk", 128, F32)?,
        linear_case("linear", rows, 2048, 6144, false, F32)?,
        linear_case("linear_residual", rows, 6144, 2048, true, F32)?,
        linear_case("linear_narrow", rows, 2048, 128, false, F32)?,
        linear_case("linear_chunk", 128, 2048, 6144, false, F32)?,
        linear_case("linear_residual_chunk", 128, 6144, 2048, true, F32)?,
        swiglu_case("swiglu", rows, F32)?,
        swiglu_case("swiglu_chunk", 128, F32)?,
        attention_chunk_case("attention_chunk_decode", 16, 512, 300, 1, Q2B, F32)?,
        attention_chunk_case("attention_chunk_prefill", 128, 512, 0, 128, Q2B, F32)?,
        attention_chunk_case("attention_chunk_partial", 128, 512, 128, 37, Q2B, F32)?,
        attention_chunk_case("attention_chunk_two", 16, 512, 141, 2, Q2B, F32)?,
        delta_case("delta_step", Q2B, F32)?,
        delta_chunk_case("delta_chunk_full", 128, false, Q2B, F32)?,
        delta_chunk_case("delta_chunk_partial", 37, false, Q2B, F32)?,
        delta_chunk_case("delta_chunk_two", 2, false, Q2B, F32)?,
        delta_chunk_case("delta_chunk_repeated", 128, true, Q2B, F32)?,
        pick_case("argmax", rows, 248_320, None, F32)?,
        pick_case("argmax_chunk", 128, 24_832, None, F32)?,
        pick_case("sample", rows, 248_320, Some((key, 0.8)), F32)?,
        linear_with_case("linear_bias_gelu", 128, 1024, 4096, gelu(F32))?,
        linear_with_case(
            "linear_precise_tanh",
            256,
            1024,
            4096,
            kernels::LinearOptions {
                bias: true,
                activation: kernels::Activation::GeluTanh,
                precise: true,
                ..Default::default()
            },
        )?,
        linear_with_case(
            "linear_precise_residual",
            256,
            4096,
            1024,
            kernels::LinearOptions {
                bias: true,
                residual: true,
                precise: true,
                ..Default::default()
            },
        )?,
        layernorm_case("layernorm", F32)?,
        vision_rope_case("vision_rope", F32)?,
        vision_attention_case("vision_attention", 200, F32)?,
        vision_attention_case("vision_attention_frames", 64, F32)?,
        merge_rows_case("merge_rows", F32)?,
        insert_rows_case("insert_rows", F32)?,
        // bf16.
        embed_case("embed_bf16", Bf16)?,
        embed_chunk_case("embed_chunk_bf16", Bf16)?,
        rmsnorm_case("rmsnorm_bf16", rows, Bf16)?,
        rmsnorm_case("rmsnorm_chunk_bf16", 128, Bf16)?,
        linear_case("linear_bf16", rows, 2048, 6144, false, Bf16)?,
        linear_case("linear_residual_chunk_bf16", 128, 6144, 2048, true, Bf16)?,
        swiglu_case("swiglu_chunk_bf16", 128, Bf16)?,
        attention_chunk_case("attention_chunk_decode_bf16", 16, 512, 300, 1, Q2B, Bf16)?,
        attention_chunk_case("attention_chunk_prefill_bf16", 128, 512, 0, 128, Q2B, Bf16)?,
        attention_chunk_case("attention_chunk_partial_bf16", 128, 512, 133, 37, Q2B, Bf16)?,
        attention_chunk_case("attention_chunk_two_bf16", 16, 512, 141, 2, Q2B, Bf16)?,
        delta_case("delta_step_bf16", Q2B, Bf16)?,
        delta_chunk_case("delta_chunk_full_bf16", 128, false, Q2B, Bf16)?,
        delta_chunk_case("delta_chunk_partial_bf16", 37, false, Q2B, Bf16)?,
        delta_chunk_case("delta_chunk_repeated_bf16", 128, true, Q2B, Bf16)?,
        pick_case("argmax_bf16", rows, 248_320, None, Bf16)?,
        pick_case("sample_bf16", rows, 248_320, Some((key, 0.8)), Bf16)?,
        linear_with_case("linear_bias_gelu_bf16", 128, 1024, 4096, gelu(Bf16))?,
        layernorm_case("layernorm_bf16", Bf16)?,
        vision_rope_case("vision_rope_bf16", Bf16)?,
        vision_attention_case("vision_attention_frames_bf16", 64, Bf16)?,
        merge_rows_case("merge_rows_bf16", Bf16)?,
        insert_rows_case("insert_rows_bf16", Bf16)?,
        // Continuous batching.
        attention_batch_case("attention_batch", 16, Q2B, F32)?,
        attention_batch_case("attention_batch_bf16", 16, Q2B, Bf16)?,
        attention_batch_case("attention_batch_four_bf16", 4, Q2B, Bf16)?,
        delta_batch_case("delta_batch", 16, Q2B, F32)?,
        delta_batch_case("delta_batch_bf16", 16, Q2B, Bf16)?,
        delta_batch_case("delta_batch_four_bf16", 4, Q2B, Bf16)?,
        attention_batch_case("attention_batch_32", 32, Q2B, F32)?,
        attention_batch_case("attention_batch_32_bf16", 32, Q2B, Bf16)?,
        attention_batch_case("attention_batch_17_bf16", 17, Q2B, Bf16)?,
        delta_batch_case("delta_batch_32", 32, Q2B, F32)?,
        delta_batch_case("delta_batch_32_bf16", 32, Q2B, Bf16)?,
        delta_batch_case("delta_batch_17_bf16", 17, Q2B, Bf16)?,
        pick_case("argmax_32_bf16", 32, 248_320, None, Bf16)?,
        pick_case("sample_32_bf16", 32, 248_320, Some((key, 0.8)), Bf16)?,
        delta_case("delta_step_27b_bf16", Q27B, Bf16)?,
        delta_chunk_case("delta_chunk_27b_bf16", 37, false, Q27B, Bf16)?,
        delta_case("delta_step_shard_bf16", Q27B_SHARD, Bf16)?,
        delta_chunk_case("delta_chunk_shard_bf16", 128, true, Q27B_SHARD, Bf16)?,
        delta_batch_case("delta_batch_27b_bf16", 4, Q27B, Bf16)?,
        attention_chunk_case("attention_chunk_decode_27b_bf16", 16, 512, 300, 1, Q27B, Bf16)?,
        attention_chunk_case("attention_chunk_partial_27b_bf16", 128, 512, 133, 37, Q27B, Bf16)?,
        attention_chunk_case("attention_chunk_shard_bf16", 16, 512, 141, 2, Q27B_SHARD, Bf16)?,
        attention_batch_case("attention_batch_27b_bf16", 4, Q27B, Bf16)?,
        // Each of eight cores of Qwen3.8-27B, with 16 slots.
        attention_batch_case("attention_batch_shard_bf16", 16, Q27B_SHARD, Bf16)?,
        delta_batch_case("delta_batch_shard_bf16", 16, Q27B_SHARD, Bf16)?,
        linear_int4_case("linear_int4", rows, 2048, 6144, (32, DType::F32), false, F32)?,
        linear_int4_case("linear_int4_bf16", rows, 2048, 6144, (32, DType::F32), false, Bf16)?,
        linear_int4_case(
            "linear_int4_residual_bf16",
            rows,
            6144,
            2048,
            (32, DType::F32),
            true,
            Bf16,
        )?,
        linear_int4_case("linear_int4_chunk_bf16", 128, 2048, 2048, (32, DType::F32), true, Bf16)?,
        // Qwen3.8-27B: 5120 inputs, 17408 for the down projection, groups of
        // 128, `bf16` scales.
        linear_int4_case(
            "linear_int4_wide_bf16",
            rows,
            5120,
            1024,
            (128, DType::BF16),
            false,
            Bf16,
        )?,
        linear_int4_case(
            "linear_int4_deep_bf16",
            rows,
            17408,
            512,
            (128, DType::BF16),
            true,
            Bf16,
        )?,
        linear_int4_case(
            "linear_int4_wide_chunk_bf16",
            128,
            5120,
            512,
            (128, DType::BF16),
            false,
            Bf16,
        )?,
        swiglu_int4_case("swiglu_int4_bf16", rows, Bf16)?,
        swiglu_int4_case("swiglu_int4_chunk_bf16", 128, Bf16)?,
        copy_into_case("copy_into_bf16", Bf16)?,
        // One of eight cores of Qwen3.8-27B: the output projections of the
        // attention (768 inputs of 6144) and of the MLP (2176 of 17408), and
        // the logits of 248832 tokens (248320 padded).
        partial_case("linear_partial_bf16", rows, 768, 5120, None, Bf16)?,
        partial_case("linear_partial_chunk_bf16", 128, 2176, 5120, None, Bf16)?,
        partial_case("linear_int4_partial_bf16", rows, 768, 5120, Some((128, DType::BF16)), Bf16)?,
        partial_case(
            "linear_int4_partial_deep_bf16",
            rows,
            2176,
            5120,
            Some((128, DType::BF16)),
            Bf16,
        )?,
        partial_case(
            "linear_int4_partial_chunk_bf16",
            128,
            768,
            5120,
            Some((128, DType::BF16)),
            Bf16,
        )?,
        // Qwen3.5-2B on eight cores: groups of 32, `f32` scales.
        partial_case("linear_int4_partial_2b", rows, 256, 2048, Some((32, DType::F32)), F32)?,
        pick_shard_case("pick_shard_bf16", rows, 31_104, 30_592, 7, Bf16)?,
        pick_shard_case("pick_shard", rows, 31_104, 31_104, 2, F32)?,
        merge_picks_case("merge_picks", rows, 8)?,
        sum_parts_case("sum_parts_bf16", 8, rows, 5120, Bf16)?,
        sum_parts_case("sum_parts_chunk_bf16", 8, 128, 5120, Bf16)?,
        sum_parts_case("sum_parts", 4, rows, 2048, F32)?,
    ])
}

/// Mean time of `reps` back-to-back runs of the kernel of `case` on inputs
/// that stay on the device, the last run waited for. A PJRT execution costs
/// about 110 us of this; compare the same case before and after a change.
fn bench_case(runtime: &Runtime, case: &Case, reps: usize) -> Result<f64, Failure> {
    let compiled = runtime.compile(&case.kernel)?;
    let inputs: Vec<_> =
        case.inputs.iter().map(|input| runtime.upload(input)).collect::<Result<_, _>>()?;
    let refs: Vec<_> = inputs.iter().collect();
    for _ in 0..5 {
        compiled.run_device(&refs)?;
    }
    let start = std::time::Instant::now();
    let mut last = None;
    for _ in 0..reps {
        last = Some(compiled.run_device(&refs)?);
    }
    if let Some(outputs) = last {
        outputs.first().ok_or("no output")?.to_host()?;
    }
    Ok(start.elapsed().as_secs_f64() * 1e6 / reps as f64)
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

/// The megakernel of Qwen3.5-2B (`tests/data/config.json`), for 1024
/// positions.
fn mega_shape() -> Result<kernels::MegaShape, Failure> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    let c = Config::from_dir(&dir)?;
    Ok(kernels::MegaShape {
        layers: c.layer_kinds.clone(),
        heads: c.heads(),
        hidden: c.hidden_size as i64,
        intermediate: c.intermediate_size as i64,
        vocab: c.vocab_size as i64,
        max_len: 1024,
        slots: kernels::MEGA_SLOTS,
        eps: c.rms_norm_eps,
    })
}

fn main() -> Result<ExitCode, Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("emit-passes") {
        let (Some(config), Some(dir)) = (args.get(1), args.get(2)) else {
            return Err("emit-passes needs a config directory and an output directory".into());
        };
        let config = Config::from_dir(Path::new(config))?;
        // A context of 1024 tokens, with the multi-token head; `bf16`
        // projections, then int4 ones as the GPTQ (groups of 32, `f16` scales
        // widened to `f32`) and compressed-tensors (groups of 128, `bf16`)
        // checkpoints store them; on one core, then split over eight, the
        // parts added up by `sum_parts` or by remote-DMA kernels.
        let formats = [
            ("", None, 1, CoreSum::Ordered),
            ("int4_", Some((32, DType::F32)), 1, CoreSum::Ordered),
            ("int4_g128_", Some((128, DType::BF16)), 1, CoreSum::Ordered),
            ("cores8_", None, 8, CoreSum::Ordered),
            ("cores8_int4_g128_", Some((128, DType::BF16)), 8, CoreSum::Ordered),
            ("cores8_rdma_", None, 8, CoreSum::Rdma),
        ];
        for (prefix, int4, cores, sum) in formats {
            let passes =
                qwen35::programs(&config, 1024, Numerics::default(), true, int4, cores, sum)?;
            for (name, text) in passes {
                let path = Path::new(dir).join(format!("{prefix}{name}.hlo.mlir"));
                std::fs::write(path, text)?;
            }
        }
        return Ok(ExitCode::SUCCESS);
    }
    let cases = cases()?;
    match args.first().map(String::as_str) {
        Some("emit") => {
            let dir = Path::new(args.get(1).ok_or("emit needs a directory")?);
            for case in &cases {
                let lowered = lower(&case.kernel, ExportOptions::default())?;
                std::fs::write(dir.join(format!("{}.mlir", case.name)), lowered.mosaic)?;
            }
            // The megakernel has no host reference: it is checked against the
            // passes by `serve --mega`.
            let mega = kernels::decode_step(&mega_shape()?, Numerics::default())?;
            let lowered = lower(&mega, ExportOptions::default())?;
            std::fs::write(dir.join("decode_step.mlir"), lowered.mosaic)?;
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
        Some("bench") => {
            let runtime = Runtime::from_env()?;
            let mut names = Vec::new();
            let mut reps = 200;
            let mut rest = args[1..].iter();
            while let Some(arg) = rest.next() {
                if arg == "--reps" {
                    reps = rest.next().ok_or("--reps needs a count")?.parse()?;
                } else {
                    names.push(arg.as_str());
                }
            }
            for case in cases.iter().filter(|c| names.contains(&c.name)) {
                println!("{}: {:.1} us per run ({reps} runs)", case.name, bench_case(&runtime, case, reps)?);
            }
            Ok(ExitCode::SUCCESS)
        }
        _ => {
            Err("usage: kernel_check emit DIR | emit-passes CONFIG_DIR DIR | run [NAME...] | bench [--reps N] NAME...".into())
        }
    }
}
