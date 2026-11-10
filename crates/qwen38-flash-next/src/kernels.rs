//! Flash-Next authoring: gated residuals, PLE, QSA preparation and sparse reads.
//! These builders do not load a TPU or depend on another model crate.
use tpu_kernel::{
    Comparison, DType, DotOptions, Grid, IndexMap, Ix, Kernel, KernelBuilder, KernelError,
    OperandSpec, ScratchSpec, Tile,
};
use tpu_transformer_kernels::{Numerics, ROWS};
use tpu_types::spec;

mod sparse;
pub use sparse::{kv_gather, kv_gather_int4, sparse_attention};

type KResult<T> = Result<T, KernelError>;
fn act(n: Numerics, w: i64) -> OperandSpec {
    OperandSpec::vmem(n.spec([ROWS, w]))
}
fn rounded(k: &mut KernelBuilder<'_>, x: Tile, n: Numerics) -> KResult<Tile> {
    let x = k.cast(x, n.dtype())?;
    k.cast(x, DType::F32)
}
fn float(k: &mut KernelBuilder<'_>, r: &tpu_kernel::Ref) -> KResult<Tile> {
    let x = k.load(r)?;
    k.cast(x, DType::F32)
}
fn sigmoid(k: &mut KernelBuilder<'_>, x: Tile) -> KResult<Tile> {
    let a = k.neg(x)?;
    let a = k.exp(a)?;
    let one = k.splat(1., a)?;
    let a = k.add(a, one)?;
    k.div(one, a)
}
fn silu(k: &mut KernelBuilder<'_>, x: Tile) -> KResult<Tile> {
    let s = sigmoid(k, x)?;
    k.mul(x, s)
}
fn norm(k: &mut KernelBuilder<'_>, x: Tile, gamma: Tile, eps: f32, n: Numerics) -> KResult<Tile> {
    let dims = k.dims(x);
    let sq = k.mul(x, x)?;
    let sum = k.reduce_sum(sq, 1)?;
    let w = k.splat(dims[1] as f64, sum)?;
    let mean = k.div(sum, w)?;
    let e = k.splat(eps as f64, mean)?;
    let var = k.add(mean, e)?;
    let inv = k.rsqrt(var)?;
    let inv = k.broadcast_to(inv, &dims)?;
    let y = k.mul(x, inv)?;
    let gamma = k.broadcast_to(gamma, &dims)?;
    let y = k.mul(y, gamma)?;
    rounded(k, y, n)
}
fn rotate(
    k: &mut KernelBuilder<'_>,
    x: Tile,
    cos: Tile,
    sin: Tile,
    rot: i64,
    n: Numerics,
) -> KResult<Tile> {
    let dims = k.dims(x);
    let half = rot / 2;
    let c = k.slice(cos, &[0, 0], &[1, half])?;
    let s = k.slice(sin, &[0, 0], &[1, half])?;
    let c = k.broadcast_to(c, &[ROWS, half])?;
    let s = k.broadcast_to(s, &[ROWS, half])?;
    let lo = k.slice(x, &[0, 0], &[ROWS, half])?;
    let hi = k.slice(x, &[0, half], &[ROWS, half])?;
    let a = k.mul(lo, c)?;
    let a = rounded(k, a, n)?;
    let b = k.mul(hi, s)?;
    let b = rounded(k, b, n)?;
    let low = k.sub(a, b)?;
    let low = rounded(k, low, n)?;
    let a = k.mul(hi, c)?;
    let a = rounded(k, a, n)?;
    let b = k.mul(lo, s)?;
    let b = rounded(k, b, n)?;
    let high = k.add(a, b)?;
    let high = rounded(k, high, n)?;
    let mut parts = vec![low, high];
    if dims[1] > rot {
        parts.push(k.slice(x, &[0, rot], &[ROWS, dims[1] - rot])?);
    }
    k.concatenate(&parts, 1)
}
/// Elementwise activation used between checkpoint projections.
#[derive(Clone, Copy, Debug)]
pub enum Unary {
    /// SiLU after division by the residual branch count.
    ScaledSilu(f32),
    /// Elementwise product of two activation arrays.
    Product,
    /// Elementwise sum of two activation arrays.
    Add,
}
/// Unary/binary activation, preserving checkpoint dtype boundaries.
pub fn elementwise(width: i64, op: Unary, n: Numerics) -> KResult<Kernel> {
    let mut d = Kernel::builder("flash_elementwise").input(act(n, width));
    if matches!(op, Unary::Product | Unary::Add) {
        d = d.input(act(n, width));
    }
    d.output(act(n, width)).build(move |k, a| {
        let x = float(k, &a.input(0)?)?;
        let y = match op {
            Unary::ScaledSilu(divisor) => {
                let d = k.splat(divisor as f64, x)?;
                let x = k.div(x, d)?;
                let x = rounded(k, x, n)?;
                silu(k, x)?
            }
            Unary::Product => {
                let y = float(k, &a.input(1)?)?;
                k.mul(x, y)?
            }
            Unary::Add => {
                let y = float(k, &a.input(1)?)?;
                k.add(x, y)?
            }
        };
        let y = k.cast(y, n.dtype())?;
        k.store(&a.output(0)?, y)
    })
}
/// Pads or trims activation columns. New columns are zero, never repeated.
pub fn resize(input: i64, output: i64, n: Numerics) -> KResult<Kernel> {
    Kernel::builder("flash_resize").input(act(n, input)).output(act(n, output)).build(
        move |k, a| {
            let x = k.load(&a.input(0)?)?;
            let y = if input >= output {
                k.slice(x, &[0, 0], &[ROWS, output])?
            } else {
                let z = k.full(&[ROWS, output - input], n.dtype(), 0.)?;
                k.concatenate(&[x, z], 1)?
            };
            k.store(&a.output(0)?, y)
        },
    )
}
/// Grouped zero-centered RMSNorm. The host supplies the saved weight plus one.
pub fn group_norm(groups: i64, width: i64, eps: f32, n: Numerics) -> KResult<Kernel> {
    Kernel::builder("flash_group_norm")
        .input(act(n, groups * width))
        .input(OperandSpec::vmem(spec::f32([1, groups * width])))
        .output(act(n, groups * width))
        .build(move |k, a| {
            let x = float(k, &a.input(0)?)?;
            let g = k.load(&a.input(1)?)?;
            let mut ys = Vec::new();
            for i in 0..groups {
                let x = k.slice(x, &[0, i * width], &[ROWS, width])?;
                let gamma = k.slice(g, &[0, i * width], &[1, width])?;
                ys.push(norm(k, x, gamma, eps, n)?);
            }
            let y = k.concatenate(&ys, 1)?;
            let y = k.cast(y, n.dtype())?;
            k.store(&a.output(0)?, y)
        })
}
/// Sigmoid read gates followed by the mean over residual branches.
pub fn residual_mix(branches: i64, h: i64, n: Numerics) -> KResult<Kernel> {
    Kernel::builder("flash_residual_mix")
        .input(act(n, branches * h))
        .input(act(n, branches * h))
        .output(act(n, h))
        .build(move |k, a| {
            let x = float(k, &a.input(0)?)?;
            let logits = float(k, &a.input(1)?)?;
            let mut sum = k.full(&[ROWS, h], DType::F32, 0.)?;
            for i in 0..branches {
                let x = k.slice(x, &[0, i * h], &[ROWS, h])?;
                let g = k.slice(logits, &[0, i * h], &[ROWS, h])?;
                let g = sigmoid(k, g)?;
                let g = rounded(k, g, n)?;
                let part = k.mul(x, g)?;
                let part = rounded(k, part, n)?;
                sum = k.add(sum, part)?;
            }
            let b = k.splat(branches as f64, sum)?;
            let y = k.div(sum, b)?;
            let y = k.cast(y, n.dtype())?;
            k.store(&a.output(0)?, y)
        })
}
/// Injects a block result into every stream with 2*sigmoid(logits/branches).
pub fn residual_inject(branches: i64, h: i64, n: Numerics) -> KResult<Kernel> {
    Kernel::builder("flash_residual_inject")
        .input(act(n, branches * h))
        .input(act(n, h))
        .input(act(n, 128))
        .output(act(n, branches * h))
        .build(move |k, a| {
            let x = float(k, &a.input(0)?)?;
            let y = float(k, &a.input(1)?)?;
            let g = float(k, &a.input(2)?)?;
            let mut parts = Vec::new();
            for i in 0..branches {
                let gate = k.slice(g, &[0, i], &[ROWS, 1])?;
                let divisor = k.splat(branches as f64, gate)?;
                let gate = k.div(gate, divisor)?;
                let gate = rounded(k, gate, n)?;
                let gate = sigmoid(k, gate)?;
                let gate = rounded(k, gate, n)?;
                let two = k.splat(2., gate)?;
                let gate = k.mul(gate, two)?;
                let gate = rounded(k, gate, n)?;
                let gate = k.broadcast_to(gate, &[ROWS, h])?;
                let v = k.mul(y, gate)?;
                let v = rounded(k, v, n)?;
                let old = k.slice(x, &[0, i * h], &[ROWS, h])?;
                let v = k.add(old, v)?;
                parts.push(rounded(k, v, n)?);
            }
            let out = k.concatenate(&parts, 1)?;
            let out = k.cast(out, n.dtype())?;
            k.store(&a.output(0)?, out)
        })
}
/// Shared-expert sigmoid gate (first logit) and weighted expert accumulation.
pub fn weighted_add(h: i64, shared_gate: bool, n: Numerics) -> KResult<Kernel> {
    let mut d = Kernel::builder("flash_weighted_add").input(act(n, h)).input(act(n, h));
    d = d.input(if shared_gate { act(n, 128) } else { OperandSpec::vmem(spec::f32([1, 128])) });
    d.output(act(n, h)).build(move |k, a| {
        let acc = float(k, &a.input(0)?)?;
        let x = float(k, &a.input(1)?)?;
        let factor = if shared_gate {
            let g = float(k, &a.input(2)?)?;
            let g = k.slice(g, &[0, 0], &[ROWS, 1])?;
            let g = sigmoid(k, g)?;
            let g = rounded(k, g, n)?;
            k.broadcast_to(g, &[ROWS, h])?
        } else {
            let g = k.load(&a.input(2)?)?;
            let g = k.slice(g, &[0, 0], &[1, 1])?;
            k.broadcast_to(g, &[ROWS, h])?
        };
        let part = k.mul(x, factor)?;
        let part = rounded(k, part, n)?;
        let y = k.add(acc, part)?;
        let y = k.cast(y, n.dtype())?;
        k.store(&a.output(0)?, y)
    })
}
/// PLE query/key signed-square-root gates, one per residual branch.
pub fn ple_gate(branches: i64, h: i64, n: Numerics) -> KResult<Kernel> {
    Kernel::builder("flash_ple_gate")
        .input(act(n, branches * h))
        .input(act(n, branches * h))
        .input(act(n, h))
        .output(act(n, branches * h))
        .build(move |k, a| {
            let key = float(k, &a.input(0)?)?;
            let query = float(k, &a.input(1)?)?;
            let value = float(k, &a.input(2)?)?;
            let mut parts = Vec::new();
            for i in 0..branches {
                let key = k.slice(key, &[0, i * h], &[ROWS, h])?;
                let query = k.slice(query, &[0, i * h], &[ROWS, h])?;
                let prod = k.mul(key, query)?;
                let prod = rounded(k, prod, n)?;
                let dot = k.reduce_sum(prod, 1)?;
                let dot = rounded(k, dot, n)?;
                let scale = k.splat((h as f64).sqrt(), dot)?;
                let dot = k.div(dot, scale)?;
                let dot = rounded(k, dot, n)?;
                let abs = k.abs(dot)?;
                let floor = k.splat(1e-6, abs)?;
                let abs = k.max(abs, floor)?;
                let abs = rounded(k, abs, n)?;
                let root = k.sqrt(abs)?;
                let root = rounded(k, root, n)?;
                let zero = k.splat(0., dot)?;
                let pos = k.compare_tiles(dot, Comparison::Gt, zero)?;
                let neg = k.compare_tiles(dot, Comparison::Lt, zero)?;
                let minus = k.neg(root)?;
                let signed = k.select_tiles(neg, minus, zero)?;
                let signed = k.select_tiles(pos, root, signed)?;
                let g = sigmoid(k, signed)?;
                let g = rounded(k, g, n)?;
                let g = k.broadcast_to(g, &[ROWS, h])?;
                let out = k.mul(g, value)?;
                parts.push(rounded(k, out, n)?);
            }
            let y = k.concatenate(&parts, 1)?;
            let y = k.cast(y, n.dtype())?;
            k.store(&a.output(0)?, y)
        })
}
/// Dilated PLE convolution and its incremental normalized-input history.
pub fn ple_conv(width: i64, taps: i64, dilation: i64, n: Numerics) -> KResult<Kernel> {
    let history = (taps - 1) * dilation;
    if history >= ROWS {
        return Err(KernelError::Shape("PLE history exceeds its 16-row state".into()));
    }
    Kernel::builder("flash_ple_conv")
        .input(act(n, width))
        .input(act(n, width))
        .input(act(n, width))
        .input(OperandSpec::vmem(spec::f32([ROWS, width])))
        .output(act(n, width))
        .output(act(n, width))
        .build(move |k, a| {
            let gated = float(k, &a.input(0)?)?;
            let current = float(k, &a.input(1)?)?;
            let state = float(k, &a.input(2)?)?;
            let weights = k.load(&a.input(3)?)?;
            let mut sum = k.full(&[ROWS, width], DType::F32, 0.)?;
            for j in 0..taps {
                let input = if j == taps - 1 {
                    current
                } else {
                    let row = history - (taps - 1 - j) * dilation;
                    let x = k.slice(state, &[row, 0], &[1, width])?;
                    k.broadcast_to(x, &[ROWS, width])?
                };
                let w = k.slice(weights, &[j, 0], &[1, width])?;
                let w = k.broadcast_to(w, &[ROWS, width])?;
                let p = k.mul(input, w)?;
                sum = k.add(sum, p)?;
            }
            let sum = rounded(k, sum, n)?;
            let conv = silu(k, sum)?;
            let conv = rounded(k, conv, n)?;
            let out = k.add(gated, conv)?;
            let out = k.cast(out, n.dtype())?;
            k.store(&a.output(0)?, out)?;
            let mut rows = Vec::new();
            for r in 0..ROWS {
                rows.push(if r < history - 1 {
                    k.slice(state, &[r + 1, 0], &[1, width])?
                } else {
                    k.slice(current, &[0, 0], &[1, width])?
                });
            }
            let state = k.concatenate(&rows, 0)?;
            let state = k.cast(state, n.dtype())?;
            k.store(&a.output(1)?, state)
        })
}
/// Normalizes and rotates main queries/keys and indexer queries. Outputs
/// mirrored K/V and raw index-key outputs repeat the single live token on
/// 16 rows for the TPU bf16 layout. The host mirror consumes row zero.
#[allow(clippy::too_many_arguments)] // Separate main-attention and indexer head geometry.
pub fn qsa_prepare(
    heads: i64,
    kv: i64,
    hd: i64,
    ih: i64,
    id: i64,
    rot: i64,
    eps: f32,
    n: Numerics,
) -> KResult<Kernel> {
    let mut d = Kernel::builder("flash_qsa_prepare")
        .input(act(n, 2 * heads * hd))
        .input(act(n, kv * hd))
        .input(act(n, kv * hd))
        .input(act(n, (ih + 1) * id));
    for w in [hd, hd, id, 128, 128] {
        d = d.input(OperandSpec::vmem(spec::f32([1, w])));
    }
    d.output(act(n, heads * hd))
        .output(act(n, heads * hd))
        .output(act(n, ih * id))
        .output(act(n, kv * hd))
        .output(act(n, kv * hd))
        .output(act(n, id))
        .build(move |k, a| {
            let qg = float(k, &a.input(0)?)?;
            let keys = float(k, &a.input(1)?)?;
            let values = k.load(&a.input(2)?)?;
            let iqk = float(k, &a.input(3)?)?;
            let qn = k.load(&a.input(4)?)?;
            let kn = k.load(&a.input(5)?)?;
            let iqn = k.load(&a.input(6)?)?;
            let cos = k.load(&a.input(7)?)?;
            let sin = k.load(&a.input(8)?)?;
            let mut queries = Vec::new();
            let mut gates = Vec::new();
            for h in 0..heads {
                let q = k.slice(qg, &[0, h * 2 * hd], &[ROWS, hd])?;
                let q = norm(k, q, qn, eps, n)?;
                queries.push(rotate(k, q, cos, sin, rot, n)?);
                gates.push(k.slice(qg, &[0, h * 2 * hd + hd], &[ROWS, hd])?);
            }
            let mut normalized = Vec::new();
            for h in 0..kv {
                let x = k.slice(keys, &[0, h * hd], &[ROWS, hd])?;
                let x = norm(k, x, kn, eps, n)?;
                normalized.push(rotate(k, x, cos, sin, rot, n)?);
            }
            let mut iq = Vec::new();
            for h in 0..ih {
                let x = k.slice(iqk, &[0, h * id], &[ROWS, id])?;
                let x = norm(k, x, iqn, eps, n)?;
                iq.push(rotate(k, x, cos, sin, rot, n)?);
            }
            for (o, parts) in [(0, queries), (1, gates), (2, iq)] {
                let x = k.concatenate(&parts, 1)?;
                let x = k.cast(x, n.dtype())?;
                k.store(&a.output(o)?, x)?;
            }
            let keys = k.concatenate(&normalized, 1)?;
            let keys = k.cast(keys, n.dtype())?;
            k.store(&a.output(3)?, keys)?;
            k.store(&a.output(4)?, values)?;
            let raw = k.slice(iqk, &[0, ih * id], &[ROWS, id])?;
            let raw = k.cast(raw, n.dtype())?;
            k.store(&a.output(5)?, raw)
        })
}
/// Compresses one complete native index block, normalizes and rotates it at
/// its first token position. Raw index keys occupy the leading ratio rows.
pub fn qsa_compress(dim: i64, ratio: i64, rot: i64, eps: f32, n: Numerics) -> KResult<Kernel> {
    if ratio > ROWS {
        return Err(KernelError::Shape("QSA compression exceeds staging rows".into()));
    }
    Kernel::builder("flash_qsa_compress")
        .input(act(n, dim))
        .input(OperandSpec::vmem(spec::f32([1, dim])))
        .input(OperandSpec::vmem(spec::f32([1, 128])))
        .input(OperandSpec::vmem(spec::f32([1, 128])))
        .output(act(n, dim))
        .build(move |k, a| {
            let raw = float(k, &a.input(0)?)?;
            let mut sum = k.full(&[1, dim], DType::F32, 0.)?;
            for row in 0..ratio {
                let x = k.slice(raw, &[row, 0], &[1, dim])?;
                sum = k.add(sum, x)?;
            }
            let count = k.splat(ratio as f64, sum)?;
            let mean = k.div(sum, count)?;
            let mean = rounded(k, mean, n)?;
            let mean = k.broadcast_to(mean, &[ROWS, dim])?;
            let scale = k.load(&a.input(1)?)?;
            let x = norm(k, mean, scale, eps, n)?;
            let c = k.load(&a.input(2)?)?;
            let s = k.load(&a.input(3)?)?;
            let x = rotate(k, x, c, s, rot, n)?;
            let x = k.cast(x, n.dtype())?;
            k.store(&a.output(0)?, x)
        })
}
/// Writes one index-key row into a donated HBM array.
pub fn index_write(dim: i64, blocks: i64, n: Numerics) -> KResult<Kernel> {
    Kernel::builder("flash_index_write")
        .scalar_prefetch(spec::s32([1]))
        .input(OperandSpec::hbm(n.spec([ROWS, dim])))
        .input(OperandSpec::hbm(n.spec([blocks, dim])))
        .output(OperandSpec::hbm(n.spec([blocks, dim])))
        .alias(1, 0)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |k, a| {
            let pos = k.smem_load(&a.prefetch(0)?, &[0.into()])?;
            let pos = k.multiple_of(pos, 1);
            let sem = a.take_semaphore(0)?;
            let d = k.copy_hbm(
                a.hbm_input(0)?.at([Ix::ds(0, 1), Ix::All]),
                a.hbm_output(0)?.at([Ix::ds(pos, 1), Ix::All]),
                sem,
            )?;
            let _ = k.wait_hbm(d);
            Ok(())
        })
}
/// Aggregate rectified index-head scores on TPU; only one row is returned
/// for host top-k. Invalid future index blocks are masked before readback.
pub fn qsa_scores(heads: i64, dim: i64, blocks: i64, active: i64, n: Numerics) -> KResult<Kernel> {
    if active <= 0 || active > blocks || active % 128 != 0 {
        return Err(KernelError::Shape("invalid active QSA index size".into()));
    }
    Kernel::builder("flash_qsa_scores")
        .grid(Grid::new([active / 128]))
        .scalar_prefetch(spec::s32([1]))
        .input(act(n, heads * dim))
        .input(OperandSpec::blocked(
            n.spec([blocks, dim]),
            [128, dim],
            IndexMap::new(|b, g| Ok(vec![g[0], b.constant(0)])),
        ))
        .output(OperandSpec::blocked(
            spec::f32([1, active]),
            [1, 128],
            IndexMap::new(|b, g| Ok(vec![b.constant(0), g[0]])),
        ))
        .build(move |k, a| {
            let q = k.load(&a.input(0)?)?;
            let keys = k.load(&a.input(1)?)?;
            let mut total = k.full(&[ROWS, 128], DType::F32, 0.)?;
            for h in 0..heads {
                let q = k.slice(q, &[0, h * dim], &[ROWS, dim])?;
                let score = k.dot_with(
                    q,
                    keys,
                    DotOptions {
                        transpose_rhs: true,
                        precision: n.precision(),
                        ..Default::default()
                    },
                )?;
                let zero = k.splat(0., score)?;
                let score = k.max(score, zero)?;
                total = k.add(total, score)?;
            }
            let divisor = k.splat((dim as f64).sqrt(), total)?;
            let total = k.div(total, divisor)?;
            let valid = k.smem_load(&a.prefetch(0)?, &[0.into()])?;
            let grid = k.program_id(0)?;
            let offset = k.imul(grid, 128);
            let cols = k.iota(&[ROWS, 128], 1)?;
            let off = k.broadcast(offset, cols)?;
            let cols = k.add(cols, off)?;
            let valid = k.broadcast(valid, cols)?;
            let inside = k.compare_tiles(cols, Comparison::Lt, valid)?;
            let floor = k.splat(f64::NEG_INFINITY, total)?;
            let total = k.select_tiles(inside, total, floor)?;
            let row = k.slice(total, &[0, 0], &[1, 128])?;
            k.store(&a.output(0)?, row)
        })
}
#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn qsa_kernels_build_for_bounded_scores_and_cached_int4_pages() {
        let scores = qsa_scores(8, 128, 1024, 128, Numerics::Bf16).unwrap();
        assert_eq!(scores.outputs()[0].array.dims, [1, 128]);
        tpu_runtime::lower(&scores, Default::default()).unwrap();
        let gather = kv_gather_int4(512, 129, 16, 1152, 2048).unwrap();
        tpu_runtime::lower(&gather, Default::default()).unwrap();
        assert!(qsa_scores(8, 128, 1024, 129, Numerics::Bf16).is_err());
    }
}
