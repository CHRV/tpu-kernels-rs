//! Flash-Next authoring: gated residuals, PLE, QSA preparation and sparse reads.
//! These builders do not load a TPU or depend on another model crate.
use tpu_kernel::{
    CmpIPredicate, Comparison, DType, DotOptions, Grid, IndexMap, Ix, Kernel, KernelBuilder,
    KernelError, OperandSpec, ScratchSpec, Tile,
};
use tpu_transformer_kernels::{Numerics, ROWS};
use tpu_types::spec;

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
/// Gathers contiguous QSA compression groups and a partial tail from hot
/// HBM into donated, initially-zero staging arrays. No RAM history is read.
pub fn kv_gather(
    width: i64,
    hot_rows: i64,
    limit: i64,
    ratio: i64,
    n: Numerics,
) -> KResult<Kernel> {
    let mut d = Kernel::builder("flash_kv_gather")
        .scalar_prefetch(spec::s32([1 + limit / ratio]))
        .input(OperandSpec::hbm(n.spec([hot_rows, width])))
        .input(OperandSpec::hbm(n.spec([hot_rows, width])))
        .input(OperandSpec::hbm(n.spec([limit, width])))
        .input(OperandSpec::hbm(n.spec([limit, width])))
        .output(OperandSpec::hbm(n.spec([limit, width])))
        .output(OperandSpec::hbm(n.spec([limit, width])))
        .alias(2, 0)
        .alias(3, 1);
    for _ in 0..ratio {
        d = d.scratch(ScratchSpec::DmaSemaphore);
    }
    d.build(move |k, a| {
        let pref = a.prefetch(0)?;
        let count = k.smem_load(&pref, &[0.into()])?;
        let groups = k.idiv(count, ratio as i32);
        let tail = k.irem(count, ratio as i32);
        let keys = a.hbm_input(0)?;
        let values = a.hbm_input(1)?;
        let outk = a.hbm_output(0)?;
        let outv = a.hbm_output(1)?;
        let sem = a.take_semaphore(0)?;
        k.fori_loop_dynamic(0, groups, 1, (), |k, i, ()| {
            let at = k.iadd(i, 1);
            let source = k.smem_load(&pref, &[at.into()])?;
            let source = k.multiple_of(source, 1);
            let dest = k.imul(i, ratio as i32);
            let dest = k.multiple_of(dest, 1);
            let from = [Ix::ds(source, ratio), Ix::All];
            let to = [Ix::ds(dest, ratio), Ix::All];
            let d = k.copy_hbm(keys.at(from), outk.at(to), sem)?;
            let sem = k.wait_hbm(d);
            let d = k.copy_hbm(values.at(from), outv.at(to), sem)?;
            let _ = k.wait_hbm(d);
            Ok(())
        })?;
        let at = k.iadd(groups, 1);
        let dest = k.imul(groups, ratio as i32);
        for j in 0..ratio - 1 {
            let sem = a.take_semaphore((j + 1) as usize)?;
            let yes = k.compare(tail, CmpIPredicate::Sgt, j as i32);
            k.when(yes, |k| {
                let source = k.smem_load(&pref, &[at.into()])?;
                let src = k.iadd(source, j as i32);
                let src = k.multiple_of(src, 1);
                let dst = k.iadd(dest, j as i32);
                let dst = k.multiple_of(dst, 1);
                let from = [Ix::ds(src, 1), Ix::All];
                let to = [Ix::ds(dst, 1), Ix::All];
                let d = k.copy_hbm(keys.at(from), outk.at(to), sem)?;
                let sem = k.wait_hbm(d);
                let d = k.copy_hbm(values.at(from), outv.at(to), sem)?;
                let _ = k.wait_hbm(d);
                Ok(())
            })?;
        }
        Ok(())
    })
}
/// Gathers selected int4 KV rows from page-packed HBM and dequantizes only
/// those rows into donated bf16 attention staging. Scale groups are 128
/// channels; page words contain packed row words followed by row scale bits.
pub fn kv_gather_int4(
    width: i64,
    pages: i64,
    page_rows: i64,
    page_words: i64,
    limit: i64,
) -> KResult<Kernel> {
    if width <= 0
        || width % 128 != 0
        || width > i32::MAX as i64
        || pages <= 0
        || page_rows <= 0
        || page_rows % 16 != 0
        || pages.checked_mul(page_rows).is_none_or(|n| n > i32::MAX as i64)
        || page_words > i32::MAX as i64
        || page_words < page_rows * (width / 8 + width / 128)
        || page_words % 128 != 0
        || limit <= 0
        || limit > i32::MAX as i64
        || limit % 128 != 0
    {
        return Err(KernelError::Shape("invalid int4 gather layout".into()));
    }
    let hot = || OperandSpec::hbm(spec::s32([pages, page_words]));
    let staging = || OperandSpec::hbm(spec::bf16([limit, width]));
    Kernel::builder("flash_kv_gather_int4")
        .vmem_limit(64 << 20)
        .scalar_prefetch(spec::s32([1 + limit]))
        .input(hot())
        .input(hot())
        .input(staging())
        .input(staging())
        .output(staging())
        .output(staging())
        .alias(2, 0)
        .alias(3, 1)
        .scratch(ScratchSpec::Vmem(spec::s32([1, page_words])))
        .scratch(ScratchSpec::Vmem(spec::s32([1, page_words])))
        .scratch(ScratchSpec::Vmem(spec::bf16([16, width])))
        .build(move |k, a| {
            let pref = a.prefetch(0)?;
            let count = k.smem_load(&pref, &[0.into()])?;
            let packed_k = a.take_vmem(0)?;
            let packed_v = a.take_vmem(1)?;
            let decoded = a.take_vmem(2)?;
            let hotk = a.hbm_input(0)?;
            let hotv = a.hbm_input(1)?;
            let outk = a.hbm_output(0)?;
            let outv = a.hbm_output(1)?;
            let previous = k.constant(-1);
            k.fori_loop_dynamic(0, count, 1, previous, |k, i, previous| {
                let at = k.iadd(i, 1);
                let physical = k.smem_load(&pref, &[at.into()])?;
                let page = k.idiv(physical, page_rows as i32);
                let row = k.irem(physical, page_rows as i32);
                let base = k.imul(row, (width / 8 + width / 128) as i32);
                let lane = k.iota(&[16, width], 1)?;
                let three = k.splat(3., lane)?;
                let word = k.shift_right(lane, three)?;
                let base = k.broadcast(base, word)?;
                let word = k.add(word, base)?;
                let seven = k.splat(7., lane)?;
                let nibble = k.bit_and(lane, seven)?;
                let four = k.splat(4., nibble)?;
                let shift = k.mul(nibble, four)?;
                let seven = k.splat(7., lane)?;
                let group = k.shift_right(lane, seven)?;
                let offset = k.splat((width / 8) as f64, group)?;
                let scale_index = k.add(group, offset)?;
                let scale_index = k.add(scale_index, base)?;
                let page = k.multiple_of(page, 1);
                let dest = k.multiple_of(i, 1);
                let changed = k.compare(page, CmpIPredicate::Ne, previous);
                k.when(changed, |k| {
                    k.sync_copy_in(hotk.at([Ix::ds(page, 1), Ix::All]), &packed_k)?;
                    k.sync_copy_in(hotv.at([Ix::ds(page, 1), Ix::All]), &packed_v)?;
                    Ok(())
                })?;
                for (packed, dst) in [(&packed_k, &outk), (&packed_v, &outv)] {
                    let data = k.load(packed)?;
                    let data = k.broadcast_to(data, &[16, page_words])?;
                    let q = k.gather(data, word, &[1])?;
                    let q = k.shift_right(q, shift)?;
                    let mask = k.splat(15., q)?;
                    let q = k.bit_and(q, mask)?;
                    let amount = k.splat(28., q)?;
                    let q = k.shift_left(q, amount)?;
                    let q = k.shift_right(q, amount)?;
                    let q = k.cast(q, DType::F32)?;
                    let scale = k.gather(data, scale_index, &[1])?;
                    let scale = k.bitcast(scale, DType::F32)?;
                    let value = k.mul(q, scale)?;
                    let value = k.cast(value, DType::BF16)?;
                    k.store(&decoded, value)?;
                    k.sync_copy_out(
                        &decoded.at([Ix::ds(0, 1), Ix::All]),
                        dst.at([Ix::ds(dest, 1), Ix::All]),
                    )?;
                }
                Ok(page)
            })?;
            Ok(())
        })
}

/// Online softmax over only gathered selected KV, followed by the main
/// attention output gate. Original token positions were used before gather.
pub fn sparse_attention(heads: i64, kv: i64, hd: i64, limit: i64, n: Numerics) -> KResult<Kernel> {
    Kernel::builder("flash_sparse_attention")
        .vmem_limit(64 << 20)
        .scalar_prefetch(spec::s32([1]))
        .input(act(n, heads * hd))
        .input(act(n, heads * hd))
        .input(OperandSpec::hbm(n.spec([limit, kv * hd])))
        .input(OperandSpec::hbm(n.spec([limit, kv * hd])))
        .output(act(n, heads * hd))
        .build(move |k, a| {
            let q = k.load(&a.input(0)?)?;
            let gates = float(k, &a.input(1)?)?;
            let keys = a.hbm_input(2)?;
            let vals = a.hbm_input(3)?;
            let count = k.smem_load(&a.prefetch(0)?, &[0.into()])?;
            let end = k.iadd(count, 127);
            let end = k.idiv(end, 128);
            let output = a.output(0)?;
            // Scoped scratch per head gives DMA handles a fresh lifetime for the loop.
            for head in 0..heads {
                let query = k.slice(q, &[0, head * hd], &[ROWS, hd])?;
                let m = k.full(&[ROWS, 128], DType::F32, -1e30)?;
                let l = k.full(&[ROWS, 128], DType::F32, 0.)?;
                let out = k.full(&[ROWS, hd], DType::F32, 0.)?;
                k.run_scoped(
                    &[
                        ScratchSpec::Vmem(n.spec([128, kv * hd])),
                        ScratchSpec::Vmem(n.spec([128, kv * hd])),
                        ScratchSpec::DmaSemaphore,
                        ScratchSpec::DmaSemaphore,
                    ],
                    |k, s| {
                        let kb = s.take_vmem(0)?;
                        let vb = s.take_vmem(1)?;
                        let ks = s.take_semaphore(2)?;
                        let vs = s.take_semaphore(3)?;
                        let (_, l, out) = k.fori_loop_dynamic(
                            0,
                            end,
                            1,
                            (m, l, out),
                            |k, i, (old_m, old_l, old_out)| {
                                let start = k.imul(i, 128);
                                let start = k.multiple_of(start, 128);
                                let view = [Ix::ds(start, 128), Ix::All];
                                let kd = k.copy_in(keys.at(view), kb, ks)?;
                                let vd = k.copy_in(vals.at(view), vb, vs)?;
                                let (kb, _) = k.wait(kd);
                                let (vb, _) = k.wait(vd);
                                let group = head / (heads / kv);
                                let key = k.load(&kb)?;
                                let key = k.slice(key, &[0, group * hd], &[128, hd])?;
                                let value = k.load(&vb)?;
                                let value = k.slice(value, &[0, group * hd], &[128, hd])?;
                                let scores = k.dot_with(
                                    query,
                                    key,
                                    DotOptions {
                                        transpose_rhs: true,
                                        precision: n.precision(),
                                        ..Default::default()
                                    },
                                )?;
                                let scale = k.splat((hd as f64).sqrt(), scores)?;
                                let scores = k.div(scores, scale)?;
                                let cols = k.iota(&[ROWS, 128], 1)?;
                                let first = k.broadcast(start, cols)?;
                                let cols = k.add(cols, first)?;
                                let stop = k.broadcast(count, cols)?;
                                let valid = k.compare_tiles(cols, Comparison::Lt, stop)?;
                                let floor = k.splat(-1e30, scores)?;
                                let scores = k.select_tiles(valid, scores, floor)?;
                                let rowmax = k.reduce_max(scores, 1)?;
                                let rowmax = k.broadcast_to(rowmax, &[ROWS, 128])?;
                                let m = k.max(old_m, rowmax)?;
                                let diff = k.sub(old_m, m)?;
                                let corr = k.exp(diff)?;
                                let shifted = k.sub(scores, m)?;
                                let p = k.exp(shifted)?;
                                let sum = k.reduce_sum(p, 1)?;
                                let sum = k.broadcast_to(sum, &[ROWS, 128])?;
                                let l = k.mul(old_l, corr)?;
                                let l = k.add(l, sum)?;
                                let corr = k.lanes(corr, hd)?;
                                let out = k.mul(old_out, corr)?;
                                let p = k.cast(p, n.dtype())?;
                                let weighted = k.dot_with(
                                    p,
                                    value,
                                    DotOptions { precision: n.precision(), ..Default::default() },
                                )?;
                                let out = k.add(out, weighted)?;
                                Ok((m, l, out))
                            },
                        )?;
                        let l = k.lanes(l, hd)?;
                        let out = k.div(out, l)?;
                        let out = rounded(k, out, n)?;
                        let gate = k.slice(gates, &[0, head * hd], &[ROWS, hd])?;
                        let gate = sigmoid(k, gate)?;
                        let gate = rounded(k, gate, n)?;
                        let out = k.mul(out, gate)?;
                        let out = k.cast(out, n.dtype())?;
                        k.store(&output.at([Ix::All, Ix::ds((head * hd) as i32, hd)]), out)
                    },
                )?;
            }
            Ok(())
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
