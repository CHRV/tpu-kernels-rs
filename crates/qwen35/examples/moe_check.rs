//! Checks the mixture-of-experts kernels of `qwen35::kernels` (`moe.rs`)
//! against host computations; then an MoE MLP shaped like Qwen3-Next's on
//! one core, and split by experts over every core of the runtime, the rows
//! exchanged with a dense all-to-all (a fixed capacity per expert) or a
//! ragged one.
//!
//! ```text
//! moe_check emit DIR          write DIR/NAME.mlir for every kernel and
//!                             DIR/NAME.hlo.mlir for every program (no TPU)
//! moe_check run [NAME...]     run on the TPUs named by TPU_LIBRARY_PATH
//! ```
//!
//! Kernel cases: `router_*` (top-k, weights, dispatch rows and plan, ties,
//! padding lanes, a capacity overflow), `dispatch_*`, `ragged_dot_*` and
//! `ragged_swiglu_*` (`bf16` and int4 weights, plans with empty experts,
//! unused tiles and out-of-order tiles), `combine_*` (with the shared
//! expert and a residual), `ragged_plan`, and `probe_*` (pieces of the
//! router alone, as it was first written and as it is now, to tell which
//! one libtpu lowers wrongly). A case with several outputs reports each,
//! with the first wrong value. Programs: `moe_mlp` (one core, sorted rows,
//! shared expert), `moe_mlp_capacity` (one core, a capacity that drops
//! assignments), `moe_ep_dense` and `moe_ep_ragged` (every core, compared
//! with the one-core program on each core's tokens). Every program is
//! compared with the host MoE computed with the experts its own router
//! chose, so that a router error does not hide the rest; how many tokens it
//! routed differently from the host is reported beside.

use std::path::Path;
use std::process::ExitCode;

use mosaic_export::ExportOptions;
use qwen35::kernels::{self, CombineOptions, Dispatch, ExpertFormat, MOE_TILE, Numerics, Routing};
use tpu_kernel::{
    Comparison, ContractPrecision, DType, DotOptions, Kernel, KernelBuilder, KernelError,
    OperandSpec, Tile,
};
use tpu_runtime::{DeviceArray, Graph, Groups, MosaicCall, Runtime, Value, lower, lower_call};
use tpu_types::{Bf16, HostArray, spec};

type Failure = Box<dyn std::error::Error>;

/// Tokens per core of the expert-parallel programs; also their capacity per
/// expert, which then drops nothing (a token picks an expert once).
const EP_TOKENS: i64 = 32;

/// A kernel, its inputs, and the output it must produce.
struct Case {
    name: &'static str,
    kernel: Kernel,
    inputs: Vec<HostArray>,
    /// The leading values of each output.
    expected: Vec<Vec<f32>>,
    /// Names of the outputs, for the report (`output N` if absent).
    labels: &'static [&'static str],
    tolerance: f32,
}

/// The router's outputs.
const ROUTER_OUTPUTS: &[&str] = &["ids", "weights", "slots", "slot_weights", "plan", "counts"];

/// The error of one value, relative to it when it exceeds 1; a NaN is an
/// infinite error (unless both are NaN), not one that `max` drops.
fn value_error(got: f32, want: f32) -> f32 {
    if got == want || (got.is_nan() && want.is_nan()) {
        0.0
    } else if got.is_nan() || want.is_nan() {
        f32::INFINITY
    } else {
        (got - want).abs() / want.abs().max(1.0)
    }
}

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

/// `values` as an activation of the `numerics` type holds them.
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

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum()
}

fn to_f32(values: &[f64]) -> Vec<f32> {
    values.iter().map(|&v| v as f32).collect()
}

/// The largest error of `got` against the leading values `want`, relative
/// to the value when it exceeds 1.
fn max_error(got: &[f32], want: &[f32]) -> f32 {
    if got.len() < want.len() {
        return f32::INFINITY;
    }
    got.iter().zip(want).map(|(&g, &w)| value_error(g, w)).fold(0.0f32, f32::max)
}

/// How many values of `got` are off `want` by more than `tolerance`, and
/// the first of them: (index, got, want).
fn mismatches(got: &[f32], want: &[f32], tolerance: f32) -> (usize, Option<(usize, f32, f32)>) {
    let mut wrong =
        got.iter().zip(want).enumerate().filter(|&(_, (&g, &w))| value_error(g, w) > tolerance);
    let first = wrong.next().map(|(i, (&g, &w))| (i, g, w));
    (first.map_or(0, |_| 1 + wrong.count()), first)
}

/// The plan of `width` lanes of a buffer whose experts' tiles end at `ends`
/// and whose first `used` tiles hold rows, as the router writes it.
fn plan_from_ends(ends: &[usize], used: usize, width: usize) -> Vec<i32> {
    let last = used.saturating_sub(1);
    let mut plan = vec![0i32; 2 * width];
    let (tiles, experts) = plan.split_at_mut(width);
    for (i, (tile, expert)) in tiles.iter_mut().zip(experts.iter_mut()).enumerate() {
        *tile = i as i32;
        *expert = ends.iter().filter(|&&end| end <= i.min(last)).count() as i32;
    }
    plan[width - 1] = used as i32;
    plan
}

/// The plan of a sorted buffer of `tiles` tiles whose experts have `sizes`
/// rows.
fn sorted_plan(sizes: &[usize], tiles: usize) -> Vec<i32> {
    let tile = MOE_TILE as usize;
    let mut end = 0;
    let ends: Vec<usize> = sizes
        .iter()
        .map(|&size| {
            end += size.div_ceil(tile);
            end
        })
        .collect();
    plan_from_ends(&ends, end, kernels::plan_lanes(tiles as i64) as usize)
}

/// The `top_k` largest logits of each token (`logits` `[tokens, lanes]`),
/// the first expert on ties, as the router chooses them.
fn host_choices(logits: &[f32], routing: Routing) -> Vec<usize> {
    let (t, e, k) = (routing.tokens as usize, routing.experts as usize, routing.top_k as usize);
    let mut ids = Vec::with_capacity(t * k);
    for row in logits.chunks(routing.lanes() as usize).take(t) {
        let row = &row[..e];
        let mut chosen: Vec<usize> = Vec::with_capacity(k);
        for _ in 0..k {
            let best =
                (0..e).filter(|i| !chosen.contains(i)).fold(None::<usize>, |best, i| match best {
                    Some(b) if row[b] >= row[i] => Some(b),
                    _ => Some(i),
                });
            chosen.push(best.unwrap_or(0));
        }
        ids.extend(&chosen);
    }
    ids
}

/// The first `top_k` lanes of each token's row of the router's ids
/// (`s32[tokens, 128]`), if they are distinct experts.
fn device_choices(ids: &[i32], routing: Routing) -> Option<Vec<usize>> {
    let (e, k) = (routing.experts as usize, routing.top_k as usize);
    let mut choices = Vec::with_capacity(routing.tokens as usize * k);
    for row in ids.chunks(128).take(routing.tokens as usize) {
        let row = row.get(..k)?;
        for (j, &id) in row.iter().enumerate() {
            let id = usize::try_from(id).ok().filter(|&id| id < e)?;
            if row[..j].iter().any(|&other| other as usize == id) {
                return None;
            }
            choices.push(id);
        }
    }
    (choices.len() == routing.tokens as usize * k).then_some(choices)
}

/// What the router computes, on the host.
struct HostRoute {
    /// Experts per token.
    top_k: usize,
    /// Each token's experts, by decreasing logit (`[tokens, top_k]`).
    ids: Vec<usize>,
    /// Their weights.
    weights: Vec<f64>,
    /// The dispatch row of each assignment, `j`-major; `None` if dropped.
    slots: Vec<Option<usize>>,
    /// Its weight, 0 if dropped.
    slot_weights: Vec<f64>,
    /// Assignments per expert, over the router's lanes.
    counts: Vec<i32>,
    /// The plan of the dispatch buffer.
    plan: Vec<i32>,
}

impl HostRoute {
    /// The routing the host chooses from `logits` (`[tokens, lanes]`).
    fn new(logits: &[f32], routing: Routing) -> HostRoute {
        Self::with_ids(logits, routing, host_choices(logits, routing))
    }

    /// The routing to the experts `ids` (`[tokens, top_k]`, in the order of
    /// the choices: the order of the ranks within each expert), weighed by
    /// `logits` as the router weighs them.
    fn with_ids(logits: &[f32], routing: Routing, ids: Vec<usize>) -> HostRoute {
        let (t, e, k) = (routing.tokens as usize, routing.experts as usize, routing.top_k as usize);
        let lanes = routing.lanes() as usize;
        let mut weights = Vec::with_capacity(t * k);
        for (row, chosen) in logits.chunks(lanes).zip(ids.chunks(k)) {
            let row = &row[..e];
            // Any shift gives the same softmax; the router's is the largest.
            let top = chosen.iter().map(|&i| f64::from(row[i])).fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = chosen.iter().map(|&i| (f64::from(row[i]) - top).exp()).collect();
            let total: f64 = if routing.normalize {
                exps.iter().sum()
            } else {
                row.iter().map(|&v| (f64::from(v) - top).exp()).sum()
            };
            weights.extend(exps.iter().map(|x| x / total));
        }

        // Ranks among an expert's assignments, in `j`-major order.
        let mut counts = vec![0usize; lanes];
        let mut ranks = vec![0usize; t * k];
        for (a, rank) in ranks.iter_mut().enumerate() {
            let expert = ids[(a % t) * k + a / t];
            *rank = counts[expert];
            counts[expert] += 1;
        }
        let tile = MOE_TILE as usize;
        let (starts, ends, used): (Vec<usize>, Vec<usize>, usize) = match routing.dispatch {
            Dispatch::Sorted => {
                let (mut starts, mut ends, mut row) = (Vec::new(), Vec::new(), 0);
                for &count in &counts {
                    starts.push(row);
                    row += count.div_ceil(tile) * tile;
                    ends.push(row / tile);
                }
                (starts, ends, row / tile)
            }
            Dispatch::Capacity(capacity) => {
                let c = capacity as usize;
                (
                    (0..lanes).map(|x| x * c).collect(),
                    (0..lanes).map(|x| (x + 1) * c / tile).collect(),
                    routing.tiles() as usize,
                )
            }
        };
        let mut slots = vec![None; t * k];
        let mut slot_weights = vec![0.0; t * k];
        for (a, (slot, slot_weight)) in slots.iter_mut().zip(&mut slot_weights).enumerate() {
            let choice = (a % t) * k + a / t;
            let kept = match routing.dispatch {
                Dispatch::Sorted => true,
                Dispatch::Capacity(capacity) => (ranks[a] as i64) < capacity,
            };
            if kept {
                *slot = Some(starts[ids[choice]] + ranks[a]);
                *slot_weight = weights[choice];
            }
        }
        let width = kernels::plan_lanes(routing.tiles()) as usize;
        let plan = plan_from_ends(&ends[..e], used, width);
        let counts = counts.iter().map(|&c| c as i32).collect();
        HostRoute { top_k: k, ids, weights, slots, slot_weights, counts, plan }
    }

    /// The router's output 2.
    fn slot_array(&self) -> Result<HostArray, Failure> {
        let values: Vec<i32> = self
            .slots
            .iter()
            .flat_map(|s| std::iter::repeat_n(s.map_or(-1, |p| p as i32), 128))
            .collect();
        Ok(HostArray::s32([self.slots.len() as i64, 128], &values)?)
    }

    /// The router's output 3.
    fn slot_weight_array(&self) -> Result<HostArray, Failure> {
        let values: Vec<f32> =
            self.slot_weights.iter().flat_map(|&w| std::iter::repeat_n(w as f32, 128)).collect();
        Ok(HostArray::f32([self.slots.len() as i64, 128], &values)?)
    }

    /// Every output of the router, as `f32`: choice `j` in lane `j` of the
    /// ids (-1 past the choices) and weights (0 past them).
    fn expected(&self) -> Vec<Vec<f32>> {
        let per_token = |values: Vec<f32>, past: f32| -> Vec<f32> {
            values
                .chunks(self.top_k)
                .flat_map(|choices| {
                    let mut lanes = vec![past; 128];
                    lanes[..choices.len()].copy_from_slice(choices);
                    lanes
                })
                .collect()
        };
        let slots = self.slots.iter().map(|s| s.map_or(-1.0, |p| p as f32));
        vec![
            per_token(self.ids.iter().map(|&i| i as f32).collect(), -1.0),
            per_token(to_f32(&self.weights), 0.0),
            slots.flat_map(|s| std::iter::repeat_n(s, 128)).collect(),
            self.slot_weights.iter().flat_map(|&w| std::iter::repeat_n(w as f32, 128)).collect(),
            self.plan.iter().map(|&p| p as f32).collect(),
            self.counts.iter().map(|&c| c as f32).collect(),
        ]
    }
}

/// Random logits for `routing` with lanes past the experts that would win
/// if read, and every fifth token's top two tied (the first expert first).
fn sorted_logits(routing: Routing) -> Vec<f32> {
    let lanes = routing.lanes() as usize;
    let experts = routing.experts as usize;
    let mut logits = pseudo_random(routing.tokens as usize * lanes, 31, 4.0);
    for (token, row) in logits.chunks_mut(lanes).enumerate() {
        row[experts..].fill(20.0);
        if token % 5 == 0 {
            row[experts - 3] = 6.0;
            row[3] = 6.0;
        }
    }
    logits
}

/// Random logits for `routing` whose first 20 tokens all pick expert 3
/// first: more than a capacity of 16.
fn capacity_logits(routing: Routing) -> Vec<f32> {
    let lanes = routing.lanes() as usize;
    let experts = routing.experts as usize;
    let mut logits = pseudo_random(routing.tokens as usize * lanes, 32, 4.0);
    for (token, row) in logits.chunks_mut(lanes).enumerate() {
        row[experts..].fill(20.0);
        if token < 20 {
            row[3] = 6.0;
        }
    }
    logits
}

fn router_case(name: &'static str, routing: Routing, logits: Vec<f32>) -> Result<Case, Failure> {
    let route = HostRoute::new(&logits, routing);
    Ok(Case {
        name,
        kernel: kernels::router(routing)?,
        inputs: vec![HostArray::f32([routing.tokens, routing.lanes()], &logits)?],
        expected: route.expected(),
        labels: ROUTER_OUTPUTS,
        // The weights; an index one off is an error of at least 1 / 4096.
        tolerance: 1e-5,
    })
}

fn dispatch_case(
    name: &'static str,
    routing: Routing,
    hidden: usize,
    numerics: Numerics,
    logits: Vec<f32>,
) -> Result<Case, Failure> {
    let route = HostRoute::new(&logits, routing);
    let t = routing.tokens as usize;
    let x = as_read(pseudo_random(t * hidden, 33, 1.0), numerics);
    let mut expected = vec![0.0f32; routing.rows() as usize * hidden];
    for (a, slot) in route.slots.iter().enumerate() {
        if let Some(p) = *slot {
            let token = a % t;
            expected[p * hidden..(p + 1) * hidden]
                .copy_from_slice(&x[token * hidden..(token + 1) * hidden]);
        }
    }
    Ok(Case {
        name,
        kernel: kernels::dispatch(routing, hidden as i64, numerics)?,
        inputs: vec![act_array([t as i64, hidden as i64], &x, numerics)?, route.slot_array()?],
        expected: vec![expected],
        labels: &[],
        tolerance: 1e-6,
    })
}

/// The shape of a grouped product.
#[derive(Clone, Copy)]
struct Grouped {
    rows: usize,
    k: usize,
    n: usize,
    experts: usize,
}

/// What a grouped product computes: for each step in use, the rows of its
/// tile (`x`, `[rows, k]`, values as the MXU reads them) times its expert's
/// matrix (`w`, `[experts, n, k]`), in `f64`; zeros elsewhere.
fn host_grouped(plan: &[i32], shape: Grouped, x: &[f32], w: &[f32]) -> Vec<f64> {
    let Grouped { rows, k, n, .. } = shape;
    let tile = MOE_TILE as usize;
    let width = plan.len() / 2;
    let used = (plan[width - 1] as usize).min(rows / tile);
    let mut out = vec![0.0; rows * n];
    for (&t, &e) in plan[..width].iter().zip(&plan[width..]).take(used) {
        let (t, e) = (t as usize, e as usize);
        for r in t * tile..(t + 1) * tile {
            let row = &x[r * k..(r + 1) * k];
            for (c, o) in out[r * n..(r + 1) * n].iter_mut().enumerate() {
                let base = (e * n + c) * k;
                *o = dot(row, &w[base..base + k]);
            }
        }
    }
    out
}

/// Random int4 matrices of `experts` experts (`[k, n]` each, in groups of
/// `group` inputs, with scales of the `scales` type), packed by outputs or
/// by inputs: the packed weights, the scales, and the `[experts, n, k]`
/// weights they stand for, rounded as the kernels round them.
fn int4_experts(
    shape: Grouped,
    (group, scales_dtype): (usize, DType),
    by_outputs: bool,
    seed: u64,
) -> Result<(HostArray, HostArray, Vec<f32>), Failure> {
    let Grouped { k, n, experts, .. } = shape;
    let mut packed = Vec::new();
    let mut all_scales = Vec::new();
    let mut w = vec![0.0f32; experts * n * k];
    for (e, matrix) in w.chunks_mut(n * k).enumerate() {
        let seed = seed + 2 * e as u64;
        let q: Vec<i8> = pseudo_random(k * n, seed, 8.0)
            .iter()
            .map(|v| v.floor().clamp(-8.0, 7.0) as i8)
            .collect();
        let scales: Vec<f32> = pseudo_random(k / group * n, seed + 1, 1.0)
            .iter()
            .map(|v| 0.004 + 0.004 * v.abs())
            .collect();
        let scales = if scales_dtype == DType::BF16 { round_bf16(&scales) } else { scales };
        for i in 0..k {
            for o in 0..n {
                let value = f32::from(q[i * n + o]) * scales[(i / group) * n + o];
                // Groups of 128 or more scale the product, not the weights.
                matrix[o * k + i] =
                    if group >= 128 { value } else { Bf16::from_f32(value).to_f32() };
            }
        }
        packed.extend(if by_outputs {
            kernels::pack_int4_outputs(&q, k, n)
        } else {
            kernels::pack_int4(&q, k, n)
        });
        all_scales.extend(scales);
    }
    let (e, k, n) = (experts as i64, k as i64, n as i64);
    let packed = if by_outputs {
        HostArray::s32([e, k, n / 8], &packed)?
    } else {
        HostArray::s32([e, k / 8, n], &packed)?
    };
    let dims = [e, k / group as i64, n];
    let scales = match scales_dtype {
        DType::BF16 => HostArray::bf16(dims, &all_scales)?,
        _ => HostArray::f32(dims, &all_scales)?,
    };
    Ok((packed, scales, w))
}

/// `ragged_dot` with `bf16` weights, or int4 ones (packed by outputs) of the
/// format `int4`.
fn ragged_dot_case(
    name: &'static str,
    plan: Vec<i32>,
    shape: Grouped,
    int4: Option<(usize, DType)>,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let Grouped { rows, k, n, experts } = shape;
    let x = as_read(pseudo_random(rows * k, 41, 1.0), numerics);
    let width = plan.len() / 2;
    let mut inputs = vec![
        HostArray::s32([2, width as i64], &plan)?,
        act_array([rows as i64, k as i64], &x, numerics)?,
    ];
    let (format, w) = match int4 {
        None => {
            let w = round_bf16(&pseudo_random(experts * n * k, 42, 0.05));
            inputs.push(HostArray::bf16([experts as i64, n as i64, k as i64], &w)?);
            (ExpertFormat::Bf16, w)
        }
        Some((group, scales)) => {
            let (packed, scale_array, w) = int4_experts(shape, (group, scales), true, 43)?;
            inputs.extend([packed, scale_array]);
            (ExpertFormat::Int4 { group: group as i64, scales }, w)
        }
    };
    let expected = host_grouped(&plan, shape, &round_bf16(&x), &w);
    let (r, k, n, e) = (rows as i64, k as i64, n as i64, experts as i64);
    Ok(Case {
        name,
        kernel: kernels::ragged_dot(r, k, n, e, format, numerics)?,
        inputs,
        expected: vec![to_f32(&expected)],
        // An `f32` output: only the order of the sums differs.
        labels: &[],
        tolerance: 1e-4,
    })
}

/// `ragged_swiglu` with `bf16` weights, or int4 ones (packed by inputs) of
/// the format `int4`.
fn ragged_swiglu_case(
    name: &'static str,
    plan: Vec<i32>,
    shape: Grouped,
    int4: Option<(usize, DType)>,
    numerics: Numerics,
) -> Result<Case, Failure> {
    let Grouped { rows, k, n, experts } = shape;
    let x = as_read(pseudo_random(rows * k, 51, 1.0), numerics);
    let width = plan.len() / 2;
    let mut inputs = vec![
        HostArray::s32([2, width as i64], &plan)?,
        act_array([rows as i64, k as i64], &x, numerics)?,
    ];
    let mut matrices = Vec::new();
    let mut format = ExpertFormat::Bf16;
    for seed in [52, 54] {
        match int4 {
            None => {
                let w = round_bf16(&pseudo_random(experts * n * k, seed, 0.05));
                inputs.push(HostArray::bf16([experts as i64, n as i64, k as i64], &w)?);
                matrices.push(w);
            }
            Some((group, scales)) => {
                let (packed, scale_array, w) = int4_experts(shape, (group, scales), false, seed)?;
                inputs.extend([packed, scale_array]);
                matrices.push(w);
                format = ExpertFormat::Int4 { group: group as i64, scales };
            }
        }
    }
    let read = round_bf16(&x);
    let gate = host_grouped(&plan, shape, &read, &matrices[0]);
    let up = host_grouped(&plan, shape, &read, &matrices[1]);
    let swiglu: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| (silu(g) * u) as f32).collect();
    let (r, k, n, e) = (rows as i64, k as i64, n as i64, experts as i64);
    Ok(Case {
        name,
        kernel: kernels::ragged_swiglu(r, k, n, e, format, numerics)?,
        inputs,
        expected: vec![as_read(swiglu, numerics)],
        labels: &[],
        tolerance: pick_tolerance(numerics, 2e-3, 2e-2),
    })
}

fn combine_case(
    name: &'static str,
    routing: Routing,
    hidden: usize,
    options: CombineOptions,
    numerics: Numerics,
    logits: Vec<f32>,
) -> Result<Case, Failure> {
    let route = HostRoute::new(&logits, routing);
    let (t, rows) = (routing.tokens as usize, routing.rows() as usize);
    let y = pseudo_random(rows * hidden, 61, 1.0);
    let mut expected = vec![0.0f64; t * hidden];
    for (a, slot) in route.slots.iter().enumerate() {
        if let Some(p) = *slot {
            let token = a % t;
            let weight = route.slot_weights[a];
            let out = &mut expected[token * hidden..(token + 1) * hidden];
            for (o, &v) in out.iter_mut().zip(&y[p * hidden..(p + 1) * hidden]) {
                *o += weight * f64::from(v);
            }
        }
    }
    let mut inputs = vec![
        HostArray::f32([rows as i64, hidden as i64], &y)?,
        route.slot_array()?,
        route.slot_weight_array()?,
    ];
    let dims = [t as i64, hidden as i64];
    if options.shared {
        let shared = as_read(pseudo_random(t * hidden, 62, 1.0), numerics);
        // Every lane random: only lane 0 is the gate's logit.
        let logits = pseudo_random(t * 128, 63, 3.0);
        for (token, out) in expected.chunks_mut(hidden).enumerate() {
            let gate = sigmoid(f64::from(logits[token * 128]));
            for (o, &s) in out.iter_mut().zip(&shared[token * hidden..(token + 1) * hidden]) {
                *o += gate * f64::from(s);
            }
        }
        inputs.push(act_array(dims, &shared, numerics)?);
        inputs.push(HostArray::f32([t as i64, 128], &logits)?);
    }
    if options.residual {
        let residual = as_read(pseudo_random(t * hidden, 64, 1.0), numerics);
        for (o, &r) in expected.iter_mut().zip(&residual) {
            *o += f64::from(r);
        }
        inputs.push(act_array(dims, &residual, numerics)?);
    }
    Ok(Case {
        name,
        kernel: kernels::combine(routing, hidden as i64, options, numerics)?,
        inputs,
        expected: vec![as_read(to_f32(&expected), numerics)],
        labels: &[],
        tolerance: pick_tolerance(numerics, 1e-4, 2e-2),
    })
}

/// What `ragged_plan` computes on core `me` from every core's `counts`.
fn host_ragged_plan(counts: &[Vec<i32>], me: usize, local: usize, tiles: usize) -> Vec<Vec<i32>> {
    let cores = counts.len();
    let tile = MOE_TILE as usize;
    let padded = |s: usize, e: usize| (counts[s][e].max(0) as usize).div_ceil(tile) * tile;
    let sum = |s: usize, from: usize, to: usize| (from..to).map(|e| padded(s, e)).sum::<usize>();
    let input_offsets: Vec<usize> = (0..cores).map(|d| sum(me, 0, d * local)).collect();
    let send: Vec<usize> = (0..cores).map(|d| sum(me, d * local, (d + 1) * local)).collect();
    let output_offsets: Vec<usize> = (0..cores)
        .map(|d| (0..me).map(|s| sum(s, d * local, (d + 1) * local)).sum::<usize>())
        .collect();
    let recv: Vec<usize> = (0..cores).map(|s| sum(s, me * local, (me + 1) * local)).collect();
    let back_inputs: Vec<usize> = (0..cores).map(|s| recv[..s].iter().sum::<usize>()).collect();
    let back_outputs: Vec<usize> = (0..cores).map(|s| sum(s, 0, me * local)).collect();

    let width = kernels::plan_lanes(tiles as i64) as usize;
    let mut plan = vec![0i32; 2 * width];
    let mut starts = vec![0usize; cores];
    let (mut step, mut last) = (0usize, 0usize);
    for e in 0..local {
        for (s, (start, &base)) in starts.iter_mut().zip(&back_inputs).enumerate() {
            let rows = padded(s, me * local + e);
            let first = (base + *start) / tile;
            for i in 0..rows / tile {
                plan[step] = (first + i) as i32;
                plan[width + step] = e as i32;
                step += 1;
            }
            if rows > 0 {
                last = e;
            }
            *start += rows;
        }
    }
    let used = step;
    let received: usize = recv.iter().sum();
    for t in received / tile..tiles {
        plan[step] = t as i32;
        plan[width + step] = last as i32;
        step += 1;
    }
    plan[width - 1] = used as i32;
    let as_i32 = |v: Vec<usize>| v.into_iter().map(|x| x as i32).collect::<Vec<i32>>();
    vec![
        as_i32(input_offsets),
        as_i32(send),
        as_i32(output_offsets),
        as_i32(recv),
        as_i32(back_inputs),
        as_i32(back_outputs),
        plan,
    ]
}

/// `ragged_plan` on core 2 of 4, from the counts of four random routings.
fn ragged_plan_case(name: &'static str) -> Result<Case, Failure> {
    let routing =
        Routing { tokens: 32, experts: 32, top_k: 4, normalize: true, dispatch: Dispatch::Sorted };
    let (cores, me) = (4usize, 2usize);
    let lanes = routing.lanes() as usize;
    let counts: Vec<Vec<i32>> = (0..cores)
        .map(|c| {
            let mut logits = pseudo_random(32 * lanes, 90 + c as u64, 4.0);
            if c == 1 {
                // Core 1 sends most of its tokens to this core's experts.
                for row in logits.chunks_mut(lanes) {
                    row[me * 8 + 1] = 6.0;
                    row[me * 8 + 5] = 6.0;
                }
            }
            HostRoute::new(&logits, routing).counts
        })
        .collect();
    let tiles = (routing.receive_rows(cores as i64) / MOE_TILE) as usize;
    let expected = host_ragged_plan(&counts, me, routing.experts as usize / cores, tiles);
    Ok(Case {
        name,
        kernel: kernels::ragged_plan(routing, cores as i64)?,
        inputs: vec![
            HostArray::s32([cores as i64, lanes as i64], &counts.concat())?,
            HostArray::s32([1], &[me as i32])?,
        ],
        expected: expected.iter().map(|v| v.iter().map(|&x| x as f32).collect()).collect(),
        labels: &[],
        tolerance: 0.0,
    })
}

/// The router's first plan computed the tiles in use as a lane sum of a
/// one-row tile into a `[1, 1]` tile, then `- 1` and broadcasts; the plan
/// came out wrong on a v5e. Outputs (`s32[8, 128]`, every element `sum -
/// 1`): that chain from a row reduced over sublanes, as in the router; the
/// same from a row loaded from memory; and the sum as a product with ones,
/// which the router uses now.
fn probe_row_sum() -> Result<Case, Failure> {
    let x: Vec<f32> = (0..8 * 128).map(|i| ((i * 7) % 4) as f32).collect();
    let row: Vec<f32> = (0..128).map(|i| (i % 3) as f32).collect();
    let kernel = Kernel::builder("probe_row_sum")
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .input(OperandSpec::vmem(spec::f32([1, 128])))
        .output(OperandSpec::vmem(spec::s32([8, 128])))
        .output(OperandSpec::vmem(spec::s32([8, 128])))
        .output(OperandSpec::vmem(spec::s32([8, 128])))
        .build(|b, args| {
            let minus_one = |b: &mut KernelBuilder<'_>, total: Tile| -> Result<Tile, KernelError> {
                let total = b.cast(total, DType::S32)?;
                let dims = b.dims(total);
                let one = b.full(&dims, DType::S32, 1.0)?;
                let last = b.sub(total, one)?;
                let last = b.broadcast_to(last, &[1, 128])?;
                b.broadcast_to(last, &[8, 128])
            };
            let x = b.load(&args.input(0)?)?;
            let reduced = b.reduce_sum(x, 0)?;
            let total = b.reduce_sum(reduced, 1)?;
            let out = minus_one(b, total)?;
            b.store(&args.output(0)?, out)?;
            let loaded = b.load(&args.input(1)?)?;
            let total = b.reduce_sum(loaded, 1)?;
            let out = minus_one(b, total)?;
            b.store(&args.output(1)?, out)?;
            let spread = b.broadcast_to(reduced, &[8, 128])?;
            let ones = b.full(&[128, 128], DType::F32, 1.0)?;
            let exact =
                DotOptions { precision: Some(ContractPrecision::Fp32), ..DotOptions::default() };
            let total = b.dot_with(spread, ones, exact)?;
            let total = b.cast(total, DType::S32)?;
            let one = b.full(&[8, 128], DType::S32, 1.0)?;
            let out = b.sub(total, one)?;
            b.store(&args.output(2)?, out)
        })?;
    let x_sum = x.iter().sum::<f32>() - 1.0;
    let row_sum = row.iter().sum::<f32>() - 1.0;
    Ok(Case {
        name: "probe_row_sum",
        kernel,
        inputs: vec![HostArray::f32([8, 128], &x)?, HostArray::f32([1, 128], &row)?],
        expected: vec![vec![x_sum; 8 * 128], vec![row_sum; 8 * 128], vec![x_sum; 8 * 128]],
        labels: &["lane sum of a reduced row", "lane sum of a loaded row", "product"],
        tolerance: 0.0,
    })
}

/// The router's first ids and weights outputs were `[tokens, top_k]` tiles,
/// which came out wrong on a v5e. Each row's argmax plus `j` and its maximum
/// plus `j` in lane `j < 8`, built as the router built them: 0. `s32[32,
/// 8]`; 1. `f32[32, 8]`; 2. `s32[32, 128]` (-1 past lane 8), as the router
/// builds its ids now.
fn probe_narrow() -> Result<Case, Failure> {
    let (rows, k) = (32i64, 8i64);
    let x = pseudo_random((rows * 128) as usize, 37, 4.0);
    let kernel = Kernel::builder("probe_narrow")
        .input(OperandSpec::vmem(spec::f32([rows, 128])))
        .output(OperandSpec::vmem(spec::s32([rows, k])))
        .output(OperandSpec::vmem(spec::f32([rows, k])))
        .output(OperandSpec::vmem(spec::s32([rows, 128])))
        .build(|b, args| {
            let x = b.load(&args.input(0)?)?;
            let lane = b.iota(&[rows, 128], 1)?;
            let best = b.reduce_max(x, 1)?;
            let spread = b.broadcast_to(best, &[rows, 128])?;
            let is_best = b.compare_tiles(x, Comparison::Eq, spread)?;
            let past_end = b.splat(f64::from(i32::MAX), lane)?;
            let candidates = b.select_tiles(is_best, lane, past_end)?;
            let index = b.reduce_min(candidates, 1)?;
            for (output, width) in [(0, k), (2, 128)] {
                let column = b.iota(&[rows, width], 1)?;
                let mut ids = b.full(&[rows, width], DType::S32, -1.0)?;
                for j in 0..k {
                    let wanted = b.splat(j as f64, column)?;
                    let here = b.compare_tiles(column, Comparison::Eq, wanted)?;
                    let shift = b.splat(j as f64, index)?;
                    let value = b.add(index, shift)?;
                    let value = b.broadcast_to(value, &[rows, width])?;
                    ids = b.select_tiles(here, value, ids)?;
                }
                b.store(&args.output(output)?, ids)?;
            }
            let column = b.iota(&[rows, k], 1)?;
            let mut values = b.full(&[rows, k], DType::F32, 0.0)?;
            for j in 0..k {
                let wanted = b.splat(j as f64, column)?;
                let here = b.compare_tiles(column, Comparison::Eq, wanted)?;
                let shift = b.splat(j as f64, best)?;
                let value = b.add(best, shift)?;
                let value = b.broadcast_to(value, &[rows, k])?;
                values = b.select_tiles(here, value, values)?;
            }
            b.store(&args.output(1)?, values)
        })?;
    let (mut narrow_ids, mut narrow_values, mut wide_ids) = (Vec::new(), Vec::new(), Vec::new());
    for row in x.chunks(128) {
        let (index, best) =
            row.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            });
        for j in 0..128 {
            let id = if j < k as usize { (index + j) as f32 } else { -1.0 };
            wide_ids.push(id);
            if j < k as usize {
                narrow_ids.push(id);
                narrow_values.push(best + j as f32);
            }
        }
    }
    Ok(Case {
        name: "probe_narrow",
        kernel,
        inputs: vec![HostArray::f32([rows, 128], &x)?],
        expected: vec![narrow_ids, narrow_values, wide_ids],
        labels: &["s32[32, 8]", "f32[32, 8]", "s32[32, 128]"],
        tolerance: 0.0,
    })
}

fn cases() -> Result<Vec<Case>, Failure> {
    use Numerics::{Bf16, F32};
    let sorted =
        Routing { tokens: 32, experts: 64, top_k: 8, normalize: true, dispatch: Dispatch::Sorted };
    let capacity = Routing {
        tokens: 48,
        experts: 16,
        top_k: 2,
        normalize: false,
        dispatch: Dispatch::Capacity(16),
    };
    // Eight experts over 16 tiles (6 unused), two of them empty.
    let groups = [5, 0, 17, 32, 1, 0, 40, 9];
    let narrow = Grouped { rows: 128, k: 512, n: 2048, experts: 4 };
    let wide = Grouped { rows: 128, k: 2048, n: 512, experts: 4 };
    Ok(vec![
        router_case("router_sorted", sorted, sorted_logits(sorted))?,
        router_case("router_capacity", capacity, capacity_logits(capacity))?,
        dispatch_case("dispatch_bf16", sorted, 512, Bf16, sorted_logits(sorted))?,
        dispatch_case("dispatch_capacity_f32", capacity, 256, F32, capacity_logits(capacity))?,
        ragged_dot_case(
            "ragged_dot_sorted",
            sorted_plan(&groups, 16),
            Grouped { rows: 256, k: 512, n: 1024, experts: 8 },
            None,
            Bf16,
        )?,
        // The tiles of each expert, source core by source core: out of order.
        ragged_dot_case(
            "ragged_dot_capacity",
            kernels::capacity_plan(4, 2, 32),
            Grouped { rows: 256, k: 256, n: 2048, experts: 4 },
            None,
            F32,
        )?,
        ragged_swiglu_case(
            "ragged_swiglu_bf16",
            sorted_plan(&groups, 16),
            Grouped { rows: 256, k: 1024, n: 512, experts: 8 },
            None,
            Bf16,
        )?,
        ragged_swiglu_case(
            "ragged_swiglu_f32",
            kernels::capacity_plan(4, 2, 32),
            Grouped { rows: 256, k: 1024, n: 512, experts: 4 },
            None,
            F32,
        )?,
        ragged_swiglu_case(
            "ragged_swiglu_int4",
            sorted_plan(&[20, 0, 33, 7], 8),
            wide,
            Some((32, DType::F32)),
            Bf16,
        )?,
        ragged_swiglu_case(
            "ragged_swiglu_int4_g128",
            sorted_plan(&[20, 0, 33, 7], 8),
            wide,
            Some((128, DType::BF16)),
            Bf16,
        )?,
        ragged_dot_case(
            "ragged_dot_int4",
            sorted_plan(&[9, 40, 0, 16], 8),
            narrow,
            Some((128, DType::BF16)),
            Bf16,
        )?,
        ragged_dot_case(
            "ragged_dot_int4_g32",
            sorted_plan(&[9, 40, 0, 16], 8),
            narrow,
            Some((32, DType::F32)),
            Bf16,
        )?,
        combine_case(
            "combine_shared_bf16",
            sorted,
            512,
            CombineOptions { shared: true, residual: true },
            Bf16,
            sorted_logits(sorted),
        )?,
        combine_case(
            "combine_capacity_f32",
            capacity,
            256,
            CombineOptions::default(),
            F32,
            capacity_logits(capacity),
        )?,
        ragged_plan_case("ragged_plan")?,
        probe_row_sum()?,
        probe_narrow()?,
    ])
}

fn run_case(runtime: &Runtime, case: &Case) -> Result<bool, Failure> {
    let compiled = runtime.compile(&case.kernel)?;
    let outputs = compiled.run(&case.inputs)?;
    let mut error = 0.0f32;
    let mut parts = Vec::new();
    for (i, (output, expected)) in outputs.iter().zip(&case.expected).enumerate() {
        let got = output.to_f32()?;
        let part_error = max_error(&got, expected);
        error = error.max(part_error);
        let label = case.labels.get(i).map_or_else(|| format!("output {i}"), |l| (*l).to_owned());
        let mut part = format!("{label} {part_error:e}");
        if let (wrong, Some((at, g, w))) = mismatches(&got, expected, case.tolerance) {
            part += &format!(" ({wrong} of {} wrong, first at {at}: {g} for {w})", expected.len());
        }
        parts.push(part);
    }
    // Each output's error, so that a wrong output is named.
    let named = parts.len() > 1 || error > case.tolerance;
    let parts = if named { format!(": {}", parts.join(", ")) } else { String::new() };
    println!("{}: max error {error:e} (tolerance {:e}){parts}", case.name, case.tolerance);
    Ok(error <= case.tolerance)
}

/// An MoE MLP.
#[derive(Clone, Copy, Debug)]
struct MoeConfig {
    routing: Routing,
    hidden: i64,
    /// Width of an expert.
    width: i64,
    /// Width of the shared expert, 0 for none.
    shared: i64,
    numerics: Numerics,
    /// An expert every token picks first: its router weight on input 0,
    /// which is 1 for every token, is 4.
    boost: Option<usize>,
}

/// Qwen3-Next's MoE MLP (hidden 2048, experts of 512, a shared expert of
/// 512, top 8), with 64 experts and a decoding batch of 32 tokens.
fn mlp_config() -> MoeConfig {
    MoeConfig {
        routing: Routing {
            tokens: 32,
            experts: 64,
            top_k: 8,
            normalize: true,
            dispatch: Dispatch::Sorted,
        },
        hidden: 2048,
        width: 512,
        shared: 512,
        numerics: Numerics::Bf16,
        boost: None,
    }
}

/// 16 experts, top 2 with the softmax over all experts, a capacity of 16
/// that the boosted expert overflows (48 tokens pick it), `f32`.
fn capacity_config() -> MoeConfig {
    MoeConfig {
        routing: Routing {
            tokens: 48,
            experts: 16,
            top_k: 2,
            normalize: false,
            dispatch: Dispatch::Capacity(16),
        },
        hidden: 1024,
        width: 512,
        shared: 0,
        numerics: Numerics::F32,
        boost: Some(3),
    }
}

/// The expert-parallel MLP: 64 experts, top 4, 32 tokens per core.
fn ep_config(dispatch: Dispatch) -> MoeConfig {
    MoeConfig {
        routing: Routing { tokens: EP_TOKENS, experts: 64, top_k: 4, normalize: true, dispatch },
        hidden: 1024,
        width: 256,
        shared: 0,
        numerics: Numerics::Bf16,
        boost: None,
    }
}

/// The weights of an MoE MLP, as `bf16` values.
struct MoeWeights {
    /// `[lanes, hidden]`, zero past the experts.
    router: Vec<f32>,
    /// `[experts, width, hidden]`.
    gate: Vec<f32>,
    /// `[experts, width, hidden]`.
    up: Vec<f32>,
    /// `[experts, hidden, width]`.
    down: Vec<f32>,
    /// The shared expert's gate and up (`[shared, hidden]`), down
    /// (`[hidden, shared]`) and gate logit (`[128, hidden]`, row 0) weights.
    shared: [Vec<f32>; 4],
}

fn router_weights(c: &MoeConfig, seed: u64) -> Vec<f32> {
    let (e, h) = (c.routing.experts as usize, c.hidden as usize);
    let mut w = round_bf16(&pseudo_random(c.routing.lanes() as usize * h, seed, 0.05));
    w[e * h..].fill(0.0);
    if let Some(boost) = c.boost {
        w[boost * h] = 4.0;
    }
    w
}

/// Router logits on the host: `x` rounded to `bf16` times the router.
fn host_logits(c: &MoeConfig, router: &[f32], x: &[f32]) -> Vec<f32> {
    let (h, lanes) = (c.hidden as usize, c.routing.lanes() as usize);
    let x = round_bf16(x);
    x.chunks(h)
        .flat_map(|row| router.chunks(h).take(lanes).map(move |w| dot(row, w) as f32))
        .collect()
}

/// The smallest gap between a token's last chosen logit and the next one.
fn margin(logits: &[f32], routing: Routing) -> f32 {
    let (e, k) = (routing.experts as usize, routing.top_k as usize);
    if k >= e {
        return f32::INFINITY;
    }
    logits
        .chunks(routing.lanes() as usize)
        .map(|row| {
            let mut values = row[..e].to_vec();
            values.sort_by(|a, b| b.total_cmp(a));
            values[k - 1] - values[k]
        })
        .fold(f32::INFINITY, f32::min)
}

impl MoeWeights {
    /// Random weights whose router leaves no near tie at the edge of a
    /// token's choice for any of `inputs`, which would make the device and
    /// the host route differently.
    fn for_inputs(c: &MoeConfig, seed: u64, inputs: &[&[f32]]) -> Result<MoeWeights, Failure> {
        let (e, h, w, s) =
            (c.routing.experts as usize, c.hidden as usize, c.width as usize, c.shared as usize);
        let random = |n: usize, seed: u64| round_bf16(&pseudo_random(n, seed, 0.05));
        let mut logit = vec![0.0; if s > 0 { 128 * h } else { 0 }];
        if s > 0 {
            logit[..h].copy_from_slice(&random(h, seed + 7));
        }
        let shared =
            [random(s * h, seed + 4), random(s * h, seed + 5), random(h * s, seed + 6), logit];
        for attempt in 0..100 {
            let router = router_weights(c, seed + 1000 * attempt);
            let clear = |x: &&[f32]| margin(&host_logits(c, &router, x), c.routing) > 1e-4;
            if inputs.iter().all(clear) {
                return Ok(MoeWeights {
                    router,
                    gate: random(e * w * h, seed + 1),
                    up: random(e * w * h, seed + 2),
                    down: random(e * h * w, seed + 3),
                    shared,
                });
            }
        }
        Err("no router weights without near ties".into())
    }
}

/// Random input of an MLP, as the kernels read it.
fn mlp_input(c: &MoeConfig, seed: u64) -> Vec<f32> {
    let (t, h) = (c.routing.tokens as usize, c.hidden as usize);
    let mut x = pseudo_random(t * h, seed, 1.0);
    if c.boost.is_some() {
        x.iter_mut().step_by(h).for_each(|v| *v = 1.0);
    }
    as_read(x, c.numerics)
}

/// The MoE MLP on the host with the routing `route`, rounding where the
/// kernels round: `x` to `bf16` for the products, the experts' hidden values
/// to `bf16`, the shared expert's output and the result to the `numerics`
/// type.
fn host_moe(c: &MoeConfig, weights: &MoeWeights, x: &[f32], route: &HostRoute) -> Vec<f32> {
    let r = c.routing;
    let (t, h, width, k) =
        (r.tokens as usize, c.hidden as usize, c.width as usize, r.top_k as usize);
    let read = round_bf16(x);
    let mut out = vec![0.0f64; t * h];
    for (a, slot) in route.slots.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        let token = a % t;
        let expert = route.ids[token * k + a / t];
        let row = &read[token * h..(token + 1) * h];
        let hidden: Vec<f32> = (0..width)
            .map(|o| {
                let base = (expert * width + o) * h;
                let g = dot(row, &weights.gate[base..base + h]);
                let u = dot(row, &weights.up[base..base + h]);
                Bf16::from_f32((silu(g) * u) as f32).to_f32()
            })
            .collect();
        let weight = route.slot_weights[a];
        for (o, value) in out[token * h..(token + 1) * h].iter_mut().enumerate() {
            let base = (expert * h + o) * width;
            let y = dot(&hidden, &weights.down[base..base + width]) as f32;
            *value += weight * f64::from(y);
        }
    }
    let s = c.shared as usize;
    if s > 0 {
        let [gate, up, down, logit] = &weights.shared;
        for (token, value) in out.chunks_mut(h).enumerate() {
            let row = &read[token * h..(token + 1) * h];
            let hidden: Vec<f32> = (0..s)
                .map(|o| {
                    let g = dot(row, &gate[o * h..(o + 1) * h]);
                    let u = dot(row, &up[o * h..(o + 1) * h]);
                    Bf16::from_f32((silu(g) * u) as f32).to_f32()
                })
                .collect();
            let shared: Vec<f32> =
                (0..h).map(|o| dot(&hidden, &down[o * s..(o + 1) * s]) as f32).collect();
            let shared = as_read(shared, c.numerics);
            let scale = sigmoid(f64::from(dot(row, &logit[..h]) as f32));
            for (v, &y) in value.iter_mut().zip(&shared) {
                *v += scale * f64::from(y);
            }
        }
    }
    as_read(to_f32(&out), c.numerics)
}

/// The first `k` lanes of each 128-lane row of `ids`, sorted: a token's
/// experts as a set.
fn expert_sets(ids: &[i32], k: usize) -> Vec<Vec<i32>> {
    ids.chunks(128)
        .map(|row| {
            let mut set: Vec<i32> = row.iter().take(k).copied().collect();
            set.sort_unstable();
            set
        })
        .collect()
}

/// The tokens whose experts the device (`ids`, the router's `s32[tokens,
/// 128]`) chose differently from the host's `route`.
fn routing_differences(ids: &[i32], route: &HostRoute, routing: Routing) -> usize {
    let k = routing.top_k as usize;
    let host: Vec<i32> = route
        .ids
        .chunks(k)
        .flat_map(|choices| {
            let mut lanes = vec![-1; 128];
            for (lane, &id) in lanes.iter_mut().zip(choices) {
                *lane = id as i32;
            }
            lanes
        })
        .collect();
    let (device, host) = (expert_sets(ids, k), expert_sets(&host, k));
    device.iter().zip(&host).filter(|(d, h)| d != h).count()
}

/// Host MoE outputs already computed, by the layout and the experts they
/// route to (`None`: the host's own choice).
type References = Vec<((Dispatch, Option<Vec<usize>>), Vec<f32>)>;

/// How one core's output of a program compares with the host.
struct Verdict {
    /// The largest error against the host MoE computed with the experts the
    /// program's router chose (the host's own choice if they are not valid).
    error: f32,
    /// Whether the router's ids were valid experts.
    valid: bool,
    /// The tokens whose experts differ from the host's own choice.
    differing: usize,
}

/// One core's `out` of a program whose router chose `ids` (`s32[tokens,
/// 128]`) for the tokens `x`, against the host MoE computed with those
/// experts, so that a wrong choice of experts does not hide whether the rest
/// of the MLP is right.
fn judge(
    c: &MoeConfig,
    weights: &MoeWeights,
    x: &[f32],
    (out, ids): (&[f32], &[i32]),
    cache: &mut References,
) -> Verdict {
    let r = c.routing;
    let logits = host_logits(c, &weights.router, x);
    let own = HostRoute::new(&logits, r);
    let differing = routing_differences(ids, &own, r);
    let key = (r.dispatch, device_choices(ids, r));
    let valid = key.1.is_some();
    let cached = cache.iter().find(|(k, _)| *k == key).map(|(_, reference)| reference.clone());
    let reference = match cached {
        Some(reference) => reference,
        None => {
            let route = match &key.1 {
                Some(chosen) => HostRoute::with_ids(&logits, r, chosen.clone()),
                None => own,
            };
            let reference = host_moe(c, weights, x, &route);
            cache.push((key, reference.clone()));
            reference
        }
    };
    Verdict { error: max_error(out, &reference), valid, differing }
}

fn lowered(kernel: Result<Kernel, KernelError>) -> Result<MosaicCall, Failure> {
    Ok(lower_call(&kernel?, ExportOptions::default())?)
}

fn call1(g: &mut Graph, kernel: &MosaicCall, operands: &[Value]) -> Result<Value, Failure> {
    g.call(kernel, operands)?.first().copied().ok_or_else(|| Failure::from("no result"))
}

/// The router's outputs, and the dispatch buffer.
struct Routed {
    ids: Value,
    weights: Value,
    slots: Value,
    slot_weights: Value,
    plan: Value,
    counts: Value,
    rows: Value,
}

/// The router logits of `x`, the router, and the dispatch of `x`.
fn route_rows(g: &mut Graph, c: &MoeConfig, x: Value, router: Value) -> Result<Routed, Failure> {
    let r = c.routing;
    let logits = lowered(kernels::linear_partial(r.tokens, c.hidden, r.lanes(), c.numerics))?;
    let logits = call1(g, &logits, &[x, router])?;
    let outputs = g.call(&lowered(kernels::router(r))?, &[logits])?;
    let &[ids, weights, slots, slot_weights, plan, counts] = outputs.as_slice() else {
        return Err("the router has six outputs".into());
    };
    let dispatch = lowered(kernels::dispatch(r, c.hidden, c.numerics))?;
    let rows = call1(g, &dispatch, &[x, slots])?;
    Ok(Routed { ids, weights, slots, slot_weights, plan, counts, rows })
}

/// The experts' products on `x` (`rows` rows, `experts` experts' weights).
fn expert_products(
    g: &mut Graph,
    c: &MoeConfig,
    (rows, experts): (i64, i64),
    plan: Value,
    x: Value,
    (gate, up, down): (Value, Value, Value),
) -> Result<Value, Failure> {
    let (h, w, f) = (c.hidden, c.width, ExpertFormat::Bf16);
    let swiglu = lowered(kernels::ragged_swiglu(rows, h, w, experts, f, c.numerics))?;
    let hidden = call1(g, &swiglu, &[plan, x, gate, up])?;
    let down_call = lowered(kernels::ragged_dot(rows, w, h, experts, f, c.numerics))?;
    call1(g, &down_call, &[plan, hidden, down])
}

/// The arguments of the experts' weights: `experts` experts' gate, up and
/// down matrices.
fn expert_arguments(g: &mut Graph, c: &MoeConfig, experts: i64) -> (Value, Value, Value) {
    let (h, w) = (c.hidden, c.width);
    let gate = g.argument(spec::bf16([experts, w, h]));
    let up = g.argument(spec::bf16([experts, w, h]));
    let down = g.argument(spec::bf16([experts, h, w]));
    (gate, up, down)
}

/// The MoE MLP on one core. Arguments: `x`, the router, gate, up and down
/// weights, then the shared expert's gate, up, down and gate logit weights
/// if any. Outputs: the MLP's output, the experts chosen, their weights.
fn one_core_graph(c: &MoeConfig) -> Result<Graph, Failure> {
    let r = c.routing;
    let (t, h) = (r.tokens, c.hidden);
    let mut g = Graph::new();
    let x = g.argument(c.numerics.spec([t, h]));
    let router = g.argument(spec::bf16([r.lanes(), h]));
    let weights = expert_arguments(&mut g, c, r.experts);
    let routed = route_rows(&mut g, c, x, router)?;
    let y = expert_products(&mut g, c, (r.rows(), r.experts), routed.plan, routed.rows, weights)?;
    let mut inputs = vec![y, routed.slots, routed.slot_weights];
    if c.shared > 0 {
        let s = c.shared;
        let gate = g.argument(spec::bf16([s, h]));
        let up = g.argument(spec::bf16([s, h]));
        let down = g.argument(spec::bf16([h, s]));
        let logit = g.argument(spec::bf16([128, h]));
        let hidden =
            call1(&mut g, &lowered(kernels::swiglu(t, h, s, c.numerics))?, &[x, gate, up])?;
        let shared = lowered(kernels::linear(t, s, h, false, c.numerics))?;
        let shared = call1(&mut g, &shared, &[hidden, down])?;
        let gate_logit = lowered(kernels::linear_partial(t, h, 128, c.numerics))?;
        let gate_logit = call1(&mut g, &gate_logit, &[x, logit])?;
        inputs.extend([shared, gate_logit]);
    }
    let options = CombineOptions { shared: c.shared > 0, residual: false };
    let combine = lowered(kernels::combine(r, h, options, c.numerics))?;
    let out = call1(&mut g, &combine, &inputs)?;
    g.output(out)?;
    g.output(routed.ids)?;
    g.output(routed.weights)?;
    Ok(g)
}

/// The MoE MLP split by experts over `cores` cores, the rows exchanged with
/// a dense all-to-all ([`Dispatch::Capacity`] rows: each core's rows for
/// core `d` are its `d`-th share). Arguments: `x`, the router weights, the
/// core's share of the gate, up and down weights, the plan of the received
/// rows (`capacity_plan`). Outputs: the MLP's output, the experts chosen.
fn dense_ep_graph(c: &MoeConfig, cores: i64) -> Result<Graph, Failure> {
    let r = c.routing;
    let Dispatch::Capacity(capacity) = r.dispatch else {
        return Err("a dense all-to-all needs a capacity".into());
    };
    let local = r.experts / cores;
    let mut g = Graph::replicated(cores as usize);
    let x = g.argument(c.numerics.spec([r.tokens, c.hidden]));
    let router = g.argument(spec::bf16([r.lanes(), c.hidden]));
    let weights = expert_arguments(&mut g, c, local);
    let tiles = cores * local * capacity / MOE_TILE;
    let plan = g.argument(spec::s32([2, kernels::plan_lanes(tiles)]));
    let routed = route_rows(&mut g, c, x, router)?;
    let received = g.all_to_all(routed.rows, 0, 0, &Groups::All)?;
    let y = expert_products(&mut g, c, (r.rows(), local), plan, received, weights)?;
    let back = g.all_to_all(y, 0, 0, &Groups::All)?;
    let combine = lowered(kernels::combine(r, c.hidden, CombineOptions::default(), c.numerics))?;
    let out = call1(&mut g, &combine, &[back, routed.slots, routed.slot_weights])?;
    g.output(out)?;
    g.output(routed.ids)?;
    Ok(g)
}

/// The MoE MLP split by experts over `cores` cores, the rows exchanged with
/// a ragged all-to-all ([`Dispatch::Sorted`] rows), whose offsets every
/// core computes from the gathered expert counts (`ragged_plan`).
/// Arguments: `x`, the router weights, the core's share of the gate, up and
/// down weights, the core's number (`s32[1]`), the zeros the received rows
/// and the returned ones are written over. Outputs: the MLP's output, the
/// experts chosen.
fn ragged_ep_graph(c: &MoeConfig, cores: i64) -> Result<Graph, Failure> {
    let r = c.routing;
    let local = r.experts / cores;
    let receive = r.receive_rows(cores);
    let mut g = Graph::replicated(cores as usize);
    let x = g.argument(c.numerics.spec([r.tokens, c.hidden]));
    let router = g.argument(spec::bf16([r.lanes(), c.hidden]));
    let weights = expert_arguments(&mut g, c, local);
    let core = g.argument(spec::s32([1]));
    let to_receive = g.argument(c.numerics.spec([receive, c.hidden]));
    let to_return = g.argument(spec::f32([r.rows(), c.hidden]));
    let routed = route_rows(&mut g, c, x, router)?;
    let counts = g.all_gather(routed.counts, 0, &Groups::All)?;
    let plans = g.call(&lowered(kernels::ragged_plan(r, cores))?, &[counts, core])?;
    let &[input_offsets, send_sizes, output_offsets, recv_sizes, back_inputs, back_outputs, plan] =
        plans.as_slice()
    else {
        return Err("ragged_plan has seven outputs".into());
    };
    let received = g.ragged_all_to_all(
        routed.rows,
        to_receive,
        input_offsets,
        send_sizes,
        output_offsets,
        recv_sizes,
        &Groups::All,
    )?;
    let y = expert_products(&mut g, c, (receive, local), plan, received, weights)?;
    let back = g.ragged_all_to_all(
        y,
        to_return,
        back_inputs,
        recv_sizes,
        back_outputs,
        send_sizes,
        &Groups::All,
    )?;
    let combine = lowered(kernels::combine(r, c.hidden, CombineOptions::default(), c.numerics))?;
    let out = call1(&mut g, &combine, &[back, routed.slots, routed.slot_weights])?;
    g.output(out)?;
    g.output(routed.ids)?;
    Ok(g)
}

/// Every program, the expert-parallel ones for `cores` cores.
fn programs(cores: i64) -> Result<Vec<(&'static str, Graph)>, Failure> {
    Ok(vec![
        ("moe_mlp", one_core_graph(&mlp_config())?),
        ("moe_mlp_capacity", one_core_graph(&capacity_config())?),
        ("moe_ep_dense", dense_ep_graph(&ep_config(Dispatch::Capacity(EP_TOKENS)), cores)?),
        ("moe_ep_ragged", ragged_ep_graph(&ep_config(Dispatch::Sorted), cores)?),
    ])
}

/// The weights of the one-core program after `x`, on every core.
fn one_core_weights(
    runtime: &Runtime,
    c: &MoeConfig,
    w: &MoeWeights,
) -> Result<Vec<DeviceArray>, Failure> {
    let (e, h, width, s) = (c.routing.experts, c.hidden, c.width, c.shared);
    let mut arrays = vec![
        runtime.upload(&HostArray::bf16([c.routing.lanes(), h], &w.router)?)?,
        runtime.upload(&HostArray::bf16([e, width, h], &w.gate)?)?,
        runtime.upload(&HostArray::bf16([e, width, h], &w.up)?)?,
        runtime.upload(&HostArray::bf16([e, h, width], &w.down)?)?,
    ];
    if s > 0 {
        let dims = [[s, h], [s, h], [h, s], [128, h]];
        for (values, dims) in w.shared.iter().zip(dims) {
            arrays.push(runtime.upload(&HostArray::bf16(dims, values)?)?);
        }
    }
    Ok(arrays)
}

/// Each core's MLP output and router ids (`s32[tokens, 128]`): the first two
/// outputs of the programs.
type CoreOutputs = (Vec<Vec<f32>>, Vec<Vec<i32>>);

fn program_outputs(outputs: Vec<DeviceArray>) -> Result<CoreOutputs, Failure> {
    let (Some(out), Some(ids)) = (outputs.first(), outputs.get(1)) else {
        return Err("a program without its output and its experts".into());
    };
    let out = out
        .to_host_shards()?
        .iter()
        .map(|a| -> Result<Vec<f32>, Failure> { Ok(a.to_f32()?) })
        .collect::<Result<Vec<_>, _>>()?;
    let ids = ids
        .to_host_shards()?
        .iter()
        .map(|a| -> Result<Vec<i32>, Failure> { Ok(a.to_s32()?) })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((out, ids))
}

/// What the error is measured against, for the reports.
fn basis(valid: bool) -> &'static str {
    if valid {
        "the host MoE with the experts the program chose"
    } else {
        "the host MoE with the host's experts (the program's ids are not valid experts)"
    }
}

/// The MoE MLP of `c` on one core against the host.
fn check_mlp(runtime: &Runtime, name: &str, c: &MoeConfig, seed: u64) -> Result<bool, Failure> {
    let x = mlp_input(c, seed);
    let weights = MoeWeights::for_inputs(c, seed + 1, &[&x])?;
    let program = runtime.compile_graph(&one_core_graph(c)?, name)?;
    let arrays = one_core_weights(runtime, c, &weights)?;
    let x_array = runtime.upload(&act_array([c.routing.tokens, c.hidden], &x, c.numerics)?)?;
    let mut inputs = vec![&x_array];
    inputs.extend(&arrays);
    let (out, ids) = program_outputs(program.run_device(&inputs)?)?;
    let (Some(out), Some(ids)) = (out.first(), ids.first()) else {
        return Err("no output on core 0".into());
    };
    let verdict = judge(c, &weights, &x, (out.as_slice(), ids.as_slice()), &mut Vec::new());
    let host = HostRoute::new(&host_logits(c, &weights.router, &x), c.routing);
    let dropped = host.slots.iter().filter(|s| s.is_none()).count();
    let tolerance = pick_tolerance(c.numerics, 2e-3, 1e-2);
    println!(
        "{name}: max error {:e} (tolerance {tolerance:e}) against {}; the router chose the \
         experts of {} of {} tokens differently from the host; the host drops {dropped} \
         assignments",
        verdict.error,
        basis(verdict.valid),
        verdict.differing,
        c.routing.tokens
    );
    Ok(verdict.valid && verdict.error <= tolerance)
}

/// The expert-parallel MLP over every core of `runtime`, with the dense
/// all-to-all and the ragged one as asked, against the one-core program on
/// each core's tokens and against the host.
fn check_ep(runtime: &Runtime, dense: bool, ragged: bool, seed: u64) -> Result<bool, Failure> {
    let cores = runtime.cores();
    let sorted = ep_config(Dispatch::Sorted);
    let (experts, t, h, w) =
        (sorted.routing.experts, sorted.routing.tokens, sorted.hidden, sorted.width);
    if experts % cores as i64 != 0 {
        println!("moe_ep: {experts} experts do not split over {cores} cores; skipped");
        return Ok(true);
    }
    let local = experts / cores as i64;
    let xs: Vec<Vec<f32>> = (0..cores).map(|core| mlp_input(&sorted, seed + core as u64)).collect();
    let inputs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let weights = MoeWeights::for_inputs(&sorted, seed + 100, &inputs)?;
    let x_shards =
        xs.iter().map(|x| act_array([t, h], x, sorted.numerics)).collect::<Result<Vec<_>, _>>()?;
    let x_array = runtime.upload_shards(&x_shards)?;

    // The one-core program on each core's tokens, every expert on each.
    let program = runtime.compile_graph(&one_core_graph(&sorted)?, "moe_one_core")?;
    let full = one_core_weights(runtime, &sorted, &weights)?;
    let mut arguments = vec![&x_array];
    arguments.extend(&full);
    let one_core = program_outputs(program.run_device(&arguments)?)?;

    // Each core's share of the experts.
    let share = |values: &[f32], dims: [i64; 2]| -> Result<DeviceArray, Failure> {
        let per_core = (local * dims[0] * dims[1]) as usize;
        let shards = values
            .chunks(per_core)
            .map(|chunk| HostArray::bf16([local, dims[0], dims[1]], chunk))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(runtime.upload_shards(&shards)?)
    };
    let router = runtime.upload(&HostArray::bf16([sorted.routing.lanes(), h], &weights.router)?)?;
    let gate = share(&weights.gate, [w, h])?;
    let up = share(&weights.up, [w, h])?;
    let down = share(&weights.down, [h, w])?;
    let dense_config = ep_config(Dispatch::Capacity(EP_TOKENS));
    let mut results = Vec::new();
    if dense {
        let c = &dense_config;
        let program = runtime.compile_graph(&dense_ep_graph(c, cores as i64)?, "moe_ep_dense")?;
        let plan = kernels::capacity_plan(local, cores as i64, EP_TOKENS);
        let lanes = plan.len() as i64 / 2;
        let plan = runtime.upload(&HostArray::s32([2, lanes], &plan)?)?;
        let outputs = program.run_device(&[&x_array, &router, &gate, &up, &down, &plan])?;
        results.push(("moe_ep_dense", c, program_outputs(outputs)?));
    }
    if ragged {
        let program =
            runtime.compile_graph(&ragged_ep_graph(&sorted, cores as i64)?, "moe_ep_ragged")?;
        let numbers =
            (0..cores).map(|c| HostArray::s32([1], &[c as i32])).collect::<Result<Vec<_>, _>>()?;
        let numbers = runtime.upload_shards(&numbers)?;
        let receive = sorted.routing.receive_rows(cores as i64);
        let zeros = vec![0.0f32; receive as usize * h as usize];
        let to_receive = runtime.upload(&act_array([receive, h], &zeros, sorted.numerics)?)?;
        let rows = sorted.routing.rows();
        let zeros = vec![0.0f32; rows as usize * h as usize];
        let to_return = runtime.upload(&HostArray::f32([rows, h], &zeros)?)?;
        let arguments = [&x_array, &router, &gate, &up, &down, &numbers, &to_receive, &to_return];
        let outputs = program.run_device(&arguments)?;
        results.push(("moe_ep_ragged", &sorted, program_outputs(outputs)?));
    }

    let tolerance = pick_tolerance(sorted.numerics, 2e-3, 1e-2);
    let k = sorted.routing.top_k as usize;
    println!(
        "moe_ep on {cores} cores, {t} tokens each, max errors (tolerance {tolerance:e}): each \
         program against the host MoE with the experts its router chose; each split program \
         also against the one-core program on the same core's tokens (all experts on the core)"
    );
    let mut passed = true;
    let (one_out, one_ids) = &one_core;
    for (core, x) in xs.iter().enumerate() {
        let mut cache = Vec::new();
        let (Some(one), Some(one_chosen)) = (one_out.get(core), one_ids.get(core)) else {
            return Err("a core without output".into());
        };
        let mut programs = vec![("one-core program", &sorted, one, one_chosen)];
        for (name, c, (outs, ids)) in &results {
            let (Some(out), Some(chosen)) = (outs.get(core), ids.get(core)) else {
                return Err("a core without output".into());
            };
            programs.push((*name, *c, out, chosen));
        }
        for (name, c, out, chosen) in programs {
            let verdict = judge(c, &weights, x, (out.as_slice(), chosen.as_slice()), &mut cache);
            passed &= verdict.valid && verdict.error <= tolerance;
            let mut line = format!(
                "moe_ep core {core}: {name}: {:e} against {}, {} of {t} tokens routed \
                 differently from the host",
                verdict.error,
                basis(verdict.valid),
                verdict.differing
            );
            if !std::ptr::eq(out, one) {
                if expert_sets(chosen, k) == expert_sets(one_chosen, k) {
                    let error = max_error(out, one);
                    passed &= error <= tolerance;
                    line += &format!("; {error:e} against the one-core program");
                } else {
                    line += "; routed differently from the one-core program: not compared";
                }
            }
            println!("{line}");
        }
    }
    Ok(passed)
}

fn report(name: &str, result: Result<bool, Failure>) -> bool {
    result.unwrap_or_else(|e| {
        println!("{name}: error: {e}");
        false
    })
}

fn main() -> Result<ExitCode, Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("emit") => {
            let dir = Path::new(args.get(1).ok_or("emit needs a directory")?);
            for case in cases()? {
                let lowered = lower(&case.kernel, ExportOptions::default())?;
                std::fs::write(dir.join(format!("{}.mlir", case.name)), lowered.mosaic)?;
            }
            for (name, graph) in programs(8)? {
                std::fs::write(dir.join(format!("{name}.hlo.mlir")), graph.to_stablehlo(name))?;
            }
            Ok(ExitCode::SUCCESS)
        }
        Some("run") => {
            let wanted = &args[1..];
            let selected = |name: &str| wanted.is_empty() || wanted.iter().any(|w| w == name);
            let runtime = Runtime::from_env()?;
            let cores = runtime.num_devices();
            let runtime = runtime.with_cores(cores)?;
            let mut passed = true;
            for case in cases()?.iter().filter(|c| selected(c.name)) {
                let ok = report(case.name, run_case(&runtime, case));
                // Probes report what libtpu does with patterns the kernels
                // avoid; they do not fail the run.
                passed &= ok || case.name.starts_with("probe_");
            }
            for (name, config, seed) in
                [("moe_mlp", mlp_config(), 71), ("moe_mlp_capacity", capacity_config(), 72)]
            {
                if selected(name) {
                    passed &= report(name, check_mlp(&runtime, name, &config, seed));
                }
            }
            let (dense, ragged) = (selected("moe_ep_dense"), selected("moe_ep_ragged"));
            if dense || ragged {
                passed &= report("moe_ep", check_ep(&runtime, dense, ragged, 81));
            }
            Ok(if passed { ExitCode::SUCCESS } else { ExitCode::FAILURE })
        }
        _ => Err("usage: moe_check emit DIR | run [NAME...]".into()),
    }
}
