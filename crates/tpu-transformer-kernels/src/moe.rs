//! Mixture-of-experts building blocks: the router (top-k experts of each
//! token), the moves of token rows into expert order and back, and the
//! grouped products of the experts (megablox's `gmm`, XLA's `ragged_dot`).
//! They make the MoE MLP of Qwen3-Next and Qwen3.5-MoE, whose layers are
//! otherwise those of Qwen3.5: each token goes to its `top_k` experts,
//! weighted by the softmax of their logits over the chosen ones, plus a
//! shared expert gated by a sigmoid.
//!
//! An MoE MLP on one core is
//!
//! ```text
//! logits = linear_partial(x, router)             f32[tokens, lanes]
//! ids, weights, slots, slot_weights, plan, counts = router(logits)
//! rows = dispatch(x, slots)                      [rows, hidden], expert order
//! h = ragged_swiglu(plan, rows, gate, up)        [rows, width]
//! y = ragged_dot(plan, h, down)                  f32[rows, hidden]
//! out = combine(y, slots, slot_weights, shared, shared_gate)
//! ```
//!
//! and split over cores by experts, the rows go to the core of their expert
//! and back with an all-to-all between `dispatch` and `ragged_swiglu`, and
//! between `ragged_dot` and `combine`.
//!
//! Layouts:
//!
//! * An *assignment* is a token's `j`-th expert (`j < top_k`, by decreasing
//!   weight). Per-assignment arrays are `j`-major: row `j * tokens + t` is
//!   token `t`'s `j`-th expert, its value repeated over 128 lanes so that
//!   every kernel reads it as whole tiles.
//! * The *dispatch buffer* has a row per assignment, a copy of its token,
//!   grouped by expert ([`Dispatch`]); the other rows are zeros. Experts
//!   start on a row tile ([`MOE_TILE`] rows): a tile never straddles two
//!   experts, so the grouped product needs no row masks, and the padding
//!   rows, zeros, give zeros. Megablox instead lets tiles straddle groups
//!   and visits such a tile once per group with a row mask; with decoding
//!   batches every expert has a few rows and both read each expert's weights
//!   once, which is the whole cost.
//! * A *plan* (`s32[2, plan_lanes(tiles)]`, `tiles` the row tiles of the
//!   buffer) drives the grouped products: step `i` computes row tile `plan[0,
//!   i]` with expert `plan[1, i]` while `i < plan[0, L - 1]` (`L` the plan's
//!   width), and writes zeros into tile `plan[0, i]` after that. Each tile is
//!   named by exactly one step, and the steps of an expert are consecutive,
//!   so that its weights are read once per column block (megablox's
//!   `m_tile_ids` and `group_ids`). The router writes the plan of its own
//!   buffer; [`capacity_plan`] and [`ragged_plan`] give those of the buffers
//!   an all-to-all hands to the core of the experts.

use tpu_kernel::DimensionSemantics::{Arbitrary, Parallel};
use tpu_kernel::{
    CmpIPredicate, Comparison, ContractPrecision, DType, DotOptions, Grid, IndexMap, Ix, Kernel,
    KernelBuilder, KernelError, OperandSpec, Pred, Ref, ScratchSpec, SmemRef, Tile,
};
use tpu_types::{TensorSpec, spec};

use tpu_kiln::{Int, KilnError, Kx, Scalar as Sc, Smem, with_builder};

use super::linear::{INT4_OUTPUT_BLOCK, INT4_PER_WORD, project, sigmoid, silu};
use super::{CHUNK_VMEM_LIMIT, Numerics};

/// Rows of a row tile of the dispatch buffer: one `bf16` tile. Each expert's
/// rows start on a tile, and the grouped products work a tile at a time.
pub const MOE_TILE: i64 = 16;

/// Lanes of a vector register.
const LANES: i64 = 128;

/// Rows of the dispatch buffer that `dispatch` and `combine` move per grid
/// step: one lane per row in their selection tiles.
const BLOCK_ROWS: i64 = 128;

/// Largest weight block, in bytes. Mosaic pipelines two of them (four for
/// `ragged_swiglu`), which must fit the scoped VMEM of the core.
const MAX_BLOCK_BYTES: i64 = 2 << 20;

fn round_up(x: i64, multiple: i64) -> i64 {
    (x + multiple - 1) / multiple * multiple
}

/// Lanes of the plan of a buffer of `tiles` row tiles: room for a step per
/// tile and, in the last lane, the number of steps in use.
pub fn plan_lanes(tiles: i64) -> i64 {
    round_up(tiles + 1, LANES)
}

/// How the router lays the assignments out in the dispatch buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// Sorted by expert, each expert's rows padded to whole tiles, nothing
    /// dropped. Within an expert, assignments are in `j`-major order. The
    /// buffer's size ([`Routing::rows`]) is a bound; the plan says how many
    /// tiles hold rows. The rows bound for core `d` (experts `d * experts /
    /// cores..`) are contiguous, so a ragged all-to-all can send them.
    Sorted,
    /// A fixed capacity per expert: expert `e` owns rows `e * capacity..(e +
    /// 1) * capacity` and keeps its first `capacity` assignments in `j`-major
    /// order; the others are dropped (slot `-1`, weight 0). The rows bound
    /// for core `d` are the same number for every core, as a dense
    /// all-to-all wants. `capacity` is a multiple of [`MOE_TILE`].
    Capacity(i64),
}

/// The routing of a batch of tokens to their experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Routing {
    /// Tokens, a multiple of 16.
    pub tokens: i64,
    /// Experts.
    pub experts: i64,
    /// Experts per token, at most `experts`.
    pub top_k: i64,
    /// The weights of a token's experts are the softmax of their logits
    /// over the chosen ones (Qwen3-MoE's `norm_topk_prob`); otherwise over
    /// every expert.
    pub normalize: bool,
    /// The layout of the dispatch buffer.
    pub dispatch: Dispatch,
}

impl Routing {
    /// Assignments: `tokens * top_k`.
    pub fn assignments(self) -> i64 {
        self.tokens * self.top_k
    }

    /// Width of the router logits: `experts` rounded up to 128 (the extra
    /// lanes are never chosen).
    pub fn lanes(self) -> i64 {
        round_up(self.experts, LANES)
    }

    /// Rows of the dispatch buffer, a multiple of 128. For
    /// [`Dispatch::Sorted`], a bound: each expert with assignments adds less
    /// than a tile of padding.
    pub fn rows(self) -> i64 {
        match self.dispatch {
            Dispatch::Sorted => {
                let a = self.assignments();
                round_up(MOE_TILE * (a / MOE_TILE + self.experts.min(a)), BLOCK_ROWS)
            }
            Dispatch::Capacity(capacity) => self.experts * capacity,
        }
    }

    /// Row tiles of the dispatch buffer.
    pub fn tiles(self) -> i64 {
        self.rows() / MOE_TILE
    }

    /// Rows a core can receive from `cores` cores, each sending the rows of
    /// its [`Dispatch::Sorted`] buffer that go to the core's `experts /
    /// cores` experts: the size of the buffer of [`ragged_plan`].
    pub fn receive_rows(self, cores: i64) -> i64 {
        let local = self.experts / cores.max(1);
        let a = self.assignments();
        round_up(cores.max(1) * MOE_TILE * (a / MOE_TILE + local.min(a)), BLOCK_ROWS)
    }

    fn check(self) -> Result<(), KernelError> {
        let shape = self.tokens > 0
            && self.tokens % 16 == 0
            && self.experts > 0
            && self.top_k > 0
            && self.top_k <= self.experts
            && self.top_k <= LANES;
        if !shape {
            return Err(KernelError::Shape(format!(
                "routing {} tokens (a multiple of 16) to {} of {} experts",
                self.tokens, self.top_k, self.experts
            )));
        }
        if let Dispatch::Capacity(capacity) = self.dispatch
            && (capacity <= 0 || capacity % MOE_TILE != 0 || self.rows() % BLOCK_ROWS != 0)
        {
            return Err(KernelError::Shape(format!(
                "a capacity of {capacity} rows per expert: need whole tiles of {MOE_TILE} and \
                 {} experts' rows in blocks of {BLOCK_ROWS}",
                self.experts
            )));
        }
        Ok(())
    }
}

/// The router: each token's `top_k` experts and their weights, where each
/// assignment goes in the dispatch buffer, and the plan of the grouped
/// products over that buffer.
///
/// Input: the logits, `f32[tokens, lanes]` (`lanes` = [`Routing::lanes`];
/// lanes from `experts` on are ignored), e.g. from
/// [`super::linear_partial`] with the router matrix padded with zero rows.
///
/// Outputs:
/// 0. `s32[tokens, 128]`: the experts, by decreasing logit (the lowest
///    index first among equal logits), choice `j` in lane `j` (lanes from
///    `top_k` on hold -1);
/// 1. `f32[tokens, 128]`: their weights, `exp(l_j - l_0) / sum`, the sum
///    over the chosen experts or, without [`Routing::normalize`], over all
///    (lanes from `top_k` on hold 0);
/// 2. `s32[top_k * tokens, 128]`: the dispatch row of each assignment
///    (`j`-major, repeated over the lanes), `-1` if dropped;
/// 3. `f32[top_k * tokens, 128]`: the weight of each assignment, 0 if
///    dropped;
/// 4. `s32[2, plan_lanes(tiles)]`: the plan of the buffer (see the module):
///    tile `i` at step `i`, with the expert owning it;
/// 5. `s32[1, lanes]`: the assignments of each expert, dropped ones
///    included.
///
/// Counting is done with one-hot tiles: an assignment's rank among those of
/// its expert is a product with a strictly lower triangular matrix (exact:
/// the operands are 0 and 1), and the experts' first rows a prefix sum over
/// the lanes (a product at `f32` precision, exact for integers below 2^24).
pub fn router(routing: Routing) -> Result<Kernel, KernelError> {
    routing.check()?;
    let Routing { tokens, experts, top_k, normalize, .. } = routing;
    let lanes = routing.lanes();
    let assignments = routing.assignments();
    Kernel::builder("moe_router")
        .input(OperandSpec::vmem(spec::f32([tokens, lanes])))
        .output(OperandSpec::vmem(spec::s32([tokens, LANES])))
        .output(OperandSpec::vmem(spec::f32([tokens, LANES])))
        .output(OperandSpec::vmem(spec::s32([assignments, LANES])))
        .output(OperandSpec::vmem(spec::f32([assignments, LANES])))
        .output(OperandSpec::vmem(spec::s32([2, plan_lanes(routing.tiles())])))
        .output(OperandSpec::vmem(spec::s32([1, lanes])))
        .build(move |b, args| {
            let logits = b.load(&args.input(0)?)?;
            let (choices, masked) = choose(b, logits, experts, top_k)?;
            let weights = choice_weights(b, &choices, masked, normalize)?;
            let places = place(b, routing, &choices, &weights)?;

            // Choice `j` in lane `j` of whole lane tiles: narrower `[tokens,
            // top_k]` tiles came out wrong on a v5e (libtpu 0.0.50).
            let column = b.iota(&[tokens, LANES], 1)?;
            let mut ids = b.full(&[tokens, LANES], DType::S32, -1.0)?;
            let mut picked = b.full(&[tokens, LANES], DType::F32, 0.0)?;
            for (j, (choice, weight)) in choices.iter().zip(&weights).enumerate() {
                let wanted = b.splat(j as f64, column)?;
                let here = b.compare_tiles(column, Comparison::Eq, wanted)?;
                let index = b.broadcast_to(choice.index, &[tokens, LANES])?;
                ids = b.select_tiles(here, index, ids)?;
                let weight = b.broadcast_to(*weight, &[tokens, LANES])?;
                picked = b.select_tiles(here, weight, picked)?;
            }
            b.store(&args.output(0)?, ids)?;
            b.store(&args.output(1)?, picked)?;

            let (slots, slot_weights) = (args.output(2)?, args.output(3)?);
            for (j, (slot, weight)) in places.slots.iter().zip(&places.weights).enumerate() {
                let rows = [Ix::ds((j as i64 * tokens) as i32, tokens), Ix::All];
                let slot = b.broadcast_to(*slot, &[tokens, LANES])?;
                b.store(&slots.at(rows), slot)?;
                let weight = b.broadcast_to(*weight, &[tokens, LANES])?;
                b.store(&slot_weights.at(rows), weight)?;
            }
            b.store(&args.output(4)?, places.plan)?;
            let counts = b.cast(places.counts, DType::S32)?;
            b.store(&args.output(5)?, counts)
        })
}

/// One of a token's experts, for every token.
struct Choice {
    /// Its logit, `f32[tokens, 1]`.
    logit: Tile,
    /// Its index, `s32[tokens, 1]`.
    index: Tile,
    /// 1 in its lane, `f32[tokens, lanes]`.
    onehot: Tile,
}

/// The `top_k` largest logits of each row of `logits` (`f32[tokens, lanes]`,
/// lanes from `experts` on ignored), the first lane winning ties, as the
/// argmax of `pick` does; and the logits with the ignored lanes at `-inf`.
fn choose(
    b: &mut KernelBuilder<'_>,
    logits: Tile,
    experts: i64,
    top_k: i64,
) -> Result<(Vec<Choice>, Tile), KernelError> {
    let dims = b.dims(logits);
    let lane = b.iota(&dims, 1)?;
    let count = b.splat(experts as f64, lane)?;
    let real = b.compare_tiles(lane, Comparison::Lt, count)?;
    let lowest = b.neg_inf(&dims, DType::F32)?;
    let masked = b.select_tiles(real, logits, lowest)?;
    let past_end = b.splat(f64::from(i32::MAX), lane)?;
    let one = b.full(&dims, DType::F32, 1.0)?;
    let zero = b.full(&dims, DType::F32, 0.0)?;
    let mut left = masked;
    let mut choices = Vec::new();
    for _ in 0..top_k {
        let logit = b.reduce_max(left, 1)?;
        let spread = b.broadcast_to(logit, &dims)?;
        let is_best = b.compare_tiles(left, Comparison::Eq, spread)?;
        let candidates = b.select_tiles(is_best, lane, past_end)?;
        let index = b.reduce_min(candidates, 1)?;
        let spread = b.broadcast_to(index, &dims)?;
        let chosen = b.compare_tiles(lane, Comparison::Eq, spread)?;
        left = b.select_tiles(chosen, lowest, left)?;
        let onehot = b.select_tiles(chosen, one, zero)?;
        choices.push(Choice { logit, index, onehot });
    }
    Ok((choices, masked))
}

/// The weight of each choice, `f32[tokens, 1]`: `exp(l_j - l_0)` over the sum
/// of those of the choices (`normalize`) or of every expert (`masked`, the
/// logits with `-inf` past the experts).
fn choice_weights(
    b: &mut KernelBuilder<'_>,
    choices: &[Choice],
    masked: Tile,
    normalize: bool,
) -> Result<Vec<Tile>, KernelError> {
    let top = choices.first().ok_or_else(|| KernelError::Shape("no expert chosen".into()))?.logit;
    let mut exps = Vec::with_capacity(choices.len());
    for choice in choices {
        let difference = b.sub(choice.logit, top)?;
        exps.push(b.exp(difference)?);
    }
    let total = if normalize {
        let mut sum = exps[0];
        for &e in &exps[1..] {
            sum = b.add(sum, e)?;
        }
        sum
    } else {
        let dims = b.dims(masked);
        let top = b.broadcast_to(top, &dims)?;
        let difference = b.sub(masked, top)?;
        let all = b.exp(difference)?;
        b.reduce_sum(all, 1)?
    };
    exps.iter().map(|&e| b.div(e, total)).collect()
}

/// Where the assignments go.
struct Places {
    /// The dispatch row of each choice, `s32[tokens, 1]`, `-1` if dropped.
    slots: Vec<Tile>,
    /// Its weight, 0 if dropped.
    weights: Vec<Tile>,
    /// The plan, `s32[2, plan_lanes(tiles)]`.
    plan: Tile,
    /// The assignments of each expert, `f32[1, lanes]`.
    counts: Tile,
}

/// Places the assignments of `choices` in the dispatch buffer of `routing`.
fn place(
    b: &mut KernelBuilder<'_>,
    routing: Routing,
    choices: &[Choice],
    weights: &[Tile],
) -> Result<Places, KernelError> {
    let (t, lanes) = (routing.tokens, routing.lanes());
    // lower[r, c] = 1 for c < r: the tokens before token r.
    let rows = b.iota(&[t, t], 0)?;
    let columns = b.iota(&[t, t], 1)?;
    let earlier = b.compare_tiles(columns, Comparison::Lt, rows)?;
    let one = b.full(&[t, t], DType::BF16, 1.0)?;
    let zero = b.full(&[t, t], DType::BF16, 0.0)?;
    let lower = b.select_tiles(earlier, one, zero)?;
    // Assignments of the earlier choices, per expert.
    let mut before = b.full(&[1, lanes], DType::F32, 0.0)?;
    let mut ranks = Vec::with_capacity(choices.len());
    for choice in choices {
        let onehot = b.cast(choice.onehot, DType::BF16)?;
        let within = b.dot(lower, onehot)?;
        let earlier = b.broadcast_to(before, &[t, lanes])?;
        let rank = b.add(within, earlier)?;
        let rank = b.mul(rank, choice.onehot)?;
        ranks.push(b.reduce_sum(rank, 1)?);
        let count = b.reduce_sum(choice.onehot, 0)?;
        before = b.add(before, count)?;
    }
    let counts = before;

    // The first row of each expert, the tile after its last, and the tiles
    // in use.
    let tile = MOE_TILE as f64;
    let (starts, ends, used) = match routing.dispatch {
        Dispatch::Sorted => {
            let up = b.splat(tile - 1.0, counts)?;
            let tiles = b.add(counts, up)?;
            let inverse = b.splat(1.0 / tile, tiles)?;
            let tiles = b.mul(tiles, inverse)?;
            // Truncated: whole tiles, `ceil(count / tile)`.
            let tiles = b.cast(tiles, DType::S32)?;
            let tiles = b.cast(tiles, DType::F32)?;
            let size = b.splat(tile, tiles)?;
            let padded = b.mul(tiles, size)?;
            let starts = exclusive_sum(b, padded)?;
            let ends = b.add(starts, padded)?;
            let inverse = b.splat(1.0 / tile, ends)?;
            let ends = b.mul(ends, inverse)?;
            (starts, ends, Used::Sum(tiles))
        }
        Dispatch::Capacity(capacity) => {
            let lane = b.iota(&[1, lanes], 1)?;
            let lane = b.cast(lane, DType::F32)?;
            let size = b.splat(capacity as f64, lane)?;
            let starts = b.mul(lane, size)?;
            let ends = b.add(starts, size)?;
            let inverse = b.splat(1.0 / tile, ends)?;
            let ends = b.mul(ends, inverse)?;
            (starts, ends, Used::Constant(routing.tiles()))
        }
    };

    let starts = b.broadcast_to(starts, &[t, lanes])?;
    let mut slots = Vec::with_capacity(choices.len());
    let mut kept = Vec::with_capacity(choices.len());
    for ((choice, &rank), &weight) in choices.iter().zip(&ranks).zip(weights) {
        let start = b.mul(choice.onehot, starts)?;
        let start = b.reduce_sum(start, 1)?;
        let slot = b.add(start, rank)?;
        let (slot, weight) = match routing.dispatch {
            Dispatch::Sorted => (slot, weight),
            Dispatch::Capacity(capacity) => {
                let limit = b.splat(capacity as f64, rank)?;
                let fits = b.compare_tiles(rank, Comparison::Lt, limit)?;
                (b.select_or_literal(fits, slot, -1.0)?, b.select_or_literal(fits, weight, 0.0)?)
            }
        };
        slots.push(b.cast(slot, DType::S32)?);
        kept.push(weight);
    }
    let plan = plan_tile(b, routing, ends, used)?;
    Ok(Places { slots, weights: kept, plan, counts })
}

/// The number of row tiles in use.
enum Used {
    /// The sum of the tiles of each expert (`f32[1, lanes]`).
    Sum(Tile),
    /// Every tile of the buffer.
    Constant(i64),
}

/// [`Used`] in every element of an `f32[rows, width]` tile.
///
/// The sum is a product with ones at `f32` precision (exact for integers
/// below 2^24), made directly in the shape it is needed in. On a v5e (libtpu
/// 0.0.50) the sorted plan was wrong when this sum was a lane reduction of
/// the one-row tile into a `[1, 1]` tile, broadcast to the plan, and the
/// capacity plan, whose `[1, 1]` tile was a constant, was right
/// (`moe_check`'s `probe_row_sum` checks that reduction alone).
fn used_tile(
    b: &mut KernelBuilder<'_>,
    used: &Used,
    rows: i64,
    width: i64,
) -> Result<Tile, KernelError> {
    match *used {
        Used::Constant(tiles) => b.full(&[rows, width], DType::F32, tiles as f64),
        Used::Sum(tiles) => {
            let lanes = b.dims(tiles)[1];
            let spread = b.broadcast_to(tiles, &[rows, lanes])?;
            let ones = b.full(&[lanes, width], DType::F32, 1.0)?;
            let exact =
                DotOptions { precision: Some(ContractPrecision::Fp32), ..DotOptions::default() };
            b.dot_with(spread, ones, exact)
        }
    }
}

/// `out[e] = sum of row[e'] for e' < e` for a `f32[1, lanes]` row of
/// integers, exactly (a product at `f32` precision).
fn exclusive_sum(b: &mut KernelBuilder<'_>, row: Tile) -> Result<Tile, KernelError> {
    let lanes = b.dims(row)[1];
    let from = b.iota(&[lanes, lanes], 0)?;
    let to = b.iota(&[lanes, lanes], 1)?;
    let before = b.compare_tiles(from, Comparison::Lt, to)?;
    let one = b.full(&[lanes, lanes], DType::F32, 1.0)?;
    let zero = b.full(&[lanes, lanes], DType::F32, 0.0)?;
    let upper = b.select_tiles(before, one, zero)?;
    // Eight rows: a whole sublane tile for the MXU.
    let rows = b.broadcast_to(row, &[8, lanes])?;
    let exact = DotOptions { precision: Some(ContractPrecision::Fp32), ..DotOptions::default() };
    let sums = b.dot_with(rows, upper, exact)?;
    b.slice(sums, &[0, 0], &[1, lanes])
}

/// The plan of the router's buffer: step `i` is tile `i`, whose expert is
/// the number of experts whose tiles end at or before it (`ends`,
/// `f32[1, lanes]`), counted at the last tile in use for the steps after it
/// (so that they keep its weights); the tiles in use in the last lane.
fn plan_tile(
    b: &mut KernelBuilder<'_>,
    routing: Routing,
    ends: Tile,
    used: Used,
) -> Result<Tile, KernelError> {
    let (lanes, width) = (routing.lanes(), plan_lanes(routing.tiles()));
    let ends = b.cast(ends, DType::S32)?;
    // Steps on the sublanes, experts on the lanes.
    let total = used_tile(b, &used, width, lanes)?;
    let one = b.full(&[width, lanes], DType::F32, 1.0)?;
    let last = b.sub(total, one)?;
    let last = b.cast(last, DType::S32)?;
    let step = b.iota(&[width, lanes], 0)?;
    let step = b.min(step, last)?;
    let ends = b.broadcast_to(ends, &[width, lanes])?;
    let done = b.compare_tiles(ends, Comparison::Le, step)?;
    let lane = b.iota(&[width, lanes], 1)?;
    let count = b.splat(routing.experts as f64, lane)?;
    let real = b.compare_tiles(lane, Comparison::Lt, count)?;
    let done = b.mask_and(done, real)?;
    let one = b.full(&[width, lanes], DType::BF16, 1.0)?;
    let zero = b.full(&[width, lanes], DType::BF16, 0.0)?;
    let done = b.select_tiles(done, one, zero)?;
    // Summed over the lanes into a row, steps on the lanes: `ones @ done.T`.
    let ones = b.full(&[8, lanes], DType::BF16, 1.0)?;
    let by_rows = DotOptions { transpose_rhs: true, ..DotOptions::default() };
    let experts = b.dot_with(ones, done, by_rows)?;
    let experts = b.cast(experts, DType::S32)?;
    let lane = b.iota(&[8, width], 1)?;
    let last_lane = b.splat((width - 1) as f64, lane)?;
    let is_count = b.compare_tiles(lane, Comparison::Eq, last_lane)?;
    let used = used_tile(b, &used, 8, width)?;
    let used = b.cast(used, DType::S32)?;
    let tiles = b.select_tiles(is_count, used, lane)?;
    let row = b.iota(&[8, width], 0)?;
    let first_row = b.full(&[8, width], DType::S32, 0.0)?;
    let first = b.compare_tiles(row, Comparison::Eq, first_row)?;
    let plan = b.select_tiles(first, tiles, experts)?;
    b.slice(plan, &[0, 0], &[2, width])
}

/// For the [`BLOCK_ROWS`] dispatch rows of the current grid step,
/// `f32[tokens, 128]`: lane `c` of row `t` is 1 (or the assignment's weight,
/// with `weights`) when one of token `t`'s assignments goes to row `c` of the
/// block. `slots` and `weights` are the router's outputs 2 and 3.
fn selection(
    b: &mut KernelBuilder<'_>,
    slots: &Ref,
    weights: Option<&Ref>,
    tokens: i64,
    top_k: i64,
) -> Result<Tile, KernelError> {
    let block = b.program_id(0)?;
    let first = b.imul(block, BLOCK_ROWS as i32);
    let lane = b.iota(&[tokens, LANES], 1)?;
    let first = b.broadcast(first, lane)?;
    let row = b.add(lane, first)?;
    let one = b.full(&[tokens, LANES], DType::F32, 1.0)?;
    let zero = b.full(&[tokens, LANES], DType::F32, 0.0)?;
    let mut sum = zero;
    for j in 0..top_k {
        let window = [Ix::ds((j * tokens) as i32, tokens), Ix::All];
        let slot = b.load(&slots.at(window))?;
        let hit = b.compare_tiles(slot, Comparison::Eq, row)?;
        let value = match weights {
            Some(weights) => b.load(&weights.at(window))?,
            None => one,
        };
        let picked = b.select_tiles(hit, value, zero)?;
        sum = b.add(sum, picked)?;
    }
    Ok(sum)
}

fn row_blocks() -> IndexMap {
    IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]))
}

/// Copies each token into the rows of its assignments: the dispatch buffer
/// (`[rows, hidden]`, rows = [`Routing::rows`], the other rows zeros) of
/// `x` (`[tokens, hidden]`); activations of the `numerics` type.
///
/// Inputs: `x`, the router's slots (output 2). Grid step `i` makes rows
/// `128 i..128 (i + 1)` as `selection.T @ x`, a 0/1 product at `f32`
/// precision, which copies the values exactly.
pub fn dispatch(routing: Routing, hidden: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    routing.check()?;
    let (tokens, top_k, rows) = (routing.tokens, routing.top_k, routing.rows());
    Kernel::builder("moe_dispatch")
        .grid(Grid::new([rows / BLOCK_ROWS]).semantics([Parallel]))
        .input(OperandSpec::vmem(numerics.spec([tokens, hidden])))
        .input(OperandSpec::vmem(spec::s32([routing.assignments(), LANES])))
        .output(OperandSpec::blocked(
            numerics.spec([rows, hidden]),
            [BLOCK_ROWS, hidden],
            row_blocks(),
        ))
        .vmem_limit(CHUNK_VMEM_LIMIT)
        .build(move |b, args| {
            let picks = selection(b, &args.input(1)?, None, tokens, top_k)?;
            let x = b.load(&args.input(0)?)?;
            let x = b.cast(x, DType::F32)?;
            let gather = DotOptions {
                transpose_lhs: true,
                precision: Some(ContractPrecision::Fp32),
                ..DotOptions::default()
            };
            let rows = b.dot_with(picks, x, gather)?;
            let rows = b.cast(rows, numerics.dtype())?;
            b.store(&args.output(0)?, rows)
        })
}

/// What [`combine`] adds to the experts' weighted outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CombineOptions {
    /// The shared expert: two more inputs, its output (`[tokens, hidden]`)
    /// and its gate logit (`f32[tokens, 128]`, lane 0, e.g. from
    /// [`super::linear_partial`] with the gate's row padded to 128), which
    /// scales it by `sigmoid(logit)` (Qwen3-Next's `shared_expert_gate`).
    pub shared: bool,
    /// A residual input, `[tokens, hidden]`, last.
    pub residual: bool,
}

/// Each token's output: the sum of its experts' outputs (`y`, `f32[rows,
/// hidden]`, rows in the dispatch layout) times their weights, plus what
/// `options` adds, rounded once to the `numerics` type.
///
/// Inputs: `y`, the router's slots and slot weights (outputs 2 and 3), then
/// the inputs of `options`; the shared expert's output and the residual of
/// the `numerics` type. Output: `[tokens, hidden]`. Grid step `i` adds
/// `weights @ y[128 i..128 (i + 1)]` (at `f32` precision) into an `f32`
/// accumulator; dropped assignments and padding rows weigh 0.
pub fn combine(
    routing: Routing,
    hidden: i64,
    options: CombineOptions,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    routing.check()?;
    let (tokens, top_k, rows) = (routing.tokens, routing.top_k, routing.rows());
    let steps = rows / BLOCK_ROWS;
    let assignments = routing.assignments();
    let mut builder = Kernel::builder("moe_combine")
        .grid(Grid::new([steps]).semantics([Arbitrary]))
        .input(OperandSpec::blocked(spec::f32([rows, hidden]), [BLOCK_ROWS, hidden], row_blocks()))
        .input(OperandSpec::vmem(spec::s32([assignments, LANES])))
        .input(OperandSpec::vmem(spec::f32([assignments, LANES])));
    if options.shared {
        builder = builder
            .input(OperandSpec::vmem(numerics.spec([tokens, hidden])))
            .input(OperandSpec::vmem(spec::f32([tokens, LANES])));
    }
    if options.residual {
        builder = builder.input(OperandSpec::vmem(numerics.spec([tokens, hidden])));
    }
    builder
        .output(OperandSpec::vmem(numerics.spec([tokens, hidden])))
        .scratch(ScratchSpec::Vmem(spec::f32([tokens, hidden])))
        .vmem_limit(CHUNK_VMEM_LIMIT)
        .build(move |b, args| {
            let step = b.program_id(0)?;
            let total = args.take_vmem(0)?;
            let is_first = b.eq(step, 0);
            b.when(is_first, |b| {
                let zero = b.zeros_like(&total)?;
                b.store(&total, zero)
            })?;
            let slot_weights = args.input(2)?;
            let weights = selection(b, &args.input(1)?, Some(&slot_weights), tokens, top_k)?;
            let y = b.load(&args.input(0)?)?;
            let exact =
                DotOptions { precision: Some(ContractPrecision::Fp32), ..DotOptions::default() };
            let part = b.dot_with(weights, y, exact)?;
            let sum = b.load(&total)?;
            let sum = b.add(sum, part)?;
            b.store(&total, sum)?;

            let shared = if options.shared { Some((args.input(3)?, args.input(4)?)) } else { None };
            let residual = match (options.residual, options.shared) {
                (true, true) => Some(args.input(5)?),
                (true, false) => Some(args.input(3)?),
                (false, _) => None,
            };
            let out = args.output(0)?;
            let is_last = b.eq(step, (steps - 1) as i32);
            b.when(is_last, |b| {
                let mut y = sum;
                if let Some((shared, gate)) = shared {
                    let gate = b.load(&gate)?;
                    let lane = b.iota(&[tokens, LANES], 1)?;
                    let first = b.full(&[tokens, LANES], DType::S32, 0.0)?;
                    let is_logit = b.compare_tiles(lane, Comparison::Eq, first)?;
                    let gate = b.select_or_literal(is_logit, gate, 0.0)?;
                    let gate = b.reduce_sum(gate, 1)?;
                    let gate = sigmoid(b, gate)?;
                    let gate = b.broadcast_to(gate, &[tokens, hidden])?;
                    let shared = b.load(&shared)?;
                    let shared = b.cast(shared, DType::F32)?;
                    let shared = b.mul(shared, gate)?;
                    y = b.add(y, shared)?;
                }
                if let Some(residual) = residual {
                    let residual = b.load(&residual)?;
                    let residual = b.cast(residual, DType::F32)?;
                    y = b.add(y, residual)?;
                }
                let y = b.cast(y, numerics.dtype())?;
                b.store(&out, y)
            })
        })
}

/// How the experts' weight matrices of a grouped product are stored.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertFormat {
    /// `bf16[experts, n, k]`: each expert's `[out, in]` matrix, as the
    /// checkpoints store them.
    #[default]
    Bf16,
    /// Int4 weights in groups of `group` inputs, with scales of the `scales`
    /// type (`f32` or `bf16`): each expert's `[k, n]` matrix packed as
    /// [`super::linear_int4`] reads it ([`super::pack_int4`], for
    /// [`ragged_swiglu`]: `s32[experts, k / 8, n]`, `k / 8` a multiple of
    /// `max(group, 128)`) or as [`super::linear_int4_partial`] reads it
    /// ([`super::pack_int4_outputs`], for [`ragged_dot`]: `s32[experts, k, n /
    /// 8]`, `k` a multiple of `max(group, 128)` and `n` of 1024), and scales
    /// `[experts, k / group, n]`. An MoE's experts are narrow: the
    /// projections into them have few outputs and the one out of them few
    /// inputs, which these two packings take.
    Int4 {
        /// Inputs per group of scales.
        group: i64,
        /// Type of the scales.
        scales: DType,
    },
}

/// The block of the weights of the expert of the current step (`plan[1,
/// step]`, `grid[1]`) and column block `grid[0]`: along the second
/// dimension (`[experts, n, k]` matrices) or, `by_columns`, the third
/// (int4, `[experts, rows, n]`).
fn expert_block(by_columns: bool) -> IndexMap {
    IndexMap::new(move |ib, grid| {
        let plan = ib.prefetch(0)?;
        let expert = ib.smem_load(&plan, &[1.into(), grid[1].into()])?;
        let zero = ib.constant(0);
        Ok(if by_columns { vec![expert, zero, grid[0]] } else { vec![expert, grid[0], zero] })
    })
}

/// The row tile of the current step (`plan[0, step]`), in column block
/// `grid[0]` (`columns`) or whole.
fn tile_block(columns: bool) -> IndexMap {
    IndexMap::new(move |ib, grid| {
        let plan = ib.prefetch(0)?;
        let tile = ib.smem_load(&plan, &[0.into(), grid[1].into()])?;
        let column = if columns { grid[0] } else { ib.constant(0) };
        Ok(vec![tile, column])
    })
}

/// Whether the current step computes (`step < plan[0, width - 1]`).
fn in_use(b: &mut KernelBuilder<'_>, plan: &SmemRef, width: i64) -> Result<Pred, KernelError> {
    let step = b.program_id(1)?;
    let used = b.smem_load(plan, &[0.into(), ((width - 1) as i32).into()])?;
    Ok(b.compare(step, CmpIPredicate::Slt, used))
}

fn check_rows(rows: i64, experts: i64) -> Result<(), KernelError> {
    if rows <= 0 || rows % MOE_TILE != 0 || experts <= 0 {
        return Err(KernelError::Shape(format!(
            "a grouped product over {rows} rows (whole tiles of {MOE_TILE}) and {experts} experts"
        )));
    }
    Ok(())
}

/// The widest multiple of 128 that divides `n` and keeps a `[block, k]`
/// block of `bytes`-byte weights within [`MAX_BLOCK_BYTES`] (128 if none
/// does), or `n` itself when it is not a multiple of 128 and fits.
fn block_width(n: i64, k: i64, bytes: i64) -> Result<i64, KernelError> {
    let fits = |b: i64| b * k * bytes <= MAX_BLOCK_BYTES;
    if n % LANES != 0 {
        return if fits(n) {
            Ok(n)
        } else {
            Err(KernelError::Shape(format!("no block width for {n} outputs of {k} inputs")))
        };
    }
    Ok((1..=n / LANES).rev().map(|m| m * LANES).find(|&b| n % b == 0 && fits(b)).unwrap_or(LANES))
}

/// The grouped product: each row tile of `x` (`[rows, k]`, of the `numerics`
/// type) times the transposed weights of its expert, as the plan says
/// (`x[tile] @ w[expert].T`); megablox's `gmm` with `transpose_rhs`, XLA's
/// `ragged_dot` on the dispatch layout.
///
/// Inputs: the plan (scalar prefetch, `s32[2, plan_lanes(rows / 16)]`), `x`,
/// and the weights of `experts` experts in `format` ([`ExpertFormat`]; int4
/// packed by outputs). Output: `f32[rows, n]`, zeros in the tiles of the
/// steps out of use.
///
/// The grid is (column blocks, steps): for each block of outputs, the steps
/// in order, so that an expert's block of weights is fetched once and kept
/// while its tiles go by.
pub fn ragged_dot(
    rows: i64,
    k: i64,
    n: i64,
    experts: i64,
    format: ExpertFormat,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    check_rows(rows, experts)?;
    let tiles = rows / MOE_TILE;
    let width = plan_lanes(tiles);
    let (bn, weights) = match format {
        ExpertFormat::Bf16 => {
            let bn = block_width(n, k, 2)?;
            let w =
                OperandSpec::blocked(spec::bf16([experts, n, k]), [1, bn, k], expert_block(false));
            (bn, vec![w])
        }
        ExpertFormat::Int4 { group, scales } => {
            check_int4_outputs(k, n, group)?;
            let packed = OperandSpec::blocked(
                spec::s32([experts, k, n / INT4_PER_WORD]),
                [1, k, LANES],
                expert_block(true),
            );
            let scales = OperandSpec::blocked(
                TensorSpec::new(scales, vec![experts, k / group, n]),
                [1, k / group, INT4_OUTPUT_BLOCK],
                expert_block(true),
            );
            (INT4_OUTPUT_BLOCK, vec![packed, scales])
        }
    };
    let count = weights.len();
    let mut builder = Kernel::builder("moe_ragged_dot")
        .grid(Grid::new([n / bn, tiles]).semantics([Parallel, Arbitrary]))
        .scalar_prefetch(spec::s32([2, width]))
        .input(OperandSpec::blocked(numerics.spec([rows, k]), [MOE_TILE, k], tile_block(false)));
    for w in weights {
        builder = builder.input(w);
    }
    builder
        .output(OperandSpec::blocked(spec::f32([rows, n]), [MOE_TILE, bn], tile_block(true)))
        .build(move |b, args| {
            let x = args.input(0)?;
            let operands = (1..=count).map(|i| args.input(i)).collect::<Result<Vec<Ref>, _>>()?;
            let out = args.output(0)?;
            let active = in_use(b, &args.prefetch(0)?, width)?;
            b.when_else(
                active,
                |b| {
                    let x = b.load(&x)?;
                    let y = match (format, operands.as_slice()) {
                        (ExpertFormat::Bf16, [w]) => {
                            let w = b.load(&w.at([Ix::at(0)]))?;
                            project(b, x, w)?
                        }
                        (ExpertFormat::Int4 { group, .. }, [packed, scales]) => {
                            project_int4_outputs(b, x, packed, scales, group)?
                        }
                        _ => return Err(KernelError::Operand("weights of another format".into())),
                    };
                    b.store(&out, y)
                },
                |b| {
                    let zero = b.full(&[MOE_TILE, bn], DType::F32, 0.0)?;
                    b.store(&out, zero)
                },
            )
        })
}

/// The grouped gated up-projection: `silu(x[tile] @ gate[e].T) * (x[tile] @
/// up[e].T)` for each row tile and its expert `e`, as the plan says.
///
/// Inputs: the plan (scalar prefetch), `x` (`[rows, k]`), then the gate's
/// weights and the up-projection's in `format` (int4 packed by inputs: the
/// packed weights then the scales of each). Output: `[rows, n]` of the
/// `numerics` type, zeros in the tiles of the steps out of use.
pub fn ragged_swiglu(
    rows: i64,
    k: i64,
    n: i64,
    experts: i64,
    format: ExpertFormat,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    check_rows(rows, experts)?;
    let tiles = rows / MOE_TILE;
    let width = plan_lanes(tiles);
    // Two matrices per step: blocks half as wide.
    let (bn, matrix) = match format {
        ExpertFormat::Bf16 => {
            let bn = block_width(n, 2 * k, 2)?;
            let w =
                OperandSpec::blocked(spec::bf16([experts, n, k]), [1, bn, k], expert_block(false));
            (bn, vec![w])
        }
        ExpertFormat::Int4 { group, scales } => {
            check_int4_inputs(k, group)?;
            let bn = int4_block_width(n, 2 * k)?;
            let packed = OperandSpec::blocked(
                spec::s32([experts, k / INT4_PER_WORD, n]),
                [1, k / INT4_PER_WORD, bn],
                expert_block(true),
            );
            let scales = OperandSpec::blocked(
                TensorSpec::new(scales, vec![experts, k / group, n]),
                [1, k / group, bn],
                expert_block(true),
            );
            (bn, vec![packed, scales])
        }
    };
    let per_matrix = matrix.len();
    let mut builder = Kernel::builder("moe_ragged_swiglu")
        .grid(Grid::new([n / bn, tiles]).semantics([Parallel, Arbitrary]))
        .scalar_prefetch(spec::s32([2, width]))
        .input(OperandSpec::blocked(numerics.spec([rows, k]), [MOE_TILE, k], tile_block(false)));
    for w in matrix.iter().chain(&matrix) {
        builder = builder.input(w.clone());
    }
    builder
        .output(OperandSpec::blocked(numerics.spec([rows, n]), [MOE_TILE, bn], tile_block(true)))
        .build(move |b, args| {
            let x = args.input(0)?;
            let operands =
                (1..=2 * per_matrix).map(|i| args.input(i)).collect::<Result<Vec<Ref>, _>>()?;
            let (gate, up) = operands.split_at(per_matrix);
            let out = args.output(0)?;
            let active = in_use(b, &args.prefetch(0)?, width)?;
            b.when_else(
                active,
                |b| {
                    let x = b.load(&x)?;
                    let gate = project_expert(b, x, format, gate)?;
                    let up = project_expert(b, x, format, up)?;
                    let gate = silu(b, gate)?;
                    let y = b.mul(gate, up)?;
                    let y = b.cast(y, numerics.dtype())?;
                    b.store(&out, y)
                },
                |b| {
                    let zero = b.full(&[MOE_TILE, bn], numerics.dtype(), 0.0)?;
                    b.store(&out, zero)
                },
            )
        })
}

/// `x @ w.T` for the block of one expert's matrix in `operands` (`bf16`, or
/// int4 packed by inputs), in `f32`.
fn project_expert(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    format: ExpertFormat,
    operands: &[Ref],
) -> Result<Tile, KernelError> {
    match (format, operands) {
        (ExpertFormat::Bf16, [w]) => {
            let w = b.load(&w.at([Ix::at(0)]))?;
            project(b, x, w)
        }
        (ExpertFormat::Int4 { group, .. }, [packed, scales]) => {
            project_int4_inputs(b, x, packed, scales, group)
        }
        _ => Err(KernelError::Operand("weights of another format".into())),
    }
}

/// Rows of `k` an int4 product unpacks at a time: a lane tile, or a group
/// when groups are larger (as in `linear.rs`).
fn int4_window(group: i64) -> i64 {
    group.max(128)
}

fn check_int4_inputs(k: i64, group: i64) -> Result<(), KernelError> {
    let slice = k / INT4_PER_WORD;
    let window = int4_window(group);
    if k % INT4_PER_WORD != 0 || group % 8 != 0 || window % group != 0 || slice % window != 0 {
        return Err(KernelError::Shape(format!(
            "int4 weights of {k} inputs in groups of {group}, packed by inputs: need k / 8 a \
             multiple of {window} and groups of whole tiles"
        )));
    }
    Ok(())
}

fn check_int4_outputs(k: i64, n: i64, group: i64) -> Result<(), KernelError> {
    let window = int4_window(group);
    if n % INT4_OUTPUT_BLOCK != 0 || group % 8 != 0 || window % group != 0 || k % window != 0 {
        return Err(KernelError::Shape(format!(
            "int4 weights of {k} inputs and {n} outputs in groups of {group}, packed by \
             outputs: need k a multiple of {window} and n of {INT4_OUTPUT_BLOCK}"
        )));
    }
    if k * LANES * 4 > 2 * MAX_BLOCK_BYTES {
        return Err(KernelError::Shape(format!("{k} int4 inputs are too many for one block")));
    }
    Ok(())
}

/// The widest int4 output block (as in `linear.rs`): a multiple of 128 that
/// divides `n`, at most 512 columns, packed weights within
/// [`MAX_BLOCK_BYTES`].
fn int4_block_width(n: i64, k: i64) -> Result<i64, KernelError> {
    [512, 384, 256, 128]
        .into_iter()
        .find(|&b| n % b == 0 && k / INT4_PER_WORD * b * 4 <= MAX_BLOCK_BYTES)
        .ok_or_else(|| KernelError::Shape(format!("no int4 block for {n} outputs of {k} inputs")))
}

/// The signed 4-bit value in bits `4j..4j + 4` of each word, as `f32`: a
/// shift left, then an arithmetic shift right.
fn nibble(b: &mut KernelBuilder<'_>, words: Tile, j: i64) -> Result<Tile, KernelError> {
    let up = b.splat((28 - 4 * j) as f64, words)?;
    let down = b.splat(28.0, words)?;
    let raised = b.shift_left(words, up)?;
    let weights = b.shift_right(raised, down)?;
    b.cast(weights, DType::F32)
}

/// `x @ w` for the block of an expert's int4 matrix packed by inputs
/// (`packed` `s32[1, k / 8, block]`, `scales` `[1, k / group, block]`), a
/// window of inputs at a time, as `linear_int4` does it.
fn project_int4_inputs(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    packed: &Ref,
    scales: &Ref,
    group: i64,
) -> Result<Tile, KernelError> {
    let x = b.cast(x, DType::BF16)?;
    let (rows, k) = (b.dims(x)[0], b.dims(x)[1]);
    let slice = k / INT4_PER_WORD;
    let window = int4_window(group);
    let groups = window / group;
    let mut acc = None;
    for t in 0..slice / window {
        let rows_of_words = [Ix::at(0), Ix::ds((t * window) as i32, window), Ix::All];
        let words = b.load(&packed.at(rows_of_words))?;
        for j in 0..INT4_PER_WORD {
            let weights = nibble(b, words, j)?;
            let first = j * slice + t * window;
            let rows_of_scales = [Ix::at(0), Ix::ds((first / group) as i32, groups), Ix::All];
            let window_scales = b.load(&scales.at(rows_of_scales))?;
            let window_scales = b.cast(window_scales, DType::F32)?;
            let part = b.slice(x, &[0, first], &[rows, window])?;
            let product = scaled_product(b, part, weights, window_scales, group)?;
            acc = Some(match acc {
                Some(acc) => b.add(acc, product)?,
                None => product,
            });
        }
    }
    acc.ok_or_else(|| KernelError::Shape("an int4 product with no inputs".to_owned()))
}

/// `x @ w` for the [`INT4_OUTPUT_BLOCK`] outputs of an expert's int4 matrix
/// packed by outputs (`packed` `s32[1, k, 128]`, `scales` `[1, k / group,
/// 1024]`), eight accumulators of 128 outputs, as `linear_int4_partial`
/// does it.
fn project_int4_outputs(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    packed: &Ref,
    scales: &Ref,
    group: i64,
) -> Result<Tile, KernelError> {
    let x = b.cast(x, DType::BF16)?;
    let (rows, k) = (b.dims(x)[0], b.dims(x)[1]);
    let window = int4_window(group);
    let groups = window / group;
    let mut acc: Vec<Option<Tile>> = vec![None; INT4_PER_WORD as usize];
    for t in 0..k / window {
        let rows_of_words = [Ix::at(0), Ix::ds((t * window) as i32, window), Ix::All];
        let words = b.load(&packed.at(rows_of_words))?;
        let rows_of_scales = [Ix::at(0), Ix::ds((t * window / group) as i32, groups), Ix::All];
        let window_scales = b.load(&scales.at(rows_of_scales))?;
        let window_scales = b.cast(window_scales, DType::F32)?;
        let part = b.slice(x, &[0, t * window], &[rows, window])?;
        for (j, acc) in acc.iter_mut().enumerate() {
            let j = j as i64;
            let weights = nibble(b, words, j)?;
            let these = b.slice(window_scales, &[0, j * LANES], &[groups, LANES])?;
            let product = scaled_product(b, part, weights, these, group)?;
            *acc = Some(match *acc {
                Some(sum) => b.add(sum, product)?,
                None => product,
            });
        }
    }
    let parts = acc
        .into_iter()
        .collect::<Option<Vec<Tile>>>()
        .ok_or_else(|| KernelError::Shape("an int4 product with no inputs".to_owned()))?;
    b.concatenate(&parts, 1)
}

/// `part @ (weights * scales)` for one window of int4 `weights` (as in
/// `linear.rs`): with one group per window the integers go to the MXU as
/// they are and the scales multiply the product; smaller groups scale each
/// weight, rounded to `bf16`.
fn scaled_product(
    b: &mut KernelBuilder<'_>,
    part: Tile,
    weights: Tile,
    scales: Tile,
    group: i64,
) -> Result<Tile, KernelError> {
    let (rows, width) = (b.dims(part)[0], b.dims(weights)[1]);
    let groups = b.dims(scales)[0];
    if groups == 1 {
        let weights = b.cast(weights, DType::BF16)?;
        let product = b.dot(part, weights)?;
        let scales = b.broadcast_to(scales, &[rows, width])?;
        return b.mul(product, scales);
    }
    let mut spread = Vec::new();
    for g in 0..groups {
        let row = b.slice(scales, &[g, 0], &[1, width])?;
        spread.push(b.broadcast_to(row, &[group, width])?);
    }
    let spread = b.concatenate(&spread, 0)?;
    let weights = b.mul(weights, spread)?;
    let weights = b.cast(weights, DType::BF16)?;
    b.dot(part, weights)
}

/// The plan of the buffer a core receives from a dense all-to-all of
/// [`Dispatch::Capacity`] buffers over `cores` cores, each with `local`
/// experts: its rows are `(source core, local expert, slot)`, and the steps
/// go expert by expert, then source by source, so that each expert's
/// weights are read once. Every step computes. Returns `s32[2,
/// plan_lanes(tiles)]`, row-major.
pub fn capacity_plan(local: i64, cores: i64, capacity: i64) -> Vec<i32> {
    let pieces = (capacity / MOE_TILE).max(0);
    let tiles = cores * local * pieces;
    let width = plan_lanes(tiles) as usize;
    let mut plan = vec![0i32; 2 * width];
    let steps = (0..local).flat_map(|e| {
        (0..cores).flat_map(move |s| (0..pieces).map(move |c| (e, (s * local + e) * pieces + c)))
    });
    for (step, (expert, tile)) in steps.enumerate() {
        plan[step] = tile as i32;
        plan[width + step] = expert as i32;
    }
    plan[width - 1] = tiles as i32;
    plan
}

/// `ceil(count / tile) * tile` for the count of expert `expert` of core
/// `core` in `counts` (`s32[cores, lanes]` in SMEM).
fn padded_count<'c>(
    counts: Smem<'c, 2, Int>,
    core: Sc<'c, Int>,
    expert: Sc<'c, Int>,
) -> Sc<'c, Int> {
    let tile = MOE_TILE as i32;
    let count = counts.load([core.into(), expert.into()]);
    let count = count + (tile - 1);
    let tiles = count / tile;
    tiles * tile
}

/// The padded counts of experts `from..to` of core `core`, added up.
fn padded_sum<'c>(
    kx: Kx<'c>,
    counts: Smem<'c, 2, Int>,
    core: Sc<'c, Int>,
    from: Sc<'c, Int>,
    to: Sc<'c, Int>,
) -> Sc<'c, Int> {
    let zero = kx.constant(0);
    kx.for_range(from, to, zero, |e, sum| sum + padded_count(counts, core, e))
}

/// What a ragged all-to-all of [`Dispatch::Sorted`] buffers over `cores`
/// cores needs on each core, each core owning `experts / cores` experts
/// (core `d` experts `d * local..(d + 1) * local`), and the plan of the
/// buffer it receives.
///
/// Inputs, in SMEM: every core's expert counts (`s32[cores, lanes]`, the
/// router's output 5 gathered over the cores) and the core's number
/// (`s32[1]`). Outputs, in SMEM, `s32[cores]` each, in rows of the buffers:
/// 0. `input_offsets[d]`: where this core's rows for core `d` start in its
///    buffer;
/// 1. `send_sizes[d]`: how many there are;
/// 2. `output_offsets[d]`: where they go in core `d`'s receive buffer (after
///    those of the cores before this one);
/// 3. `recv_sizes[s]`: the rows core `s` sends here;
/// 4. `back_input_offsets[s]`: where they start in the receive buffer;
/// 5. `back_output_offsets[s]`: where they came from in core `s`'s buffer;
///
/// and 6. the plan of the receive buffer ([`Routing::receive_rows`] rows),
/// `s32[2, plan_lanes(receive_rows / 16)]`: the tiles of each local expert,
/// source by source, then the rest. The way there takes 0 to 3, the way
/// back 4, 3, 5, 1. Every core computes the same offsets from the gathered
/// counts, so that no other exchange is needed.
pub fn ragged_plan(routing: Routing, cores: i64) -> Result<Kernel, KernelError> {
    routing.check()?;
    if routing.dispatch != Dispatch::Sorted || cores < 1 || routing.experts % cores != 0 {
        return Err(KernelError::Shape(format!(
            "a ragged all-to-all needs sorted buffers and {} experts shared by {cores} cores",
            routing.experts
        )));
    }
    let local = routing.experts / cores;
    let tiles = routing.receive_rows(cores) / MOE_TILE;
    let width = plan_lanes(tiles);
    let per_core = || OperandSpec::smem(spec::s32([cores]));
    Kernel::builder("moe_ragged_plan")
        .input(OperandSpec::smem(spec::s32([cores, routing.lanes()])))
        .input(OperandSpec::smem(spec::s32([1])))
        .output(per_core())
        .output(per_core())
        .output(per_core())
        .output(per_core())
        .output(per_core())
        .output(per_core())
        .output(OperandSpec::smem(spec::s32([2, width])))
        .scratch(ScratchSpec::Smem(spec::s32([cores])))
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let counts = kx.smem_input::<2, Int>(args, 0)?;
                let core = kx.smem_input::<1, Int>(args, 1)?;
                let me = core.load([0.into()]);
                let input_offsets = kx.smem_output::<1, Int>(args, 0)?;
                let send_sizes = kx.smem_output::<1, Int>(args, 1)?;
                let output_offsets = kx.smem_output::<1, Int>(args, 2)?;
                let recv_sizes = kx.smem_output::<1, Int>(args, 3)?;
                let back_inputs = kx.smem_output::<1, Int>(args, 4)?;
                let back_outputs = kx.smem_output::<1, Int>(args, 5)?;
                let plan = kx.smem_output::<2, Int>(args, 6)?;
                let starts = kx.take_smem::<1, Int>(args, 0)?;
                let local_i = local as i32;
                let tile = MOE_TILE as i32;

                // The way there.
                let mut offset = kx.constant(0);
                for d in 0..cores as i32 {
                    let from = kx.int(d * local_i);
                    let to = kx.int((d + 1) * local_i);
                    let size = padded_sum(kx, counts, me, from, to);
                    input_offsets.store([d.into()], offset);
                    send_sizes.store([d.into()], size);
                    offset += size;
                    let mut before = kx.constant(0);
                    for s in 0..cores as i32 {
                        let size = padded_sum(kx, counts, kx.int(s), from, to);
                        let earlier = kx.int(s).lt(me);
                        let size = earlier.select(size, kx.int(0));
                        before += size;
                    }
                    output_offsets.store([d.into()], before);
                }

                // The way back.
                let mine = me * local_i;
                let mine_end = mine + local_i;
                let mut received = kx.constant(0);
                for s in 0..cores as i32 {
                    let size = padded_sum(kx, counts, kx.int(s), mine, mine_end);
                    let start = padded_sum(kx, counts, kx.int(s), kx.int(0), mine);
                    recv_sizes.store([s.into()], size);
                    back_inputs.store([s.into()], received);
                    back_outputs.store([s.into()], start);
                    received += size;
                }

                // The plan: each local expert's pieces, source by source.
                kx.for_range(0, width as i32, (), |i, ()| {
                    plan.store([0.into(), i.into()], kx.int(0));
                    plan.store([1.into(), i.into()], kx.int(0));
                });
                for s in 0..cores as i32 {
                    starts.store([s.into()], kx.int(0));
                }
                let zero = kx.constant(0);
                let (used, last) = kx.for_range(0, local_i, (zero, zero), |e, (step, last)| {
                    let expert = mine + e;
                    let (mut step, mut last) = (step, last);
                    for s in 0..cores as i32 {
                        let rows = padded_count(counts, kx.int(s), expert);
                        let base = back_inputs.load([s.into()]);
                        let within = starts.load([s.into()]);
                        let first_row = base + within;
                        let first_tile = first_row / tile;
                        let pieces = rows / tile;
                        step = kx.for_range(0, pieces, step, |i, step| {
                            let t = first_tile + i;
                            plan.store([0.into(), step.into()], t);
                            plan.store([1.into(), step.into()], e);
                            step + 1
                        });
                        let any = pieces.gt(kx.int(0));
                        last = any.select(e, last);
                        let next = within + rows;
                        starts.store([s.into()], next);
                    }
                    (step, last)
                });
                // The tiles past the received rows: zeros, with the weights of the
                // last expert (nothing fetched).
                let first_unused = received / tile;
                kx.for_range(first_unused, tiles as i32, used, |t, step| {
                    plan.store([0.into(), step.into()], t);
                    plan.store([1.into(), step.into()], last);
                    step + 1
                });
                plan.store([0.into(), ((width - 1) as i32).into()], used);
                Ok(())
            })??)
        })
}
