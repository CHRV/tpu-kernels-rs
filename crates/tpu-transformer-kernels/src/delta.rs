//! Gated DeltaNet (linear attention): one decoding step, and a chunk of
//! tokens at once.

use tpu_kernel::{ContractPrecision, DotOptions, Kernel, KernelError, OperandSpec};
use tpu_kiln::{
    Dim, DmaSem, Float, FloatDType, Hbm, Int, IntDType, KilnError, Kx, Mask, Scalar, Tile, VmemBuf,
    with_builder,
};
use tpu_types::spec;

use super::linear::{sigmoid_tile, silu_tile};
use super::{CHUNK_VMEM_LIMIT, Heads, Numerics, ROWS, Rows, TakeScratch};

/// Width of a head (one lane tile).
pub const DELTA_HEAD_DIM: i64 = 128;
/// Taps of the causal convolution.
pub const CONV_TAPS: i64 = 4;
/// Lanes of the per-head scalars (`a`, `b`, `A_log`, `dt_bias`): the first
/// 16 are used.
const LANES: i64 = 128;
/// `F.softplus` returns its input above this value.
const SOFTPLUS_THRESHOLD: f64 = 20.0;
/// Precision of every product of the recurrence, whatever the activations:
/// transformers runs the delta rule in `float32` even for a `bf16` model, and
/// one `bf16` pass on the in-chunk inverse doubles the error of a chunk. The
/// products are small next to the weights a step reads.
const STATE_PRECISION: ContractPrecision = ContractPrecision::Fp32;

/// One Gated DeltaNet step: causal convolution of the projected stream,
/// the delta-rule update of each head's state, and the gated norm.
///
/// Inputs, in order:
///
/// * `qkv` (`f32[ROWS, CONV_WIDTH]`): the projection of the current
///   token (all rows equal);
/// * `z` (`f32[ROWS, SECTION]`): the output gate's projection;
/// * `b`, `a` (`f32[ROWS, 128]`): the projections of `beta` and the decay,
///   one value per head in the first 16 lanes;
/// * `conv_state` (`f32[ROWS, CONV_WIDTH]`): the three previous inputs of
///   the convolution, oldest in row 0;
/// * `conv_weight` (`f32[ROWS, CONV_WIDTH]`): row `j` is tap `j` (the
///   checkpoint's `conv1d.weight[:, 0, j]`);
/// * `a_log`, `dt_bias` (`f32[1, 128]`): per-head parameters, first 16
///   lanes;
/// * `norm` (`f32[1, 128]`): the scale of the gated norm;
/// * `state` (`f32[DELTA_HEADS * 128, 128]`): per head, the `[key,
///   value]` memory matrix.
///
/// Outputs: the normalized, gated attention output `f32[ROWS, SECTION]`
/// (before the output projection), the new convolution state (the three
/// last inputs in rows 0 to 2, the current one repeated below), and the
/// new memory matrices.
pub fn delta_step(heads: Heads, eps: f32, numerics: Numerics) -> Result<Kernel, KernelError> {
    delta_step_with(heads, eps, numerics, DeltaStepOptions::default())
}

/// Gate and checkpoint rounding for a recurrent delta step.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeltaStepOptions {
    /// Use sigmoid instead of SiLU on the output gate.
    pub sigmoid_gate: bool,
    /// Round convolution, beta, recurrence output and gated norm like the
    /// Flash-Next checkpoint, at its activation dtype boundaries.
    pub checkpoint_rounding: bool,
    /// Alias recurrent and convolution outputs to their consumed inputs.
    pub in_place: bool,
}

/// Configurable one-token delta step. Legacy callers retain the default
/// rounding and SiLU gate; Flash-Next requests its checkpoint conventions.
pub fn delta_step_with(
    heads: Heads,
    eps: f32,
    numerics: Numerics,
    options: DeltaStepOptions,
) -> Result<Kernel, KernelError> {
    check_heads(heads)?;
    let (conv_width, section) = (heads.conv_width(), heads.delta_value_width());
    let wide = |rows| OperandSpec::vmem(numerics.spec([rows, conv_width]));
    let taps = || OperandSpec::vmem(spec::f32([ROWS, conv_width]));
    let per_head = || OperandSpec::vmem(spec::f32([1, LANES]));
    let mut def = Kernel::builder("delta_step");
    if options.checkpoint_rounding {
        def = def.vmem_limit(CHUNK_VMEM_LIMIT);
    }
    if options.in_place {
        def = def.alias(4, 1).alias(9, 2);
    }
    def.input(wide(ROWS))
        .input(OperandSpec::vmem(numerics.spec([ROWS, section])))
        .input(OperandSpec::vmem(numerics.spec([ROWS, LANES])))
        .input(OperandSpec::vmem(numerics.spec([ROWS, LANES])))
        .input(wide(ROWS))
        .input(taps())
        .input(per_head())
        .input(per_head())
        .input(per_head())
        .input(OperandSpec::vmem(spec::f32([heads.memory_rows(), DELTA_HEAD_DIM])))
        .output(OperandSpec::vmem(numerics.spec([ROWS, section])))
        .output(wide(ROWS))
        .output(OperandSpec::vmem(spec::f32([heads.memory_rows(), DELTA_HEAD_DIM])))
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let dtype = numerics.float_dtype();
                let mut loaded = Vec::new();
                for i in 0..5 {
                    loaded.push(kx.input::<2, Float>(args, i)?.load().cast(FloatDType::F32));
                }
                let token = Token {
                    qkv: loaded[0],
                    z: loaded[1],
                    beta_input: loaded[2],
                    decay_input: loaded[3],
                    conv_state: loaded[4],
                    params: load_params(kx, args)?,
                };
                let state_in = kx.input::<2, Float>(args, 9)?;
                let (out, conv_out, state_out) = (
                    kx.output::<2, Float>(args, 0)?,
                    kx.output::<2, Float>(args, 1)?,
                    kx.output::<2, Float>(args, 2)?,
                );
                let (next, gated) =
                    step_token(kx, &token, &state_in, &state_out, eps, heads, numerics, options);
                conv_out.store(next.cast(dtype));
                out.store(gated.cast(dtype));
                Ok(())
            })??)
        })
}

/// One Gated DeltaNet step for `slots` independent sequences on `rows` rows
/// (continuous batching): row `r < slots` is a token of the sequence in
/// slot `r`; the other rows are padding.
///
/// Inputs, in order: `qkv`, `z`, `b`, `a` (`[rows, ...]`, one token per
/// row), `conv_weight`, `a_log`, `dt_bias`, `norm` (as in [`delta_step`]),
/// then the convolution states of all slots (`[slots * ROWS, CONV_WIDTH]`,
/// in HBM, slot `r` in rows `r * ROWS..`) and their memories (`f32[slots *
/// DELTA_HEADS * 128, 128]`, in HBM). Outputs: the gated output `[rows,
/// SECTION]` (zeros on padding rows), and the states and memories, aliased
/// to the inputs and updated in place. The rows are done one after the
/// other, each as [`delta_step`] on that row.
pub fn delta_batch(
    heads: Heads,
    rows: i64,
    slots: i64,
    eps: f32,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    check_heads(heads)?;
    if !(1..=rows).contains(&slots) {
        return Err(KernelError::Shape(format!("{slots} slots on {rows} rows")));
    }
    let (conv_width, section) = (heads.conv_width(), heads.delta_value_width());
    let memory_rows = heads.memory_rows();
    let per_head = || OperandSpec::vmem(spec::f32([1, LANES]));
    let conv_states = || OperandSpec::hbm(numerics.spec([slots * ROWS, conv_width]));
    let memories = || OperandSpec::hbm(spec::f32([slots * memory_rows, DELTA_HEAD_DIM]));
    let mut def = Kernel::builder("delta_batch")
        .input(OperandSpec::vmem(numerics.spec([rows, conv_width])))
        .input(OperandSpec::vmem(numerics.spec([rows, section])))
        .input(OperandSpec::vmem(numerics.spec([rows, LANES])))
        .input(OperandSpec::vmem(numerics.spec([rows, LANES])))
        .input(OperandSpec::vmem(spec::f32([ROWS, conv_width])))
        .input(per_head())
        .input(per_head())
        .input(per_head())
        .input(conv_states())
        .input(memories())
        .output(OperandSpec::vmem(numerics.spec([rows, section])))
        .output(conv_states())
        .output(memories())
        .alias(8, 1)
        .alias(9, 2);
    for scratch in row_scratch(heads, numerics) {
        def = def.scratch(scratch);
    }
    def.build(move |b, args| {
        Ok(with_builder(b, |kx| -> Result<(), KilnError> {
            let dtype = numerics.float_dtype();
            let mut loaded = Vec::new();
            for i in 0..4 {
                loaded.push(kx.input::<2, Float>(args, i)?.load().cast(FloatDType::F32));
            }
            let inputs = RowInputs {
                qkv: loaded[0],
                z: loaded[1],
                beta_input: loaded[2],
                decay_input: loaded[3],
                conv_weight: kx.input::<2, Float>(args, 4)?.load(),
                a_log: kx.input::<2, Float>(args, 5)?.load(),
                dt_bias: kx.input::<2, Float>(args, 6)?.load(),
                norm: kx.input::<2, Float>(args, 7)?.load(),
            };
            let states = (kx.hbm_output::<2, Float>(args, 1)?, kx.hbm_output::<2, Float>(args, 2)?);
            let scratch = RowScratch::take(kx, args)?;
            let out = delta_rows(kx, &inputs, states, scratch, (heads, slots), eps, numerics);
            kx.output::<2, Float>(args, 0)?.store(out.cast(dtype));
            Ok(())
        })??)
    })
}

/// What [`delta_rows`] reads: the projections of one token per row
/// (`f32[rows, ...]`), and the layer's parameters as [`delta_step`] takes
/// them (`conv_weight` `f32[ROWS, conv_width]`, the others `f32[1, 128]`).
pub(super) struct RowInputs<'c> {
    pub(super) qkv: Tile<'c, 2, Float>,
    pub(super) z: Tile<'c, 2, Float>,
    pub(super) beta_input: Tile<'c, 2, Float>,
    pub(super) decay_input: Tile<'c, 2, Float>,
    pub(super) conv_weight: Tile<'c, 2, Float>,
    pub(super) a_log: Tile<'c, 2, Float>,
    pub(super) dt_bias: Tile<'c, 2, Float>,
    pub(super) norm: Tile<'c, 2, Float>,
}

/// The buffers [`delta_rows`] moves a slot's states through: one
/// convolution state (`[ROWS, conv_width]` of the activations' type) and
/// one memory (`f32[memory_rows, 128]`).
pub(super) struct RowScratch<'c> {
    pub(super) conv: VmemBuf<'c, 2, Float>,
    pub(super) memory: VmemBuf<'c, 2, Float>,
    pub(super) conv_semaphore: DmaSem<'c>,
    pub(super) memory_semaphore: DmaSem<'c>,
}

/// The scratch of [`RowScratch`], in its order, for `run_scoped`.
pub(super) fn row_scratch(heads: Heads, numerics: Numerics) -> Vec<tpu_kernel::ScratchSpec> {
    use tpu_kernel::ScratchSpec;
    vec![
        ScratchSpec::Vmem(numerics.spec([ROWS, heads.conv_width()])),
        ScratchSpec::Vmem(spec::f32([heads.memory_rows(), DELTA_HEAD_DIM])),
        ScratchSpec::DmaSemaphore,
        ScratchSpec::DmaSemaphore,
    ]
}

impl<'c> RowScratch<'c> {
    /// The buffers of [`row_scratch`].
    pub(super) fn take(kx: Kx<'c>, scratch: &mut impl TakeScratch) -> Result<Self, KernelError> {
        Ok(Self {
            conv: kx.wrap_buffer(scratch.vmem(0)?),
            memory: kx.wrap_buffer(scratch.vmem(1)?),
            conv_semaphore: kx.wrap_semaphore(scratch.semaphore(2)?),
            memory_semaphore: kx.wrap_semaphore(scratch.semaphore(3)?),
        })
    }
}

/// One Gated DeltaNet step for the first `slots` rows of `inputs`, row `r`
/// a token of the sequence in slot `r`: its convolution state (rows `r *
/// ROWS..` of `states.0`) and memory (rows `r * memory_rows..` of
/// `states.1`) are read from HBM, stepped as [`delta_step`] does, and
/// written back. Returns the gated output (`f32[rows, value_width]`), zero on
/// the rows past `slots`.
pub(super) fn delta_rows<'c>(
    kx: Kx<'c>,
    inputs: &RowInputs<'c>,
    (conv_hbm, memory_hbm): (Hbm<'c, 2, Float>, Hbm<'c, 2, Float>),
    scratch: RowScratch<'c>,
    (heads, slots): (Heads, i64),
    eps: f32,
    numerics: Numerics,
) -> Tile<'c, 2, Float> {
    let dtype = numerics.float_dtype();
    let memory_rows = heads.memory_rows();
    let section = heads.delta_value_width();
    let loaded = [inputs.qkv, inputs.z, inputs.beta_input, inputs.decay_input];
    let rows = loaded[0].dims()[0];
    let (conv_weight, norm) = (inputs.conv_weight, inputs.norm);
    let (a_log, dt_bias) = (inputs.a_log, inputs.dt_bias);
    let RowScratch {
        conv: mut conv_buffer,
        memory: mut memory_buffer,
        conv_semaphore: mut conv_sem,
        memory_semaphore: mut memory_sem,
    } = scratch;
    let out_rows = kx.iota([rows, section], 0);
    let zero = kx.full([rows, section], FloatDType::F32, 0.0);
    kx.for_range(0, slots as i32, zero, |r, out| {
        let conv_first = (r * ROWS as i32).multiple_of(ROWS as i32);
        let conv_window = [Dim::ds(conv_first, ROWS), Dim::All];
        let memory_first = (r * memory_rows as i32).multiple_of(ROWS as i32);
        let memory_window = [Dim::ds(memory_first, memory_rows), Dim::All];
        let conv_in = conv_buffer.copy_in(&conv_hbm.view::<2, _>(conv_window), &mut conv_sem);
        let memory_in =
            memory_buffer.copy_in(&memory_hbm.view::<2, _>(memory_window), &mut memory_sem);
        conv_in.wait();
        memory_in.wait();
        let conv_state = conv_buffer.load().cast(FloatDType::F32);
        // Row r, copied on every row, as `delta_step` takes it.
        let copies = loaded.map(|x| {
            let width = x.dims()[1];
            pick_row_of(kx, x, r).broadcast_to([ROWS, width])
        });
        let token = Token {
            qkv: copies[0],
            z: copies[1],
            beta_input: copies[2],
            decay_input: copies[3],
            conv_state,
            params: Params {
                conv_weight,
                a_log: a_log.broadcast_to([ROWS, LANES]),
                dt_bias: dt_bias.broadcast_to([ROWS, LANES]),
                norm,
            },
        };
        let (next, gated) = step_token(
            kx,
            &token,
            &memory_buffer,
            &memory_buffer,
            eps,
            heads,
            numerics,
            DeltaStepOptions::default(),
        );
        conv_buffer.store(next.cast(dtype));
        let conv_out = conv_buffer.copy_out(&conv_hbm.view::<2, _>(conv_window), &mut conv_sem);
        let memory_out =
            memory_buffer.copy_out(&memory_hbm.view::<2, _>(memory_window), &mut memory_sem);
        conv_out.wait();
        memory_out.wait();
        let gated = gated.slice([0, 0], [1, section]).broadcast_to([rows, section]);
        let own = r.broadcast_like(out_rows);
        let is_own = out_rows.eq_tile(own);
        is_own.select(gated, out)
    })
}

/// Row `r` of `x`, as a `[1, width]` tile; zeros when `x` has no such row.
pub(super) fn pick_row_of<'c>(
    kx: Kx<'c>,
    x: Tile<'c, 2, Float>,
    r: Scalar<'c, Int>,
) -> Tile<'c, 2, Float> {
    let rows = kx.iota(x.dims(), 0);
    let wanted = r.broadcast_like(rows);
    let is_row = rows.eq_tile(wanted);
    let zero = x.splat(0.0);
    is_row.select(x, zero).sum(0)
}

/// The parameters of a DeltaNet layer, as tiles: taps by row, and the
/// per-head vectors (`a_log`, `dt_bias` copied on [`ROWS`] rows).
#[derive(Clone, Copy)]
struct Params<'c> {
    conv_weight: Tile<'c, 2, Float>,
    a_log: Tile<'c, 2, Float>,
    dt_bias: Tile<'c, 2, Float>,
    norm: Tile<'c, 2, Float>,
}

/// Inputs 5 to 8 of [`delta_step`].
fn load_params<'c>(kx: Kx<'c>, args: &tpu_kernel::Args) -> Result<Params<'c>, KilnError> {
    let conv_weight = kx.input::<2, Float>(args, 5)?.load();
    let a_log = kx.input::<2, Float>(args, 6)?.load();
    let dt_bias = kx.input::<2, Float>(args, 7)?.load();
    Ok(Params {
        conv_weight,
        a_log: a_log.broadcast_to([ROWS, LANES]),
        dt_bias: dt_bias.broadcast_to([ROWS, LANES]),
        norm: kx.input::<2, Float>(args, 8)?.load(),
    })
}

/// One token of Gated DeltaNet, as `f32[ROWS, ...]` tiles with the token on
/// every row.
#[derive(Clone, Copy)]
struct Token<'c> {
    qkv: Tile<'c, 2, Float>,
    z: Tile<'c, 2, Float>,
    beta_input: Tile<'c, 2, Float>,
    decay_input: Tile<'c, 2, Float>,
    conv_state: Tile<'c, 2, Float>,
    params: Params<'c>,
}

/// The step of one token: returns the new convolution state and the gated
/// output (`f32[ROWS, value_width]`), and updates the memory, read from
/// `state_in` and written to `state_out` (which may be the same buffer),
/// head by head.
#[allow(clippy::too_many_arguments)] // Explicit recurrence operands and checkpoint arithmetic policy.
fn step_token<'c>(
    kx: Kx<'c>,
    token: &Token<'c>,
    state_in: &impl Rows<'c>,
    state_out: &impl Rows<'c>,
    eps: f32,
    heads: Heads,
    numerics: Numerics,
    options: DeltaStepOptions,
) -> (Tile<'c, 2, Float>, Tile<'c, 2, Float>) {
    let Token { qkv, z, beta_input, decay_input, conv_state, .. } = *token;
    let Params { conv_weight, a_log, dt_bias, norm } = token.params;

    // Causal convolution: tap `j` sees the input `3 - j` steps ago.
    let mut sum = row_of(kx, conv_weight, 3) * qkv;
    for j in 0..CONV_TAPS - 1 {
        let (tap, input) = (row_of(kx, conv_weight, j), row_of(kx, conv_state, j));
        sum += tap * input;
    }
    let round = |x: Tile<'c, 2, Float>| {
        if options.checkpoint_rounding {
            x.cast(numerics.float_dtype()).cast(FloatDType::F32)
        } else {
            x
        }
    };
    let sum = round(sum);
    let y = silu_tile(sum);
    let y = round(y);

    // The state keeps the three last inputs, the current one last.
    let rows = kx.iota([ROWS, heads.conv_width()], 0);
    let mut next = qkv;
    for j in (0..CONV_TAPS - 2).rev() {
        let older = row_of(kx, conv_state, j + 1);
        let index = rows.splat(j as f64);
        let is_row = rows.eq_tile(index);
        next = is_row.select(older, next);
    }

    // Per-head decay `g` and `beta`, for all heads at once.
    let decay = {
        let sum = decay_input + dt_bias;
        let threshold = sum.splat(SOFTPLUS_THRESHOLD);
        let large = sum.gt(threshold);
        let exp = sum.exp();
        let one = sum.splat(1.0);
        let log = (one + exp).ln();
        let softplus = large.select(sum, log);
        let rate = -a_log.exp();
        rate * softplus
    };
    let decay = decay.exp();
    let beta = round(sigmoid_tile(beta_input));

    let lanes = kx.iota([ROWS, LANES], 1);
    let token_rows = kx.iota([ROWS, DELTA_HEAD_DIM], 0);
    let zero_row = kx.full([ROWS, DELTA_HEAD_DIM], IntDType::S32, 0.0);
    let is_token = token_rows.eq_tile(zero_row);

    let precise = DotOptions { precision: Some(STATE_PRECISION), ..DotOptions::default() };
    let outer = DotOptions { transpose_lhs: true, ..precise };
    // The normalized queries and keys of each key head, which `ratio`
    // consecutive value heads share (`repeat_interleave` in transformers).
    let key_width = heads.delta_key_width();
    let ratio = heads.delta_values / heads.delta_keys;
    let mut keys = Vec::new();
    for kh in 0..heads.delta_keys {
        let column = kh * DELTA_HEAD_DIM;
        let q = y.slice([0, column], [ROWS, DELTA_HEAD_DIM]);
        let k = y.slice([0, key_width + column], [ROWS, DELTA_HEAD_DIM]);
        let q = l2_normalize(q);
        let q_scale = q.splat(1.0 / (DELTA_HEAD_DIM as f64).sqrt());
        let q = q * q_scale;
        keys.push((q, l2_normalize(k)));
    }
    let mut outputs = Vec::new();
    for h in 0..heads.delta_values {
        let column = h * DELTA_HEAD_DIM;
        let (q, k) = keys[(h / ratio) as usize];
        let v = y.slice([0, 2 * key_width + column], [ROWS, DELTA_HEAD_DIM]);

        let decay_h = lane(decay, lanes, h);
        let beta_h = lane(beta, lanes, h);
        let rows_of_head = [Dim::ds(column as i32, DELTA_HEAD_DIM), Dim::All];
        let state = state_in.load_rows(rows_of_head);
        let decay_state = decay_h.broadcast_to([DELTA_HEAD_DIM, DELTA_HEAD_DIM]);
        let state = state * decay_state;
        let recalled = k.dot_with(state, precise);
        let error = v - recalled;
        let beta_h = beta_h.broadcast_to([ROWS, DELTA_HEAD_DIM]);
        let error = error * beta_h;
        let zero = k.splat(0.0);
        let k_token = is_token.select(k, zero);
        let update = k_token.dot_with(error, outer);
        let state = state + update;
        state_out.store_rows(rows_of_head, state);
        let attended = round(q.dot_with(state, precise));

        // Gated RMS norm.
        let squares = attended * attended;
        let sum = squares.sum(1);
        let width = sum.splat(DELTA_HEAD_DIM as f64);
        let mean = sum / width;
        let eps = mean.splat(f64::from(eps));
        let variance = mean + eps;
        let inv_rms = variance.rsqrt().broadcast_to([ROWS, DELTA_HEAD_DIM]);
        let scale = norm.broadcast_to([ROWS, DELTA_HEAD_DIM]);
        let normalized = round(attended * inv_rms);
        let normalized = round(normalized * scale);
        let gate = z.slice([0, column], [ROWS, DELTA_HEAD_DIM]);
        let gate = if options.sigmoid_gate { sigmoid_tile(gate) } else { silu_tile(gate) };
        outputs.push(normalized * gate);
    }
    (next, kx.concat(&outputs, 1))
}

/// Tokens of a [`delta_chunk`]: one lane tile, so that the token-by-token
/// matrices of the chunked algorithm are single `[128, 128]` tiles.
pub const DELTA_CHUNK: i64 = 128;

/// Gated DeltaNet over a chunk of up to [`DELTA_CHUNK`] tokens: the chunked
/// form of the delta rule (`torch_chunk_gated_delta_rule` in transformers),
/// which gives the same outputs and state as [`delta_step`] applied token
/// by token, with matrix products instead of a loop.
///
/// The scalar-prefetch input is `s32[1] = [count]`: rows `0..count` are the
/// tokens, in order; the other rows are padding, which leaves the state
/// alone and whose outputs are meaningless. Other inputs, in order:
///
/// * `qkv` (`f32[DELTA_CHUNK, CONV_WIDTH]`), `z` (`f32[DELTA_CHUNK,
///   SECTION]`), `b`, `a` (`f32[DELTA_CHUNK, 128]`): the projections of the
///   tokens, one per row;
/// * `conv_state`, `conv_weight`, `a_log`, `dt_bias`, `norm`, `state`: as in
///   [`delta_step`].
///
/// Outputs, as in [`delta_step`]: the gated output `f32[DELTA_CHUNK,
/// SECTION]` (row `r` for token `r`), the convolution state after the last
/// token (its three last inputs in rows 0 to 2, the last one repeated
/// below), and the memory matrices after the last token.
pub fn delta_chunk(heads: Heads, eps: f32, numerics: Numerics) -> Result<Kernel, KernelError> {
    check_heads(heads)?;
    let c = DELTA_CHUNK;
    let (conv_width, section) = (heads.conv_width(), heads.delta_value_width());
    let per_head = || OperandSpec::vmem(spec::f32([1, LANES]));
    let conv = || OperandSpec::vmem(numerics.spec([ROWS, conv_width]));
    let taps = || OperandSpec::vmem(spec::f32([ROWS, conv_width]));
    let memory = || OperandSpec::vmem(spec::f32([heads.memory_rows(), DELTA_HEAD_DIM]));
    Kernel::builder("delta_chunk")
        .vmem_limit(CHUNK_VMEM_LIMIT)
        .scalar_prefetch(spec::s32([1]))
        .input(OperandSpec::vmem(numerics.spec([c, conv_width])))
        .input(OperandSpec::vmem(numerics.spec([c, section])))
        .input(OperandSpec::vmem(numerics.spec([c, LANES])))
        .input(OperandSpec::vmem(numerics.spec([c, LANES])))
        .input(conv())
        .input(taps())
        .input(per_head())
        .input(per_head())
        .input(per_head())
        .input(memory())
        .output(OperandSpec::vmem(numerics.spec([c, section])))
        .output(conv())
        .output(memory())
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let dtype = numerics.float_dtype();
                let count = kx.prefetch::<1, Int>(args, 0)?.load([0.into()]);
                let (qkv, z) = (kx.input::<2, Float>(args, 0)?, kx.input::<2, Float>(args, 1)?);
                let beta_input = kx.input::<2, Float>(args, 2)?.load().cast(FloatDType::F32);
                let decay_input = kx.input::<2, Float>(args, 3)?.load().cast(FloatDType::F32);
                let (conv_state, conv_weight) =
                    (kx.input::<2, Float>(args, 4)?, kx.input::<2, Float>(args, 5)?);
                let a_log = kx.input::<2, Float>(args, 6)?.load().broadcast_to([c, LANES]);
                let dt_bias = kx.input::<2, Float>(args, 7)?.load().broadcast_to([c, LANES]);
                let norm = kx.input::<2, Float>(args, 8)?.load();
                let state_in = kx.input::<2, Float>(args, 9)?;
                let (out, conv_out, state_out) = (
                    kx.output::<2, Float>(args, 0)?,
                    kx.output::<2, Float>(args, 1)?,
                    kx.output::<2, Float>(args, 2)?,
                );

                let rows = kx.iota([c, LANES], 0);
                let columns = kx.iota([c, LANES], 1);
                let counts = count.broadcast_like(rows);
                let valid = rows.lt(counts);
                let state_rows = kx.iota([ROWS, LANES], 0);
                let three = state_rows.splat(3.0);
                let kept_state_rows = state_rows.lt(three);
                let lower = rows.ge(columns);
                let strictly_lower = rows.gt(columns);
                let diagonal = rows.eq_tile(columns);
                let one = kx.full([c, LANES], FloatDType::F32, 1.0);
                let zero = kx.full([c, LANES], FloatDType::F32, 0.0);
                let identity = diagonal.select(one, zero);
                let ones_lower = lower.select(one, zero);

                // Per-token log decay `g` and `beta`, all heads at once; padding
                // rows neither decay nor write.
                let g = {
                    let sum = decay_input + dt_bias;
                    let threshold = sum.splat(SOFTPLUS_THRESHOLD);
                    let large = sum.gt(threshold);
                    let exp = sum.exp();
                    let log = (one + exp).ln();
                    let softplus = large.select(sum, log);
                    let rate = -a_log.exp();
                    let g = rate * softplus;
                    valid.select(g, zero)
                };
                let beta = valid.select(sigmoid_tile(beta_input), zero);

                let precise =
                    DotOptions { precision: Some(STATE_PRECISION), ..DotOptions::default() };
                let by_transpose = DotOptions { transpose_rhs: true, ..precise };
                let transposed_lhs = DotOptions { transpose_lhs: true, ..precise };
                let levels = inverse_levels(kx, rows, columns, c);
                // The causal convolution of one column window of the stream, and
                // its part of the new convolution state.
                let convolved = |column: i64| -> Tile<'_, 2, Float> {
                    let window = [Dim::All, Dim::ds(column as i32, LANES)];
                    let x = qkv.load_at(window).cast(FloatDType::F32);
                    let previous = conv_state.load_at(window).cast(FloatDType::F32);
                    let taps = conv_weight.load_at(window);
                    let next = next_conv_state(kx, x, previous, kept_state_rows, state_rows, count);
                    conv_out.store_at(window, next.cast(dtype));
                    convolve(kx, x, previous, taps, rows, c)
                };
                let key_width = heads.delta_key_width();
                let ratio = heads.delta_values / heads.delta_keys;
                let mut shared: Option<(Tile<'_, 2, Float>, Tile<'_, 2, Float>)> = None;
                for h in 0..heads.delta_values {
                    // A key head's queries and keys, convolved and normalized
                    // once for the `ratio` value heads that share them.
                    if h % ratio == 0 {
                        let kh = h / ratio;
                        let q = convolved(kh * DELTA_HEAD_DIM);
                        let k = convolved(key_width + kh * DELTA_HEAD_DIM);
                        let q = l2_normalize_rows(q, c);
                        let q_scale = q.splat(1.0 / (DELTA_HEAD_DIM as f64).sqrt());
                        shared = Some((q * q_scale, l2_normalize_rows(k, c)));
                    }
                    let Some((q, k)) = shared else {
                        kx.fail(KilnError::Kernel(KernelError::Shape("no key head".to_owned())));
                        continue;
                    };
                    let v = convolved(2 * key_width + h * DELTA_HEAD_DIM);

                    let g_h = lane_column(g, columns, h, c);
                    let beta_h = lane_column(beta, columns, h, c);
                    // Cumulative log decay within the chunk, every lane equal.
                    let cumulative = ones_lower.dot_with(g_h, precise);
                    let cumulative_row = cumulative.transpose();
                    // decay[i, j] = exp(G_i - G_j) for j <= i, 0 above.
                    let difference = cumulative - cumulative_row;
                    let difference = lower.select(difference, zero);
                    let decay = difference.exp();
                    let decay = lower.select(decay, zero);

                    let k_beta = k * beta_h;
                    let v_beta = v * beta_h;
                    // A = -(k_beta k^T * decay), strictly lower: the in-chunk
                    // interactions the delta rule resolves.
                    let interactions = k_beta.dot_with(k, by_transpose);
                    let interactions = interactions * decay;
                    let interactions = -interactions;
                    let a = strictly_lower.select(interactions, zero);
                    let inverse = unit_lower_inverse(a, &levels, identity, precise);
                    let corrected_values = inverse.dot_with(v_beta, precise);
                    let growth = cumulative.exp();
                    let decayed_keys = k_beta * growth;
                    let cumulative_keys = inverse.dot_with(decayed_keys, precise);

                    let head_rows =
                        [Dim::ds((h * DELTA_HEAD_DIM) as i32, DELTA_HEAD_DIM), Dim::All];
                    let state = state_in.load_at(head_rows);
                    let recalled = cumulative_keys.dot_with(state, precise);
                    let new_values = corrected_values - recalled;
                    let scores = q.dot_with(k, by_transpose);
                    let scores = scores * decay;
                    let scores = lower.select(scores, zero);
                    let decayed_queries = q * growth;
                    let from_state = decayed_queries.dot_with(state, precise);
                    let within = scores.dot_with(new_values, precise);
                    let attended = from_state + within;

                    // The state after the chunk.
                    let total = cumulative.slice([c - 1, 0], [1, LANES]);
                    let total = total.broadcast_to([c, LANES]);
                    let remaining = (total - cumulative).exp();
                    let weighted_keys = k * remaining;
                    let update = weighted_keys.dot_with(new_values, transposed_lhs);
                    let total_decay = total.slice([0, 0], [1, LANES]).exp();
                    // Every lane holds the same total.
                    let total_decay = total_decay.broadcast_to([LANES, LANES]);
                    let state = state * total_decay;
                    let state = state + update;
                    state_out.store_at(head_rows, state);

                    // Gated RMS norm.
                    let column = h * DELTA_HEAD_DIM;
                    let window = [Dim::All, Dim::ds(column as i32, DELTA_HEAD_DIM)];
                    let squares = attended * attended;
                    let sum = squares.sum(1);
                    let width = sum.splat(DELTA_HEAD_DIM as f64);
                    let mean = sum / width;
                    let eps = mean.splat(f64::from(eps));
                    let variance = mean + eps;
                    let inv_rms = variance.rsqrt().broadcast_to([c, DELTA_HEAD_DIM]);
                    let scale = norm.broadcast_to([c, DELTA_HEAD_DIM]);
                    let normalized = attended * inv_rms;
                    let normalized = normalized * scale;
                    let gate = silu_tile(z.load_at(window).cast(FloatDType::F32));
                    let gated = (normalized * gate).cast(dtype);
                    out.store_at(window, gated);
                }
                Ok(())
            })??)
        })
}

/// For each block size `s = 1, 2, 4, ..., c / 2`, the positions `(i, j)`
/// where row `i` lies in the second `s`-block of a `2s`-block and column `j`
/// in its first: where [`unit_lower_inverse`] joins two inverted blocks.
fn inverse_levels<'c>(
    kx: Kx<'c>,
    rows: Tile<'c, 2, Int>,
    columns: Tile<'c, 2, Int>,
    c: i64,
) -> Vec<Tile<'c, 2, Mask>> {
    let _ = kx;
    let mut levels = Vec::new();
    let one = rows.splat(1.0);
    let mut shift = 0;
    while (1 << shift) < c {
        let amount = rows.splat(f64::from(shift));
        let row_block = rows >> amount;
        let column_block = columns >> amount;
        let parity = row_block & one;
        let second = parity.eq_tile(one);
        let previous = row_block - one;
        let first = column_block.eq_tile(previous);
        levels.push(second & first);
        shift += 1;
    }
    levels
}

/// `(I - a)^-1` for a strictly lower triangular `a`, by recursive halving:
/// with the diagonal `s`-blocks inverted (`d`), the `2s`-blocks are
/// `[[T1, 0], [T2 a21 T1, T2]]`, that is `d + d e d` where `e` is `a` on the
/// positions of `levels[log2 s]`. Every intermediate is a block of the
/// inverse, unlike the powers of `a` in `(I + a)(I + a^2)...`, which can
/// grow far beyond `f32` when keys repeat.
fn unit_lower_inverse<'c>(
    a: Tile<'c, 2, Float>,
    levels: &[Tile<'c, 2, Mask>],
    identity: Tile<'c, 2, Float>,
    precise: DotOptions,
) -> Tile<'c, 2, Float> {
    let zero = a.splat(0.0);
    let mut inverse = identity;
    for &level in levels {
        let joining = level.select(a, zero);
        let left = inverse.dot_with(joining, precise);
        let product = left.dot_with(inverse, precise);
        inverse = inverse + product;
    }
    inverse
}

/// `silu(sum_j taps[j] * x[t - 3 + j])` for each row `t` of the chunk `x`,
/// where `x[-3..-1]` are rows 0 to 2 of `previous`.
fn convolve<'c>(
    kx: Kx<'c>,
    x: Tile<'c, 2, Float>,
    previous: Tile<'c, 2, Float>,
    taps: Tile<'c, 2, Float>,
    rows: Tile<'c, 2, Int>,
    c: i64,
) -> Tile<'c, 2, Float> {
    let tap = |j: i64| taps.slice([j, 0], [1, LANES]).broadcast_to([c, LANES]);
    let current = tap(CONV_TAPS - 1);
    let mut sum = current * x;
    let padding = kx.full([c - ROWS, LANES], FloatDType::F32, 0.0);
    for d in 1..CONV_TAPS {
        // Row t holds x[t - d]; the first d rows come from the state, whose
        // row 3 - d + t a rotation by d - 3 brings to row t.
        let earlier = x.roll(kx.int(d as i32), 0);
        let carried = previous.roll(kx.int((d + ROWS - 3) as i32), 0);
        let carried = kx.concat(&[carried, padding], 0);
        let first = rows.splat(d as f64);
        let from_state = rows.lt(first);
        let input = from_state.select(carried, earlier);
        let weight = tap(CONV_TAPS - 1 - d);
        sum += weight * input;
    }
    silu_tile(sum)
}

/// The three last inputs of the convolution after `count` tokens of `x`
/// (rows 0 to 2; row 2 repeated below), from `previous` (rows 0 to 2) and
/// `x`.
fn next_conv_state<'c>(
    kx: Kx<'c>,
    x: Tile<'c, 2, Float>,
    previous: Tile<'c, 2, Float>,
    kept_state_rows: Tile<'c, 2, Mask>,
    state_rows: Tile<'c, 2, Int>,
    count: Scalar<'c, Int>,
) -> Tile<'c, 2, Float> {
    let zero = previous.splat(0.0);
    let previous = kept_state_rows.select(previous, zero);
    let mut picked = Vec::new();
    for j in 0..3 {
        // Input count + j of [previous rows 0..3, x]: from the state while it
        // is below 3, from x after.
        let in_state = count + j;
        let in_chunk = count + (j - 3);
        let from_state = pick_row_of(kx, previous, in_state);
        let from_chunk = pick_row_of(kx, x, in_chunk);
        let row = from_state + from_chunk;
        picked.push(row.broadcast_to([ROWS, LANES]));
    }
    let mut next = picked[2];
    for j in (0..2).rev() {
        let index = state_rows.splat(j as f64);
        let is_row = state_rows.eq_tile(index);
        next = is_row.select(picked[j], next);
    }
    next
}

/// Lane `h` of each row of `x`, repeated over the lanes.
fn lane_column<'c>(
    x: Tile<'c, 2, Float>,
    columns: Tile<'c, 2, Int>,
    h: i64,
    c: i64,
) -> Tile<'c, 2, Float> {
    let wanted = columns.splat(h as f64);
    let is_lane = columns.eq_tile(wanted);
    let zero = x.splat(0.0);
    is_lane.select(x, zero).sum(1).broadcast_to([c, LANES])
}

/// `x / sqrt(sum(x^2) + 1e-6)` along the lanes of each of the `c` rows.
fn l2_normalize_rows<'c>(x: Tile<'c, 2, Float>, c: i64) -> Tile<'c, 2, Float> {
    let squares = x * x;
    let sum = squares.sum(1);
    let eps = sum.splat(1e-6);
    let norm = sum + eps;
    let inv = norm.rsqrt().broadcast_to([c, DELTA_HEAD_DIM]);
    x * inv
}

/// Row `index` of `x`, repeated on every row.
fn row_of<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>, index: i64) -> Tile<'c, 2, Float> {
    let dims = x.dims();
    let rows = kx.iota(dims, 0);
    let wanted = rows.splat(index as f64);
    let is_row = rows.eq_tile(wanted);
    let zero = x.splat(0.0);
    is_row.select(x, zero).sum(0).broadcast_to(dims)
}

/// `x / sqrt(sum(x^2) + 1e-6)` along the lanes.
fn l2_normalize<'c>(x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    l2_normalize_rows(x, ROWS)
}

/// Lane `h` of the first row of `x`, as a `[1, 1]` tile.
fn lane<'c>(x: Tile<'c, 2, Float>, lanes: Tile<'c, 2, Int>, h: i64) -> Tile<'c, 2, Float> {
    let wanted = lanes.splat(h as f64);
    let is_lane = lanes.eq_tile(wanted);
    let zero = x.splat(0.0);
    is_lane.select(x, zero).sum(1).slice([0, 0], [1, 1])
}

/// Whether the kernels can run `heads`: value heads a multiple of the key
/// heads, and the per-head scalars within one lane tile.
fn check_heads(heads: Heads) -> Result<(), KernelError> {
    let ok = heads.delta_keys > 0
        && heads.delta_values % heads.delta_keys == 0
        && heads.delta_values <= LANES;
    if ok {
        Ok(())
    } else {
        Err(KernelError::Shape(format!(
            "{} DeltaNet value heads for {} key heads",
            heads.delta_values, heads.delta_keys
        )))
    }
}
