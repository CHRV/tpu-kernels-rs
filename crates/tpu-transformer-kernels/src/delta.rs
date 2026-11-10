//! Gated DeltaNet (linear attention): one decoding step, and a chunk of
//! tokens at once.

use tpu_kernel::{
    Comparison, ContractPrecision, DType, DmaSemaphore, DotOptions, HbmRef, Ix, Kernel,
    KernelBuilder, KernelError, OperandSpec, Scalar, ScratchSpec, Tile, VmemBuffer,
};
use tpu_kiln::{
    Dim, Float, FloatDType, Int, KilnError, Kx, Scalar as TypedScalar, Tile as TypedTile,
    with_builder,
};
use tpu_types::spec;

use super::linear::{sigmoid, silu};
use super::{CHUNK_VMEM_LIMIT, Heads, Numerics, ROWS, TakeScratch, Window};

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
    let dtype = numerics.dtype();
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
            let mut loaded = Vec::new();
            for i in 0..5 {
                let x = b.load(&args.input(i)?)?;
                loaded.push(b.cast(x, DType::F32)?);
            }
            let token = TokenInputs {
                qkv: loaded[0],
                z: loaded[1],
                beta_input: loaded[2],
                decay_input: loaded[3],
                conv_state: loaded[4],
                params: load_params(b, args)?,
            };
            let state_in = args.input(9)?;
            let (out, conv_out, state_out) = (args.output(0)?, args.output(1)?, args.output(2)?);
            let (next, gated) =
                step_token(b, &token, &state_in, &state_out, eps, heads, numerics, options)?;
            let next = b.cast(next, dtype)?;
            b.store(&conv_out, next)?;
            let gated = b.cast(gated, dtype)?;
            b.store(&out, gated)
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
    let dtype = numerics.dtype();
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
        let mut loaded = Vec::new();
        for i in 0..4 {
            let x = b.load(&args.input(i)?)?;
            loaded.push(b.cast(x, DType::F32)?);
        }
        let inputs = RowInputs {
            qkv: loaded[0],
            z: loaded[1],
            beta_input: loaded[2],
            decay_input: loaded[3],
            conv_weight: b.load(&args.input(4)?)?,
            a_log: b.load(&args.input(5)?)?,
            dt_bias: b.load(&args.input(6)?)?,
            norm: b.load(&args.input(7)?)?,
        };
        let states = (args.hbm_output(1)?, args.hbm_output(2)?);
        let scratch = RowScratch::take(args)?;
        let out = delta_rows(b, &inputs, states, scratch, (heads, slots), eps, numerics)?;
        let out = b.cast(out, dtype)?;
        b.store(&args.output(0)?, out)
    })
}

/// What [`delta_rows`] reads: the projections of one token per row
/// (`f32[rows, ...]`), and the layer's parameters as [`delta_step`] takes
/// them (`conv_weight` `f32[ROWS, conv_width]`, the others `f32[1, 128]`).
pub(super) struct RowInputs {
    pub(super) qkv: Tile,
    pub(super) z: Tile,
    pub(super) beta_input: Tile,
    pub(super) decay_input: Tile,
    pub(super) conv_weight: Tile,
    pub(super) a_log: Tile,
    pub(super) dt_bias: Tile,
    pub(super) norm: Tile,
}

/// The buffers [`delta_rows`] moves a slot's states through: one
/// convolution state (`[ROWS, conv_width]` of the activations' type) and
/// one memory (`f32[memory_rows, 128]`).
pub(super) struct RowScratch {
    pub(super) conv: VmemBuffer,
    pub(super) memory: VmemBuffer,
    pub(super) conv_semaphore: DmaSemaphore,
    pub(super) memory_semaphore: DmaSemaphore,
}

/// The scratch of [`RowScratch`], in its order, for `run_scoped`.
pub(super) fn row_scratch(heads: Heads, numerics: Numerics) -> Vec<ScratchSpec> {
    vec![
        ScratchSpec::Vmem(numerics.spec([ROWS, heads.conv_width()])),
        ScratchSpec::Vmem(spec::f32([heads.memory_rows(), DELTA_HEAD_DIM])),
        ScratchSpec::DmaSemaphore,
        ScratchSpec::DmaSemaphore,
    ]
}

impl RowScratch {
    /// The buffers of [`row_scratch`].
    pub(super) fn take(scratch: &mut impl TakeScratch) -> Result<Self, KernelError> {
        Ok(Self {
            conv: scratch.vmem(0)?,
            memory: scratch.vmem(1)?,
            conv_semaphore: scratch.semaphore(2)?,
            memory_semaphore: scratch.semaphore(3)?,
        })
    }
}

/// One Gated DeltaNet step for the first `slots` rows of `inputs`, row `r`
/// a token of the sequence in slot `r`: its convolution state (rows `r *
/// ROWS..` of `states.0`) and memory (rows `r * memory_rows..` of
/// `states.1`) are read from HBM, stepped as [`delta_step`] does, and
/// written back. Returns the gated output (`f32[rows, value_width]`), zero on
/// the rows past `slots`.
pub(super) fn delta_rows(
    b: &mut KernelBuilder<'_>,
    inputs: &RowInputs,
    (conv_hbm, memory_hbm): (HbmRef, HbmRef),
    scratch: RowScratch,
    (heads, slots): (Heads, i64),
    eps: f32,
    numerics: Numerics,
) -> Result<Tile, KernelError> {
    let raw = with_builder(b, |kx| -> Result<Option<Tile>, KilnError> {
        let dtype = numerics.float_dtype();
        let memory_rows = heads.memory_rows();
        let section = heads.delta_value_width();
        let wrap = |tile: Tile| kx.wrap::<2, Float>(tile);
        let loaded = [inputs.qkv, inputs.z, inputs.beta_input, inputs.decay_input].map(wrap);
        let (conv_weight, norm) = (wrap(inputs.conv_weight), wrap(inputs.norm));
        let (a_log, dt_bias) = (wrap(inputs.a_log), wrap(inputs.dt_bias));
        let rows = loaded[0].dims()[0];
        let (conv_hbm, memory_hbm) =
            (kx.wrap_hbm::<2, Float>(conv_hbm), kx.wrap_hbm::<2, Float>(memory_hbm));
        let RowScratch { conv, memory, conv_semaphore, memory_semaphore } = scratch;
        let mut conv_buffer = kx.wrap_buffer::<2, Float>(conv);
        let mut memory_buffer = kx.wrap_buffer::<2, Float>(memory);
        let (mut conv_sem, mut memory_sem) =
            (kx.wrap_semaphore(conv_semaphore), kx.wrap_semaphore(memory_semaphore));
        let out_rows = kx.iota([rows, section], 0);
        let zero = kx.full([rows, section], FloatDType::F32, 0.0);
        let out = kx.for_range(0, slots as i32, zero, |r, out| {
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
            let params = (
                a_log.broadcast_to([ROWS, LANES]).into_raw(),
                dt_bias.broadcast_to([ROWS, LANES]).into_raw(),
            );
            let token = match (copies.map(TypedTile::into_raw), conv_state.into_raw(), params) {
                (
                    [Some(qkv), Some(z), Some(beta_input), Some(decay_input)],
                    Some(conv_state),
                    (Some(a_log), Some(dt_bias)),
                ) => conv_weight.into_raw().zip(norm.into_raw()).map(|(conv_weight, norm)| {
                    TokenInputs {
                        qkv,
                        z,
                        beta_input,
                        decay_input,
                        conv_state,
                        params: Params { conv_weight, a_log, dt_bias, norm },
                    }
                }),
                _ => None,
            };
            let stepped = match (&token, memory_buffer.as_raw()) {
                (Some(token), Some(memory)) => kx.raw(|b| {
                    step_token(
                        b,
                        token,
                        memory,
                        memory,
                        eps,
                        heads,
                        numerics,
                        DeltaStepOptions::default(),
                    )
                }),
                _ => None,
            };
            let Some((next, gated)) = stepped else { return out };
            let next = kx.wrap::<2, Float>(next).cast(dtype);
            conv_buffer.store(next);
            let conv_out = conv_buffer.copy_out(&conv_hbm.view::<2, _>(conv_window), &mut conv_sem);
            let memory_out =
                memory_buffer.copy_out(&memory_hbm.view::<2, _>(memory_window), &mut memory_sem);
            conv_out.wait();
            memory_out.wait();
            let gated = kx.wrap::<2, Float>(gated).slice([0, 0], [1, section]);
            let gated = gated.broadcast_to([rows, section]);
            let own = r.broadcast_like(out_rows);
            let is_own = out_rows.eq_tile(own);
            is_own.select(gated, out)
        });
        Ok(out.into_raw())
    })??;
    raw.ok_or_else(|| KernelError::Shape("a tile was refused".to_owned()))
}

/// Row `r` of `x`, as a `[1, width]` tile; zeros when `x` has no such row.
pub(super) fn pick_row_of<'c>(
    kx: Kx<'c>,
    x: TypedTile<'c, 2, Float>,
    r: TypedScalar<'c, Int>,
) -> TypedTile<'c, 2, Float> {
    let rows = kx.iota(x.dims(), 0);
    let wanted = r.broadcast_like(rows);
    let is_row = rows.eq_tile(wanted);
    let zero = x.splat(0.0);
    is_row.select(x, zero).sum(0)
}

/// The parameters of a DeltaNet layer, as tiles: taps by row, and the
/// per-head vectors (`a_log`, `dt_bias` copied on [`ROWS`] rows).
struct Params {
    conv_weight: Tile,
    a_log: Tile,
    dt_bias: Tile,
    norm: Tile,
}

/// Inputs 5 to 8 of [`delta_step`].
fn load_params(b: &mut KernelBuilder<'_>, args: &tpu_kernel::Args) -> Result<Params, KernelError> {
    let conv_weight = b.load(&args.input(5)?)?;
    let a_log = b.load(&args.input(6)?)?;
    let dt_bias = b.load(&args.input(7)?)?;
    Ok(Params {
        conv_weight,
        a_log: b.broadcast_to(a_log, &[ROWS, LANES])?,
        dt_bias: b.broadcast_to(dt_bias, &[ROWS, LANES])?,
        norm: b.load(&args.input(8)?)?,
    })
}

/// One token of Gated DeltaNet, as `f32[ROWS, ...]` tiles with the token on
/// every row.
struct TokenInputs {
    qkv: Tile,
    z: Tile,
    beta_input: Tile,
    decay_input: Tile,
    conv_state: Tile,
    params: Params,
}

/// The step of one token: returns the new convolution state and the gated
/// output (`f32[ROWS, value_width]`), and updates the memory, read from
/// `state_in` and written to `state_out` (which may be the same buffer),
/// head by head.
#[allow(clippy::too_many_arguments)] // Explicit recurrence operands and checkpoint arithmetic policy.
fn step_token(
    b: &mut KernelBuilder<'_>,
    token: &TokenInputs,
    state_in: &impl Window,
    state_out: &impl Window,
    eps: f32,
    heads: Heads,
    numerics: Numerics,
    options: DeltaStepOptions,
) -> Result<(Tile, Tile), KernelError> {
    let TokenInputs { qkv, z, beta_input, decay_input, conv_state, .. } = *token;
    let Params { conv_weight, a_log, dt_bias, norm } = token.params;

    // Causal convolution: tap `j` sees the input `3 - j` steps ago.
    let mut sum = {
        let tap = row(b, conv_weight, 3)?;
        b.mul(tap, qkv)?
    };
    for j in 0..CONV_TAPS - 1 {
        let (tap, input) = (row(b, conv_weight, j)?, row(b, conv_state, j)?);
        let product = b.mul(tap, input)?;
        sum = b.add(sum, product)?;
    }
    let round = |b: &mut KernelBuilder<'_>, x: Tile| -> Result<Tile, KernelError> {
        if options.checkpoint_rounding {
            let x = b.cast(x, numerics.dtype())?;
            b.cast(x, DType::F32)
        } else {
            Ok(x)
        }
    };
    let sum = round(b, sum)?;
    let y = silu(b, sum)?;
    let y = round(b, y)?;

    // The state keeps the three last inputs, the current one last.
    let rows = b.iota(&[ROWS, heads.conv_width()], 0)?;
    let mut next = qkv;
    for j in (0..CONV_TAPS - 2).rev() {
        let older = row(b, conv_state, j + 1)?;
        let index = b.splat(j as f64, rows)?;
        let is_row = b.compare_tiles(rows, Comparison::Eq, index)?;
        next = b.select_tiles(is_row, older, next)?;
    }

    // Per-head decay `g` and `beta`, for all heads at once.
    let decay = {
        let sum = b.add(decay_input, dt_bias)?;
        let threshold = b.splat(SOFTPLUS_THRESHOLD, sum)?;
        let large = b.compare_tiles(sum, Comparison::Gt, threshold)?;
        let exp = b.exp(sum)?;
        let one = b.splat(1.0, sum)?;
        let log = b.add(one, exp)?;
        let log = b.log(log)?;
        let softplus = b.select_tiles(large, sum, log)?;
        let rate = b.exp(a_log)?;
        let rate = b.neg(rate)?;
        b.mul(rate, softplus)?
    };
    let decay = b.exp(decay)?;
    let beta = sigmoid(b, beta_input)?;
    let beta = round(b, beta)?;

    let lanes = b.iota(&[ROWS, LANES], 1)?;
    let token_rows = b.iota(&[ROWS, DELTA_HEAD_DIM], 0)?;
    let zero_row = b.full(&[ROWS, DELTA_HEAD_DIM], DType::S32, 0.0)?;
    let is_token = b.compare_tiles(token_rows, Comparison::Eq, zero_row)?;

    let precise = DotOptions { precision: Some(STATE_PRECISION), ..DotOptions::default() };
    let outer = DotOptions { transpose_lhs: true, ..precise };
    // The normalized queries and keys of each key head, which `ratio`
    // consecutive value heads share (`repeat_interleave` in transformers).
    let key_width = heads.delta_key_width();
    let ratio = heads.delta_values / heads.delta_keys;
    let mut keys = Vec::new();
    for kh in 0..heads.delta_keys {
        let column = kh * DELTA_HEAD_DIM;
        let q = b.slice(y, &[0, column], &[ROWS, DELTA_HEAD_DIM])?;
        let k = b.slice(y, &[0, key_width + column], &[ROWS, DELTA_HEAD_DIM])?;
        let q = l2_normalize(b, q)?;
        let q_scale = b.splat(1.0 / (DELTA_HEAD_DIM as f64).sqrt(), q)?;
        let q = b.mul(q, q_scale)?;
        keys.push((q, l2_normalize(b, k)?));
    }
    let mut outputs = Vec::new();
    for h in 0..heads.delta_values {
        let column = h * DELTA_HEAD_DIM;
        let (q, k) = keys[(h / ratio) as usize];
        let v = b.slice(y, &[0, 2 * key_width + column], &[ROWS, DELTA_HEAD_DIM])?;

        let decay_h = lane(b, decay, lanes, h)?;
        let beta_h = lane(b, beta, lanes, h)?;
        let rows_of_head = [Ix::ds(column as i32, DELTA_HEAD_DIM), Ix::All];
        let state = b.load(&state_in.window(rows_of_head))?;
        let decay_state = b.broadcast_to(decay_h, &[DELTA_HEAD_DIM, DELTA_HEAD_DIM])?;
        let state = b.mul(state, decay_state)?;
        let recalled = b.dot_with(k, state, precise)?;
        let error = b.sub(v, recalled)?;
        let beta_h = b.broadcast_to(beta_h, &[ROWS, DELTA_HEAD_DIM])?;
        let error = b.mul(error, beta_h)?;
        let zero = b.splat(0.0, k)?;
        let k_token = b.select_tiles(is_token, k, zero)?;
        let update = b.dot_with(k_token, error, outer)?;
        let state = b.add(state, update)?;
        b.store(&state_out.window(rows_of_head), state)?;
        let attended = b.dot_with(q, state, precise)?;
        let attended = round(b, attended)?;

        // Gated RMS norm.
        let squares = b.mul(attended, attended)?;
        let sum = b.reduce_sum(squares, 1)?;
        let width = b.splat(DELTA_HEAD_DIM as f64, sum)?;
        let mean = b.div(sum, width)?;
        let eps = b.splat(f64::from(eps), mean)?;
        let variance = b.add(mean, eps)?;
        let inv_rms = b.rsqrt(variance)?;
        let inv_rms = b.broadcast_to(inv_rms, &[ROWS, DELTA_HEAD_DIM])?;
        let scale = b.broadcast_to(norm, &[ROWS, DELTA_HEAD_DIM])?;
        let normalized = b.mul(attended, inv_rms)?;
        let normalized = round(b, normalized)?;
        let normalized = b.mul(normalized, scale)?;
        let normalized = round(b, normalized)?;
        let gate = b.slice(z, &[0, column], &[ROWS, DELTA_HEAD_DIM])?;
        let gate = if options.sigmoid_gate { sigmoid(b, gate)? } else { silu(b, gate)? };
        outputs.push(b.mul(normalized, gate)?);
    }
    Ok((next, b.concatenate(&outputs, 1)?))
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
    let dtype = numerics.dtype();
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
            let prefetch = args.prefetch(0)?;
            let count = b.smem_load(&prefetch, &[0.into()])?;
            let (qkv, z) = (args.input(0)?, args.input(1)?);
            let beta_input = b.load(&args.input(2)?)?;
            let beta_input = b.cast(beta_input, DType::F32)?;
            let decay_input = b.load(&args.input(3)?)?;
            let decay_input = b.cast(decay_input, DType::F32)?;
            let (conv_state, conv_weight) = (args.input(4)?, args.input(5)?);
            let a_log = b.load(&args.input(6)?)?;
            let a_log = b.broadcast_to(a_log, &[c, LANES])?;
            let dt_bias = b.load(&args.input(7)?)?;
            let dt_bias = b.broadcast_to(dt_bias, &[c, LANES])?;
            let norm = b.load(&args.input(8)?)?;
            let state_in = args.input(9)?;
            let (out, conv_out, state_out) = (args.output(0)?, args.output(1)?, args.output(2)?);

            let rows = b.iota(&[c, LANES], 0)?;
            let columns = b.iota(&[c, LANES], 1)?;
            let counts = b.broadcast(count, rows)?;
            let valid = b.compare_tiles(rows, Comparison::Lt, counts)?;
            let state_rows = b.iota(&[ROWS, LANES], 0)?;
            let three = b.splat(3.0, state_rows)?;
            let kept_state_rows = b.compare_tiles(state_rows, Comparison::Lt, three)?;
            let lower = b.compare_tiles(rows, Comparison::Ge, columns)?;
            let strictly_lower = b.compare_tiles(rows, Comparison::Gt, columns)?;
            let diagonal = b.compare_tiles(rows, Comparison::Eq, columns)?;
            let one = b.full(&[c, LANES], DType::F32, 1.0)?;
            let zero = b.full(&[c, LANES], DType::F32, 0.0)?;
            let identity = b.select_tiles(diagonal, one, zero)?;
            let ones_lower = b.select_tiles(lower, one, zero)?;

            // Per-token log decay `g` and `beta`, all heads at once; padding
            // rows neither decay nor write.
            let g = {
                let sum = b.add(decay_input, dt_bias)?;
                let threshold = b.splat(SOFTPLUS_THRESHOLD, sum)?;
                let large = b.compare_tiles(sum, Comparison::Gt, threshold)?;
                let exp = b.exp(sum)?;
                let log = b.add(one, exp)?;
                let log = b.log(log)?;
                let softplus = b.select_tiles(large, sum, log)?;
                let rate = b.exp(a_log)?;
                let rate = b.neg(rate)?;
                let g = b.mul(rate, softplus)?;
                b.select_tiles(valid, g, zero)?
            };
            let beta = sigmoid(b, beta_input)?;
            let beta = b.select_tiles(valid, beta, zero)?;

            let precise = DotOptions { precision: Some(STATE_PRECISION), ..DotOptions::default() };
            let by_transpose = DotOptions { transpose_rhs: true, ..precise };
            let transposed_lhs = DotOptions { transpose_lhs: true, ..precise };
            let levels = inverse_levels(b, rows, columns, c)?;
            // The causal convolution of one column window of the stream, and
            // its part of the new convolution state.
            let convolved = |b: &mut KernelBuilder<'_>, column: i64| -> Result<Tile, KernelError> {
                let window = [Ix::All, Ix::ds(column as i32, LANES)];
                let x = b.load(&qkv.at(window))?;
                let x = b.cast(x, DType::F32)?;
                let previous = b.load(&conv_state.at(window))?;
                let previous = b.cast(previous, DType::F32)?;
                let taps = b.load(&conv_weight.at(window))?;
                let next = next_conv_state(b, x, previous, kept_state_rows, state_rows, count)?;
                let next = b.cast(next, dtype)?;
                b.store(&conv_out.at(window), next)?;
                convolve(b, x, previous, taps, rows, c)
            };
            let key_width = heads.delta_key_width();
            let ratio = heads.delta_values / heads.delta_keys;
            let mut shared: Option<(Tile, Tile)> = None;
            for h in 0..heads.delta_values {
                // A key head's queries and keys, convolved and normalized
                // once for the `ratio` value heads that share them.
                if h % ratio == 0 {
                    let kh = h / ratio;
                    let q = convolved(b, kh * DELTA_HEAD_DIM)?;
                    let k = convolved(b, key_width + kh * DELTA_HEAD_DIM)?;
                    let q = l2_normalize_rows(b, q, c)?;
                    let q_scale = b.splat(1.0 / (DELTA_HEAD_DIM as f64).sqrt(), q)?;
                    shared = Some((b.mul(q, q_scale)?, l2_normalize_rows(b, k, c)?));
                }
                let (q, k) = shared.ok_or_else(|| KernelError::Shape("no key head".to_owned()))?;
                let v = convolved(b, 2 * key_width + h * DELTA_HEAD_DIM)?;

                let g_h = lane_column(b, g, columns, h, c)?;
                let beta_h = lane_column(b, beta, columns, h, c)?;
                // Cumulative log decay within the chunk, every lane equal.
                let cumulative = b.dot_with(ones_lower, g_h, precise)?;
                let cumulative_row = b.transpose(cumulative)?;
                // decay[i, j] = exp(G_i - G_j) for j <= i, 0 above.
                let difference = b.sub(cumulative, cumulative_row)?;
                let difference = b.select_tiles(lower, difference, zero)?;
                let decay = b.exp(difference)?;
                let decay = b.select_tiles(lower, decay, zero)?;

                let k_beta = b.mul(k, beta_h)?;
                let v_beta = b.mul(v, beta_h)?;
                // A = -(k_beta k^T * decay), strictly lower: the in-chunk
                // interactions the delta rule resolves.
                let interactions = b.dot_with(k_beta, k, by_transpose)?;
                let interactions = b.mul(interactions, decay)?;
                let interactions = b.neg(interactions)?;
                let a = b.select_tiles(strictly_lower, interactions, zero)?;
                let inverse = unit_lower_inverse(b, a, &levels, identity, precise)?;
                let corrected_values = b.dot_with(inverse, v_beta, precise)?;
                let growth = b.exp(cumulative)?;
                let decayed_keys = b.mul(k_beta, growth)?;
                let cumulative_keys = b.dot_with(inverse, decayed_keys, precise)?;

                let head_rows = [Ix::ds((h * DELTA_HEAD_DIM) as i32, DELTA_HEAD_DIM), Ix::All];
                let state = b.load(&state_in.at(head_rows))?;
                let recalled = b.dot_with(cumulative_keys, state, precise)?;
                let new_values = b.sub(corrected_values, recalled)?;
                let scores = b.dot_with(q, k, by_transpose)?;
                let scores = b.mul(scores, decay)?;
                let scores = b.select_tiles(lower, scores, zero)?;
                let decayed_queries = b.mul(q, growth)?;
                let from_state = b.dot_with(decayed_queries, state, precise)?;
                let within = b.dot_with(scores, new_values, precise)?;
                let attended = b.add(from_state, within)?;

                // The state after the chunk.
                let total = b.slice(cumulative, &[c - 1, 0], &[1, LANES])?;
                let total = b.broadcast_to(total, &[c, LANES])?;
                let remaining = b.sub(total, cumulative)?;
                let remaining = b.exp(remaining)?;
                let weighted_keys = b.mul(k, remaining)?;
                let update = b.dot_with(weighted_keys, new_values, transposed_lhs)?;
                let total_decay = b.slice(total, &[0, 0], &[1, LANES])?;
                let total_decay = b.exp(total_decay)?;
                // Every lane holds the same total.
                let total_decay = b.broadcast_to(total_decay, &[LANES, LANES])?;
                let state = b.mul(state, total_decay)?;
                let state = b.add(state, update)?;
                b.store(&state_out.at(head_rows), state)?;

                // Gated RMS norm.
                let column = h * DELTA_HEAD_DIM;
                let window = [Ix::All, Ix::ds(column as i32, DELTA_HEAD_DIM)];
                let squares = b.mul(attended, attended)?;
                let sum = b.reduce_sum(squares, 1)?;
                let width = b.splat(DELTA_HEAD_DIM as f64, sum)?;
                let mean = b.div(sum, width)?;
                let eps = b.splat(f64::from(eps), mean)?;
                let variance = b.add(mean, eps)?;
                let inv_rms = b.rsqrt(variance)?;
                let inv_rms = b.broadcast_to(inv_rms, &[c, DELTA_HEAD_DIM])?;
                let scale = b.broadcast_to(norm, &[c, DELTA_HEAD_DIM])?;
                let normalized = b.mul(attended, inv_rms)?;
                let normalized = b.mul(normalized, scale)?;
                let gate = b.load(&z.at(window))?;
                let gate = b.cast(gate, DType::F32)?;
                let gate = silu(b, gate)?;
                let gated = b.mul(normalized, gate)?;
                let gated = b.cast(gated, dtype)?;
                b.store(&out.at(window), gated)?;
            }
            Ok(())
        })
}

/// For each block size `s = 1, 2, 4, ..., c / 2`, the positions `(i, j)`
/// where row `i` lies in the second `s`-block of a `2s`-block and column `j`
/// in its first: where [`unit_lower_inverse`] joins two inverted blocks.
fn inverse_levels(
    b: &mut KernelBuilder<'_>,
    rows: Tile,
    columns: Tile,
    c: i64,
) -> Result<Vec<tpu_kernel::Mask>, KernelError> {
    let mut levels = Vec::new();
    let one = b.splat(1.0, rows)?;
    let mut shift = 0;
    while (1 << shift) < c {
        let amount = b.splat(f64::from(shift), rows)?;
        let row_block = b.shift_right(rows, amount)?;
        let column_block = b.shift_right(columns, amount)?;
        let parity = b.bit_and(row_block, one)?;
        let second = b.compare_tiles(parity, Comparison::Eq, one)?;
        let previous = b.sub(row_block, one)?;
        let first = b.compare_tiles(column_block, Comparison::Eq, previous)?;
        levels.push(b.mask_and(second, first)?);
        shift += 1;
    }
    Ok(levels)
}

/// `(I - a)^-1` for a strictly lower triangular `a`, by recursive halving:
/// with the diagonal `s`-blocks inverted (`d`), the `2s`-blocks are
/// `[[T1, 0], [T2 a21 T1, T2]]`, that is `d + d e d` where `e` is `a` on the
/// positions of `levels[log2 s]`. Every intermediate is a block of the
/// inverse, unlike the powers of `a` in `(I + a)(I + a^2)...`, which can
/// grow far beyond `f32` when keys repeat.
fn unit_lower_inverse(
    b: &mut KernelBuilder<'_>,
    a: Tile,
    levels: &[tpu_kernel::Mask],
    identity: Tile,
    precise: DotOptions,
) -> Result<Tile, KernelError> {
    let zero = b.splat(0.0, a)?;
    let mut inverse = identity;
    for &level in levels {
        let joining = b.select_tiles(level, a, zero)?;
        let left = b.dot_with(inverse, joining, precise)?;
        let product = b.dot_with(left, inverse, precise)?;
        inverse = b.add(inverse, product)?;
    }
    Ok(inverse)
}

/// `silu(sum_j taps[j] * x[t - 3 + j])` for each row `t` of the chunk `x`,
/// where `x[-3..-1]` are rows 0 to 2 of `previous`.
fn convolve(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    previous: Tile,
    taps: Tile,
    rows: Tile,
    c: i64,
) -> Result<Tile, KernelError> {
    let tap = |b: &mut KernelBuilder<'_>, j: i64| -> Result<Tile, KernelError> {
        let row = b.slice(taps, &[j, 0], &[1, LANES])?;
        b.broadcast_to(row, &[c, LANES])
    };
    let current = tap(b, CONV_TAPS - 1)?;
    let mut sum = b.mul(current, x)?;
    let padding = b.full(&[c - ROWS, LANES], DType::F32, 0.0)?;
    for d in 1..CONV_TAPS {
        // Row t holds x[t - d]; the first d rows come from the state, whose
        // row 3 - d + t a rotation by d - 3 brings to row t.
        let earlier = b.roll(x, d as i32, 0)?;
        let carried = b.roll(previous, (d + ROWS - 3) as i32, 0)?;
        let carried = b.concatenate(&[carried, padding], 0)?;
        let first = b.splat(d as f64, rows)?;
        let from_state = b.compare_tiles(rows, Comparison::Lt, first)?;
        let input = b.select_tiles(from_state, carried, earlier)?;
        let weight = tap(b, CONV_TAPS - 1 - d)?;
        let product = b.mul(weight, input)?;
        sum = b.add(sum, product)?;
    }
    silu(b, sum)
}

/// The three last inputs of the convolution after `count` tokens of `x`
/// (rows 0 to 2; row 2 repeated below), from `previous` (rows 0 to 2) and
/// `x`.
fn next_conv_state(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    previous: Tile,
    kept_state_rows: tpu_kernel::Mask,
    state_rows: Tile,
    count: Scalar,
) -> Result<Tile, KernelError> {
    let zero = b.splat(0.0, previous)?;
    let previous = b.select_tiles(kept_state_rows, previous, zero)?;
    let mut picked = Vec::new();
    for j in 0..3 {
        // Input count + j of [previous rows 0..3, x]: from the state while it
        // is below 3, from x after.
        let in_state = b.iadd(count, j);
        let in_chunk = b.iadd(count, j - 3);
        let from_state = pick_row(b, previous, in_state)?;
        let from_chunk = pick_row(b, x, in_chunk)?;
        let row = b.add(from_state, from_chunk)?;
        picked.push(b.broadcast_to(row, &[ROWS, LANES])?);
    }
    let mut next = picked[2];
    for j in (0..2).rev() {
        let index = b.splat(j as f64, state_rows)?;
        let is_row = b.compare_tiles(state_rows, Comparison::Eq, index)?;
        next = b.select_tiles(is_row, picked[j], next)?;
    }
    Ok(next)
}

/// Row `r` (a run-time value) of `x` as a `[1, width]` tile; zeros when `x`
/// has no such row.
pub(super) fn pick_row(b: &mut KernelBuilder<'_>, x: Tile, r: Scalar) -> Result<Tile, KernelError> {
    let picked = with_builder(b, |kx| {
        pick_row_of(kx, kx.wrap::<2, Float>(x), kx.scalar::<Int>(r)).into_raw()
    })?;
    picked.ok_or_else(|| KernelError::Shape("a tile was refused".to_owned()))
}

/// Lane `h` of each row of `x`, repeated over the lanes.
fn lane_column(
    b: &mut KernelBuilder<'_>,
    x: Tile,
    columns: Tile,
    h: i64,
    c: i64,
) -> Result<Tile, KernelError> {
    let wanted = b.splat(h as f64, columns)?;
    let is_lane = b.compare_tiles(columns, Comparison::Eq, wanted)?;
    let zero = b.splat(0.0, x)?;
    let picked = b.select_tiles(is_lane, x, zero)?;
    let sum = b.reduce_sum(picked, 1)?;
    b.broadcast_to(sum, &[c, LANES])
}

/// `x / sqrt(sum(x^2) + 1e-6)` along the lanes of each of the `c` rows.
fn l2_normalize_rows(b: &mut KernelBuilder<'_>, x: Tile, c: i64) -> Result<Tile, KernelError> {
    let squares = b.mul(x, x)?;
    let sum = b.reduce_sum(squares, 1)?;
    let eps = b.splat(1e-6, sum)?;
    let norm = b.add(sum, eps)?;
    let inv = b.rsqrt(norm)?;
    let inv = b.broadcast_to(inv, &[c, DELTA_HEAD_DIM])?;
    b.mul(x, inv)
}

/// Row `index` of `x`, repeated on every row.
fn row(b: &mut KernelBuilder<'_>, x: Tile, index: i64) -> Result<Tile, KernelError> {
    let dims = b.dims(x);
    let rows = b.iota(&dims, 0)?;
    let wanted = b.splat(index as f64, rows)?;
    let is_row = b.compare_tiles(rows, Comparison::Eq, wanted)?;
    let zero = b.splat(0.0, x)?;
    let picked = b.select_tiles(is_row, x, zero)?;
    let sum = b.reduce_sum(picked, 0)?;
    b.broadcast_to(sum, &dims)
}

/// `x / sqrt(sum(x^2) + 1e-6)` along the lanes.
fn l2_normalize(b: &mut KernelBuilder<'_>, x: Tile) -> Result<Tile, KernelError> {
    let squares = b.mul(x, x)?;
    let sum = b.reduce_sum(squares, 1)?;
    let eps = b.splat(1e-6, sum)?;
    let norm = b.add(sum, eps)?;
    let inv = b.rsqrt(norm)?;
    let inv = b.broadcast_to(inv, &[ROWS, DELTA_HEAD_DIM])?;
    b.mul(x, inv)
}

/// Lane `h` of the first row of `x`, as a `[1, 1]` tile.
fn lane(b: &mut KernelBuilder<'_>, x: Tile, lanes: Tile, h: i64) -> Result<Tile, KernelError> {
    let wanted = b.splat(h as f64, lanes)?;
    let is_lane = b.compare_tiles(lanes, Comparison::Eq, wanted)?;
    let zero = b.splat(0.0, x)?;
    let picked = b.select_tiles(is_lane, x, zero)?;
    let sum = b.reduce_sum(picked, 1)?;
    b.slice(sum, &[0, 0], &[1, 1])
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
