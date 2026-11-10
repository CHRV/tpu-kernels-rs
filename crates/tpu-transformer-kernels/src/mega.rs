//! The decoding step of a batch as one kernel (a megakernel): the embedding
//! of each sequence's token, every layer, the final norm, the output
//! projection and the argmax, without leaving the kernel.
//!
//! Every weight matrix goes from HBM through VMEM in chunks of one
//! [`ChunkStream`], in the order the step uses them: the copy of a chunk
//! overlaps the work on the previous one, and the first chunk of the next
//! matrix is copied while the step does what needs no weight (norms, the
//! DeltaNet recurrence, attention). Activations stay in VMEM. The arithmetic
//! is that of the separate kernels (`linear`, `swiglu`, `rmsnorm`,
//! `delta_batch`, `attention_batch`, `pick`), rounded at the same places,
//! so the step chooses the tokens a pass of those kernels chooses.

use tpu_kernel::{DType, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_kiln::{
    Dim, DmaSem, Float, FloatDType, Hbm, Int, KilnError, Kx, Scalar, Smem, Source, Stream,
    Tile as TypedTile, Vmem, VmemBuf, build,
};
use tpu_types::{TensorSpec, spec};

use super::attention::{
    AttentionInputs, HEAD_DIM, Rotation, RowsOf, attention_rows, attention_scratch,
};
use super::delta::{DELTA_HEAD_DIM, RowInputs, RowScratch, delta_rows, pick_row_of, row_scratch};
use super::linear::{project_tiles, silu_tile};
use super::norm::normalize_tiles;
use super::sample::{merge_tiles, reset_tiles};
use super::{Heads, Numerics, ROWS};
use crate::LayerKind;

/// Sequences one [`decode_step`] decodes, by default.
pub const MEGA_SLOTS: i64 = 32;
/// Lanes of the per-head vectors and of the picks.
const LANES: i64 = 128;
/// Largest chunk of a weight matrix, in bytes, as the `linear` blocks.
const CHUNK_BYTES: i64 = 2 << 20;
/// Scoped VMEM of the kernel: its slots, buffers and small weights take
/// a fraction of the 128 MiB of a v5e; activation sizes depend on the batch.
const VMEM_LIMIT: u64 = 48 << 20;
/// Rows of the embedding table read to get one token: a `bf16` tile.
const TABLE_BLOCK: i64 = 16;

/// The shapes [`decode_step`] is built for.
#[derive(Clone, Debug)]
pub struct MegaShape {
    /// The kind of each layer.
    pub layers: Vec<LayerKind>,
    /// The head counts.
    pub heads: Heads,
    /// Width of the activations.
    pub hidden: i64,
    /// Width of the MLP.
    pub intermediate: i64,
    /// Rows of the embedding table (and of the output projection).
    pub vocab: i64,
    /// Positions of each sequence's key-value cache.
    pub max_len: i64,
    /// Sequences decoded at once, at most [`MEGA_SLOTS`].
    pub slots: i64,
    /// Epsilon of the norms.
    pub eps: f32,
}

/// The pair of slots each kind of chunk goes through.
const WIDE: usize = 0;
const DEEP: usize = 1;
const TAPS: usize = 2;

/// Scratch, in declaration order.
const SLOTS_WIDE: usize = 0;
const SLOTS_DEEP: usize = 2;
const SLOTS_TAPS: usize = 4;
const X: usize = 6;
const NORMED: usize = 7;
const QKV: usize = 8;
const Z: usize = 9;
const BETA: usize = 10;
const DECAY: usize = 11;
const CONV_TAPS: usize = 12;
const ATTENDED: usize = 13;
const GATE: usize = 14;
const HIDDEN: usize = 15;
const QG: usize = 16;
const KEYS: usize = 17;
const VALUES: usize = 18;
const TABLE_ROWS: usize = 19;
const TABLE_SEMAPHORE: usize = 20;
const BEST: usize = 21;
const BEST_INDEX: usize = 22;

/// Input indices of a layer's operands.
enum MixerOperands {
    Linear {
        qkv: usize,
        z: usize,
        b: usize,
        a: usize,
        conv_weight: usize,
        a_log: usize,
        dt_bias: usize,
        norm: usize,
        out: usize,
    },
    Full {
        q: usize,
        k: usize,
        v: usize,
        o: usize,
        q_norm: usize,
        k_norm: usize,
    },
}

struct LayerOperands {
    input_norm: usize,
    post_norm: usize,
    mixer: MixerOperands,
    gate: usize,
    up: usize,
    down: usize,
    /// The two memory arrays, as inputs and as outputs.
    memory_in: (usize, usize),
    memory_out: (usize, usize),
}

/// Inputs in declaration order.
#[derive(Default)]
struct Operands {
    specs: Vec<OperandSpec>,
}

impl Operands {
    fn add(&mut self, spec: OperandSpec) -> usize {
        self.specs.push(spec);
        self.specs.len() - 1
    }

    fn matrix(&mut self, rows: i64, columns: i64) -> usize {
        self.add(OperandSpec::hbm(spec::bf16([rows, columns])))
    }

    fn vector(&mut self, width: i64) -> usize {
        self.add(OperandSpec::vmem(spec::f32([1, width])))
    }
}

/// One decoding step for `shape.slots` sequences, each with its own memory
/// slot (continuous batching), in one kernel. Activation rows are padded to
/// 16 through 16 slots and to 32 above; per-slot state and convolution taps
/// retain their original 16-row layout.
///
/// The scalar-prefetch input is `s32[3 * slots]`: for each slot `token /
/// 16`, then for each slot `token % 16`, then for each slot the token's
/// position in its slot. Inputs, in order:
///
/// * the weights, in the order of the model's weights without the
///   multi-token head: the embedding table (`bf16[vocab, hidden]`, also the
///   output projection), the final norm, then per layer its two norms, its
///   mixer (DeltaNet: `qkv`, `z`, `b`, `a`, `conv_weight`, `a_log`,
///   `dt_bias`, `norm`, `out`; attention: `q`, `k`, `v`, `o`, `q_norm`,
///   `k_norm`), and `gate`, `up`, `down`; matrices and the convolution taps
///   in HBM, vectors (`f32[1, width]`) in VMEM;
/// * the rotation tables of each row (`cos`, `sin_lo`, `sin_hi`, `f32[rows,
///   128]`, as [`super::attention_batch`] takes them);
/// * per layer, its memory for all slots, in HBM: DeltaNet convolution
///   states and memories (as [`super::delta_batch`] takes them), or key and
///   value caches (as [`super::attention_batch`]).
///
/// Outputs: the greedy token of each row (`s32[rows, 128]`, the index in
/// every lane of the row; rows past the slots are meaningless), then the
/// memory arrays, aliased to their inputs and updated in place.
pub fn decode_step(shape: &MegaShape, numerics: Numerics) -> Result<Kernel, KernelError> {
    let MegaShape { hidden: h, intermediate: m, vocab, max_len, slots, eps, .. } = *shape;
    if !(1..=MEGA_SLOTS).contains(&slots) || max_len % super::CACHE_BLOCK != 0 {
        return Err(KernelError::Shape(format!(
            "{slots} slots of {max_len} positions: need 1 to {MEGA_SLOTS} slots and whole cache blocks"
        )));
    }
    let rows = (slots.max(ROWS) + ROWS - 1) / ROWS * ROWS;
    let dtype = numerics.dtype();
    let heads = shape.heads;
    let q_width = heads.query_width();
    let kv_width = heads.kv_width();
    let value = heads.delta_value_width();
    let conv_width = heads.conv_width();

    let mut operands = Operands::default();
    let embedding = operands.matrix(vocab, h);
    let final_norm = operands.vector(h);
    let mut layers = Vec::new();
    for kind in &shape.layers {
        let input_norm = operands.vector(h);
        let post_norm = operands.vector(h);
        let mixer = match kind {
            LayerKind::LinearAttention => MixerOperands::Linear {
                qkv: operands.matrix(conv_width, h),
                z: operands.matrix(value, h),
                b: operands.matrix(LANES, h),
                a: operands.matrix(LANES, h),
                conv_weight: operands.add(OperandSpec::hbm(spec::f32([ROWS, conv_width]))),
                a_log: operands.vector(LANES),
                dt_bias: operands.vector(LANES),
                norm: operands.vector(LANES),
                out: operands.matrix(h, value),
            },
            LayerKind::FullAttention => MixerOperands::Full {
                q: operands.matrix(q_width, h),
                k: operands.matrix(kv_width, h),
                v: operands.matrix(kv_width, h),
                o: operands.matrix(h, heads.attention_width()),
                q_norm: operands.vector(HEAD_DIM),
                k_norm: operands.vector(HEAD_DIM),
            },
        };
        let (gate, up, down) =
            (operands.matrix(m, h), operands.matrix(m, h), operands.matrix(h, m));
        layers.push(LayerOperands {
            input_norm,
            post_norm,
            mixer,
            gate,
            up,
            down,
            memory_in: (0, 0),
            memory_out: (0, 0),
        });
    }
    let table = || OperandSpec::vmem(spec::f32([rows, LANES]));
    let rope = (operands.add(table()), operands.add(table()), operands.add(table()));
    let mut memory_specs = Vec::new();
    for (layer, kind) in layers.iter_mut().zip(&shape.layers) {
        let pair = match kind {
            LayerKind::LinearAttention => (
                numerics.spec([slots * ROWS, conv_width]),
                spec::f32([slots * heads.memory_rows(), DELTA_HEAD_DIM]),
            ),
            LayerKind::FullAttention => (
                numerics.spec([slots * max_len, kv_width]),
                numerics.spec([slots * max_len, kv_width]),
            ),
        };
        let first = operands.add(OperandSpec::hbm(pair.0.clone()));
        let second = operands.add(OperandSpec::hbm(pair.1.clone()));
        // Output 0 is the picks.
        let outputs = (1 + memory_specs.len(), 2 + memory_specs.len());
        layer.memory_in = (first, second);
        layer.memory_out = outputs;
        memory_specs.extend([pair.0, pair.1]);
    }

    let mut def = Kernel::builder("decode_step")
        .scalar_prefetch(spec::s32([3 * slots]))
        .vmem_limit(VMEM_LIMIT);
    for spec in operands.specs {
        def = def.input(spec);
    }
    def = def.output(OperandSpec::vmem(spec::s32([rows, LANES])));
    for spec in memory_specs {
        def = def.output(OperandSpec::hbm(spec));
    }
    for layer in &layers {
        def = def.alias(layer.memory_in.0, layer.memory_out.0);
        def = def.alias(layer.memory_in.1, layer.memory_out.1);
    }
    let wide_rows = 512.min(CHUNK_BYTES / (2 * h));
    let deep_rows = chunk_rows(h, m)?;
    let vmem = |dims: Vec<i64>, dtype: DType| ScratchSpec::Vmem(TensorSpec::new(dtype, dims));
    let typed = |columns: i64| vmem(vec![rows, columns], dtype);
    def = def
        .scratch(vmem(vec![2, wide_rows, h], DType::BF16))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .scratch(vmem(vec![2, deep_rows, m], DType::BF16))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .scratch(vmem(vec![2, ROWS, conv_width], DType::F32))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .scratch(typed(h))
        .scratch(typed(h))
        .scratch(typed(conv_width))
        .scratch(typed(value))
        .scratch(typed(LANES))
        .scratch(typed(LANES))
        .scratch(vmem(vec![ROWS, conv_width], DType::F32))
        .scratch(typed(heads.attention_width()))
        .scratch(vmem(vec![rows, m], DType::F32))
        .scratch(typed(m))
        .scratch(typed(q_width))
        .scratch(typed(kv_width))
        .scratch(typed(kv_width))
        .scratch(vmem(vec![TABLE_BLOCK, h], DType::BF16))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(vmem(vec![rows, LANES], DType::F32))
        .scratch(vmem(vec![rows, LANES], DType::S32));

    build(def, move |kx, args| {
        let positions = args.prefetch(0)?;
        let prefetch = kx.wrap_smem::<1, Int>(positions);
        // Every matrix of the step, in the order it is used.
        let wide = |index: usize, rows: i64| -> Result<Source<'_, 2, Float>, KilnError> {
            let rows = rows.min(wide_rows);
            Ok(Source::new(&kx.hbm_input::<2, Float>(args, index)?.all(), WIDE, rows))
        };
        let tall =
            |index: usize, pair: usize, rows: i64| -> Result<Source<'_, 2, Float>, KilnError> {
                Ok(Source::new(&kx.hbm_input::<2, Float>(args, index)?.all(), pair, rows))
            };
        let mut sources = Vec::new();
        for layer in &layers {
            match layer.mixer {
                MixerOperands::Linear { qkv, z, b, a, conv_weight, out, .. } => {
                    sources.push(tall(conv_weight, TAPS, ROWS)?);
                    sources.push(wide(qkv, conv_width)?);
                    sources.push(wide(z, value)?);
                    sources.push(wide(b, LANES)?);
                    sources.push(wide(a, LANES)?);
                    sources.push(wide(out, h)?);
                }
                MixerOperands::Full { q, k, v, o, .. } => {
                    sources.push(wide(q, q_width)?);
                    sources.push(wide(k, kv_width)?);
                    sources.push(wide(v, kv_width)?);
                    sources.push(wide(o, h)?);
                }
            }
            sources.push(wide(layer.gate, m)?);
            sources.push(wide(layer.up, m)?);
            sources.push(tall(layer.down, DEEP, deep_rows)?);
        }
        sources.push(wide(embedding, vocab)?);
        let pairs = vec![
            kx.scratch_slots::<3, Float>(args, SLOTS_WIDE, SLOTS_WIDE + 1)?,
            kx.scratch_slots::<3, Float>(args, SLOTS_DEEP, SLOTS_DEEP + 1)?,
            kx.scratch_slots::<3, Float>(args, SLOTS_TAPS, SLOTS_TAPS + 1)?,
        ];
        let mut stream = kx.chunk_stream(pairs, sources);

        let mut buffer = |i: usize| kx.scratch_vmem::<2, Float>(args, i);
        let x = buffer(X)?;
        let normed = buffer(NORMED)?;
        let qkv = buffer(QKV)?;
        let z = buffer(Z)?;
        let beta = buffer(BETA)?;
        let decay = buffer(DECAY)?;
        let taps = buffer(CONV_TAPS)?;
        let attended = buffer(ATTENDED)?;
        let gate = buffer(GATE)?;
        let hidden = buffer(HIDDEN)?;
        let qg = buffer(QG)?;
        let keys = buffer(KEYS)?;
        let values = buffer(VALUES)?;
        let mut table_rows = buffer(TABLE_ROWS)?;
        let best = buffer(BEST)?;
        let best_index = kx.scratch_vmem::<2, Int>(args, BEST_INDEX)?;
        let mut table_semaphore = kx.dma_semaphore(args, TABLE_SEMAPHORE)?;

        let table = kx.hbm_input::<2, Float>(args, embedding)?;
        embed(
            kx,
            &prefetch,
            &table,
            (&mut table_rows, &mut table_semaphore),
            &x,
            (slots, h),
            numerics,
        );
        let load = |index: usize| -> Result<TypedTile<'_, 2, Float>, KilnError> {
            Ok(kx.input::<2, Float>(args, index)?.load())
        };
        let rope = (load(rope.0)?.into_raw(), load(rope.1)?.into_raw(), load(rope.2)?.into_raw());
        let rope = match rope {
            (Some(cos), Some(sin_lo), Some(sin_hi)) => Some(Rotation { cos, sin_lo, sin_hi }),
            _ => None,
        };

        for layer in &layers {
            norm_into(
                kx,
                &x,
                &kx.input::<2, Float>(args, layer.input_norm)?,
                &normed,
                eps,
                numerics,
            );
            let states =
                (args.hbm_output(layer.memory_out.0)?, args.hbm_output(layer.memory_out.1)?);
            match layer.mixer {
                MixerOperands::Linear { a_log, dt_bias, norm, .. } => {
                    stream.next(|_, chunk| taps.store(chunk.load()));
                    project_into(&mut stream, &normed, &qkv, false);
                    project_into(&mut stream, &normed, &z, false);
                    project_into(&mut stream, &normed, &beta, false);
                    project_into(&mut stream, &normed, &decay, false);
                    let inputs = (
                        f32_of(&qkv).into_raw(),
                        f32_of(&z).into_raw(),
                        f32_of(&beta).into_raw(),
                        f32_of(&decay).into_raw(),
                        taps.load().into_raw(),
                        load(a_log)?.into_raw(),
                        load(dt_bias)?.into_raw(),
                        load(norm)?.into_raw(),
                    );
                    let (
                        Some(qkv),
                        Some(z),
                        Some(beta_input),
                        Some(decay_input),
                        Some(conv_weight),
                        Some(a_log),
                        Some(dt_bias),
                        Some(norm),
                    ) = inputs
                    else {
                        continue;
                    };
                    let inputs = RowInputs {
                        qkv,
                        z,
                        beta_input,
                        decay_input,
                        conv_weight,
                        a_log,
                        dt_bias,
                        norm,
                    };
                    kx.run_scoped(&row_scratch(heads, numerics), |scratch| {
                        let scratch = match RowScratch::take(scratch) {
                            Ok(scratch) => scratch,
                            Err(error) => return kx.fail(KilnError::Kernel(error)),
                        };
                        let shape = (heads, slots);
                        let out = kx
                            .raw(|b| delta_rows(b, &inputs, states, scratch, shape, eps, numerics));
                        if let Some(out) = out {
                            attended.store(kx.wrap::<2, Float>(out).cast(numerics.float_dtype()));
                        }
                    });
                }
                MixerOperands::Full { q_norm, k_norm, .. } => {
                    project_into(&mut stream, &normed, &qg, false);
                    project_into(&mut stream, &normed, &keys, false);
                    project_into(&mut stream, &normed, &values, false);
                    let inputs = (
                        f32_of(&qg).into_raw(),
                        f32_of(&keys).into_raw(),
                        f32_of(&values).into_raw(),
                        load(q_norm)?.into_raw(),
                        load(k_norm)?.into_raw(),
                    );
                    let (Some(qg), Some(k), Some(v), Some(q_norm), Some(k_norm), Some(rope)) =
                        (inputs.0, inputs.1, inputs.2, inputs.3, inputs.4, rope)
                    else {
                        continue;
                    };
                    let inputs = AttentionInputs { qg, k, v, q_norm, k_norm, rope };
                    let row_spec =
                        RowsOf { positions, first: 2 * slots as i32, slots, cache_len: max_len };
                    let Some(out) = attended.as_raw() else { continue };
                    kx.run_scoped(&attention_scratch(heads, rows, numerics), |scratch| {
                        let rows = (heads, row_spec);
                        kx.raw(|b| {
                            attention_rows(b, &inputs, states, scratch, rows, eps, numerics, out)
                        });
                    });
                }
            }
            // The output projection, with the residual.
            project_into(&mut stream, &attended, &x, true);

            norm_into(
                kx,
                &x,
                &kx.input::<2, Float>(args, layer.post_norm)?,
                &normed,
                eps,
                numerics,
            );
            project_into(&mut stream, &normed, &gate, false);
            let input = normed.load().cast(FloatDType::BF16);
            stream.next(|i, chunk| {
                let w = chunk.load();
                let up = project_tiles(input, w);
                let columns = columns_of(i, up.dims()[1]);
                let gate = silu_tile(gate.load_at(columns));
                let y = (gate * up).cast(numerics.float_dtype());
                hidden.store_at(columns, y);
            });
            project_into(&mut stream, &hidden, &x, true);
        }

        // The output projection (the embedding table) and the argmax.
        norm_into(kx, &x, &kx.input::<2, Float>(args, final_norm)?, &normed, eps, numerics);
        reset_tiles(kx, &best, &best_index, rows);
        let input = normed.load().cast(FloatDType::BF16);
        stream.next(|i, chunk| {
            let w = chunk.load();
            let logits = project_tiles(input, w);
            // The logits are activations: rounded like `linear`'s output.
            let logits = logits.cast(numerics.float_dtype()).cast(FloatDType::F32);
            let dims = logits.dims();
            let columns = kx.iota(dims, 1);
            let first = (i * dims[1] as i32).broadcast_like(columns);
            let index = columns + first;
            merge_tiles(logits, index, &best, &best_index);
        });
        let picks = best_index.load();
        kx.output::<2, Int>(args, 0)?.store(picks);
        stream.finish();
        Ok(())
    })
    .map_err(KernelError::from)
}

/// Rows of a chunk of a `[n, k]` matrix: the most of 512, 256 and 128 that
/// divides `n` and keeps the chunk within [`CHUNK_BYTES`].
fn chunk_rows(n: i64, k: i64) -> Result<i64, KernelError> {
    [512, 256, 128]
        .into_iter()
        .find(|&rows| n % rows == 0 && rows * k * 2 <= CHUNK_BYTES)
        .ok_or_else(|| KernelError::Shape(format!("no chunk of a {n}x{k} matrix fits")))
}

/// An activation buffer as an `f32` tile.
fn f32_of<'c>(buffer: &VmemBuf<'c, 2, Float>) -> TypedTile<'c, 2, Float> {
    buffer.load().cast(FloatDType::F32)
}

/// Columns `i * width..(i + 1) * width` of an activation buffer.
fn columns_of<'c>(i: Scalar<'c, Int>, width: i64) -> [Dim<'c>; 2] {
    let first = (i * width as i32).multiple_of(width as i32);
    [Dim::All, Dim::ds(first, width)]
}

/// `out = in @ w.T` (plus `out`, with `residual`), `w` being the next source
/// of `stream`: each chunk of `w`'s rows gives the same columns of `out`,
/// rounded to `out`'s type.
fn project_into<'c>(
    stream: &mut Stream<'c, 3, 2, Float>,
    input: &VmemBuf<'c, 2, Float>,
    out: &VmemBuf<'c, 2, Float>,
    residual: bool,
) {
    let x = input.load().cast(FloatDType::BF16);
    stream.next(|i, chunk| {
        let w = chunk.load();
        let mut y = project_tiles(x, w);
        let columns = columns_of(i, y.dims()[1]);
        if residual {
            y += out.load_at(columns).cast(FloatDType::F32);
        }
        // The buffers are activations: `bf16` or `f32`.
        let dtype = FloatDType::new(out.dtype()).unwrap_or(FloatDType::F32);
        out.store_at(columns, y.cast(dtype));
    });
}

/// `out = rmsnorm(x) * scale`, rounded to the activations' type.
fn norm_into<'c>(
    kx: Kx<'c>,
    x: &VmemBuf<'c, 2, Float>,
    scale: &Vmem<'c, 2, Float>,
    out: &VmemBuf<'c, 2, Float>,
    eps: f32,
    numerics: Numerics,
) {
    let _ = kx;
    let y = normalize_tiles(x.load().cast(FloatDType::F32), scale.load(), eps);
    out.store(y.cast(numerics.float_dtype()));
}

/// Row `r` of `x` is the embedding of slot `r`'s token, for the first
/// `slots` rows; the others are zeros. Each token's row is read with the
/// [`TABLE_BLOCK`] rows around it (an aligned `bf16` tile).
fn embed<'c>(
    kx: Kx<'c>,
    prefetch: &Smem<'c, 1, Int>,
    table: &Hbm<'c, 2, Float>,
    (rows, semaphore): (&mut VmemBuf<'c, 2, Float>, &mut DmaSem<'c>),
    x: &VmemBuf<'c, 2, Float>,
    (slots, width): (i64, i64),
    numerics: Numerics,
) {
    let dims = [((slots.max(ROWS) + ROWS - 1) / ROWS * ROWS), width];
    let row_index = kx.iota(dims, 0);
    let mut out = kx.full(dims, FloatDType::F32, 0.0);
    for r in 0..slots {
        let block = prefetch.load([(r as i32).into()]);
        let within = prefetch.load([((slots + r) as i32).into()]);
        let first = (block * TABLE_BLOCK as i32).multiple_of(TABLE_BLOCK as i32);
        let source = table.view::<2, _>([Dim::ds(first, TABLE_BLOCK), Dim::All]);
        rows.copy_in(&source, semaphore).wait();
        let block = rows.load().cast(FloatDType::F32);
        let row = pick_row_of(kx, block, within).broadcast_to(dims);
        let own = row_index.splat(r as f64);
        let is_own = row_index.eq_tile(own);
        out = is_own.select(row, out);
    }
    x.store(out.cast(numerics.float_dtype()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_step_builds_for_qwen35_2b() {
        let shape =
            MegaShape {
                layers: (0..24)
                    .map(|i| {
                        if i % 4 == 3 {
                            LayerKind::FullAttention
                        } else {
                            LayerKind::LinearAttention
                        }
                    })
                    .collect(),
                heads: Heads::QWEN35_2B,
                hidden: 2048,
                intermediate: 6144,
                vocab: 248320,
                max_len: 4096,
                slots: MEGA_SLOTS,
                eps: 1e-6,
            };
        let kernel = decode_step(&shape, Numerics::Bf16).unwrap();
        // The prefetch, 320 weights, 3 rotation tables, 2 memory arrays per
        // layer.
        assert_eq!(kernel.inputs().len(), 1 + 320 + 3 + 48);
        assert_eq!(kernel.outputs().len(), 1 + 48);
        assert_eq!(kernel.aliases().len(), 48);
        assert_eq!(kernel.vmem_limit(), Some(VMEM_LIMIT));
        assert_eq!(kernel.outputs()[0].array, spec::s32([32, 128]));
        for (slots, rows) in [(4, 16), (17, 32)] {
            let smaller = MegaShape { slots, ..shape.clone() };
            let kernel = decode_step(&smaller, Numerics::Bf16).unwrap();
            assert_eq!(kernel.outputs()[0].array, spec::s32([rows, 128]));
            assert_eq!(kernel.inputs()[0].array, spec::s32([3 * slots]));
        }
        let too_many = MegaShape { slots: MEGA_SLOTS + 1, ..shape };
        assert!(decode_step(&too_many, Numerics::Bf16).is_err());
    }
}
