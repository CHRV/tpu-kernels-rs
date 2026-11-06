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

use tpu_kernel::{
    Comparison, DType, DmaSemaphore, HbmRef, Ix, Kernel, KernelBuilder, KernelError, OperandSpec,
    ScratchSpec, SmemRef, StreamSource, Tile, VmemBuffer, VmemSlice,
};
use tpu_types::{TensorSpec, spec};

use super::attention::{
    AttentionInputs, HEAD_DIM, Rotation, RowsOf, attention_rows, attention_scratch,
};
use super::delta::{DELTA_HEAD_DIM, RowInputs, RowScratch, delta_rows, pick_row, row_scratch};
use super::linear::{project, silu};
use super::norm::normalize;
use super::sample::{merge_best, reset_best};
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

    def.build(move |k, args| {
        let prefetch = args.prefetch(0)?;
        // Every matrix of the step, in the order it is used.
        let wide = |index: usize, rows: i64| -> Result<StreamSource, KernelError> {
            let rows = rows.min(wide_rows);
            Ok(StreamSource::new(args.hbm_input(index)?, WIDE, rows))
        };
        let mut sources = Vec::new();
        for layer in &layers {
            match layer.mixer {
                MixerOperands::Linear { qkv, z, b, a, conv_weight, out, .. } => {
                    sources.push(StreamSource::new(args.hbm_input(conv_weight)?, TAPS, ROWS));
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
            sources.push(StreamSource::new(args.hbm_input(layer.down)?, DEEP, deep_rows));
        }
        sources.push(wide(embedding, vocab)?);
        let pairs = vec![
            (args.take_vmem(SLOTS_WIDE)?, args.take_semaphores(SLOTS_WIDE + 1)?),
            (args.take_vmem(SLOTS_DEEP)?, args.take_semaphores(SLOTS_DEEP + 1)?),
            (args.take_vmem(SLOTS_TAPS)?, args.take_semaphores(SLOTS_TAPS + 1)?),
        ];
        let mut stream = k.chunk_stream(pairs, sources)?;

        let mut buffer = |i: usize| args.take_vmem(i);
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
        let table_rows = buffer(TABLE_ROWS)?;
        let (best, best_index) = (buffer(BEST)?, buffer(BEST_INDEX)?);
        let table_semaphore = args.take_semaphore(TABLE_SEMAPHORE)?;

        let table = args.hbm_input(embedding)?;
        let table_buffers = (table_rows, table_semaphore);
        embed(k, &prefetch, &table, table_buffers, &x, (slots, h), numerics)?;
        let rope = Rotation {
            cos: k.load(&args.input(rope.0)?)?,
            sin_lo: k.load(&args.input(rope.1)?)?,
            sin_hi: k.load(&args.input(rope.2)?)?,
        };
        let f32_of =
            |k: &mut KernelBuilder<'_>, buffer: &VmemBuffer| -> Result<Tile, KernelError> {
                let x = k.load(buffer)?;
                k.cast(x, DType::F32)
            };

        for layer in &layers {
            norm_into(k, &x, &args.input(layer.input_norm)?, &normed, eps, numerics)?;
            let states =
                (args.hbm_output(layer.memory_out.0)?, args.hbm_output(layer.memory_out.1)?);
            match layer.mixer {
                MixerOperands::Linear { a_log, dt_bias, norm, .. } => {
                    k.stream_next(&mut stream, |k, _, chunk| {
                        let t = k.load(chunk)?;
                        k.store(&taps, t)
                    })?;
                    project_into(k, &mut stream, &normed, &qkv, false)?;
                    project_into(k, &mut stream, &normed, &z, false)?;
                    project_into(k, &mut stream, &normed, &beta, false)?;
                    project_into(k, &mut stream, &normed, &decay, false)?;
                    let inputs = RowInputs {
                        qkv: f32_of(k, &qkv)?,
                        z: f32_of(k, &z)?,
                        beta_input: f32_of(k, &beta)?,
                        decay_input: f32_of(k, &decay)?,
                        conv_weight: k.load(&taps)?,
                        a_log: k.load(&args.input(a_log)?)?,
                        dt_bias: k.load(&args.input(dt_bias)?)?,
                        norm: k.load(&args.input(norm)?)?,
                    };
                    k.run_scoped(&row_scratch(heads, numerics), |k, scratch| {
                        let scratch = RowScratch::take(scratch)?;
                        let shape = (heads, slots);
                        let out = delta_rows(k, &inputs, states, scratch, shape, eps, numerics)?;
                        let out = k.cast(out, dtype)?;
                        k.store(&attended, out)
                    })?;
                }
                MixerOperands::Full { q_norm, k_norm, .. } => {
                    project_into(k, &mut stream, &normed, &qg, false)?;
                    project_into(k, &mut stream, &normed, &keys, false)?;
                    project_into(k, &mut stream, &normed, &values, false)?;
                    let inputs = AttentionInputs {
                        qg: f32_of(k, &qg)?,
                        k: f32_of(k, &keys)?,
                        v: f32_of(k, &values)?,
                        q_norm: k.load(&args.input(q_norm)?)?,
                        k_norm: k.load(&args.input(k_norm)?)?,
                        rope,
                    };
                    let row_spec = RowsOf {
                        positions: prefetch,
                        first: 2 * slots as i32,
                        slots,
                        cache_len: max_len,
                    };
                    k.run_scoped(&attention_scratch(heads, rows, numerics), |k, scratch| {
                        let rows = (heads, row_spec);
                        attention_rows(k, &inputs, states, scratch, rows, eps, numerics, &attended)
                    })?;
                }
            }
            // The output projection, with the residual.
            project_into(k, &mut stream, &attended, &x, true)?;

            norm_into(k, &x, &args.input(layer.post_norm)?, &normed, eps, numerics)?;
            project_into(k, &mut stream, &normed, &gate, false)?;
            let input = k.load(&normed)?;
            let input = k.cast(input, DType::BF16)?;
            k.stream_next(&mut stream, |k, i, chunk| {
                let w = k.load(chunk)?;
                let up = project(k, input, w)?;
                let width = k.dims(up)[1];
                let columns = columns_of(k, i, width)?;
                let gate = k.load(&gate.at(columns))?;
                let gate = silu(k, gate)?;
                let y = k.mul(gate, up)?;
                let y = k.cast(y, dtype)?;
                k.store(&hidden.at(columns), y)
            })?;
            project_into(k, &mut stream, &hidden, &x, true)?;
        }

        // The output projection (the embedding table) and the argmax.
        norm_into(k, &x, &args.input(final_norm)?, &normed, eps, numerics)?;
        reset_best(k, &best, &best_index, rows)?;
        let input = k.load(&normed)?;
        let input = k.cast(input, DType::BF16)?;
        k.stream_next(&mut stream, |k, i, chunk| {
            let w = k.load(chunk)?;
            let logits = project(k, input, w)?;
            // The logits are activations: rounded like `linear`'s output.
            let logits = k.cast(logits, dtype)?;
            let logits = k.cast(logits, DType::F32)?;
            let dims = k.dims(logits);
            let columns = k.iota(&dims, 1)?;
            let first = k.imul(i, dims[1] as i32);
            let first = k.broadcast(first, columns)?;
            let index = k.add(columns, first)?;
            merge_best(k, logits, index, &best, &best_index)?;
            Ok(())
        })?;
        let picks = k.load(&best_index)?;
        k.store(&args.output(0)?, picks)?;
        let _ = k.finish_stream(stream)?;
        Ok(())
    })
}

/// Rows of a chunk of a `[n, k]` matrix: the most of 512, 256 and 128 that
/// divides `n` and keeps the chunk within [`CHUNK_BYTES`].
fn chunk_rows(n: i64, k: i64) -> Result<i64, KernelError> {
    [512, 256, 128]
        .into_iter()
        .find(|&rows| n % rows == 0 && rows * k * 2 <= CHUNK_BYTES)
        .ok_or_else(|| KernelError::Shape(format!("no chunk of a {n}x{k} matrix fits")))
}

/// Columns `i * width..(i + 1) * width` of an activation buffer.
fn columns_of(
    k: &mut KernelBuilder<'_>,
    i: tpu_kernel::Scalar,
    width: i64,
) -> Result<[Ix; 2], KernelError> {
    let first = k.imul(i, width as i32);
    let first = k.multiple_of(first, width as i32);
    Ok([Ix::All, Ix::ds(first, width)])
}

/// `out = in @ w.T` (plus `out`, with `residual`), `w` being the next source
/// of `stream`: each chunk of `w`'s rows gives the same columns of `out`,
/// rounded to `out`'s type.
fn project_into(
    k: &mut KernelBuilder<'_>,
    stream: &mut tpu_kernel::ChunkStream,
    input: &VmemBuffer,
    out: &VmemBuffer,
    residual: bool,
) -> Result<(), KernelError> {
    let x = k.load(input)?;
    let x = k.cast(x, DType::BF16)?;
    k.stream_next(stream, |k, i, chunk: &VmemSlice<'_>| {
        let w = k.load(chunk)?;
        let mut y = project(k, x, w)?;
        let width = k.dims(y)[1];
        let columns = columns_of(k, i, width)?;
        let target = out.at(columns);
        if residual {
            let r = k.load(&target)?;
            let r = k.cast(r, DType::F32)?;
            y = k.add(y, r)?;
        }
        let dtype = k.vmem_dtype(out);
        let y = k.cast(y, dtype)?;
        k.store(&target, y)
    })
}

/// `out = rmsnorm(x) * scale`, rounded to the activations' type.
fn norm_into(
    k: &mut KernelBuilder<'_>,
    x: &VmemBuffer,
    scale: &tpu_kernel::Ref,
    out: &VmemBuffer,
    eps: f32,
    numerics: Numerics,
) -> Result<(), KernelError> {
    let x = k.load(x)?;
    let x = k.cast(x, DType::F32)?;
    let scale = k.load(scale)?;
    let y = normalize(k, x, scale, eps)?;
    let y = k.cast(y, numerics.dtype())?;
    k.store(out, y)
}

/// Row `r` of `x` is the embedding of slot `r`'s token, for the first
/// `slots` rows; the others are zeros. Each token's row is read with the
/// [`TABLE_BLOCK`] rows around it (an aligned `bf16` tile).
fn embed(
    k: &mut KernelBuilder<'_>,
    prefetch: &SmemRef,
    table: &HbmRef,
    (rows, semaphore): (VmemBuffer, DmaSemaphore),
    x: &VmemBuffer,
    (slots, width): (i64, i64),
    numerics: Numerics,
) -> Result<(), KernelError> {
    let dims = [((slots.max(ROWS) + ROWS - 1) / ROWS * ROWS), width];
    let row_index = k.iota(&dims, 0)?;
    let mut out = k.full(&dims, DType::F32, 0.0)?;
    let (mut rows, mut semaphore) = (rows, semaphore);
    for r in 0..slots {
        let block = k.smem_load(prefetch, &[(r as i32).into()])?;
        let within = k.smem_load(prefetch, &[((slots + r) as i32).into()])?;
        let first = k.imul(block, TABLE_BLOCK as i32);
        let first = k.multiple_of(first, TABLE_BLOCK as i32);
        let dma = k.copy_in(table.at([Ix::ds(first, TABLE_BLOCK), Ix::All]), rows, semaphore)?;
        (rows, semaphore) = k.wait(dma);
        let block = k.load(&rows)?;
        let block = k.cast(block, DType::F32)?;
        let row = pick_row(k, block, within)?;
        let row = k.broadcast_to(row, &dims)?;
        let own = k.splat(r as f64, row_index)?;
        let is_own = k.compare_tiles(row_index, Comparison::Eq, own)?;
        out = k.select_tiles(is_own, row, out)?;
    }
    let out = k.cast(out, numerics.dtype())?;
    k.store(x, out)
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
