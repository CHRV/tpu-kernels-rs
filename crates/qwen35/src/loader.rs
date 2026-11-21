//! Checkpoint conversion, quantization unpacking and per-core weight upload.

use tpu_runtime::{DeviceArray, Runtime};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::checkpoint::Checkpoint;
use crate::config::Config;
use crate::error::{Error, Result};
use crate::kernels::{self, CONV_TAPS, DELTA_HEAD_DIM, ROWS};
use crate::model::{LANES, array_error};
use crate::split::Split;
use crate::weights::{Layer, Matrix, Mixer, Mtp};

/// Reads tensors of the checkpoint in the form the kernels take, and
/// uploads them: whole to each core, or each core's part of them when the
/// model is split.
pub(crate) struct Loader<'a> {
    pub(crate) runtime: &'a Runtime,
    pub(crate) checkpoint: &'a Checkpoint,
    pub(crate) split: Split,
}

/// Which part of a projection each core of a split model holds.
#[derive(Clone, Copy)]
pub(crate) enum Part<'a> {
    /// All of it.
    Whole,
    /// The outputs in these ranges, side by side (the projection is split
    /// by outputs).
    Outputs(&'a (dyn Fn(usize) -> Vec<std::ops::Range<usize>> + Sync)),
    /// The inputs in this range (the projection is split by inputs).
    Inputs(&'a (dyn Fn(usize) -> std::ops::Range<usize> + Sync)),
}

/// Threads to unpack checkpoints with.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from).min(32)
}

impl Loader<'_> {
    pub(crate) fn upload(&self, array: HostArray) -> Result<DeviceArray> {
        Ok(self.runtime.upload(&array)?)
    }

    /// `part(core)` on each core of a split model; `part(0)` otherwise.
    fn upload_each(&self, part: impl Fn(usize) -> Result<HostArray>) -> Result<DeviceArray> {
        if !self.split.is_split() {
            return self.upload(part(0)?);
        }
        let shards = (0..self.split.cores as usize).map(part).collect::<Result<Vec<_>>>()?;
        Ok(self.runtime.upload_shards(&shards)?)
    }

    /// The `bf16` matrix `name` (`dims = [out, in]`), or each core's `part`
    /// of it when the model is split; output rows past `out` are zeros.
    pub(crate) fn dense_part(
        &self,
        name: &str,
        dims: &[i64],
        part: Part<'_>,
    ) -> Result<DeviceArray> {
        let array = to_bf16(self.checkpoint.read_shaped(name, dims)?)?;
        if !self.split.is_split() || matches!(part, Part::Whole) {
            return self.upload(array);
        }
        let (out, inputs) = (dims[0] as usize, dims[1] as usize);
        let bytes = array.bytes();
        let row = 2 * inputs;
        self.upload_each(|core| {
            let (shape, data) = match part {
                Part::Whole => return Ok(array.clone()),
                Part::Outputs(ranges) => {
                    let mut data = Vec::new();
                    for range in ranges(core) {
                        let real = range.start.min(out)..range.end.min(out);
                        data.extend_from_slice(&bytes[real.start * row..real.end * row]);
                        data.resize(data.len() + (range.len() - real.len()) * row, 0);
                    }
                    ([(data.len() / row) as i64, inputs as i64], data)
                }
                Part::Inputs(range) => {
                    let range = range(core);
                    let mut data = Vec::with_capacity(2 * out * range.len());
                    for o in 0..out {
                        data.extend_from_slice(
                            &bytes[o * row + 2 * range.start..o * row + 2 * range.end],
                        );
                    }
                    ([out as i64, range.len() as i64], data)
                }
            };
            let spec = TensorSpec::new(DType::BF16, shape.to_vec());
            HostArray::from_bytes(spec, data).map_err(array_error)
        })
    }

    /// A weight matrix as `bf16`, in the checkpoint's `[out, in]` layout.
    pub(crate) fn matrix(&self, name: &str, dims: &[i64]) -> Result<DeviceArray> {
        let array = self.checkpoint.read_shaped(name, dims)?;
        self.upload(to_bf16(array)?)
    }

    /// The projection `{prefix}.weight` (`dims = [out, in]`), or its int4
    /// form ([`Loader::int4`]) repacked for [`kernels::linear_int4`]; each
    /// core's `part` of it when the model is split (split by inputs, int4
    /// weights are packed for [`kernels::linear_int4_partial`]).
    pub(crate) fn projection(&self, prefix: &str, dims: &[i64], part: Part<'_>) -> Result<Matrix> {
        let whole = !self.split.is_split() || matches!(part, Part::Whole);
        let Some(int4) = self.int4(prefix, dims)? else {
            let name = format!("{prefix}.weight");
            return Ok(Matrix::Dense(self.dense_part(&name, dims, part)?));
        };
        let (out, inputs) = (dims[0] as usize, dims[1] as usize);
        let group = int4.group;
        let scales = |groups: usize, n: usize, values: &[f32]| -> Result<HostArray> {
            // `bf16` scales stay `bf16`; others (`f16`) widen to `f32`, exactly.
            let dims = [groups as i64, n as i64];
            match int4.scales_dtype {
                DType::BF16 => HostArray::bf16(dims, values),
                _ => HostArray::f32(dims, values),
            }
            .map_err(array_error)
        };
        let by_inputs = |q: &[i8], n: usize| {
            HostArray::s32([(inputs / 8) as i64, n as i64], &kernels::pack_int4(q, inputs, n))
                .map_err(array_error)
        };
        if whole {
            return Ok(Matrix::Int4 {
                packed: self.upload(by_inputs(&int4.weights, out)?)?,
                scales: self.upload(scales(inputs / group, out, &int4.scales)?)?,
            });
        }
        // Each core's part, on a thread of its own.
        let core_part = |core: usize| -> Result<(HostArray, HostArray)> {
            match part {
                Part::Whole => Err(Error::Request("a whole projection has no parts".into())),
                Part::Outputs(ranges) => {
                    let columns: Vec<usize> = ranges(core).into_iter().flatten().collect();
                    let n = columns.len();
                    let pick = |values: &[f32], rows: usize| -> Vec<f32> {
                        (0..rows)
                            .flat_map(|r| columns.iter().map(move |&o| values[r * out + o]))
                            .collect()
                    };
                    let weights = &int4.weights;
                    let q: Vec<i8> = (0..inputs)
                        .flat_map(|i| columns.iter().map(move |&o| weights[i * out + o]))
                        .collect();
                    Ok((
                        by_inputs(&q, n)?,
                        scales(inputs / group, n, &pick(&int4.scales, inputs / group))?,
                    ))
                }
                Part::Inputs(range) => {
                    let rows = range(core);
                    if rows.start % group != 0 || rows.len() % group != 0 {
                        return Err(Error::Checkpoint(format!(
                            "{prefix}: inputs {rows:?} are not whole groups of {group}"
                        )));
                    }
                    let q = &int4.weights[rows.start * out..rows.end * out];
                    let words = kernels::pack_int4_outputs(q, rows.len(), out);
                    let words = HostArray::s32([rows.len() as i64, (out / 8) as i64], &words);
                    let groups = rows.start / group..rows.end / group;
                    let values = &int4.scales[groups.start * out..groups.end * out];
                    Ok((words.map_err(array_error)?, scales(groups.len(), out, values)?))
                }
            }
        };
        let parts = std::thread::scope(|scope| {
            let threads: Vec<_> = (0..self.split.cores as usize)
                .map(|core| scope.spawn(move || core_part(core)))
                .collect();
            threads
                .into_iter()
                .map(|t| {
                    t.join()
                        .unwrap_or_else(|_| Err(Error::Request("a loader thread panicked".into())))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let (packed, scale_parts): (Vec<HostArray>, Vec<HostArray>) = parts.into_iter().unzip();
        Ok(Matrix::Int4 {
            packed: self.runtime.upload_shards(&packed)?,
            scales: self.runtime.upload_shards(&scale_parts)?,
        })
    }

    /// [`read_int4`] from the loader's checkpoint.
    fn int4(&self, prefix: &str, dims: &[i64]) -> Result<Option<Int4Weights>> {
        read_int4(self.checkpoint, prefix, dims)
    }

    /// The `bf16[rows, in]` matrix of the outputs `heads(core)` of
    /// `{prefix}` (`dims = [out, in]`), zero rows added, whether the
    /// checkpoint stores it in `bf16` or int4 (dequantized here: the kernels
    /// take small matrices in `bf16`).
    fn padded_projection(
        &self,
        prefix: &str,
        dims: &[i64],
        rows: i64,
        heads: &dyn Fn(usize) -> std::ops::Range<usize>,
    ) -> Result<DeviceArray> {
        let (out, inputs) = (dims[0] as usize, dims[1] as usize);
        let values = match self.int4(prefix, dims)? {
            Some(int4) => {
                let mut values = vec![0.0f32; out * inputs];
                for i in 0..inputs {
                    for o in 0..out {
                        let scale = int4.scales[(i / int4.group) * out + o];
                        values[o * inputs + i] = f32::from(int4.weights[i * out + o]) * scale;
                    }
                }
                values
            }
            None => to_bf16(self.checkpoint.read_shaped(&format!("{prefix}.weight"), dims)?)?
                .to_f32()
                .map_err(array_error)?,
        };
        self.upload_each(|core| {
            let range = heads(core);
            let mut padded = vec![0.0f32; rows as usize * inputs];
            padded[..range.len() * inputs]
                .copy_from_slice(&values[range.start * inputs..range.end * inputs]);
            HostArray::bf16([rows, inputs as i64], &padded).map_err(array_error)
        })
    }

    pub(crate) fn floats(&self, name: &str, dims: &[i64]) -> Result<Vec<f32>> {
        self.checkpoint.read_shaped(name, dims)?.to_f32().map_err(array_error)
    }

    /// The scale of a norm of this model: its weight plus one.
    pub(crate) fn norm(&self, name: &str, width: i64) -> Result<DeviceArray> {
        let scale: Vec<f32> = self.floats(name, &[width])?.iter().map(|w| w + 1.0).collect();
        self.upload(HostArray::f32([1, width], &scale).map_err(array_error)?)
    }

    /// A per-head vector, in the first lanes of `f32[1, 128]`.
    fn per_head(&self, name: &str, width: i64) -> Result<DeviceArray> {
        let mut values = self.floats(name, &[width])?;
        values.resize(LANES, 0.0);
        self.upload(HostArray::f32([1, LANES as i64], &values).map_err(array_error)?)
    }

    /// A vector of one value per DeltaNet value head, each core's in the
    /// first lanes of `f32[1, 128]`.
    fn per_value_head(&self, name: &str) -> Result<DeviceArray> {
        let values = self.floats(name, &[self.split.all.delta_values])?;
        self.upload_each(|core| {
            let mut mine = values[self.split.value_heads(core)].to_vec();
            mine.resize(LANES, 0.0);
            HostArray::f32([1, LANES as i64], &mine).map_err(array_error)
        })
    }

    pub(crate) fn linear_mixer(&self, c: &Config, p: &str) -> Result<Mixer> {
        let h = c.hidden_size as i64;
        let split = &self.split;
        let heads = split.all;
        let (value, width) = (heads.delta_value_width(), heads.conv_width());
        // The convolution weight `[channels, 1, taps]` as `f32[ROWS,
        // channels]` with tap `j` in row `j`, for each core's channels.
        let weights = self.floats(&format!("{p}.conv1d.weight"), &[width, 1, CONV_TAPS])?;
        let conv_weight = self.upload_each(|core| {
            let channels: Vec<usize> = split.qkv_outputs(core).into_iter().flatten().collect();
            let n = channels.len();
            let mut taps = vec![0.0f32; ROWS as usize * n];
            for (i, &channel) in channels.iter().enumerate() {
                for tap in 0..CONV_TAPS as usize {
                    taps[tap * n + i] = weights[channel * CONV_TAPS as usize + tap];
                }
            }
            HostArray::f32([ROWS, n as i64], &taps).map_err(array_error)
        })?;
        let per_value_head = [heads.delta_values, h];
        let values = |core| vec![split.value_outputs(core)];
        let lanes = LANES as i64;
        Ok(Mixer::Linear {
            qkv: self.projection(
                &format!("{p}.in_proj_qkv"),
                &[width, h],
                Part::Outputs(&|core| split.qkv_outputs(core)),
            )?,
            z: self.projection(&format!("{p}.in_proj_z"), &[value, h], Part::Outputs(&values))?,
            b: self.padded_projection(
                &format!("{p}.in_proj_b"),
                &per_value_head,
                lanes,
                &|core| split.value_heads(core),
            )?,
            a: self.padded_projection(
                &format!("{p}.in_proj_a"),
                &per_value_head,
                lanes,
                &|core| split.value_heads(core),
            )?,
            conv_weight,
            a_log: self.per_value_head(&format!("{p}.A_log"))?,
            dt_bias: self.per_value_head(&format!("{p}.dt_bias"))?,
            norm: self.per_head(&format!("{p}.norm.weight"), DELTA_HEAD_DIM)?,
            out: self.projection(
                &format!("{p}.out_proj"),
                &[h, value],
                Part::Inputs(&|core| split.value_outputs(core)),
            )?,
        })
    }

    /// The multi-token prediction head.
    pub(crate) fn mtp(&self, c: &Config) -> Result<Mtp> {
        let (h, m) = (c.hidden_size as i64, c.intermediate_size as i64);
        // `mtp.fc.weight` is `[h, 2h]`: columns `0..h` read the embedding,
        // `h..2h` the hidden state.
        let fc = self.floats("mtp.fc.weight", &[h, 2 * h])?;
        let half = |offset: usize| -> Result<DeviceArray> {
            let values: Vec<f32> = fc
                .chunks(2 * h as usize)
                .flat_map(|row| row[offset..offset + h as usize].iter().copied())
                .collect();
            self.upload(HostArray::bf16([h, h], &values).map_err(array_error)?)
        };
        let p = "mtp.layers.0";
        Ok(Mtp {
            fc_embedding: half(0)?,
            fc_hidden: half(h as usize)?,
            norm_embedding: self.norm("mtp.pre_fc_norm_embedding.weight", h)?,
            norm_hidden: self.norm("mtp.pre_fc_norm_hidden.weight", h)?,
            norm: self.norm("mtp.norm.weight", h)?,
            layer: Layer {
                input_norm: self.norm(&format!("{p}.input_layernorm.weight"), h)?,
                post_norm: self.norm(&format!("{p}.post_attention_layernorm.weight"), h)?,
                mixer: self.full_mixer(c, &format!("{p}.self_attn"))?,
                gate: self.projection(&format!("{p}.mlp.gate_proj"), &[m, h], Part::Whole)?,
                up: self.projection(&format!("{p}.mlp.up_proj"), &[m, h], Part::Whole)?,
                down: self.projection(&format!("{p}.mlp.down_proj"), &[h, m], Part::Whole)?,
            },
        })
    }

    pub(crate) fn full_mixer(&self, c: &Config, p: &str) -> Result<Mixer> {
        let h = c.hidden_size as i64;
        let q_width = (c.num_attention_heads * c.head_dim) as i64;
        let kv_width = (c.num_key_value_heads * c.head_dim) as i64;
        let head = c.head_dim as i64;
        let split = &self.split;
        let kv = |core| vec![split.kv_outputs(core)];
        Ok(Mixer::Full {
            q: self.projection(
                &format!("{p}.q_proj"),
                &[2 * q_width, h],
                Part::Outputs(&|core| vec![split.query_outputs(core)]),
            )?,
            k: self.projection(&format!("{p}.k_proj"), &[kv_width, h], Part::Outputs(&kv))?,
            v: self.projection(&format!("{p}.v_proj"), &[kv_width, h], Part::Outputs(&kv))?,
            o: self.projection(
                &format!("{p}.o_proj"),
                &[h, q_width],
                Part::Inputs(&|core| split.attention_inputs(core)),
            )?,
            q_norm: self.norm(&format!("{p}.q_norm.weight"), head)?,
            k_norm: self.norm(&format!("{p}.k_norm.weight"), head)?,
        })
    }
}

/// The int4 weights of `{prefix}` (`dims = [out, in]`), if the checkpoint
/// quantizes it, as `[in, out]` values in `-8..8` and `[in / group, out]`
/// scales. Two symmetric formats are read, groups of consecutive inputs only
/// (a group order other than the trivial one and zero points other than 0
/// are rejected):
///
/// * GPTQ (AutoRound, `gptq`): `qweight` `s32[in / 8, out]` (input `8i +
///   j` in bits `4j..4j + 4` of row `i`), `scales` `f16[in / group, out]`,
///   `qzeros` packed along the outputs, every zero 8 stored as 7;
/// * compressed-tensors (`pack-quantized`): `weight_packed` `s32[out, in /
///   8]` (input `8i + j` in bits `4j..4j + 4` of column `i`), the value
///   plus 8, and `weight_scale` `[out, in / group]`.
fn read_int4(checkpoint: &Checkpoint, prefix: &str, dims: &[i64]) -> Result<Option<Int4Weights>> {
    let (out, inputs) = (dims[0] as usize, dims[1] as usize);
    let words_per_row = inputs / 8;
    let gptq = format!("{prefix}.qweight");
    let packed = format!("{prefix}.weight_packed");
    let (weights, scales, scales_dtype) = if checkpoint.has(&gptq) {
        let words = checkpoint.read_shaped(&gptq, &[words_per_row as i64, out as i64])?;
        let words = words.to_s32().map_err(array_error)?;
        let zeros = checkpoint.read(&format!("{prefix}.qzeros"))?;
        let zeros = zeros.to_s32().map_err(array_error)?;
        if zeros.iter().any(|&w| (0..8).any(|j| (w >> (4 * j)) & 0xF != 7)) {
            return Err(Error::Checkpoint(format!(
                "{prefix}: only symmetric int4 (zero 8, stored as 7) is supported"
            )));
        }
        let mut q = vec![0i8; inputs * out];
        for (input, row) in q.chunks_mut(out).enumerate() {
            let shift = 4 * (input % 8);
            let words = &words[(input / 8) * out..(input / 8 + 1) * out];
            for (value, &word) in row.iter_mut().zip(words) {
                *value = ((word >> shift) & 0xF) as i8 - 8;
            }
        }
        let scales = checkpoint.read(&format!("{prefix}.scales"))?;
        let dtype = scales.spec().dtype;
        let groups = scales.spec().dims.first().copied().unwrap_or(0) as usize;
        if groups == 0 || scales.spec().dims != [groups as i64, out as i64] {
            return Err(Error::Checkpoint(format!("{prefix}.scales: not [in / group, out]")));
        }
        (q, scales.to_f32().map_err(array_error)?, dtype)
    } else if checkpoint.has(&packed) {
        let words = checkpoint.read_shaped(&packed, &[out as i64, words_per_row as i64])?;
        let words = words.to_s32().map_err(array_error)?;
        let mut q = vec![0i8; inputs * out];
        // Column `i` of the words fills rows `8i..8i + 8` of `q`, written
        // row by row (writing down the columns of `q` instead is what
        // made Qwen3.8-27B load in minutes), bands of columns on threads
        // of their own.
        let band = words_per_row.div_ceil(threads());
        std::thread::scope(|scope| {
            for (t, rows) in q.chunks_mut(band * 8 * out).enumerate() {
                let words = &words;
                scope.spawn(move || {
                    for (k, eight) in rows.chunks_mut(8 * out).enumerate() {
                        let i = t * band + k;
                        for o in 0..out {
                            let word = words[o * words_per_row + i];
                            for j in 0..8 {
                                eight[j * out + o] = ((word >> (4 * j)) & 0xF) as i8 - 8;
                            }
                        }
                    }
                });
            }
        });
        let scales = checkpoint.read(&format!("{prefix}.weight_scale"))?;
        let dtype = scales.spec().dtype;
        let groups = scales.spec().dims.get(1).copied().unwrap_or(0) as usize;
        if groups == 0 || scales.spec().dims != [out as i64, groups as i64] {
            return Err(Error::Checkpoint(format!("{prefix}.weight_scale: not [out, in / group]")));
        }
        let by_output = scales.to_f32().map_err(array_error)?;
        let mut scales = vec![0.0f32; groups * out];
        for (o, row) in by_output.chunks(groups).enumerate() {
            for (g, &value) in row.iter().enumerate() {
                scales[g * out + o] = value;
            }
        }
        (q, scales, dtype)
    } else {
        return Ok(None);
    };
    let groups = scales.len() / out;
    if groups == 0 || inputs % groups != 0 {
        return Err(Error::Checkpoint(format!("{prefix}: {groups} groups of {inputs} inputs")));
    }
    let group = inputs / groups;
    let is_gptq = checkpoint.has(&gptq);
    let order = if is_gptq { "g_idx" } else { "weight_g_idx" };
    check_group_order(checkpoint, &format!("{prefix}.{order}"), inputs, group)?;
    if !is_gptq {
        check_zero_points(checkpoint, &format!("{prefix}.weight_zero_point"), out, groups)?;
    }
    Ok(Some(Int4Weights { weights, scales, group, scales_dtype }))
}

/// Checks that the group order `name`, if the checkpoint has one, puts input
/// `i` in group `i / group`: in activation order (GPTQ's `desc_act`,
/// compressed-tensors' `actorder: group`) the inputs of a group are
/// scattered, which the kernels, reading groups of consecutive inputs, do not
/// take.
fn check_group_order(
    checkpoint: &Checkpoint,
    name: &str,
    inputs: usize,
    group: usize,
) -> Result<()> {
    if !checkpoint.has(name) {
        return Ok(());
    }
    let order = checkpoint.read(name)?.to_f32().map_err(array_error)?;
    if order.len() != inputs || order.iter().enumerate().any(|(i, &g)| g != (i / group) as f32) {
        return Err(Error::Checkpoint(format!(
            "{name}: activation-order int4 (inputs not grouped in order) is not supported"
        )));
    }
    Ok(())
}

/// Checks that the compressed-tensors zero points `name`, if the checkpoint
/// has them, are all 0 (symmetric quantization, which is all the kernels
/// take): either `s32[out / 8, groups]` packed along the outputs, each the
/// value plus 8 (output `8i + j` in bits `4j..4j + 4` of row `i`), or one
/// value per output and group. compressed-tensors stores zero points only
/// for asymmetric schemes, so one that cannot be read is rejected too.
fn check_zero_points(checkpoint: &Checkpoint, name: &str, out: usize, groups: usize) -> Result<()> {
    if !checkpoint.has(name) {
        return Ok(());
    }
    let unsupported =
        |why: String| Error::Checkpoint(format!("{name}: {why}; only symmetric int4 is supported"));
    let zeros = checkpoint.read(name).map_err(|e| unsupported(format!("unreadable ({e})")))?;
    let dims = &zeros.spec().dims;
    let packed_dims = [out.div_ceil(8) as i64, groups as i64];
    let symmetric = if zeros.spec().dtype == DType::S32 && dims[..] == packed_dims {
        let words = zeros.to_s32().map_err(array_error)?;
        // Padding outputs past `out` are not checked.
        (0..out)
            .all(|o| (0..groups).all(|g| (words[(o / 8) * groups + g] >> (4 * (o % 8))) & 0xF == 8))
    } else if dims[..] == [out as i64, groups as i64] {
        zeros.to_f32().map_err(array_error)?.iter().all(|&z| z == 0.0)
    } else {
        return Err(unsupported(format!("dimensions {dims:?}")));
    };
    if !symmetric {
        return Err(unsupported("zero points other than 0".into()));
    }
    Ok(())
}

/// The int4 weights of a projection, read by [`read_int4`].
struct Int4Weights {
    /// `[in, out]`, each in `-8..8`.
    weights: Vec<i8>,
    /// `[in / group, out]`.
    scales: Vec<f32>,
    group: usize,
    /// The checkpoint's type of the scales.
    scales_dtype: DType,
}

/// `array` as `bf16` (checkpoints are `bf16` already; this converts others).
fn to_bf16(array: HostArray) -> Result<HostArray> {
    if array.spec().dtype == DType::BF16 {
        return Ok(array);
    }
    let values = array.to_f32().map_err(array_error)?;
    HostArray::bf16(array.spec().dims.clone(), &values).map_err(array_error)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    const PREFIX: &str = "model.layers.0.mlp.down_proj";
    /// Outputs, inputs and inputs per group of the test projection.
    const OUT: usize = 16;
    const IN: usize = 32;
    const GROUP: usize = 8;
    const GROUPS: usize = IN / GROUP;

    /// A tensor of a test checkpoint: name, safetensors type, shape, bytes.
    type Tensor = (String, &'static str, Vec<usize>, Vec<u8>);

    fn s32(name: &str, shape: &[usize], values: &[i32]) -> Tensor {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        (format!("{PREFIX}.{name}"), "I32", shape.to_vec(), bytes)
    }

    fn f32s(name: &str, shape: &[usize], values: &[f32]) -> Tensor {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        (format!("{PREFIX}.{name}"), "F32", shape.to_vec(), bytes)
    }

    /// Reads the test projection from a checkpoint of `tensors`.
    fn read(tensors: &[Tensor]) -> Result<Option<Int4Weights>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "qwen35-int4-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let offsets = [data.len(), data.len() + bytes.len()];
            data.extend_from_slice(bytes);
            let entry =
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": offsets});
            header.insert(name.clone(), entry);
        }
        let mut header = serde_json::Value::Object(header).to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(data);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        let checkpoint = Checkpoint::open(&dir).unwrap();
        let int4 = read_int4(&checkpoint, PREFIX, &[OUT as i64, IN as i64]);
        drop(checkpoint);
        std::fs::remove_dir_all(&dir).unwrap();
        int4
    }

    /// The test weight of input `i` and output `o`, in `-8..8`.
    fn weight(i: usize, o: usize) -> i32 {
        ((i * 7 + o * 3) % 16) as i32 - 8
    }

    fn scales() -> Vec<f32> {
        (0..GROUPS * OUT).map(|k| 0.5 + k as f32 / 64.0).collect()
    }

    /// A symmetric GPTQ checkpoint: `qweight`, `qzeros` (every zero 8,
    /// stored as 7) and `scales`.
    fn gptq() -> Vec<Tensor> {
        let mut words = vec![0i32; IN / 8 * OUT];
        for i in 0..IN {
            for o in 0..OUT {
                words[(i / 8) * OUT + o] |= (weight(i, o) + 8) << (4 * (i % 8));
            }
        }
        let zeros = vec![0x7777_7777; GROUPS * OUT / 8];
        vec![
            s32("qweight", &[IN / 8, OUT], &words),
            s32("qzeros", &[GROUPS, OUT / 8], &zeros),
            f32s("scales", &[GROUPS, OUT], &scales()),
        ]
    }

    /// A symmetric compressed-tensors (`pack-quantized`) checkpoint:
    /// `weight_packed` and `weight_scale`.
    fn packed() -> Vec<Tensor> {
        let mut words = vec![0i32; OUT * IN / 8];
        for i in 0..IN {
            for o in 0..OUT {
                words[o * (IN / 8) + i / 8] |= (weight(i, o) + 8) << (4 * (i % 8));
            }
        }
        let by_group = scales();
        let by_output: Vec<f32> =
            (0..OUT * GROUPS).map(|k| by_group[(k % GROUPS) * OUT + k / GROUPS]).collect();
        vec![
            s32("weight_packed", &[OUT, IN / 8], &words),
            f32s("weight_scale", &[OUT, GROUPS], &by_output),
        ]
    }

    fn trivial_order() -> Vec<i32> {
        (0..IN).map(|i| (i / GROUP) as i32).collect()
    }

    /// Activation order: inputs are grouped out of order.
    fn act_order() -> Vec<i32> {
        (0..IN).map(|i| (i % GROUPS) as i32).collect()
    }

    fn check(int4: Option<Int4Weights>) {
        let int4 = int4.unwrap();
        assert_eq!(int4.group, GROUP);
        assert_eq!(int4.scales, scales());
        for i in 0..IN {
            for o in 0..OUT {
                assert_eq!(i32::from(int4.weights[i * OUT + o]), weight(i, o), "{i}, {o}");
            }
        }
    }

    fn with(mut tensors: Vec<Tensor>, extra: Tensor) -> Vec<Tensor> {
        tensors.push(extra);
        tensors
    }

    #[test]
    fn reads_symmetric_gptq_with_or_without_a_trivial_group_order() {
        check(read(&gptq()).unwrap());
        check(read(&with(gptq(), s32("g_idx", &[IN], &trivial_order()))).unwrap());
    }

    #[test]
    fn rejects_gptq_in_activation_order() {
        let error = read(&with(gptq(), s32("g_idx", &[IN], &act_order()))).err();
        assert!(error.is_some_and(|e| e.to_string().contains("g_idx")));
    }

    #[test]
    fn reads_symmetric_compressed_tensors_with_or_without_zero_points() {
        check(read(&packed()).unwrap());
        // Packed along the outputs, each the value plus 8: 0 is 0x8.
        let packed_zero = vec![0x8888_8888_u32 as i32; OUT / 8 * GROUPS];
        check(
            read(&with(packed(), s32("weight_zero_point", &[OUT / 8, GROUPS], &packed_zero)))
                .unwrap(),
        );
        let zero = vec![0; OUT * GROUPS];
        check(read(&with(packed(), s32("weight_zero_point", &[OUT, GROUPS], &zero))).unwrap());
        check(read(&with(packed(), s32("weight_g_idx", &[IN], &trivial_order()))).unwrap());
    }

    #[test]
    fn rejects_asymmetric_compressed_tensors() {
        let mut packed_zero = vec![0x8888_8888_u32 as i32; OUT / 8 * GROUPS];
        packed_zero[1] = 0x8888_8889_u32 as i32;
        let packed_zero = s32("weight_zero_point", &[OUT / 8, GROUPS], &packed_zero);
        let error = read(&with(packed(), packed_zero)).err();
        assert!(error.is_some_and(|e| e.to_string().contains("weight_zero_point")));
        let mut zero = vec![0; OUT * GROUPS];
        zero[5] = 3;
        let zero = s32("weight_zero_point", &[OUT, GROUPS], &zero);
        let error = read(&with(packed(), zero)).err();
        assert!(error.is_some_and(|e| e.to_string().contains("weight_zero_point")));
    }

    #[test]
    fn rejects_compressed_tensors_in_activation_order() {
        let error = read(&with(packed(), s32("weight_g_idx", &[IN], &act_order()))).err();
        assert!(error.is_some_and(|e| e.to_string().contains("weight_g_idx")));
    }
}
