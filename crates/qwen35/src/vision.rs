//! The vision tower on a TPU: from an image to the features that take the
//! place of its placeholder tokens.

use std::cell::RefCell;
use std::collections::HashMap;

use tpu_runtime::{CompiledKernel, DeviceArray, Runtime};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::config::VisionConfig;
use crate::error::{Error, Result};
use crate::image::{self, Image, MERGE, PATCH, PATCH_VALUES, Patches, Video};
use crate::kernels::{self, Activation, LinearOptions, Numerics, PATCH_BLOCK};
use crate::loader::Loader;
use crate::model::{array_error, one};

/// `eps` of the vision tower's layer norms.
const LAYER_NORM_EPS: f32 = 1e-6;
/// RoPE base of the vision attention.
const ROPE_THETA: f64 = 10_000.0;
/// Lanes of a tile.
const LANES: usize = 128;

/// An image, or a video, after the vision tower, on the TPU.
pub struct ImageEmbedding {
    /// `f32[rows, text width]`, a row per token (and padding rows), the
    /// tokens of each pair of frames after those of the previous pair.
    pub(crate) features: DeviceArray,
    /// Pairs of frames: 1 for an image.
    pub(crate) frames: usize,
    /// Tokens of each pair of frames.
    pub(crate) tokens_per_frame: usize,
    /// Patches per column and per row.
    pub(crate) grid: (usize, usize),
}

impl ImageEmbedding {
    /// Tokens an image takes in a prompt (one per 2x2 block of patches), or
    /// that a pair of video frames takes.
    pub fn tokens(&self) -> usize {
        self.tokens_per_frame
    }

    /// Pairs of frames: 1 for an image.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Patches per column and per row.
    pub fn grid(&self) -> (usize, usize) {
        self.grid
    }
}

/// A linear layer: `bf16` weight, `f32` bias.
struct Linear {
    weight: DeviceArray,
    bias: DeviceArray,
}

/// A layer norm's weight and bias.
struct Norm {
    weight: DeviceArray,
    bias: DeviceArray,
}

struct Block {
    norm1: Norm,
    qkv: Linear,
    proj: Linear,
    norm2: Norm,
    fc1: Linear,
    fc2: Linear,
}

/// The kernels for images of one padded patch count.
struct Kernels {
    patch_embed: CompiledKernel,
    norm: CompiledKernel,
    qkv: CompiledKernel,
    rope: CompiledKernel,
    attention: CompiledKernel,
    /// `proj` and `fc2`: a product plus the residual.
    project: CompiledKernel,
    fc1: CompiledKernel,
    fc2: CompiledKernel,
    merge: CompiledKernel,
    merger_fc1: CompiledKernel,
    merger_fc2: CompiledKernel,
    /// Puts this image's features into a chunk of embeddings.
    pub(crate) insert: CompiledKernel,
}

/// The weights of the vision tower, and its kernels by padded patch count.
pub(crate) struct VisionTower {
    config: VisionConfig,
    numerics: Numerics,
    patch_embed: Linear,
    /// `pos_embed.weight`, kept on the host to be resampled for each image.
    positions: Vec<f32>,
    blocks: Vec<Block>,
    merger_norm: Norm,
    merger_fc1: Linear,
    merger_fc2: Linear,
    kernels: RefCell<HashMap<usize, Kernels>>,
}

/// The checkpoint shapes the kernels are written for.
fn check_supported(c: &VisionConfig) -> Result<()> {
    let ok = c.hidden_size == 1024
        && c.num_heads * kernels::VISION_HEAD_DIM as usize == c.hidden_size
        && c.patch_size == PATCH
        && c.spatial_merge_size == MERGE
        && c.temporal_patch_size == 2
        && c.out_hidden_size == 2048
        && c.intermediate_size.is_multiple_of(LANES)
        && (c.num_position_embeddings as f64).sqrt().fract() == 0.0;
    if ok {
        Ok(())
    } else {
        Err(Error::Config("the vision kernels are written for Qwen3.5-2B".into()))
    }
}

/// Rows the patches of an image are padded to: whole blocks of 128, and
/// whole blocks of 512 once the merged tokens fill more than 128 rows.
fn padded_rows(patches: usize) -> usize {
    let block = PATCH_BLOCK as usize;
    let rows = patches.div_ceil(block) * block;
    if rows / 4 > block { patches.div_ceil(4 * block) * 4 * block } else { rows }
}

impl VisionTower {
    pub(crate) fn load(
        loader: &Loader<'_>,
        config: &VisionConfig,
        numerics: Numerics,
    ) -> Result<Self> {
        check_supported(config)?;
        let (h, m) = (config.hidden_size as i64, config.intermediate_size as i64);
        let merged = 4 * h;
        let out = config.out_hidden_size as i64;
        let linear = |name: &str, n: i64, k: i64| -> Result<Linear> {
            Ok(Linear {
                weight: loader.matrix(&format!("{name}.weight"), &[n, k])?,
                bias: vector(loader, &format!("{name}.bias"), n)?,
            })
        };
        let norm = |name: &str| -> Result<Norm> {
            Ok(Norm {
                weight: vector(loader, &format!("{name}.weight"), h)?,
                bias: vector(loader, &format!("{name}.bias"), h)?,
            })
        };
        let p = "model.visual";
        // The `Conv3d` weight `[h, 3, 2, 16, 16]` is a `[h, 1536]` matrix in
        // the patch value order.
        let conv = loader.checkpoint.read_shaped(
            &format!("{p}.patch_embed.proj.weight"),
            &[h, 3, 2, PATCH as i64, PATCH as i64],
        )?;
        let conv = HostArray::from_bytes(
            TensorSpec::new(conv.spec().dtype, vec![h, PATCH_VALUES as i64]),
            conv.bytes().to_vec(),
        )
        .map_err(array_error)?;
        let conv = if conv.spec().dtype == DType::BF16 {
            conv
        } else {
            let values = conv.to_f32().map_err(array_error)?;
            HostArray::bf16([h, PATCH_VALUES as i64], &values).map_err(array_error)?
        };
        let patch_embed = Linear {
            weight: loader.upload(conv)?,
            bias: vector(loader, &format!("{p}.patch_embed.proj.bias"), h)?,
        };
        let entries = config.num_position_embeddings as i64;
        let positions = loader.floats(&format!("{p}.pos_embed.weight"), &[entries, h])?;
        let blocks = (0..config.depth)
            .map(|i| {
                let b = format!("{p}.blocks.{i}");
                Ok(Block {
                    norm1: norm(&format!("{b}.norm1"))?,
                    qkv: linear(&format!("{b}.attn.qkv"), 3 * h, h)?,
                    proj: linear(&format!("{b}.attn.proj"), h, h)?,
                    norm2: norm(&format!("{b}.norm2"))?,
                    fc1: linear(&format!("{b}.mlp.linear_fc1"), m, h)?,
                    fc2: linear(&format!("{b}.mlp.linear_fc2"), h, m)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            config: config.clone(),
            numerics,
            patch_embed,
            positions,
            blocks,
            merger_norm: norm(&format!("{p}.merger.norm"))?,
            merger_fc1: linear(&format!("{p}.merger.linear_fc1"), merged, merged)?,
            merger_fc2: linear(&format!("{p}.merger.linear_fc2"), out, merged)?,
            kernels: RefCell::new(HashMap::new()),
        })
    }

    /// Bytes of the weights on the device.
    pub(crate) fn weight_bytes(&self) -> usize {
        let size = |a: &DeviceArray| a.spec().size_in_bytes().unwrap_or(0);
        let linear = |l: &Linear| size(&l.weight) + size(&l.bias);
        let norm = |n: &Norm| size(&n.weight) + size(&n.bias);
        linear(&self.patch_embed)
            + self
                .blocks
                .iter()
                .map(|b| {
                    norm(&b.norm1)
                        + linear(&b.qkv)
                        + linear(&b.proj)
                        + norm(&b.norm2)
                        + linear(&b.fc1)
                        + linear(&b.fc2)
                })
                .sum::<usize>()
            + norm(&self.merger_norm)
            + linear(&self.merger_fc1)
            + linear(&self.merger_fc2)
    }

    /// Runs the tower on `image`.
    pub(crate) fn encode(&self, runtime: &Runtime, image: &Image) -> Result<ImageEmbedding> {
        self.run(runtime, &image::patches(image)?)
    }

    /// Runs the tower on the frames of `video`: each pair of frames attends
    /// only to itself.
    pub(crate) fn encode_video(&self, runtime: &Runtime, video: &Video) -> Result<ImageEmbedding> {
        self.run(runtime, &image::video_patches(video)?)
    }

    fn run(&self, runtime: &Runtime, patches: &Patches) -> Result<ImageEmbedding> {
        let count = patches.positions.len();
        let per_frame = patches.grid.0 * patches.grid.1;
        let rows = padded_rows(count);
        let h = self.config.hidden_size;
        let upload_as = |values: &[f32], dims: [i64; 2], dtype: DType| -> Result<DeviceArray> {
            let mut padded = values.to_vec();
            padded.resize((dims[0] * dims[1]) as usize, 0.0);
            let array = if dtype == DType::BF16 {
                HostArray::bf16(dims, &padded)
            } else {
                HostArray::f32(dims, &padded)
            };
            Ok(runtime.upload(&array.map_err(array_error)?)?)
        };
        // Pixels and position embeddings are activations; the rotation tables
        // stay `f32`.
        let act = self.numerics.dtype();
        let upload = |values: &[f32], dims: [i64; 2]| upload_as(values, dims, act);
        let table = |values: &[f32], dims: [i64; 2]| upload_as(values, dims, DType::F32);
        let r = rows as i64;
        let pixels = upload(&patches.values, [r, PATCH_VALUES as i64])?;
        let side = (self.config.num_position_embeddings as f64).sqrt() as usize;
        let learned = image::position_embeddings(&self.positions, side, h, patches);
        let learned = upload(&learned, [r, h as i64])?;
        let tables = rotation_tables(&patches.positions);
        let tables = [
            table(&tables[0], [r, LANES as i64])?,
            table(&tables[1], [r, LANES as i64])?,
            table(&tables[2], [r, LANES as i64])?,
        ];
        let counted = runtime.upload(
            &HostArray::s32([2], &[count as i32, per_frame as i32]).map_err(array_error)?,
        )?;

        self.with_kernels(runtime, rows, |k| {
            let pe = &self.patch_embed;
            let mut x =
                one(k.patch_embed.run_device(&[&pixels, &pe.weight, &pe.bias, &learned])?)?;
            for block in &self.blocks {
                let normed = self.norm(k, &x, &block.norm1)?;
                let qkv = one(k.qkv.run_device(&[&normed, &block.qkv.weight, &block.qkv.bias])?)?;
                let rotated = k.rope.run_device(&[&qkv, &tables[0], &tables[1], &tables[2]])?;
                let [q, keys]: [DeviceArray; 2] = rotated
                    .try_into()
                    .map_err(|_| Error::Request("vision_rope returned too few outputs".into()))?;
                let attended = one(k.attention.run_device(&[&counted, &q, &keys, &qkv])?)?;
                x = one(k.project.run_device(&[
                    &attended,
                    &block.proj.weight,
                    &block.proj.bias,
                    &x,
                ])?)?;
                let normed = self.norm(k, &x, &block.norm2)?;
                let hidden =
                    one(k.fc1.run_device(&[&normed, &block.fc1.weight, &block.fc1.bias])?)?;
                x = one(k.fc2.run_device(&[&hidden, &block.fc2.weight, &block.fc2.bias, &x])?)?;
            }
            let normed = self.norm(k, &x, &self.merger_norm)?;
            let merged = one(k.merge.run_device(&[&normed])?)?;
            let (fc1, fc2) = (&self.merger_fc1, &self.merger_fc2);
            let hidden = one(k.merger_fc1.run_device(&[&merged, &fc1.weight, &fc1.bias])?)?;
            let features = one(k.merger_fc2.run_device(&[&hidden, &fc2.weight, &fc2.bias])?)?;
            Ok(ImageEmbedding {
                features,
                frames: patches.frames,
                tokens_per_frame: per_frame / 4,
                grid: patches.grid,
            })
        })
    }

    /// The kernel that puts features of `embedding` into a chunk.
    pub(crate) fn with_insert<T>(
        &self,
        runtime: &Runtime,
        embedding: &ImageEmbedding,
        f: impl FnOnce(&CompiledKernel) -> Result<T>,
    ) -> Result<T> {
        let rows = 4 * embedding.features.spec().dims[0] as usize;
        self.with_kernels(runtime, rows, |k| f(&k.insert))
    }

    fn norm(&self, k: &Kernels, x: &DeviceArray, norm: &Norm) -> Result<DeviceArray> {
        one(k.norm.run_device(&[x, &norm.weight, &norm.bias])?)
    }

    /// Calls `f` with the kernels for `rows` padded patches, compiling them
    /// the first time.
    fn with_kernels<T>(
        &self,
        runtime: &Runtime,
        rows: usize,
        f: impl FnOnce(&Kernels) -> Result<T>,
    ) -> Result<T> {
        if !self.kernels.borrow().contains_key(&rows) {
            let compiled = self.compile(runtime, rows)?;
            self.kernels.borrow_mut().insert(rows, compiled);
        }
        let kernels = self.kernels.borrow();
        let k =
            kernels.get(&rows).ok_or_else(|| Error::Request("vision kernels missing".into()))?;
        f(k)
    }

    fn compile(&self, runtime: &Runtime, rows: usize) -> Result<Kernels> {
        let c = &self.config;
        let (r, h, m) = (rows as i64, c.hidden_size as i64, c.intermediate_size as i64);
        let merged = 4 * h;
        let out = c.out_hidden_size as i64;
        let numerics = self.numerics;
        let biased = LinearOptions {
            bias: true,
            precise: numerics == Numerics::F32,
            numerics,
            ..LinearOptions::default()
        };
        let residual = LinearOptions { residual: true, ..biased };
        let linear = |rows: i64, k: i64, n: i64, options| -> Result<CompiledKernel> {
            Ok(runtime.compile(&kernels::linear_with(rows, k, n, options)?)?)
        };
        Ok(Kernels {
            patch_embed: linear(r, PATCH_VALUES as i64, h, residual)?,
            norm: runtime.compile(&kernels::layernorm(r, h, LAYER_NORM_EPS, numerics)?)?,
            qkv: linear(r, h, 3 * h, biased)?,
            rope: runtime.compile(&kernels::vision_rope(r, h, numerics)?)?,
            attention: runtime.compile(&kernels::vision_attention(r, h, numerics)?)?,
            project: linear(r, h, h, residual)?,
            fc1: linear(r, h, m, LinearOptions { activation: Activation::GeluTanh, ..biased })?,
            fc2: linear(r, m, h, residual)?,
            merge: runtime.compile(&kernels::merge_rows(r, h, numerics)?)?,
            merger_fc1: linear(
                r / 4,
                merged,
                merged,
                LinearOptions { activation: Activation::Gelu, ..biased },
            )?,
            merger_fc2: linear(r / 4, merged, out, biased)?,
            insert: runtime.compile(&kernels::insert_rows(
                crate::model::CHUNK as i64,
                out,
                r / 4,
                numerics,
            )?)?,
        })
    }
}

/// A bias or a norm vector, `f32[1, n]`.
fn vector(loader: &Loader<'_>, name: &str, n: i64) -> Result<DeviceArray> {
    let values = loader.floats(name, &[n])?;
    loader.upload(HostArray::f32([1, n], &values).map_err(array_error)?)
}

/// The rotation tables of the patches at `positions` (`(row, column)`), in
/// the layout of [`kernels::vision_rope`]: a lane tile holds two heads of
/// 64, whose first 16 frequency pairs follow the row and the next 16 the
/// column (`Qwen3_5VisionRotaryEmbedding`).
fn rotation_tables(positions: &[(usize, usize)]) -> [Vec<f32>; 3] {
    let mut tables = [Vec::new(), Vec::new(), Vec::new()];
    for &(row, column) in positions {
        for lane in 0..LANES {
            let i = lane % 64;
            let slot = i % 32;
            let (position, f) = if slot < 16 { (row, slot) } else { (column, slot - 16) };
            let angle = position as f64 * ROPE_THETA.powf(-2.0 * f as f64 / 32.0);
            let (sin, cos) = angle.sin_cos();
            tables[0].push(cos as f32);
            tables[1].push(if i < 32 { -sin as f32 } else { 0.0 });
            tables[2].push(if i < 32 { 0.0 } else { sin as f32 });
        }
    }
    tables
}
