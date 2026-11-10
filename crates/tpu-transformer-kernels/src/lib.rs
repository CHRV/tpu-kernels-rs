//! Shared parameterized TPU kernels for transformer execution.
//!
//! Single-token activations are `[ROWS, width]` arrays of the [`Numerics`]
//! type; batched passes use a multiple of `ROWS` rows. A single-token
//! decoding step repeats its token on the rows: `ROWS` is
//! the smallest height at which every layout (including `bf16`, which packs
//! 16 rows per tile) is valid and costs nothing, since the step is bound by
//! the weights it reads. Weights are `bf16`, read in the `[out, in]` layout
//! of the checkpoint. Inside a kernel, elementwise math is `f32` (a v5e has
//! no `bf16` vector arithmetic).

use tpu_kernel::{Args, ContractPrecision, DType, DmaSemaphore, KernelError, Scratch, VmemBuffer};
use tpu_types::TensorSpec;

mod attention;
mod delta;
mod embed;
mod linear;
mod mega;
mod moe;
mod norm;
mod reduce;
mod sample;
mod vision;

pub use attention::{CACHE_BLOCK, HEAD_DIM, attention_batch, attention_chunk};
pub use delta::{
    CONV_TAPS, DELTA_CHUNK, DELTA_HEAD_DIM, DeltaStepOptions, delta_batch, delta_chunk, delta_step,
    delta_step_with,
};
pub use embed::{copy_into, embed, embed_chunk, take_rows};
pub use linear::{
    Activation, INT4_OUTPUT_BLOCK, INT4_PER_WORD, LinearOptions, linear, linear_int4,
    linear_int4_partial, linear_int4_with, linear_partial, linear_with, pack_int4,
    pack_int4_outputs, swiglu, swiglu_int4,
};
pub use mega::{MEGA_SLOTS, MegaShape, decode_step};
pub use moe::{
    CombineOptions, Dispatch, ExpertFormat, MOE_TILE, Routing, capacity_plan, combine, dispatch,
    plan_lanes, ragged_dot, ragged_plan, ragged_swiglu, router,
};
pub use norm::rmsnorm;
pub use reduce::sum_parts;
pub use sample::{merge_picks, pick, pick_shard, sample_key, uniform_host};
pub use vision::{
    PATCH_BLOCK, VISION_HEAD_DIM, insert_rows, layernorm, merge_rows, vision_attention, vision_rope,
};

/// Mixer kind for the shared fused decoding builder.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LayerKind {
    /// Recurrent gated delta rule.
    LinearAttention,
    /// Gated full softmax attention.
    FullAttention,
}

/// Minimum activation rows, and convolution-state rows per sequence.
pub const ROWS: i64 = 16;

/// The scoped VMEM of the 128-row kernels: libtpu's default (16 MiB on a
/// v5e) is too small for the widths of Qwen3.8-27B.
const CHUNK_VMEM_LIMIT: u64 = 64 << 20;

/// The head counts of a model of the family; a DeltaNet head is
/// [`DELTA_HEAD_DIM`] lanes wide, an attention head [`HEAD_DIM`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heads {
    /// DeltaNet query and key heads.
    pub delta_keys: i64,
    /// DeltaNet value heads, a multiple of `delta_keys`: value head `h`
    /// reads the queries and keys of head `h / (delta_values / delta_keys)`.
    pub delta_values: i64,
    /// Attention query heads.
    pub attention: i64,
    /// Attention key-value heads, dividing `attention` the same way.
    pub attention_kv: i64,
}

impl Heads {
    /// Qwen3.5-2B's.
    pub const QWEN35_2B: Heads =
        Heads { delta_keys: 16, delta_values: 16, attention: 8, attention_kv: 2 };

    /// Width of the DeltaNet queries, and of its keys.
    pub fn delta_key_width(self) -> i64 {
        self.delta_keys * DELTA_HEAD_DIM
    }

    /// Width of the DeltaNet values, of its gate and of its output.
    pub fn delta_value_width(self) -> i64 {
        self.delta_values * DELTA_HEAD_DIM
    }

    /// Width of the stream the DeltaNet convolution runs on: queries, keys,
    /// values.
    pub fn conv_width(self) -> i64 {
        2 * self.delta_key_width() + self.delta_value_width()
    }

    /// Rows of one sequence's DeltaNet memory: a `[128, 128]` matrix per
    /// value head.
    pub fn memory_rows(self) -> i64 {
        self.delta_values * DELTA_HEAD_DIM
    }

    /// Width of the attention query projection: per head, the query and its
    /// output gate.
    pub fn query_width(self) -> i64 {
        2 * self.attention * HEAD_DIM
    }

    /// Width of the attention output, before the output projection.
    pub fn attention_width(self) -> i64 {
        self.attention * HEAD_DIM
    }

    /// Width of the attention keys, and of its values.
    pub fn kv_width(self) -> i64 {
        self.attention_kv * HEAD_DIM
    }

    /// The heads of each of `cores` cores when a layer is split over them
    /// by heads (tensor parallelism): an equal share of each kind, a core
    /// keeping the key heads its value or query heads read. With fewer
    /// key-value heads than cores, each core gets the one its query heads
    /// read, which neighbouring cores then share. `None` if the heads do not
    /// split that way.
    pub fn split(self, cores: i64) -> Option<Heads> {
        let shares = |heads: i64| (cores > 0 && heads % cores == 0).then(|| heads / cores);
        let delta_keys = shares(self.delta_keys)?;
        let delta_values = shares(self.delta_values)?;
        let attention = shares(self.attention)?;
        let attention_kv = if self.attention_kv >= cores {
            shares(self.attention_kv)?
        } else {
            // A core's query heads must all read one key-value head.
            let group = self.attention / self.attention_kv;
            (group % attention == 0).then_some(1)?
        };
        Some(Heads { delta_keys, delta_values, attention, attention_kv })
    }
}

/// The number format of a model's activations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Numerics {
    /// `bf16` activations, key-value caches, images and logits, and products
    /// in one `bf16` pass of the MXU (accumulated in `f32`), like the
    /// checkpoint's own `bf16` inference. The DeltaNet state stays `f32`, as
    /// the checkpoint asks (`mamba_ssm_dtype`), and so do the products of
    /// its recurrence, as in transformers.
    #[default]
    Bf16,
    /// `f32` everywhere, products of activations at `f32` precision: the
    /// numbers of transformers in `float32`, for checking.
    F32,
}

impl Numerics {
    /// The float dtype of activations and caches, as a typed-tile cast target.
    pub fn float_dtype(self) -> tpu_kiln::FloatDType {
        match self {
            Numerics::Bf16 => tpu_kiln::FloatDType::BF16,
            Numerics::F32 => tpu_kiln::FloatDType::F32,
        }
    }

    /// The element type of activations and caches.
    pub fn dtype(self) -> DType {
        match self {
            Numerics::Bf16 => DType::BF16,
            Numerics::F32 => DType::F32,
        }
    }

    /// The precision of products between activations (attention, DeltaNet,
    /// vision): one `bf16` pass, or `f32`.
    pub fn precision(self) -> Option<ContractPrecision> {
        match self {
            Numerics::Bf16 => None,
            Numerics::F32 => Some(ContractPrecision::Fp32),
        }
    }

    /// An activation of `dims`.
    pub fn spec(self, dims: impl Into<Vec<i64>>) -> TensorSpec {
        TensorSpec::new(self.dtype(), dims.into())
    }
}

/// Something the body reads and writes by windows of rows: an operand or a scratch buffer.
pub(crate) trait Rows<'c> {
    /// The rows `index` selects.
    fn load_rows(&self, index: [tpu_kiln::Dim<'c>; 2]) -> tpu_kiln::Tile<'c, 2, tpu_kiln::Float>;
    /// Writes `tile` into the rows `index` selects.
    fn store_rows(
        &self,
        index: [tpu_kiln::Dim<'c>; 2],
        tile: tpu_kiln::Tile<'c, 2, tpu_kiln::Float>,
    );
}

impl<'c> Rows<'c> for tpu_kiln::Vmem<'c, 2, tpu_kiln::Float> {
    fn load_rows(&self, index: [tpu_kiln::Dim<'c>; 2]) -> tpu_kiln::Tile<'c, 2, tpu_kiln::Float> {
        self.load_at(index)
    }
    fn store_rows(
        &self,
        index: [tpu_kiln::Dim<'c>; 2],
        tile: tpu_kiln::Tile<'c, 2, tpu_kiln::Float>,
    ) {
        self.store_at(index, tile);
    }
}

impl<'c> Rows<'c> for tpu_kiln::VmemBuf<'c, 2, tpu_kiln::Float> {
    fn load_rows(&self, index: [tpu_kiln::Dim<'c>; 2]) -> tpu_kiln::Tile<'c, 2, tpu_kiln::Float> {
        self.load_at(index)
    }
    fn store_rows(
        &self,
        index: [tpu_kiln::Dim<'c>; 2],
        tile: tpu_kiln::Tile<'c, 2, tpu_kiln::Float>,
    ) {
        self.store_at(index, tile);
    }
}

/// Where scratch buffers come from: a kernel's own, or a scope's
/// (`run_scoped`).
pub(crate) trait TakeScratch {
    fn vmem(&mut self, index: usize) -> Result<VmemBuffer, KernelError>;
    fn semaphore(&mut self, index: usize) -> Result<DmaSemaphore, KernelError>;
}

impl TakeScratch for Args {
    fn vmem(&mut self, index: usize) -> Result<VmemBuffer, KernelError> {
        self.take_vmem(index)
    }

    fn semaphore(&mut self, index: usize) -> Result<DmaSemaphore, KernelError> {
        self.take_semaphore(index)
    }
}

impl TakeScratch for Scratch {
    fn vmem(&mut self, index: usize) -> Result<VmemBuffer, KernelError> {
        self.take_vmem(index)
    }

    fn semaphore(&mut self, index: usize) -> Result<DmaSemaphore, KernelError> {
        self.take_semaphore(index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_split_over_cores() {
        let qwen38_27b = Heads { delta_keys: 16, delta_values: 48, attention: 24, attention_kv: 4 };
        // Eight cores: three query heads each, a key-value head per two cores.
        assert_eq!(
            qwen38_27b.split(8),
            Some(Heads { delta_keys: 2, delta_values: 6, attention: 3, attention_kv: 1 })
        );
        assert_eq!(
            qwen38_27b.split(4),
            Some(Heads { delta_keys: 4, delta_values: 12, attention: 6, attention_kv: 1 })
        );
        assert_eq!(
            Heads::QWEN35_2B.split(8),
            Some(Heads { delta_keys: 2, delta_values: 2, attention: 1, attention_kv: 1 })
        );
        assert_eq!(Heads::QWEN35_2B.split(1), Some(Heads::QWEN35_2B));
        // Five cores share nothing evenly; with 16 cores, 24 query heads do
        // not split.
        assert_eq!(qwen38_27b.split(5), None);
        assert_eq!(qwen38_27b.split(16), None);
    }
}
