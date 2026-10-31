//! The TPU kernels of the model.
//!
//! Activations are `f32[ROWS, width]`. A decoding step handles one token,
//! so the rows are copies of it: `ROWS` is the smallest height at which
//! every layout (including `bf16`, which packs 16 rows per tile) is valid
//! and costs nothing, since the step is bound by the weights it reads.
//! Weights are `bf16`, read in the `[out, in]` layout of the checkpoint.

mod attention;
mod delta;
mod embed;
mod linear;
mod norm;
mod sample;
mod vision;

pub use attention::{CACHE_BLOCK, HEAD_DIM, HEADS, KV_HEADS, attention_chunk};
pub use delta::{
    CONV_TAPS, CONV_WIDTH, DELTA_CHUNK, DELTA_HEAD_DIM, DELTA_HEADS, delta_chunk, delta_step,
};
pub use embed::{embed, embed_chunk, take_rows};
pub use linear::{Activation, LinearOptions, linear, linear_with, swiglu};
pub use norm::rmsnorm;
pub use sample::{pick, sample_key, uniform_host};
pub use vision::{
    PATCH_BLOCK, VISION_HEAD_DIM, insert_rows, layernorm, merge_rows, vision_attention, vision_rope,
};

/// Rows of every activation.
pub const ROWS: i64 = 16;
