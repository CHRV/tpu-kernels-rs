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

pub use attention::{HEAD_DIM, HEADS, KV_HEADS, attention_decode};
pub use delta::{CONV_TAPS, CONV_WIDTH, DELTA_HEAD_DIM, DELTA_HEADS, delta_step};
pub use embed::embed;
pub use linear::{linear, swiglu};
pub use norm::rmsnorm;

/// Rows of every activation.
pub const ROWS: i64 = 16;
