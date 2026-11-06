//! Native Rust/PJRT text generation for Qwen3.8-Flash-Next (`qwen4_exp`).
//!
//! Includes validated architecture/weight metadata, lazy N-gram row reads,
//! and a reference QSA selection adapter for the hierarchical KV cache.
//! Checkpoint weights retain their original W4A16/BF16 profile. Model state
//! and bounded weight/KV caches are explicit; no dependency on qwen35.
mod checkpoint;
mod config;
mod error;
pub mod kernels;
mod model;
mod ngram;
mod parallel;
mod qsa;
mod tokenizer;
mod weights;

pub use checkpoint::{FlashCheckpoint, FlashSummary};
pub use config::{FlashConfig, FlashLayerKind};
pub use error::{Error, Result};
pub use ngram::{NgramContext, NgramTable};
pub use qsa::{QsaConfig, QsaSelection};
pub use tpu_checkpoint::Checkpoint;

pub use model::{GenerateOptions, Generation, KvPrecision, Model, ModelOptions, Sampling, State};
pub use parallel::LayerPartition;
pub use tpu_transformer_kernels::Numerics;

pub use tokenizer::Tokenizer;
