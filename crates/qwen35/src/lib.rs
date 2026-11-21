//! Qwen3.5 text model: configuration, checkpoint and tokenizer.
//!
//! The kernels are written with `tpu-kernel`; running them needs
//! `tpu-runtime`. Everything the model does on the device goes through
//! [`kernels`].

mod batch;
mod checkpoint;
mod config;
mod error;
mod executor;
pub mod hisparse;
mod image;
pub mod kernels;
mod loader;
mod model;
mod passes;
mod sampling;
mod speculative;
mod split;
mod tokenizer;
mod vision;
mod weights;

pub use batch::{Completion, Request, SLOTS, Server};
pub use checkpoint::Checkpoint;
pub use config::{Config, LayerKind, VisionConfig};
pub use error::{Error, Result};
pub use executor::{Executor, ModelExecutor, ModelPredicted, ModelPrefill};
pub use image::{Image, Video, frame_times, sample_frames, smart_resize};
pub use kernels::Numerics;
pub use model::{CHUNK, GenerateOptions, Generation, Hidden, Model, Segment, State};
pub use passes::programs;
pub use sampling::Sampling;
pub use split::CoreSum;
pub use tokenizer::Tokenizer;
pub use vision::ImageEmbedding;
