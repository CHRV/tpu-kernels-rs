//! Qwen3.5 text model: configuration, checkpoint and tokenizer.
//!
//! The kernels are written with `tpu-kernel`; running them needs
//! `tpu-runtime`. Everything the model does on the device goes through
//! [`kernels`].

mod checkpoint;
mod config;
mod error;
pub mod kernels;
mod model;
mod sampling;
mod tokenizer;

pub use checkpoint::Checkpoint;
pub use config::{Config, LayerKind};
pub use error::{Error, Result};
pub use model::{CHUNK, GenerateOptions, Generation, Hidden, Model, State};
pub use sampling::Sampling;
pub use tokenizer::Tokenizer;
