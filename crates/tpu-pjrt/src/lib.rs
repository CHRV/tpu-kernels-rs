//! Safe wrapper over the PJRT C API of a TPU plugin.
//!
//! The plugin (`libtpu.so`) is opened at runtime with [`Plugin::load`]; nothing
//! links against it, so this crate builds on machines without a TPU. Only the
//! subset needed to compile and run single-device programs is wrapped:
//!
//! ```no_run
//! use tpu_pjrt::{CompileOptions, Plugin};
//!
//! # fn main() -> Result<(), tpu_pjrt::Error> {
//! let plugin = Plugin::load("/path/to/libtpu.so")?;
//! let client = plugin.create_client()?;
//! let device = client.addressable_devices()?.remove(0);
//! let exe = client.compile_mlir("module {}", &CompileOptions::single_device())?;
//! let x = client.buffer_from_host(&[1.0f32; 1024], &[8, 128], &device)?;
//! let outputs = exe.execute(&[&x])?;
//! let host: Vec<f32> = outputs[0].to_vec()?;
//! # Ok(())
//! # }
//! ```

mod buffer;
mod client;
mod compile_options;
mod error;
mod executable;
mod plugin;
mod profiler;

pub use buffer::{Buffer, NativeType};
pub use client::{Client, Device};
pub use compile_options::{CompileOptions, OptionOverride};
pub use error::{Error, Result};
pub use executable::LoadedExecutable;
pub use plugin::{NamedValue, Plugin};
pub use profiler::Profiler;
