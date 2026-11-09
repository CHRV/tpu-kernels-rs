//! The operations Qwen3.5-2B needs, written as contracts in the manner of
//! tokamax's per-op directories.
//!
//! Each op has:
//!
//! - a **reference**: the computation on the host, in `f64`, from the same
//!   deterministic inputs the kernel gets ([`Case::expected`]); tokamax's
//!   `reference.py`;
//! - **named shapes** ([`Spec`], from [`specs`]) that the tests and the TPU
//!   check both iterate over, so they cannot disagree on shapes; tokamax's
//!   `arg_specs.py`;
//! - a **fault control** ([`Fault`], [`Op::faults`]): wrong results, from
//!   deliberately wrong host computations, that the comparison must reject;
//!   a green check means something only once a fault has turned it red;
//! - a **backend**: the kernel of `tpu-transformer-kernels`, built by
//!   [`Op::case`] and run by an [`Executor`] (a TPU through
//!   [`Runtime`](tpu_runtime::Runtime)).
//!
//! The crate depends on the kernels and the runtime, and nothing depends on
//! it: it is the specification the kernels are held to. Everything that does
//! not need a TPU (references, fault control, lowering of every kernel to
//! Mosaic) runs in `cargo test`; `examples/ops_check` runs the specs on one.

mod check;
mod data;
mod error;
mod op;
pub mod ops;

pub use check::{
    Comparison, Executor, Fault, Report, check, compare, fault_control, generic_faults,
};
pub use error::{Error, Result};
pub use op::{Case, Op, Phase, Spec};

/// Every spec of Qwen3.5-2B, in the order of a forward pass.
pub fn specs() -> Vec<Spec> {
    let mut specs = Vec::new();
    specs.extend(ops::embed::specs());
    specs.extend(ops::rmsnorm::specs());
    specs.extend(ops::linear::specs());
    specs.extend(ops::delta::specs());
    specs.extend(ops::attention::specs());
    specs.extend(ops::pick::specs());
    specs
}
