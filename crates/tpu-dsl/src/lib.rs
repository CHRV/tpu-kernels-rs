//! A small, checked-memory-first Rust syntax for Mosaic kernels.
//!
//! ```
//! use tpu_dsl::kernel;
//! #[kernel]
//! fn square(x: Input<16, 128>, out: Output<16, 128>) {
//!     let value = load(x);
//!     store(out, value * value);
//! }
//! let kernel = square()?;
//! # Ok::<(), tpu_dsl::KernelError>(())
//! ```
//!
//! The annotated function is syntax consumed at compile time, not a CPU
//! function. It becomes a zero-argument function returning a real `Kernel`.
//! Parameters are `Input<ROWS, COLS>` or `Output<ROWS, COLS>`, with positive
//! integer literal dimensions. They describe whole f32 VMEM arrays. Inputs and
//! outputs retain their relative order within their respective groups, even if
//! interleaved in the source signature. The body permits immutable `let` tile
//! bindings, `load(input)`, `store(output, tile)`, `dot(tile, tile)`, and
//! elementwise `+`, `-`, `*`, `/` and unary `-` on tiles. Parentheses are supported.
//! Each parameter is one whole tile; grids and blocked operands are not yet supported. An
//! output cannot be loaded and an input cannot be stored. Rebinding a name is
//! rejected. Every output must be stored at least once. Attributes on parameters
//! and in the body are rejected. No other Rust expressions or statements are executed or accepted.
//! All backend errors are returned. The conservative memory checker runs by
//! default; it does not prove hardware or compiler safety.

pub mod validation;

pub use tpu_dsl_macros::kernel;
pub use tpu_kernel::{Kernel, KernelError};

/// Implementation details used by generated code; not a stable DSL API.
#[doc(hidden)]
pub mod __private {
    pub use tpu_kernel::{Kernel, KernelError, OperandSpec};
    pub use tpu_types::spec;
}

/// Invalid DSL programs fail at macro expansion.
///
/// ```compile_fail
/// use tpu_dsl::kernel;
/// #[kernel]
/// fn missing(x: Input<16, 128>, out: Output<16, 128>) {
///     let value = load(x);
/// }
/// ```
///
/// ```compile_fail
/// use tpu_dsl::kernel;
/// #[kernel]
/// fn wrong(x: Input<16, 128>, out: Output<16, 128>) {
///     store(x, load(x));
/// }
/// ```
///
/// ```compile_fail
/// use tpu_dsl::kernel;
/// #[kernel]
/// fn cpu(x: Input<16, 128>, out: Output<16, 128>) {
///     store(out, arbitrary_cpu_function());
/// }
/// ```
#[doc(hidden)]
pub struct Diagnostics;
