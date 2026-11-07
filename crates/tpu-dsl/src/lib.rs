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
//!
//! For typed/generic `#[module]` functions, borrowed HBM/VMEM operands and
//! explicit DMA, see [`device`] and `examples/tpu_dsl.rs`. This newer language
//! is a Rust subset with separate type checking and Mosaic generation. Lean
//! proofs run separately under `formal/`; the runtime does not invoke Lean.

pub mod device;
pub mod kiln;
pub mod validation;

pub use tpu_dsl_macros::{kernel, module};
pub use tpu_kernel::{Kernel, KernelError};

/// Implementation details used by generated code; not a stable DSL API.
#[doc(hidden)]
pub mod __private {
    pub use tpu_kernel::ScratchSpec;
    pub use tpu_kernel::{Kernel, KernelError, OperandSpec};
    pub use tpu_types::{TensorSpec, spec};

    /// Validate a concrete Rust const-generic shape before building IR.
    pub fn tensor_spec<T: crate::device::Element>(
        rows: usize,
        cols: usize,
    ) -> Result<TensorSpec, KernelError> {
        if rows == 0 || cols == 0 || rows > i32::MAX as usize || cols > i32::MAX as usize {
            return Err(KernelError::Shape(
                "DSL dimensions must be positive i32-sized values".into(),
            ));
        }
        let spec = TensorSpec::new(T::DTYPE, vec![rows as i64, cols as i64]);
        if spec.size_in_bytes().is_none() {
            return Err(KernelError::Shape("DSL tensor size overflows usize".into()));
        }
        Ok(spec)
    }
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

/// Examples of device helper diagnostics.
///
/// A return shape is checked by rustc against the typed helper body:
/// ```compile_fail
/// #[tpu_dsl::module]
/// mod wrong {
///     fn bad(x: Tile<16, 128>) -> Tile<32, 128> { x }
///     #[entry]
///     pub fn run(x: Input<16, 128>, out: Output<16, 128>) { store(out, load(x)); }
/// }
/// ```
///
/// Recursive device calls are rejected even when unused:
/// ```compile_fail
/// #[tpu_dsl::module]
/// mod wrong {
///     fn bad(x: Tile<16, 128>) -> Tile<16, 128> { bad(x) }
///     #[entry]
///     pub fn run(x: Input<16, 128>, out: Output<16, 128>) { store(out, load(x)); }
/// }
/// ```
///
/// Helper argument shapes must agree:
/// ```compile_fail
/// #[tpu_dsl::module]
/// mod wrong {
///     fn helper(x: Tile<32, 128>) -> Tile<32, 128> { x + x }
///     #[entry]
///     pub fn run(x: Input<16, 128>, out: Output<16, 128>) { store(out, helper(load(x))); }
/// }
/// ```
#[doc(hidden)]
pub struct DeviceDiagnostics;
