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
//! For typed/generic `#[module]` functions, borrowed HBM/VMEM operands,
//! explicit DMA, and device control flow (`for` over ranges, `if` / `else`,
//! `match` on `i32`, elementwise masks and `select`), see [`device`], the
//! crate README and `examples/tpu_dsl.rs`. This newer language is a Rust
//! subset with separate type checking and Mosaic generation. [`kiln`] builds
//! kernels from ordinary Rust functions (`#[kiln::kernel]`), whose loops and
//! branches on device scalars run on the TPU. Lean proofs run separately
//! under `formal/`; the runtime does not invoke Lean.
//!
//! This crate must not depend on the runtime (`tpu-runtime`, `tpu-pjrt`):
//! it only builds kernels.

pub mod device;
pub mod kiln;
pub mod validation;

pub use tpu_dsl_macros::{kernel, module};
pub use tpu_kernel::{Kernel, KernelError};

/// Implementation details used by generated code; not a stable DSL API.
#[doc(hidden)]
pub mod __private {
    pub use tpu_kernel::ScratchSpec;
    pub use tpu_kernel::{CmpIPredicate, Comparison, FloatScalar, KernelBuilder, Pred, Tile};
    pub use tpu_kernel::{Kernel, KernelError, OperandSpec};
    pub use tpu_types::{DType, TensorSpec, spec};

    /// A `usize` const parameter as the `i32` scalars of a kernel.
    pub fn host_int(value: usize) -> Result<i32, KernelError> {
        i32::try_from(value)
            .map_err(|_| KernelError::Shape(format!("{value} does not fit a device i32")))
    }

    /// Dimension `axis` of `tile`, for the const parameters of an inlined
    /// helper.
    pub fn tile_dim(k: &KernelBuilder, tile: Tile, axis: usize) -> Result<i32, KernelError> {
        let dims = k.dims(tile);
        let dim = dims.get(axis).copied().ok_or_else(|| {
            KernelError::Shape(format!("a tile of rank {} has no axis {axis}", dims.len()))
        })?;
        i32::try_from(dim)
            .map_err(|_| KernelError::Shape(format!("{dim} does not fit a device i32")))
    }

    /// `lhs / rhs` of two build-time integers, rounding toward zero.
    pub fn host_div(lhs: i32, rhs: i32) -> Result<i32, KernelError> {
        lhs.checked_div(rhs)
            .ok_or_else(|| KernelError::Operand(format!("{lhs} / {rhs} has no i32 value")))
    }

    /// `lhs % rhs` of two build-time integers, with the sign of `lhs`.
    pub fn host_rem(lhs: i32, rhs: i32) -> Result<i32, KernelError> {
        lhs.checked_rem(rhs)
            .ok_or_else(|| KernelError::Operand(format!("{lhs} % {rhs} has no i32 value")))
    }

    /// The exclusive end of an inclusive range ending at `last`.
    pub fn host_after(last: i32) -> Result<i32, KernelError> {
        last.checked_add(1)
            .ok_or_else(|| KernelError::Operand(format!("the range ..={last} overflows i32")))
    }

    /// A device condition with the value `value`.
    pub fn pred(k: &mut KernelBuilder, value: bool) -> Pred {
        k.compare(i32::from(value), CmpIPredicate::Eq, 1)
    }

    /// Logical not of a device condition.
    pub fn not(k: &mut KernelBuilder, value: Pred) -> Pred {
        let all = pred(k, true);
        k.xor(value, all)
    }

    /// A tile of the shape and element type of `like`, filled with `value`.
    pub fn broadcast_float(
        k: &mut KernelBuilder,
        value: FloatScalar,
        like: Tile,
    ) -> Result<Tile, KernelError> {
        if like.dtype() == DType::F32 {
            return k.broadcast_float(value, like);
        }
        let dims = k.dims(like);
        let wide = k.full(&dims, DType::F32, 0.0)?;
        let wide = k.broadcast_float(value, wide)?;
        k.cast(wide, like.dtype())
    }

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
