//! `#[tpu_kiln::kernel]`, a kernel declared by its signature, and the paths its expansion
//! names.

/// Declares a kernel by the signature of a function whose body is the kernel's.
///
/// A parameter is an operand when it carries a spec; its type is what the body gets, `&` for an
/// input and `&mut` for an output:
///
/// | spec | type | declared with |
/// |---|---|---|
/// | `#[vmem(dtype, dims)]` | `&Vmem<D, K>` / `&mut Vmem<D, K>` | `Signature::input` / `output` |
/// | `#[blocked(dtype, dims, block, index_map)]` | `&Vmem<D, K>` / `&mut Vmem<D, K>` | `input_blocked` / `output_blocked` |
/// | `#[hbm(dtype, dims)]` | `&Hbm<D, K>` / `&mut Hbm<D, K>` | `input_hbm` / `output_hbm` |
/// | `#[smem(dtype, dims)]` | `&Smem<D, K>` / `&mut Smem<D, K>` | `input_smem` / `output_smem` |
/// | `#[prefetch(dims)]` | `&Smem<D, Int>` | `scalar_prefetch` (`s32`) |
///
/// An output may add `#[alias(input)]` (`input_output_aliases`). The spec's arguments are
/// expressions over the other parameters. A `Kx` parameter is the context; every other
/// parameter is a parameter of the generated function, which has the same name and visibility
/// and returns `Result<Kernel, KilnError>`. The kernel is named after the function.
///
/// Operands are declared in parameter order, so **the order of the parameters is the order
/// of the operands**: the inputs among them are inputs `0, 1, ..`, the outputs outputs
/// `0, 1, ..` and the prefetch arrays prefetch `0, 1, ..` (three separate lists; where an
/// output sits among the inputs does not matter). The calls are those a hand-written kernel
/// makes, so the Mosaic is the same.
///
/// `#[kernel(..)]` takes `grid = bounds` (anything `Into<Vec<i64>>`; a blocked operand needs
/// one), `parallel` (every grid axis `Parallel`; otherwise they are `Arbitrary`),
/// `name = expr` and `configure = f`, an `FnOnce(&mut Signature)` called after the operands
/// are declared, for the rest (`vmem_limit`, checks, mixed grid semantics...).
///
/// The body is ordinary Rust: rustc checks it against the declared types, a refused
/// operation in it reports its own line, and `?` works in it (it runs inside a closure that
/// returns `Result<(), KilnError>`; write that return type to end the body with a result
/// yourself). Values the specs need that the caller does not give (a block width, a check
/// that can fail) belong to a wrapper function that computes them and passes them on.
///
/// ```
/// use tpu_kiln::{Float, FloatDType, Kx, Vmem};
///
/// /// `x * 2` in `dtype`.
/// #[tpu_kiln::kernel]
/// fn double(
///     kx: Kx,
///     #[vmem(dtype, [rows, 128])] x: &Vmem<2, Float>,
///     #[vmem(dtype, [rows, 128])] out: &mut Vmem<2, Float>,
///     rows: i64,
///     dtype: FloatDType,
/// ) {
///     out.store(x.load() * 2.0);
/// }
///
/// let kernel = double(8, FloatDType::F32)?;
/// assert_eq!(kernel.name(), "double");
/// # Ok::<(), tpu_kiln::KilnError>(())
/// ```
///
/// The dtype of a spec must be of the operand's kind (rustc points at the attribute: expected
/// `Spec<2, Float>`, found `Spec<2, Int>`):
///
/// ```compile_fail,E0308
/// use tpu_kiln::{Float, IntDType, Vmem};
///
/// #[tpu_kiln::kernel]
/// fn bad(#[vmem(IntDType::S32, [8, 128])] x: &Vmem<2, Float>) {
///     let _ = x.load();
/// }
/// ```
///
/// and its dims of the operand's rank (rustc points at the dims):
///
/// ```compile_fail,E0308
/// use tpu_kiln::{Float, FloatDType, Vmem};
///
/// #[tpu_kiln::kernel]
/// fn bad(#[vmem(FloatDType::F32, [8, 128])] x: &Vmem<3, Float>) {
///     let _ = x.load();
/// }
/// ```
///
/// A reference parameter is an operand, so it needs a spec (with `#[vmem(FloatDType::F32, [8,
/// 128])]` on `x` this compiles):
///
/// ```compile_fail
/// use tpu_kiln::{Float, Vmem};
///
/// #[tpu_kiln::kernel]
/// fn bad(x: &Vmem<2, Float>) {
///     let _ = x.load();
/// }
/// ```
///
/// and a blocked operand needs a grid (with `#[tpu_kiln::kernel(grid = [1])]` this compiles):
///
/// ```compile_fail
/// use tpu_kernel::IndexMap;
/// use tpu_kiln::{Float, FloatDType, Vmem};
///
/// #[tpu_kiln::kernel]
/// fn bad(
///     #[blocked(FloatDType::F32, [8, 128], [8, 128], IndexMap::new(|ib, _| {
///         Ok(vec![ib.constant(0), ib.constant(0)])
///     }))]
///     x: &Vmem<2, Float>,
/// ) {
///     let _ = x.load();
/// }
/// ```
///
/// The twins of the four above, which compile:
///
/// ```
/// use tpu_kernel::IndexMap;
/// use tpu_kiln::{Float, FloatDType, Vmem};
///
/// #[tpu_kiln::kernel]
/// fn good(#[vmem(FloatDType::F32, [8, 128])] x: &Vmem<2, Float>) {
///     let _ = x.load();
/// }
///
/// #[tpu_kiln::kernel(grid = [1])]
/// fn good_blocked(
///     #[blocked(FloatDType::F32, [8, 128], [8, 128], IndexMap::new(|ib, _| {
///         Ok(vec![ib.constant(0), ib.constant(0)])
///     }))]
///     x: &Vmem<2, Float>,
/// ) {
///     let _ = x.load();
/// }
/// # good()?;
/// # good_blocked()?;
/// # Ok::<(), tpu_kiln::KilnError>(())
/// ```
pub use tpu_kiln_macros::kernel;

/// What `#[tpu_kiln::kernel]` expands to; not part of the API.
pub mod __kernel {
    pub use tpu_kernel::{DimensionSemantics, Grid, Kernel};

    use crate::Signature;

    /// Calls `change` on `signature`: a closure written in the attribute gets its argument's
    /// type from here.
    pub fn configure(signature: &mut Signature, change: impl FnOnce(&mut Signature)) {
        change(signature);
    }
}
