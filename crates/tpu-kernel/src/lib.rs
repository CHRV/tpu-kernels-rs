//! Authoring Mosaic TPU kernels in Rust.
//!
//! The API follows Kiln (`torch_tpu/csrc/internal/mosaic/kiln`), itself shaped
//! like Pallas: a kernel declares a grid, its operands and scratch buffers,
//! and a body closure records what one grid iteration does. Rust code in the
//! body runs once, at build time; [`Tile`] and [`Scalar`] are handles to
//! values of the kernel, not data.
//!
//! A blocked matmul, as in `reference/mosaic/matmul.*`:
//!
//! ```
//! use tpu_kernel::{DimensionSemantics::*, Grid, IndexMap, Kernel, OperandSpec, ScratchSpec};
//! use tpu_types::spec;
//!
//! let kernel = Kernel::builder("matmul")
//!     .grid(Grid::new([2, 2, 2]).semantics([Parallel, Parallel, Arbitrary]))
//!     .input(OperandSpec::blocked(spec::f32([256, 256]), [128, 128], IndexMap::axes([0, 2])))
//!     .input(OperandSpec::blocked(spec::f32([256, 256]), [128, 128], IndexMap::axes([2, 1])))
//!     .output(OperandSpec::blocked(spec::f32([256, 256]), [128, 128], IndexMap::axes([0, 1])))
//!     .scratch(ScratchSpec::Vmem(spec::f32([128, 128])))
//!     .build(|k, args| {
//!         let (a, b, out) = (args.input(0)?, args.input(1)?, args.output(0)?);
//!         let acc = args.take_vmem(0)?;
//!         let step = k.program_id(2)?;
//!         let first = k.eq(step, 0);
//!         k.when(first, |k| {
//!             let zeros = k.zeros_like(&acc)?;
//!             k.store(&acc, zeros)
//!         })?;
//!         let (x, y, sum) = (k.load(&a)?, k.load(&b)?, k.load(&acc)?);
//!         let product = k.dot(x, y)?;
//!         let sum = k.add(sum, product)?;
//!         k.store(&acc, sum)?;
//!         let last = k.eq(step, k.num_programs(2)? as i32 - 1);
//!         k.when(last, |k| {
//!             let result = k.load(&acc)?;
//!             k.store(&out, result)
//!         })
//!     })?;
//! assert_eq!(kernel.name(), "matmul");
//! # Ok::<(), tpu_kernel::KernelError>(())
//! ```
//!
//! DMAs are typed: [`KernelBuilder::copy_in`] moves the destination buffer
//! and the semaphore into a [`Dma`], and only [`KernelBuilder::wait`] gives
//! them back, so a buffer cannot be read while a copy is still writing it.
//! A DMA left running when the body returns is a build error.
//!
//! ```compile_fail
//! # use tpu_kernel::{Kernel, OperandSpec, ScratchSpec};
//! # use tpu_types::spec;
//! # let t = spec::f32([8, 128]);
//! Kernel::builder("bad")
//!     .input(OperandSpec::hbm(t.clone()))
//!     .output(OperandSpec::hbm(t.clone()))
//!     .scratch(ScratchSpec::Vmem(t))
//!     .scratch(ScratchSpec::DmaSemaphore)
//!     .build(|k, args| {
//!         let (src, buf, sem) = (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphore(1)?);
//!         let dma = k.copy_in(src, buf, sem)?;
//!         let early = k.load(&buf)?; // error: `buf` was moved into the DMA
//!         let _ = k.wait(dma);
//!         Ok(())
//!     });
//! ```
//!
//! Parts of refs are described with [`Ix`] (`x_ref.at[...]`, `pl.ds`) and
//! loaded, stored or copied like whole refs. A slice of a scratch buffer
//! borrows it, so the buffer cannot be handed to a DMA meanwhile:
//!
//! ```compile_fail
//! # use tpu_kernel::{Ix, Kernel, OperandSpec, ScratchSpec};
//! # use tpu_types::spec;
//! # let t = spec::f32([16, 128]);
//! Kernel::builder("bad")
//!     .input(OperandSpec::hbm(t.clone()))
//!     .scratch(ScratchSpec::Vmem(t))
//!     .scratch(ScratchSpec::DmaSemaphore)
//!     .build(|k, args| {
//!         let (src, buf, sem) = (args.hbm_input(0)?, args.take_vmem(0)?, args.take_semaphore(1)?);
//!         let top = buf.at([Ix::ds(0, 8)]);
//!         let dma = k.copy_in(src, buf, sem)?; // error: `buf` is borrowed by `top`
//!         let early = k.load(&top)?;
//!         let _ = k.wait(dma);
//!         Ok(())
//!     });
//! ```
//!
//! Double buffering goes through [`KernelBuilder::stream_in`] and
//! [`KernelBuilder::stream_out`], which own the two slots and their
//! semaphores while they stream.

mod all_reduce;
mod builder;
mod devices;
mod index_map;
mod kernel;
mod memory_check;
mod pipeline;
mod remote;
mod scalar;
mod scalar_ext;
mod scratch;
mod slicing;
mod smem;
mod spec;
mod splice;
mod tile_ops;
mod tile_shapes;
mod values;

pub use all_reduce::{AllReduce, AllReduceStrategy, IdSource};
pub use builder::{DotOptions, KernelBuilder};
pub use devices::{Mesh, Peer, RemoteView};
pub use index_map::IndexBuilder;
pub use kernel::{Args, Kernel, KernelDef};
pub use mosaic_ir::attributes::{ContractPrecision, DimensionSemantics};
pub use mosaic_ir::dialects::arith::CmpIPredicate;
pub use pipeline::{BlockRegion, PipelineBlock, PipelineOperand, PipelineStep};
pub use remote::RemoteDma;
pub use scratch::Scratch;
pub use slicing::{ChunkStream, StreamSource};
pub use spec::{Grid, IndexMap, OperandSpec, Placement, ScratchSpec};
pub use tile_ops::Comparison;
pub use tpu_types::DType;
pub use values::{
    Carried, Carry, Dma, DmaOptions, DmaSemaphore, DmaSemaphoreGrid, DmaSemaphores, FloatScalar,
    HbmDma, HbmRef, HbmView, Ix, Mask, Pred, Ref, Scalar, ScalarArg, Semaphore, SemaphoreGrid,
    Semaphores, SmemDma, SmemRef, Tile, UScalar, Vmem, VmemBuffer, VmemDma, VmemSlice,
};

/// Errors raised while building a kernel.
#[derive(Debug, thiserror::Error)]
pub enum KernelError {
    /// The conservative memory checker cannot establish an access obligation.
    #[error("memory check: {0}")]
    Memory(String),
    /// Two tiles combined by an op differ in shape or type.
    #[error("tile mismatch in {op}: {lhs} vs {rhs}")]
    TileMismatch {
        /// Operation being built.
        op: &'static str,
        /// Left operand, as `shape x dtype`.
        lhs: String,
        /// Right operand.
        rhs: String,
    },
    /// A tile is stored into a memref of another shape or type.
    #[error("cannot store a {tile} tile into a {reference} memref")]
    StoreMismatch {
        /// The stored tile.
        tile: String,
        /// The destination memref.
        reference: String,
    },
    /// The operation is not supported for this element type yet.
    #[error("{op} is not supported on {dtype} yet")]
    UnsupportedDType {
        /// Operation being built.
        op: &'static str,
        /// Offending element type.
        dtype: DType,
    },
    /// Invalid shapes for an operation.
    #[error("{0}")]
    Shape(String),
    /// Invalid grid or grid query.
    #[error("grid: {0}")]
    Grid(String),
    /// Invalid operand declaration or access.
    #[error("operand: {0}")]
    Operand(String),
    /// Invalid index into a ref.
    #[error("index: {0}")]
    Index(String),
    /// An index map returned the wrong number of indices.
    #[error("index map: {0}")]
    IndexMap(String),
    /// The body returned while DMAs were still running.
    #[error("{0} DMA(s) started but never waited for")]
    UnawaitedDma(usize),
    /// A DMA was not waited for in the block that started it: started in a
    /// region (`when`, a branch, a loop body, `run_scoped`) and waited for
    /// outside it, or started outside and waited for inside one.
    #[error("a DMA must be waited for in the region (`when`, loop, branch, scope) that started it")]
    DmaCrossesRegion,
    /// StableHLO given to [`KernelBuilder::splice_stablehlo`] cannot be
    /// spliced.
    #[error("stablehlo: {0}")]
    Stablehlo(String),
}
