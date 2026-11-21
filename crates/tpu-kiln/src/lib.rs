//! Typed tiles for Kiln kernels, over [`tpu_kernel`].
//!
//! A [`Tile<D, K>`](Tile) has its rank `D` and its kind `K` ([`Float`], [`Int`], [`UInt`],
//! [`Mask`]) in its Rust type; dimensions and dtype are run-time values the builder
//! checks. Misuses the kinds and ranks rule out (`exp` of an integer, `float + int`,
//! `select` on a non-mask, `squeeze` of a rank-1 tile, a mask cast to float) do not
//! compile; the rest is reported by [`build`] with the line of the kernel that wrote
//! the operation. The rules are modelled and proved in `formal/KilnTypes.lean`.
//!
//! This crate depends on `tpu-kernel` and `tpu-types` and on nothing above them; it
//! adds no operation of its own, it types the ones `tpu-kernel` has.
//!
//! # What the types do not say
//!
//! * Both arms of an `if` on a device mask run while the kernel is built, so an effect on a
//!   Rust value in an arm (`self.count += 1`, a push, a print) happens for both. `#[flow]`
//!   carries the *local* variables an arm assigns and leaves anything else to Rust; a `bool`
//!   condition runs one arm only.
//! * The arms of a `bool` `if` may move values, as Rust's do (the same one in both arms too).
//!   Those of an `if` on a mask that has an `else` or assigns a local may not, even when one
//!   arm only moves or when the mask is known while the kernel is built (example below): both
//!   arms of a computed condition are recorded, and `#[flow]` cannot tell from the syntax which
//!   kind of condition it has. Move the value before the `if`, or pass a reference. A lone
//!   `if` on a mask, without `else` and assigning nothing, is recorded once and may move.
//! * An input operand is a [`Vmem`] like an output: it can be stored to. The Mosaic is the
//!   same, and the hardware allows it; write to scratch or to an output instead.
//! * Initialization and bounds are checked only when asked for (`Signature::checked_memory`,
//!   `Signature::checked_initialization`), on the final IR, without the line of the kernel.
//!
//! ```
//! use tpu_kernel::{Kernel, OperandSpec};
//! use tpu_kiln::{Float, FloatDType, build};
//! use tpu_types::spec;
//!
//! let def = Kernel::builder("scaled")
//!     .input(OperandSpec::vmem(spec::f32([8, 128])))
//!     .output(OperandSpec::vmem(spec::bf16([8, 128])));
//! let kernel = build(def, |k, args| {
//!     let x = k.input::<2, Float>(args, 0)?.load();
//!     let y = (x * 2.0 + 1.0).cast(FloatDType::BF16);
//!     k.output::<2, Float>(args, 0)?.store(y);
//!     Ok(())
//! })?;
//! assert_eq!(kernel.name(), "scaled");
//! # Ok::<(), tpu_kiln::KilnError>(())
//! ```
//!
//! An integer tile has no `exp`:
//!
//! ```compile_fail,E0599
//! # use tpu_kiln::{Int, Tile};
//! fn bad(x: Tile<'_, 2, Int>) { x.exp(); }
//! ```
//!
//! and a float and an integer tile do not add:
//!
//! ```compile_fail,E0277
//! # use tpu_kiln::{Float, Int, Tile};
//! fn bad<'c>(x: Tile<'c, 2, Float>, n: Tile<'c, 2, Int>) { let _ = x + n; }
//! ```
//!
//! `select` takes a mask:
//!
//! ```compile_fail,E0599
//! # use tpu_kiln::{Float, Tile};
//! fn bad<'c>(x: Tile<'c, 2, Float>, y: Tile<'c, 2, Float>) { let _ = x.select(x, y); }
//! ```
//!
//! `squeeze` needs a rank of two or more:
//!
//! ```compile_fail,E0599
//! # use tpu_kiln::{Float, Tile};
//! fn bad(x: Tile<'_, 1, Float>) { let _ = x.squeeze(0); }
//! ```
//!
//! A mask casts to an integer, not to a float:
//!
//! ```compile_fail,E0277
//! # use tpu_kiln::{FloatDType, Mask, Tile};
//! fn bad(m: Tile<'_, 2, Mask>) { let _ = m.cast(FloatDType::F32); }
//! ```
//!
//! Tiles of two ranks do not combine, and a mask has no arithmetic:
//!
//! ```compile_fail,E0277
//! # use tpu_kiln::{Float, Tile};
//! fn bad<'c>(x: Tile<'c, 2, Float>, y: Tile<'c, 3, Float>) { let _ = x + y; }
//! ```
//!
//! ```compile_fail,E0369
//! # use tpu_kiln::{Mask, Tile};
//! fn bad<'c>(x: Tile<'c, 2, Mask>, y: Tile<'c, 2, Mask>) { let _ = x + y; }
//! ```
//!
//! A loop gives back the types it carries, so a body cannot turn a float carry into an
//! integer one:
//!
//! ```compile_fail,E0308
//! # use tpu_kiln::{Float, Int, Kx, Tile};
//! fn bad<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>, n: Tile<'c, 2, Int>) {
//!     let _ = kx.for_range(0, 4, x, |_, _| n);
//! }
//! ```
//!
//! The tiles of two kernels never meet, the context being part of their type:
//!
//! ```compile_fail
//! # use tpu_kiln::{Float, Tile};
//! fn bad<'a, 'b>(x: Tile<'a, 2, Float>, y: Tile<'b, 2, Float>) { let _ = x + y; }
//! ```
//!
//! A buffer belongs to its DMA until the wait, so reading it meanwhile does not compile:
//!
//! ```compile_fail,E0502
//! # use tpu_kiln::{DmaSem, Float, HbmView, VmemBuf};
//! fn bad<'c>(
//!     buffer: &mut VmemBuf<'c, 2, Float>,
//!     semaphore: &mut DmaSem<'c>,
//!     source: &HbmView<'c, 2, Float>,
//! ) {
//!     let dma = buffer.copy_in(source, semaphore);
//!     let _ = buffer.load();
//!     dma.wait();
//! }
//! ```
//!
//! and a mask is not carried (compare again where it is used):
//!
//! ```compile_fail,E0277
//! # use tpu_kiln::{Kx, Mask, Tile};
//! fn bad<'c>(kx: Kx<'c>, m: Tile<'c, 2, Mask>) { let _ = kx.for_range(0, 4, m, |_, m| m); }
//! ```
//!
//! In a `#[flow]` function, an arm of an `if` on a `bool` moves what it likes, here the same
//! buffer in both arms, and so does a lone `if` on a mask:
//!
//! ```
//! # use tpu_kiln::{Float, Int, Scalar, Tile, VmemBuf, flow};
//! #[flow]
//! fn picked<'c>(x: Tile<'c, 2, Float>, keep: bool, buffer: VmemBuf<'c, 2, Float>) {
//!     if keep { buffer.store(x) } else { drop(buffer) }
//! }
//! #[flow]
//! fn lone<'c>(x: Tile<'c, 2, Float>, n: Scalar<'c, Int>, buffer: VmemBuf<'c, 2, Float>) {
//!     if n > 0 {
//!         buffer.store(x);
//!         drop(buffer);
//!     }
//! }
//! ```
//!
//! but an arm of an `if` on a mask, which is recorded as well as the other, moves nothing:
//!
//! ```compile_fail,E0507
//! # use tpu_kiln::{Float, Int, Scalar, Tile, VmemBuf, flow};
//! #[flow]
//! fn bad<'c>(x: Tile<'c, 2, Float>, n: Scalar<'c, Int>, buffer: VmemBuf<'c, 2, Float>) {
//!     if n > 0 { buffer.store(x) } else { drop(buffer) }
//! }
//! ```

mod cx;
mod dma;
mod flow;
mod kernel_attr;
mod kind;
mod mem;
mod pipeline;
mod region;
mod remote;
mod scalar;
mod sig;
mod stream;
mod tile;

pub use cx::{KilnError, Kx, build, with_builder};
pub use dma::{
    Dma, DmaBuf, DmaSem, DmaSemGrid, Filled, Hbm, HbmCopy, HbmView, SmemCopy, VmemBuf, VmemCopy,
    WaitAll,
};
#[doc(hidden)]
pub use kernel_attr::__kernel;
pub use kernel_attr::kernel;
pub use kind::{
    Arith, CastTo, Data, Dotted, Float, FloatDType, Int, IntDType, Kind, Mask, Signed, Summable,
    Target, UInt, UIntDType,
};
pub use mem::{Dim, Vmem};
pub use pipeline::{Piped, PipelineBlock};
pub use region::Carry;
pub use remote::{Peer, RemoteCopy, RemoteSide, Sem, SemGrid, Sems};
pub use stream::{Chunk, Slots, Source, Stream};
pub use tpu_kernel::DmaOptions;
pub use tpu_kiln_macros::flow;

/// What `#[tpu_kiln::flow]` expands to; not part of the API.
#[doc(hidden)]
pub mod __private {
    pub use crate::flow::*;
}
pub use scalar::{Index, Scalar, ScalarKind, Smem};
pub use sig::{
    HbmIn, HbmOut, In, Out, Prefetch, ScratchParam, ScratchSem, ScratchSlots, ScratchSmem,
    ScratchVmem, Signature, SmemIn, SmemOut, Spec,
};
pub use tile::{Tile, lift1, lift2};
