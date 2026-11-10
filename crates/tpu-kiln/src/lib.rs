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

mod cx;
mod kind;
mod mem;
mod sig;
mod tile;

pub use cx::{KilnError, Kx, build, with_builder};
pub use kind::{
    Arith, CastTo, Data, Dotted, Float, FloatDType, Int, IntDType, Kind, Mask, Signed, Summable,
    Target, UInt, UIntDType,
};
pub use mem::Vmem;
pub use sig::{In, Out, Signature, Spec};
pub use tile::Tile;
