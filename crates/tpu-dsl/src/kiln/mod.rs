//! Typed, executable IR descriptors for an ordinary Rust builder, without a
//! procedural macro or a source parser. Host Rust constructs the program;
//! [`Tile`] operations record its device computations.
//!
//! ```
//! use tpu_dsl::kiln::{self, Tile};
//! fn affine<'k>(x: Tile<'k, f32, 16, 128>) -> Tile<'k, f32, 16, 128> {
//!     let mut y = x;
//!     y *= 2.0;
//!     y += 1.0;
//!     y
//! }
//! let kernel = kiln::build("affine", |s| {
//!     let input = s.input::<f32, 16, 128>()?;
//!     let mut output = s.output::<f32, 16, 128>()?;
//!     output.store(affine(input.load()))?;
//!     Ok(())
//! })?;
//! # Ok::<(), kiln::KernelError>(())
//! ```
//!
//! Handles cannot escape their build scope or be sent to other threads. Memory
//! capabilities are not cloneable; a DMA owns its buffer and semaphore and
//! retains the HBM borrow until wait. An independently recorded pending-transfer
//! set rejects dropped or forgotten DMAs. Initialization and the supported
//! final IR are checked before hardware compilation. This is not a proof of
//! libtpu, physical allocation isolation, or an untrusted-code sandbox.
//!
//! Ordinary Rust loops/conditions run on the CPU while constructing IR. This
//! initial builder records straight-line device operations and local DMAs;
//! use the lower-level backend for device-side structured control flow.
//!
//! A descriptor cannot escape its construction scope:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let mut escaped = None;
//! let _ = kiln::build("escape", |s| {
//!     let input = s.input::<f32,16,128>()?;
//!     escaped = Some(input.load());
//!     let mut output = s.output()?;
//!     output.store(input.load())?;
//!     Ok(())
//! });
//! ```
//!
//! Distinct build scopes cannot mix their values:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let _ = kiln::build("outer", |outer| {
//!     let x = outer.input::<f32,16,128>()?.load();
//!     let _ = kiln::build("inner", |inner| {
//!         let y = inner.input::<f32,16,128>()?.load();
//!         let mut out = inner.output()?;
//!         out.store(x + y)?;
//!         Ok(())
//!     });
//!     let mut out = outer.output()?;
//!     out.store(x)?;
//!     Ok(())
//! });
//! ```
//!
//! A DMA owns its buffer until wait:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let _ = kiln::build("move", |s| {
//!     let input = s.hbm_input::<f32,16,128>()?;
//!     let mut output = s.hbm_output()?;
//!     let buffer = s.vmem()?;
//!     let dma = s.copy_in(&input, buffer, s.semaphore())?;
//!     let invalid = buffer.load()?;
//!     let (buffer, semaphore) = dma.wait()?;
//!     let _ = s.copy_out(buffer, &mut output, semaphore)?.wait()?;
//!     Ok(())
//! });
//! ```
//!
//! Exclusive HBM borrows survive until wait:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let _ = kiln::build("borrow", |s| {
//!     let mut output = s.hbm_output::<f32,16,128>()?;
//!     let mut a = s.vmem()?;
//!     let mut b = s.vmem()?;
//!     a.store(s.zeros()?)?;
//!     b.store(s.zeros()?)?;
//!     let first = s.copy_out(a, &mut output, s.semaphore())?;
//!     let second = s.copy_out(b, &mut output, s.semaphore())?;
//!     let _ = first.wait()?;
//!     let _ = second.wait()?;
//!     Ok(())
//! });
//! ```
//!
//! Assignment preserves the variable's element/shape type; conversions are
//! explicit, and `as` cannot be overloaded for vector objects:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let _ = kiln::build("types", |s| {
//!     let mut x = s.input::<f32,16,128>()?.load();
//!     x = x.cast::<i32>();
//!     Ok(())
//! });
//! ```
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let _ = kiln::build("as", |s| {
//!     let x = s.input::<f32,16,128>()?.load();
//!     let invalid = x as i32;
//!     Ok(())
//! });
//! ```
//!
//! Input capabilities are immutable, and storage bytes must be widened before
//! ordinary arithmetic:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let _ = kiln::build("input_write", |s| {
//!     let mut x = s.input::<f32,16,128>()?;
//!     x.store(x.load())?;
//!     Ok(())
//! });
//! ```
//! ```compile_fail
//! use tpu_dsl::kiln;
//! let _ = kiln::build("narrow", |s| {
//!     let x = s.input::<i8,16,128>()?.load();
//!     let mut output = s.output()?;
//!     output.store(x + x)?;
//!     Ok(())
//! });
//! ```
use std::cell::RefCell;
use std::marker::PhantomData;

mod ir;
mod memory;
mod value;

pub use crate::device::{Arithmetic, Bf16, DotElement, Element, Float};
pub use crate::{Kernel, KernelError};
pub use memory::{Buffer, Dma, HbmInput, HbmOutput, Input, Output, Semaphore};
pub use value::{Tile, dot};

/// Construction errors, returned before launching device code.
pub type Result<T> = std::result::Result<T, KernelError>;

mod scalar_private {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for i32 {}
    impl Sealed for i8 {}
    impl Sealed for u8 {}
}

/// A host scalar that can initialize the specified vector element type.
/// f32 initializes floating tiles; integer storage types use matching scalars.
/// Implementations are sealed so integer literals cannot silently become floats.
pub trait ScalarFor<T: Element>: scalar_private::Sealed {
    /// Exact widening to the backend constant builder's carrier type.
    #[doc(hidden)]
    fn into_f64(self) -> f64;
}
impl<T: Float> ScalarFor<T> for f32 {
    fn into_f64(self) -> f64 {
        f64::from(self)
    }
}
impl ScalarFor<i32> for i32 {
    fn into_f64(self) -> f64 {
        f64::from(self)
    }
}
impl ScalarFor<i8> for i8 {
    fn into_f64(self) -> f64 {
        f64::from(self)
    }
}
impl ScalarFor<u8> for u8 {
    fn into_f64(self) -> f64 {
        f64::from(self)
    }
}

fn error(message: impl Into<String>) -> KernelError {
    KernelError::Operand(format!("kiln: {}", message.into()))
}

/// A fresh, invariant context for one kernel build. Fields and construction are
/// private; shared interior mutation records IR, not physical memory accesses.
pub struct Scope<'k> {
    graph: RefCell<ir::Graph>,
    brand: PhantomData<fn(&'k ()) -> &'k ()>,
}

/// Runs ordinary Rust once to record a checked kernel. No TPU is required.
/// The higher-ranked callback prevents any scope-dependent handle escaping.
pub fn build(
    name: impl Into<String>,
    body: impl for<'k> FnOnce(&'k Scope<'k>) -> Result<()>,
) -> Result<Kernel> {
    let scope = Scope { graph: RefCell::new(ir::Graph::default()), brand: PhantomData };
    body(&scope)?;
    let graph = std::mem::take(&mut *scope.graph.borrow_mut());
    graph.lower(name.into())
}

impl<'k> Scope<'k> {
    fn same(&self, other: &Self) -> Result<()> {
        if std::ptr::eq(self, other) {
            Ok(())
        } else {
            Err(error("handles belong to different build contexts"))
        }
    }

    /// An all-zero tile of the specified storage element and static shape.
    pub fn zeros<T: Element, const R: usize, const C: usize>(
        &'k self,
    ) -> Result<Tile<'k, T, R, C>> {
        let spec = crate::__private::tensor_spec::<T>(R, C)?;
        Ok(Tile::new(
            self,
            self.graph.borrow_mut().value(ir::Expression::Full { spec, value: 0.0 }),
        ))
    }

    /// A whole tile initialized from a scalar with the matching numeric type.
    pub fn full<T: Element, const R: usize, const C: usize>(
        &'k self,
        value: impl ScalarFor<T>,
    ) -> Result<Tile<'k, T, R, C>> {
        let spec = crate::__private::tensor_spec::<T>(R, C)?;
        Ok(Tile::new(
            self,
            self.graph.borrow_mut().value(ir::Expression::Full { spec, value: value.into_f64() }),
        ))
    }
}
