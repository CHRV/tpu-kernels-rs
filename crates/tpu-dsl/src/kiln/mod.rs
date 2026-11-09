//! Kernels written as Rust functions, recorded into checked Mosaic IR.
//!
//! `#[kiln::kernel]` turns a function into one that returns
//! `kiln::Result<kiln::Kernel>`: its operand parameters (`&Input<T, R, C>`,
//! `&mut Output<T, R, C>`, `&HbmInput`, `&mut HbmOutput`, `Buffer`,
//! `Semaphore`, and `&Scope` for scratch and constants) become the kernel's
//! operands, in order; its other parameters stay parameters of the
//! function. The body is ordinary Rust, run once to record the kernel:
//! [`Tile`] and [`Scalar`] operations record device operations, the rest
//! runs on the CPU.
//!
//! ```
//! use tpu_dsl::kiln::{self, Scalar};
//!
//! #[kiln::kernel]
//! fn steps(x: &Input<f32, 16, 128>, out: &mut Output<f32, 16, 128>, gain: f32) {
//!     let x = x.load();
//!     let mut acc = x * 0.0;
//!     let mut count = Scalar::from(0);
//!     // On the TPU (`scf.for`): `i` is a `Scalar<i32>`, and `acc` and
//!     // `count`, assigned in the body, are carried by the loop.
//!     for i in 0..8 {
//!         // `i % 2 == 0` is a `Scalar<bool>`: an `scf.if`.
//!         if i % 2 == 0 {
//!             acc += x * i.to_f32();
//!         } else {
//!             count += 1;
//!         }
//!     }
//!     // An `scf.while`, testing `count` on the TPU.
//!     while count < 10 {
//!         acc += x;
//!         count += 3;
//!     }
//!     // Unrolled: a Rust loop, the body recorded twice.
//!     #[unroll]
//!     for _ in 0..2 {
//!         acc *= gain;
//!     }
//!     // `gain` is an `f32`: a Rust `if`, decided now.
//!     let y = if gain > 1.0 { acc } else { -acc };
//!     out.store(y)?;
//! }
//!
//! let kernel = steps(2.0)?;
//! # Ok::<(), kiln::KernelError>(())
//! ```
//!
//! - `for` over `a..b`, `a..=b` or `(a..b).step_by(s)` is an `scf.for`, and
//!   `while` an `scf.while`, recorded once; the bounds are `i32`s or
//!   `Scalar<i32>`s. With `#[unroll]` above them they are Rust loops, which
//!   any `for` over something else (a slice, an iterator) and every `loop`
//!   must be. A device loop carries the outer variables it assigns, which
//!   must be tiles or `i32` / `f32` scalars: a counter starts as
//!   `Scalar::from(0)`. It cannot `break`, `continue` or `return`.
//! - `if` on a `bool` picks the branch while building; on a `Scalar<bool>`
//!   it records both arms in an `scf.if`, which yields the variables they
//!   assign and the branch's value. A known scalar (from Rust values only)
//!   is folded, so its conditions are decided while building too. `if let`
//!   and branches that `break` stay Rust.
//! - `match` on literals, ranges, `|`, `_`, names and guards is the chain of
//!   `if`s it means, so a device integer gives `scf.if`s; it ends with a `_`
//!   (or a name) arm. Other `match`es (enums, structs) stay Rust.
//! - `<`, `==`, `&&`... give a `bool` on Rust values and a `Scalar<bool>`
//!   when a side is computed on the TPU. Conversions are methods
//!   ([`Scalar::to_f32`]): `as` keeps its Rust meaning.
//!
//! A helper is an ordinary Rust function on [`Tile`]s and [`Scalar`]s,
//! recorded where it is called (Mosaic has no calls). With
//! `#[kiln::function]` its body is rewritten like a kernel's, so its loops
//! and branches can run on the TPU; it then returns a `kiln::Result`, and
//! callers write `f(..)?`. Its device loops take the build scope from its
//! tile, scalar, operand or `&Scope` parameters, else from their bounds or
//! carried values.
//!
//! ```
//! use tpu_dsl::kiln::{self, Scalar, Tile};
//!
//! #[kiln::function]
//! fn power<'k>(x: Tile<'k, f32, 16, 128>, n: Scalar<'k, i32>) -> kiln::Result<Tile<'k, f32, 16, 128>> {
//!     let mut y = x;
//!     for _ in 1..n {
//!         y *= x;
//!     }
//!     Ok(if n == 0 { x * 0.0 + 1.0 } else { y })
//! }
//!
//! #[kiln::kernel]
//! fn series(x: &Input<f32, 16, 128>, out: &mut Output<f32, 16, 128>) {
//!     let x = x.load();
//!     let mut acc = x * 0.0;
//!     for i in 0..4 {
//!         acc += power(x, i)?;
//!     }
//!     out.store(acc)?;
//! }
//! # series()?;
//! # Ok::<(), kiln::KernelError>(())
//! ```
//!
//! A device region checks what Rust cannot: a DMA started in a loop or branch
//! is waited for in it; a write counts after an `if` when both arms make it,
//! after a loop when its known bounds make it run; a value computed in a
//! region cannot be used outside it except through the variables it carries
//! (pushing it into a `Vec` is an error when the kernel is built). Both arms
//! of a device `if` run while building, so side effects on Rust values
//! (printing, pushing to a `Vec`) happen for both.
//!
//! [`build`] is what the macro calls: it runs a closure with a fresh
//! [`Scope`], from which operands are declared in order (`s.input()`,
//! `s.output()`...). It records straight-line code and Rust control flow;
//! device loops and branches need the macro.
//!
//! Handles cannot escape their build scope or be sent to other threads. Memory
//! capabilities are not cloneable; a DMA owns its buffer and semaphore and
//! retains the HBM borrow until wait. An independently recorded pending-transfer
//! set rejects dropped or forgotten DMAs. Initialization and the supported
//! final IR are checked before hardware compilation. This is not a proof of
//! libtpu, physical allocation isolation, or an untrusted-code sandbox.
//!
//! A Rust value assigned in a device loop is rejected, since the loop body
//! runs once while the kernel is built:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! #[kiln::kernel]
//! fn count(x: &Input<f32, 16, 128>, out: &mut Output<f32, 16, 128>) {
//!     let mut n = 0;
//!     for _ in 0..4 {
//!         n += 1;
//!     }
//!     out.store(x.load() * n as f32)?;
//! }
//! ```
//!
//! A device loop cannot be left early:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! #[kiln::kernel]
//! fn early(x: &Input<f32, 16, 128>, out: &mut Output<f32, 16, 128>) {
//!     for i in 0..4 {
//!         if i == 2 {
//!             break;
//!         }
//!     }
//!     out.store(x.load())?;
//! }
//! ```
//!
//! A function with device control flow returns a `kiln::Result`:
//! ```compile_fail
//! use tpu_dsl::kiln::{self, Tile};
//! #[kiln::function]
//! fn twice<'k>(x: Tile<'k, f32, 16, 128>) -> Tile<'k, f32, 16, 128> {
//!     let mut y = x;
//!     for _ in 0..2 {
//!         y += x;
//!     }
//!     y
//! }
//! ```
//!
//! Only ranges make device loops; others need `#[unroll]`:
//! ```compile_fail
//! use tpu_dsl::kiln;
//! #[kiln::kernel]
//! fn gains(x: &Input<f32, 16, 128>, out: &mut Output<f32, 16, 128>, gains: &[f32]) {
//!     let mut y = x.load();
//!     for g in gains {
//!         y *= *g;
//!     }
//!     out.store(y)?;
//! }
//! ```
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

mod flow;
mod ir;
mod memory;
mod scalar;
mod value;

pub use crate::device::{Arithmetic, Bf16, DotElement, Element, Float};
pub use crate::{Kernel, KernelError};
pub use flow::Carry;
pub use memory::{Buffer, Dma, HbmInput, HbmOutput, Input, Output, Semaphore, copy_in, copy_out};
pub use scalar::{Scalar, ScalarType};
pub use tpu_dsl_macros::kiln_function as function;
pub use tpu_dsl_macros::kiln_kernel as kernel;
pub use value::{Tile, dot};

/// Implementation details of `#[kiln::kernel]`; not a stable API.
#[doc(hidden)]
pub mod __private {
    pub use super::flow::{
        Bound, Branch, Equal, Logic, Order, Scoped, and, branch, eq, for_loop, ge, gt, le, lt, ne,
        or, while_loop,
    };
}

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
