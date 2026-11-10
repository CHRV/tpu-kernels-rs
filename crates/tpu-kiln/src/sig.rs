//! Typed kernel declarations: each operand's kind and rank are declared once, and the
//! handles the body gets back carry them.

use std::marker::PhantomData;

use tpu_kernel::{Args, Kernel, KernelDef, OperandSpec};
use tpu_types::{DType, TensorSpec};

use crate::cx::{KilnError, Kx, build};
use crate::kind::{Data, Target};
use crate::mem::Vmem;

/// The type of an array: kind `K`, `D` dimensions, a dtype and the sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spec<const D: usize, K: Data> {
    dtype: DType,
    dims: [i64; D],
    kind: PhantomData<K>,
}

impl<const D: usize, K: Data> Spec<D, K> {
    /// An array of `dims` of the dtype `dtype`; the dtype's kind is the spec's.
    pub fn new<T: Target<Kind = K>>(dtype: T, dims: [i64; D]) -> Self {
        Self { dtype: dtype.dtype(), dims, kind: PhantomData }
    }

    /// The dimensions.
    pub fn dims(&self) -> [i64; D] {
        self.dims
    }

    /// The array type in the form `tpu-kernel` and the runtime use.
    pub fn array(&self) -> TensorSpec {
        TensorSpec::new(self.dtype, self.dims.to_vec())
    }
}

/// The handle of a declared input: it carries the operand's index, kind and rank.
#[derive(Clone, Copy, Debug)]
pub struct In<const D: usize, K: Data> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared output.
#[derive(Clone, Copy, Debug)]
pub struct Out<const D: usize, K: Data> {
    index: usize,
    kind: PhantomData<K>,
}

/// A kernel being declared: operands are added in call order, each giving the handle the
/// body opens with [`Kx::open_in`] / [`Kx::open_out`].
pub struct Signature {
    def: Option<KernelDef>,
    inputs: usize,
    outputs: usize,
}

impl Signature {
    /// A kernel named `name` without operands.
    pub fn new(name: impl Into<String>) -> Self {
        Self { def: Some(Kernel::builder(name)), inputs: 0, outputs: 0 }
    }

    /// Adds an input held whole in VMEM.
    pub fn input<const D: usize, K: Data>(&mut self, spec: Spec<D, K>) -> In<D, K> {
        self.def = self.def.take().map(|def| def.input(OperandSpec::vmem(spec.array())));
        self.inputs += 1;
        In { index: self.inputs - 1, kind: PhantomData }
    }

    /// Adds an output held whole in VMEM.
    pub fn output<const D: usize, K: Data>(&mut self, spec: Spec<D, K>) -> Out<D, K> {
        self.def = self.def.take().map(|def| def.output(OperandSpec::vmem(spec.array())));
        self.outputs += 1;
        Out { index: self.outputs - 1, kind: PhantomData }
    }

    /// Records the kernel; see [`build`].
    pub fn build(
        self,
        body: impl FnOnce(Kx<'_>, &mut Args) -> Result<(), KilnError>,
    ) -> Result<Kernel, KilnError> {
        match self.def {
            Some(def) => build(def, body),
            None => Err(KilnError::Kernel(tpu_kernel::KernelError::Operand(
                "the signature was already used".to_owned(),
            ))),
        }
    }
}

impl<'c> Kx<'c> {
    /// Opens a declared input.
    #[track_caller]
    pub fn open_in<const D: usize, K: Data>(
        self,
        args: &Args,
        input: In<D, K>,
    ) -> Result<Vmem<'c, D, K>, KilnError> {
        self.input(args, input.index)
    }

    /// Opens a declared output.
    #[track_caller]
    pub fn open_out<const D: usize, K: Data>(
        self,
        args: &Args,
        output: Out<D, K>,
    ) -> Result<Vmem<'c, D, K>, KilnError> {
        self.output(args, output.index)
    }
}
