//! Typed kernel declarations: each operand's kind and rank are declared once, and the
//! handles the body gets back carry them.

use std::marker::PhantomData;

use tpu_kernel::{Args, Grid, IndexMap, Kernel, KernelDef, OperandSpec, ScratchSpec};
use tpu_types::{DType, TensorSpec};

use crate::cx::{KilnError, Kx, build};
use crate::dma::{DmaBuf, DmaSem, Hbm, VmemBuf};
use crate::kind::{Data, Target};
use crate::mem::Vmem;
use crate::scalar::{ScalarKind, Smem};
use crate::stream::Slots;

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

/// The handle of a declared scalar-prefetch array.
#[derive(Clone, Copy, Debug)]
pub struct Prefetch<const D: usize, K: Data + ScalarKind> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared input held in SMEM.
#[derive(Clone, Copy, Debug)]
pub struct SmemIn<const D: usize, K: Data + ScalarKind> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared input left in HBM.
#[derive(Clone, Copy, Debug)]
pub struct HbmIn<const D: usize, K: Data> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared output left in HBM.
#[derive(Clone, Copy, Debug)]
pub struct HbmOut<const D: usize, K: Data> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared SMEM output.
#[derive(Clone, Copy, Debug)]
pub struct SmemOut<const D: usize, K: Data + ScalarKind> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared scratch buffer in VMEM.
#[derive(Clone, Copy, Debug)]
pub struct ScratchVmem<const D: usize, K: Data> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared scratch array in SMEM.
#[derive(Clone, Copy, Debug)]
pub struct ScratchSmem<const D: usize, K: Data + ScalarKind> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of declared slots: a scratch buffer `[2, rows, ...]` and its two semaphores.
#[derive(Clone, Copy, Debug)]
pub struct ScratchSlots<const D: usize, K: Data> {
    index: usize,
    kind: PhantomData<K>,
}

/// The handle of a declared scratch DMA semaphore.
#[derive(Clone, Copy, Debug)]
pub struct ScratchSem {
    index: usize,
}

/// A kernel being declared: operands are added in call order, each giving the handle the
/// body opens with [`Kx::open_in`] / [`Kx::open_out`].
pub struct Signature {
    def: Option<KernelDef>,
    inputs: usize,
    outputs: usize,
    prefetches: usize,
    scratches: usize,
}

impl Signature {
    /// A kernel named `name` without operands.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            def: Some(Kernel::builder(name)),
            inputs: 0,
            outputs: 0,
            prefetches: 0,
            scratches: 0,
        }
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

    /// Adds a scalar-prefetch array: copied to SMEM before the kernel runs, read by the body
    /// and by index maps.
    pub fn scalar_prefetch<const D: usize, K: Data + ScalarKind>(
        &mut self,
        spec: Spec<D, K>,
    ) -> Prefetch<D, K> {
        self.def = self.def.take().map(|def| def.scalar_prefetch(spec.array()));
        self.prefetches += 1;
        Prefetch { index: self.prefetches - 1, kind: PhantomData }
    }

    /// Adds an input held whole in SMEM.
    pub fn input_smem<const D: usize, K: Data + ScalarKind>(
        &mut self,
        spec: Spec<D, K>,
    ) -> SmemIn<D, K> {
        self.def = self.def.take().map(|def| def.input(OperandSpec::smem(spec.array())));
        self.inputs += 1;
        SmemIn { index: self.inputs - 1, kind: PhantomData }
    }

    /// Sets the grid: the body runs once per point.
    pub fn grid(&mut self, grid: Grid) {
        self.def = self.def.take().map(|def| def.grid(grid));
    }

    /// Adds an input of which one `block` per grid point is in VMEM, chosen by `index_map`.
    pub fn input_blocked<const D: usize, K: Data>(
        &mut self,
        spec: Spec<D, K>,
        block: [i64; D],
        index_map: IndexMap,
    ) -> In<D, K> {
        let operand = OperandSpec::blocked(spec.array(), block, index_map);
        self.def = self.def.take().map(|def| def.input(operand));
        self.inputs += 1;
        In { index: self.inputs - 1, kind: PhantomData }
    }

    /// Adds an output of which one `block` per grid point is written, as for
    /// [`Signature::input_blocked`].
    pub fn output_blocked<const D: usize, K: Data>(
        &mut self,
        spec: Spec<D, K>,
        block: [i64; D],
        index_map: IndexMap,
    ) -> Out<D, K> {
        let operand = OperandSpec::blocked(spec.array(), block, index_map);
        self.def = self.def.take().map(|def| def.output(operand));
        self.outputs += 1;
        Out { index: self.outputs - 1, kind: PhantomData }
    }

    /// Adds an input left in HBM, read by DMAs.
    pub fn input_hbm<const D: usize, K: Data>(&mut self, spec: Spec<D, K>) -> HbmIn<D, K> {
        self.def = self.def.take().map(|def| def.input(OperandSpec::hbm(spec.array())));
        self.inputs += 1;
        HbmIn { index: self.inputs - 1, kind: PhantomData }
    }

    /// Adds an output left in HBM, written by DMAs.
    pub fn output_hbm<const D: usize, K: Data>(&mut self, spec: Spec<D, K>) -> HbmOut<D, K> {
        self.def = self.def.take().map(|def| def.output(OperandSpec::hbm(spec.array())));
        self.outputs += 1;
        HbmOut { index: self.outputs - 1, kind: PhantomData }
    }

    /// Adds an output held in SMEM.
    pub fn output_smem<const D: usize, K: Data + ScalarKind>(
        &mut self,
        spec: Spec<D, K>,
    ) -> SmemOut<D, K> {
        self.def = self.def.take().map(|def| def.output(OperandSpec::smem(spec.array())));
        self.outputs += 1;
        SmemOut { index: self.outputs - 1, kind: PhantomData }
    }

    /// Makes an output share the buffer of an input of the same type (`input_output_aliases`).
    pub fn alias_hbm<const D: usize, K: Data>(&mut self, input: HbmIn<D, K>, output: HbmOut<D, K>) {
        self.def = self.def.take().map(|def| def.alias(input.index, output.index));
    }

    /// Adds a scratch buffer in VMEM.
    pub fn scratch_vmem<const D: usize, K: Data>(&mut self, spec: Spec<D, K>) -> ScratchVmem<D, K> {
        self.def = self.def.take().map(|def| def.scratch(ScratchSpec::Vmem(spec.array())));
        self.scratches += 1;
        ScratchVmem { index: self.scratches - 1, kind: PhantomData }
    }

    /// Adds a scratch array in SMEM.
    pub fn scratch_smem<const D: usize, K: Data + ScalarKind>(
        &mut self,
        spec: Spec<D, K>,
    ) -> ScratchSmem<D, K> {
        self.def = self.def.take().map(|def| def.scratch(ScratchSpec::Smem(spec.array())));
        self.scratches += 1;
        ScratchSmem { index: self.scratches - 1, kind: PhantomData }
    }

    /// Adds a pair of slots for a stream: a buffer of `spec` (`[2, rows, ...]`) and two DMA
    /// semaphores.
    pub fn scratch_slots<const D: usize, K: Data>(
        &mut self,
        spec: Spec<D, K>,
    ) -> ScratchSlots<D, K> {
        self.def = self.def.take().map(|def| {
            def.scratch(ScratchSpec::Vmem(spec.array())).scratch(ScratchSpec::DmaSemaphores(2))
        });
        self.scratches += 2;
        ScratchSlots { index: self.scratches - 2, kind: PhantomData }
    }

    /// Adds a scratch DMA semaphore.
    pub fn scratch_dma_semaphore(&mut self) -> ScratchSem {
        self.def = self.def.take().map(|def| def.scratch(ScratchSpec::DmaSemaphore));
        self.scratches += 1;
        ScratchSem { index: self.scratches - 1 }
    }

    /// Changes the declaration with what `tpu-kernel` offers and this type does not wrap
    /// (`vmem_limit`, `grid` semantics, `collective_id`, `checked_memory`...).
    pub fn configure(&mut self, change: impl FnOnce(KernelDef) -> KernelDef) {
        self.def = self.def.take().map(change);
    }

    /// Turns on the memory checker of `tpu-kernel` (`KernelDef::checked_memory`): a window of a
    /// buffer that leaves it on some iteration of a loop with static bounds, a window indexed
    /// by a loop with run-time bounds, and DMAs that conflict are refused when the kernel is
    /// built. It is the check of R7 (`writes_in_bounds`, `formal/KilnRegions.lean`); it is off
    /// by default because it also refuses kernels that rely on what it cannot prove (remote
    /// DMAs need an authorization, aliases must be declared).
    pub fn checked_memory(&mut self) {
        self.configure(KernelDef::checked_memory);
    }

    /// [`Signature::checked_memory`] plus the check of initialization
    /// (`KernelDef::checked_initialization`): a read of a scratch buffer or an output that
    /// nothing wrote on every path, and an output left partly unwritten when the kernel ends,
    /// are refused when the kernel is built. It follows the final IR, so it does not depend on
    /// how the kernel was written; the errors do not carry the line of the kernel. The former `tpu_dsl::kiln`
    /// checked whole buffers only, which would be unsound with windows.
    pub fn checked_initialization(&mut self) {
        self.configure(KernelDef::checked_initialization);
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

    /// Opens a declared scalar-prefetch array.
    #[track_caller]
    pub fn open_prefetch<const D: usize, K: Data + ScalarKind>(
        self,
        args: &Args,
        prefetch: Prefetch<D, K>,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.prefetch(args, prefetch.index)
    }

    /// Opens a declared SMEM input.
    #[track_caller]
    pub fn open_smem<const D: usize, K: Data + ScalarKind>(
        self,
        args: &Args,
        input: SmemIn<D, K>,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.smem_input(args, input.index)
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

    /// Opens a declared HBM input.
    #[track_caller]
    pub fn open_hbm_in<const D: usize, K: Data>(
        self,
        args: &Args,
        input: HbmIn<D, K>,
    ) -> Result<Hbm<'c, D, K>, KilnError> {
        self.hbm_input(args, input.index)
    }

    /// Opens a declared HBM output.
    #[track_caller]
    pub fn open_hbm_out<const D: usize, K: Data>(
        self,
        args: &Args,
        output: HbmOut<D, K>,
    ) -> Result<Hbm<'c, D, K>, KilnError> {
        self.hbm_output(args, output.index)
    }

    /// Opens a declared SMEM output.
    #[track_caller]
    pub fn open_smem_out<const D: usize, K: Data + ScalarKind>(
        self,
        args: &Args,
        output: SmemOut<D, K>,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.smem_output(args, output.index)
    }

    /// Takes a declared scratch buffer in VMEM.
    #[track_caller]
    pub fn open_scratch_vmem<const D: usize, K: Data>(
        self,
        args: &mut Args,
        scratch: ScratchVmem<D, K>,
    ) -> Result<VmemBuf<'c, D, K>, KilnError> {
        self.scratch_vmem(args, scratch.index)
    }

    /// Takes a declared scratch array in SMEM.
    #[track_caller]
    pub fn open_scratch_smem<const D: usize, K: Data + ScalarKind>(
        self,
        args: &mut Args,
        scratch: ScratchSmem<D, K>,
    ) -> Result<Smem<'c, D, K>, KilnError> {
        self.take_smem(args, scratch.index)
    }

    /// Takes a declared scratch DMA semaphore.
    #[track_caller]
    pub fn open_scratch_semaphore(
        self,
        args: &mut Args,
        scratch: ScratchSem,
    ) -> Result<DmaSem<'c>, KilnError> {
        self.dma_semaphore(args, scratch.index)
    }

    /// Takes a declared scratch buffer and the declared DMA semaphore of its copies, as one
    /// value.
    #[track_caller]
    pub fn open_dma_buf<const D: usize, K: Data>(
        self,
        args: &mut Args,
        buffer: ScratchVmem<D, K>,
        semaphore: ScratchSem,
    ) -> Result<DmaBuf<'c, D, K>, KilnError> {
        Ok(DmaBuf::new(
            self.open_scratch_vmem(args, buffer)?,
            self.open_scratch_semaphore(args, semaphore)?,
        ))
    }

    /// Takes declared slots.
    #[track_caller]
    pub fn open_slots<const D: usize, K: Data>(
        self,
        args: &mut Args,
        slots: ScratchSlots<D, K>,
    ) -> Result<Slots<'c, D, K>, KilnError> {
        self.scratch_slots(args, slots.index, slots.index + 1)
    }
}

/// A value the body of a kernel owns and the kernel declares as scratch: what a `#[scratch]`
/// parameter of [`crate::kernel`] is, chosen by its type.
///
/// `declare` adds the scratch to a [`Signature`] and `open` takes it back in the body, with
/// the same calls a hand-written kernel makes, so a kernel declared either way records the
/// same operations. An implementation for a type of its own (several buffers declared
/// together, say) calls the `Signature::scratch_*` and `Kx::open_*` methods, never
/// [`Signature::configure`], which would leave the scratch count behind.
pub trait ScratchParam<'c>: Sized {
    /// What declaring it takes: a [`Spec`] for a buffer, `()` for a semaphore.
    type Spec;
    /// What the declaration gives back; it outlives the body's context, so it names no `'c`.
    type Handle;

    /// Declares the scratch.
    fn declare(signature: &mut Signature, spec: Self::Spec) -> Self::Handle;

    /// Takes the declared scratch in the body.
    #[track_caller]
    fn open(kx: Kx<'c>, args: &mut Args, handle: Self::Handle) -> Result<Self, KilnError>;
}

impl<'c, const D: usize, K: Data> ScratchParam<'c> for VmemBuf<'c, D, K> {
    type Spec = Spec<D, K>;
    type Handle = ScratchVmem<D, K>;

    fn declare(signature: &mut Signature, spec: Spec<D, K>) -> ScratchVmem<D, K> {
        signature.scratch_vmem(spec)
    }

    #[track_caller]
    fn open(kx: Kx<'c>, args: &mut Args, handle: ScratchVmem<D, K>) -> Result<Self, KilnError> {
        kx.open_scratch_vmem(args, handle)
    }
}

impl<'c> ScratchParam<'c> for DmaSem<'c> {
    type Spec = ();
    type Handle = ScratchSem;

    fn declare(signature: &mut Signature, (): ()) -> ScratchSem {
        signature.scratch_dma_semaphore()
    }

    #[track_caller]
    fn open(kx: Kx<'c>, args: &mut Args, handle: ScratchSem) -> Result<Self, KilnError> {
        kx.open_scratch_semaphore(args, handle)
    }
}

/// A buffer, then the semaphore of its copies, declared one after the other.
impl<'c, const D: usize, K: Data> ScratchParam<'c> for DmaBuf<'c, D, K> {
    type Spec = Spec<D, K>;
    type Handle = (ScratchVmem<D, K>, ScratchSem);

    fn declare(signature: &mut Signature, spec: Spec<D, K>) -> Self::Handle {
        (signature.scratch_vmem(spec), signature.scratch_dma_semaphore())
    }

    #[track_caller]
    fn open(
        kx: Kx<'c>,
        args: &mut Args,
        (buffer, semaphore): Self::Handle,
    ) -> Result<Self, KilnError> {
        kx.open_dma_buf(args, buffer, semaphore)
    }
}

/// The two slots of a stream: a buffer of `spec` (`[2, rows, ...]`) and two semaphores.
impl<'c, const D: usize, K: Data> ScratchParam<'c> for Slots<'c, D, K> {
    type Spec = Spec<D, K>;
    type Handle = ScratchSlots<D, K>;

    fn declare(signature: &mut Signature, spec: Spec<D, K>) -> ScratchSlots<D, K> {
        signature.scratch_slots(spec)
    }

    #[track_caller]
    fn open(kx: Kx<'c>, args: &mut Args, handle: ScratchSlots<D, K>) -> Result<Self, KilnError> {
        kx.open_slots(args, handle)
    }
}

impl<'c, const D: usize, K: Data + ScalarKind> ScratchParam<'c> for Smem<'c, D, K> {
    type Spec = Spec<D, K>;
    type Handle = ScratchSmem<D, K>;

    fn declare(signature: &mut Signature, spec: Spec<D, K>) -> ScratchSmem<D, K> {
        signature.scratch_smem(spec)
    }

    #[track_caller]
    fn open(kx: Kx<'c>, args: &mut Args, handle: ScratchSmem<D, K>) -> Result<Self, KilnError> {
        kx.open_scratch_smem(args, handle)
    }
}
