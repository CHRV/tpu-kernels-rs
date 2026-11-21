//! Handles to values of the kernel being built.
//!
//! Handles are cheap and only valid inside the [`crate::Kernel`] build that
//! created them. Their Rust ownership encodes what the hardware allows:
//!
//! * [`Ref`], [`HbmRef`], [`Tile`], [`Mask`], [`Scalar`] and [`Pred`] are
//!   `Copy`;
//! * [`VmemBuffer`], [`DmaSemaphore`] and [`DmaSemaphores`] are owned.
//!   Starting a DMA moves them into the returned [`Dma`], and only
//!   [`crate::KernelBuilder::wait`] gives them back. Reading a buffer that is
//!   still being written, or reusing a semaphore that is still counting,
//!   therefore does not compile;
//! * views ([`VmemSlice`], [`HbmView`]) are described with [`Ix`] and only
//!   become ops when used. A [`VmemSlice`] of a [`VmemBuffer`] borrows it,
//!   so the buffer cannot be handed to a DMA while the slice is alive.

use std::marker::PhantomData;

use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::Ptr;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use tpu_types::DType;

/// What the builder needs to load from or store to a VMEM memref.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)]
pub struct VmemAccess {
    pub(crate) value: Value,
    pub(crate) dtype: DType,
    // Vector type of a whole-memref load; uniqued, so comparable.
    pub(crate) tile_ty: TypeHandle,
}

/// A memref that the body can load from and store to: a [`Ref`], a
/// [`VmemBuffer`] or a [`VmemSlice`] of one.
pub trait Vmem: private::Sealed {}

pub(crate) mod private {
    /// Seals [`super::Vmem`] and gives the builder access to the memref.
    pub trait Sealed {
        fn access(&self) -> super::VmemAccess;

        /// The part of the memref accessed; empty for all of it.
        fn index(&self) -> &[super::Ix] {
            &[]
        }
    }
}

/// One dimension of an index into a ref (`x_ref[...]`, `x_ref.at[...]`).
/// Dimensions left out at the end are taken whole.
#[derive(Clone, Copy, Debug)]
pub enum Ix {
    /// The whole dimension (`:`).
    All,
    /// One position; the dimension disappears from the result (`x_ref[i]`).
    At(ScalarArg),
    /// `len` positions from `start` (`pl.ds(start, len)`). A dynamic start
    /// along one of the last two dimensions should come from
    /// [`crate::KernelBuilder::multiple_of`], so that Mosaic can prove it
    /// tile-aligned.
    Range {
        /// First position.
        start: ScalarArg,
        /// Number of positions.
        len: i64,
    },
    /// `len` positions from `start`, where `len` is only known at run time
    /// (Kiln's `Slice(offset, Scalar)`). Only DMA views of HBM arrays accept
    /// it; the matching VMEM buffer is cut to the same size. Along the last
    /// two dimensions, `start` and `len` must be provable multiples of the
    /// tile size ([`crate::KernelBuilder::multiple_of`]).
    Dynamic {
        /// First position.
        start: ScalarArg,
        /// Number of positions.
        len: Scalar,
    },
}

impl Ix {
    /// One position (`x_ref[i]`).
    pub fn at(index: impl Into<ScalarArg>) -> Self {
        Ix::At(index.into())
    }

    /// `len` positions from `start` (`pl.ds(start, len)`).
    pub fn ds(start: impl Into<ScalarArg>, len: i64) -> Self {
        Ix::Range { start: start.into(), len }
    }

    /// `len` positions from `start`, `len` being a run-time value.
    pub fn ds_dynamic(start: impl Into<ScalarArg>, len: Scalar) -> Self {
        Ix::Dynamic { start: start.into(), len }
    }
}

/// Part of a VMEM memref, from [`Ref::at`] or [`VmemBuffer::at`]; loads and
/// stores through it touch only that part.
#[derive(Clone, Debug)]
pub struct VmemSlice<'a> {
    pub(crate) access: VmemAccess,
    pub(crate) index: Vec<Ix>,
    // Keeps a sliced VmemBuffer borrowed, hence out of DMAs.
    pub(crate) _owner: PhantomData<&'a ()>,
}

impl VmemSlice<'_> {
    /// Element type.
    pub fn dtype(&self) -> DType {
        self.access.dtype
    }
}

impl Vmem for VmemSlice<'_> {}

impl private::Sealed for VmemSlice<'_> {
    fn access(&self) -> VmemAccess {
        self.access
    }

    fn index(&self) -> &[Ix] {
        &self.index
    }
}

/// An input or output in VMEM (a whole array or the current block).
#[derive(Clone, Copy, Debug)]
pub struct Ref {
    pub(crate) access: VmemAccess,
}

impl Ref {
    /// Element type.
    pub fn dtype(&self) -> DType {
        self.access.dtype
    }

    /// Part of the ref (`x_ref.at[index]`), e.g.
    /// `[Ix::ds(row, 8), Ix::All]`.
    pub fn at(&self, index: impl Into<Vec<Ix>>) -> VmemSlice<'static> {
        VmemSlice { access: self.access, index: index.into(), _owner: PhantomData }
    }
}

impl Vmem for Ref {}

impl private::Sealed for Ref {
    fn access(&self) -> VmemAccess {
        self.access
    }
}

/// An input or output left in HBM; only DMAs can read or write it.
#[derive(Clone, Copy, Debug)]
pub struct HbmRef {
    pub(crate) value: Value,
    pub(crate) memref_ty: TypeHandle,
    pub(crate) dtype: DType,
    pub(crate) rank: usize,
}

impl HbmRef {
    /// Element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Number of dimensions of the array.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Part of the array, as the source or target of a DMA
    /// (`x_hbm.at[index]`).
    pub fn at(&self, index: impl Into<Vec<Ix>>) -> HbmView {
        HbmView { base: *self, index: index.into() }
    }
}

/// An [`HbmRef`] or part of one: what DMAs copy from and to.
#[derive(Clone, Debug)]
pub struct HbmView {
    pub(crate) base: HbmRef,
    pub(crate) index: Vec<Ix>,
}

impl From<HbmRef> for HbmView {
    fn from(base: HbmRef) -> Self {
        HbmView { base, index: Vec::new() }
    }
}

/// A scratch VMEM buffer, owned by the body.
#[derive(Debug)]
pub struct VmemBuffer {
    pub(crate) access: VmemAccess,
    pub(crate) memref_ty: TypeHandle,
}

impl VmemBuffer {
    /// Element type.
    pub fn dtype(&self) -> DType {
        self.access.dtype
    }

    /// Part of the buffer (`buf.at[index]`). The buffer stays borrowed, so it
    /// cannot be handed to a DMA while the slice is alive.
    pub fn at(&self, index: impl Into<Vec<Ix>>) -> VmemSlice<'_> {
        VmemSlice { access: self.access, index: index.into(), _owner: PhantomData }
    }
}

impl Vmem for VmemBuffer {}

impl private::Sealed for VmemBuffer {
    fn access(&self) -> VmemAccess {
        self.access
    }
}

/// A scratch DMA semaphore, owned by the body.
#[derive(Debug)]
pub struct DmaSemaphore {
    pub(crate) value: Value,
}

/// A scratch semaphore for signalling (`pl.semaphore_signal`, `_wait`,
/// `_read`): a counter, unlike [`DmaSemaphore`] which counts bytes of a DMA.
#[derive(Clone, Copy, Debug)]
pub struct Semaphore {
    pub(crate) value: Value,
}

/// A multi-dimensional array of scratch DMA semaphores; see
/// [`crate::KernelBuilder::dma_semaphore_grid_at`].
#[derive(Clone, Debug)]
pub struct DmaSemaphoreGrid {
    pub(crate) value: Value,
    pub(crate) dims: Vec<i64>,
}

impl DmaSemaphoreGrid {
    /// Size of each dimension.
    pub fn dims(&self) -> &[i64] {
        &self.dims
    }
}

/// A multi-dimensional array of scratch [`Semaphore`]s; see
/// [`crate::KernelBuilder::semaphore_grid_at`].
#[derive(Clone, Debug)]
pub struct SemaphoreGrid {
    pub(crate) value: Value,
    pub(crate) dims: Vec<i64>,
}

impl SemaphoreGrid {
    /// Size of each dimension.
    pub fn dims(&self) -> &[i64] {
        &self.dims
    }
}

/// An array of scratch [`Semaphore`]s; see [`crate::KernelBuilder::semaphore_at`].
#[derive(Clone, Copy, Debug)]
pub struct Semaphores {
    pub(crate) value: Value,
    pub(crate) len: i64,
}

impl Semaphores {
    /// Number of semaphores.
    pub fn len(&self) -> i64 {
        self.len
    }

    /// Whether the array is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// An array in SMEM, the scalar memory: scalar-prefetch operands, SMEM
/// outputs and SMEM scratch. Read and written one element at a time with
/// [`crate::KernelBuilder::smem_load`] and friends.
#[derive(Clone, Copy, Debug)]
pub struct SmemRef {
    pub(crate) value: Value,
    pub(crate) dtype: DType,
    pub(crate) memref_ty: TypeHandle,
}

impl SmemRef {
    /// Element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

/// An array of scratch DMA semaphores, owned by the body; see
/// [`crate::KernelBuilder::stream_in`].
#[derive(Debug)]
pub struct DmaSemaphores {
    pub(crate) value: Value,
    pub(crate) len: i64,
}

impl DmaSemaphores {
    /// Number of semaphores.
    pub fn len(&self) -> i64 {
        self.len
    }

    /// Whether the array is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Direction of a [`Dma`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direction {
    HbmToVmem,
    VmemToHbm,
}

/// A DMA in flight. It owns the VMEM buffer and the semaphore until
/// [`crate::KernelBuilder::wait`] returns them.
#[must_use = "a DMA must be waited for with KernelBuilder::wait"]
#[derive(Debug)]
pub struct Dma {
    pub(crate) buffer: VmemBuffer,
    pub(crate) semaphore: DmaSemaphore,
    // The HBM memref or slice of it, as passed to `tpu.enqueue_dma`.
    pub(crate) hbm: Value,
    // The VMEM memref as passed to `tpu.enqueue_dma`: the buffer itself, or
    // a view of it cut to the size of a dynamic HBM view.
    pub(crate) vmem: Value,
    pub(crate) direction: Direction,
    // The block the DMA was started in: it must be waited for there.
    pub(crate) block: Option<Ptr<BasicBlock>>,
}

/// A DMA between two VMEM buffers in flight. It owns both buffers and the
/// semaphore until [`crate::KernelBuilder::wait_vmem`] returns them.
#[must_use = "a DMA must be waited for with KernelBuilder::wait_vmem"]
#[derive(Debug)]
pub struct VmemDma {
    pub(crate) src: VmemBuffer,
    pub(crate) dst: VmemBuffer,
    pub(crate) semaphore: DmaSemaphore,
    // The block the DMA was started in: it must be waited for there.
    pub(crate) block: Option<Ptr<BasicBlock>>,
}

/// A DMA between a VMEM buffer and an SMEM array in flight. It owns the
/// buffer and the semaphore until [`crate::KernelBuilder::wait_smem`]
/// returns them.
#[must_use = "a DMA must be waited for with KernelBuilder::wait_smem"]
#[derive(Debug)]
pub struct SmemDma {
    pub(crate) buffer: VmemBuffer,
    pub(crate) semaphore: DmaSemaphore,
    pub(crate) smem: SmemRef,
    pub(crate) to_smem: bool,
    // The block the DMA was started in: it must be waited for there.
    pub(crate) block: Option<Ptr<BasicBlock>>,
}

/// An HBM-to-HBM DMA in flight. It owns the semaphore until
/// [`crate::KernelBuilder::wait_hbm`] returns it.
#[must_use = "a DMA must be waited for with KernelBuilder::wait_hbm"]
#[derive(Debug)]
pub struct HbmDma {
    pub(crate) semaphore: DmaSemaphore,
    pub(crate) src: Value,
    pub(crate) dst: Value,
    // The block the DMA was started in: it must be waited for there.
    pub(crate) block: Option<Ptr<BasicBlock>>,
}

/// Options of a DMA (Kiln's `AsyncCopyOptions`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaOptions {
    /// Queue the DMA is issued on: 0 (default) or 1.
    pub priority: i32,
}

/// A vector value (Kiln's `Tile`, a `jax.Array` inside a Pallas kernel).
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub(crate) value: Value,
    pub(crate) dtype: DType,
    // Uniqued by pliron: equal handles mean equal shapes and element types.
    pub(crate) ty: TypeHandle,
}

impl Tile {
    /// Element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

/// A vector of booleans, from [`crate::KernelBuilder::compare_tiles`]; the
/// condition of [`crate::KernelBuilder::select_tiles`].
#[derive(Clone, Copy, Debug)]
pub struct Mask {
    pub(crate) value: Value,
    // Vector of `i1`, uniqued: equal handles mean equal shapes.
    pub(crate) ty: TypeHandle,
}

/// An `i32` scalar, such as a grid index.
#[derive(Clone, Copy, Debug)]
pub struct Scalar {
    pub(crate) value: Value,
}

/// An `f32` scalar, such as an element read from SMEM.
#[derive(Clone, Copy, Debug)]
pub struct FloatScalar {
    pub(crate) value: Value,
}

/// A `u32` scalar: the same 32 bits as an `i32`, read as unsigned by division,
/// remainder, shifts, comparisons, minimum and maximum.
#[derive(Clone, Copy, Debug)]
pub struct UScalar {
    pub(crate) value: Value,
}

/// A boolean (`i1`) scalar, the condition of [`crate::KernelBuilder::when`].
#[derive(Clone, Copy, Debug)]
pub struct Pred {
    pub(crate) value: Value,
}

/// A scalar operand: a [`Scalar`] or an `i32` constant.
#[derive(Clone, Copy, Debug)]
pub enum ScalarArg {
    /// A value of the kernel.
    Value(Scalar),
    /// A constant, materialized where it is used.
    Const(i32),
}

impl From<Scalar> for ScalarArg {
    fn from(value: Scalar) -> Self {
        ScalarArg::Value(value)
    }
}

impl From<i32> for ScalarArg {
    fn from(value: i32) -> Self {
        ScalarArg::Const(value)
    }
}

/// Values carried across iterations of [`crate::KernelBuilder::fori_loop`]:
/// a [`Tile`], a [`Scalar`], a [`FloatScalar`], a [`UScalar`], a [`Carried`],
/// `()`, a tuple of up to three of them, or a `Vec` of one of them.
pub trait Carry: Sized + private_carry::Sealed {
    #[doc(hidden)]
    fn values(&self) -> Vec<Value>;
    #[doc(hidden)]
    fn rebuild(&self, values: &mut dyn Iterator<Item = Value>) -> Self;
}

mod private_carry {
    pub trait Sealed {}
    impl Sealed for super::Tile {}
    impl Sealed for super::Scalar {}
    impl Sealed for super::FloatScalar {}
    impl Sealed for super::UScalar {}
    impl Sealed for super::Carried {}
    impl Sealed for () {}
    impl<T: Sealed> Sealed for Vec<T> {}
    impl<A: Sealed, B: Sealed> Sealed for (A, B) {}
    impl<A: Sealed, B: Sealed, C: Sealed> Sealed for (A, B, C) {}
}

impl Carry for Tile {
    fn values(&self) -> Vec<Value> {
        vec![self.value]
    }

    fn rebuild(&self, values: &mut dyn Iterator<Item = Value>) -> Self {
        Tile { value: values.next().unwrap_or(self.value), ..*self }
    }
}

/// Implements [`Carry`] for scalars, which are one value.
macro_rules! scalar_carry {
    ($($scalar:ident),+) => {$(
        impl Carry for $scalar {
            fn values(&self) -> Vec<Value> {
                vec![self.value]
            }

            fn rebuild(&self, values: &mut dyn Iterator<Item = Value>) -> Self {
                $scalar { value: values.next().unwrap_or(self.value) }
            }
        }
    )+};
}
scalar_carry!(Scalar, FloatScalar, UScalar);

/// A carried value whose kind a front end knows only when it builds the
/// kernel, so that it can carry a list of them (a `Vec<Carried>`).
#[derive(Clone, Copy, Debug)]
pub enum Carried {
    /// A tile.
    Tile(Tile),
    /// An `i32` scalar.
    Scalar(Scalar),
    /// An `f32` scalar.
    Float(FloatScalar),
    /// A `u32` scalar.
    Unsigned(UScalar),
}

impl Carry for Carried {
    fn values(&self) -> Vec<Value> {
        match self {
            Carried::Tile(v) => v.values(),
            Carried::Scalar(v) => v.values(),
            Carried::Float(v) => v.values(),
            Carried::Unsigned(v) => v.values(),
        }
    }

    fn rebuild(&self, values: &mut dyn Iterator<Item = Value>) -> Self {
        match self {
            Carried::Tile(v) => Carried::Tile(v.rebuild(values)),
            Carried::Scalar(v) => Carried::Scalar(v.rebuild(values)),
            Carried::Float(v) => Carried::Float(v.rebuild(values)),
            Carried::Unsigned(v) => Carried::Unsigned(v.rebuild(values)),
        }
    }
}

impl<T: Carry> Carry for Vec<T> {
    fn values(&self) -> Vec<Value> {
        self.iter().flat_map(Carry::values).collect()
    }

    fn rebuild(&self, values: &mut dyn Iterator<Item = Value>) -> Self {
        self.iter().map(|v| v.rebuild(values)).collect()
    }
}

impl Carry for () {
    fn values(&self) -> Vec<Value> {
        Vec::new()
    }

    fn rebuild(&self, _values: &mut dyn Iterator<Item = Value>) -> Self {}
}

impl<A: Carry, B: Carry> Carry for (A, B) {
    fn values(&self) -> Vec<Value> {
        let mut out = self.0.values();
        out.extend(self.1.values());
        out
    }

    fn rebuild(&self, values: &mut dyn Iterator<Item = Value>) -> Self {
        let a = self.0.rebuild(values);
        (a, self.1.rebuild(values))
    }
}

impl<A: Carry, B: Carry, C: Carry> Carry for (A, B, C) {
    fn values(&self) -> Vec<Value> {
        let mut out = self.0.values();
        out.extend(self.1.values());
        out.extend(self.2.values());
        out
    }

    fn rebuild(&self, values: &mut dyn Iterator<Item = Value>) -> Self {
        let a = self.0.rebuild(values);
        let b = self.1.rebuild(values);
        (a, b, self.2.rebuild(values))
    }
}
