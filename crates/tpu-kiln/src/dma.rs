//! DMAs: HBM operands, scratch VMEM buffers and semaphores, and the copies between them.
//!
//! A DMA in flight borrows its buffer and its semaphore (`&mut`) until [`Dma::wait`] gives
//! them back, so Rust refuses to read the buffer or reuse the semaphore meanwhile; one that is
//! dropped without a wait leaves them taken (the next use reports `InFlight`) and is reported
//! with the line that started it (reported only when nothing else failed first). A DMA token
//! remembers the region that started it: waiting for it in another one is refused with the line
//! of the wait (`DmaScope`), and `tpu-kernel` refuses an unbalanced count as well
//! (`DmaCrossesRegion`).
//! `formal/DmaLoop.lean` and `DmaLoop.tla` model the schedule of those that overlap.
//!
//! `Dma::wait` gives a [`Filled`], the buffer read right after the wait (`buf.copy_in(src, sem)
//! .wait().load()`); `VmemBuf::fetch` and `write_back` are a copy and its wait in one call, and
//! a tuple of DMAs is waited for in tuple order ([`WaitAll`]). They record the operations the
//! separate calls record, in the same order. `formal/DmaSugar.lean` and `DmaSugar.tla` model
//! them.

use std::marker::PhantomData;
use std::panic::Location;

use tpu_kernel::{
    Args, DmaOptions, DmaSemaphore, DmaSemaphoreGrid, HbmDma, HbmRef, Ix, SmemDma, VmemBuffer,
    VmemDma,
};

use crate::cx::{KilnError, Kx};
use crate::kind::{Data, Int};
use crate::mem::{Dim, lower_window};
use crate::scalar::{Scalar, ScalarKind, Smem};
use crate::tile::{Tile, check_rank};

/// An input or output left in HBM: only DMAs read and write it.
#[derive(Clone, Copy)]
pub struct Hbm<'c, const D: usize, K: Data> {
    kx: Kx<'c>,
    handle: HbmRef,
    kind: PhantomData<K>,
}

/// A part of an HBM operand (or all of it), the source or target of a DMA.
#[derive(Clone)]
pub struct HbmView<'c, const D: usize, K: Data> {
    kx: Kx<'c>,
    view: Option<tpu_kernel::HbmView>,
    /// The scope the view was made in: the positions it holds may be values of that region.
    scope: u32,
    kind: PhantomData<K>,
}

/// A scratch buffer in VMEM, filled and emptied by DMAs.
pub struct VmemBuf<'c, const D: usize, K: Data> {
    kx: Kx<'c>,
    buffer: Option<VmemBuffer>,
    dtype: tpu_types::DType,
    /// The scope that holds the buffer: a `run_scoped` buffer is usable inside it only.
    scope: u32,
    kind: PhantomData<K>,
}

/// A scratch DMA semaphore.
pub struct DmaSem<'c> {
    kx: Kx<'c>,
    pub(crate) semaphore: Option<DmaSemaphore>,
    scope: u32,
}

impl<'c> DmaSem<'c> {
    /// Takes the semaphore for a DMA if its scope is open.
    #[track_caller]
    pub(crate) fn take_held(&mut self) -> Option<DmaSemaphore> {
        if self.kx.check_open(self.scope) { self.semaphore.take() } else { None }
    }

    /// The context the semaphore was taken in.
    pub fn kx(&self) -> Kx<'c> {
        self.kx
    }
}

impl<'c, const D: usize, K: Data> Hbm<'c, D, K> {
    /// The context the operand was opened in.
    pub fn kx(&self) -> Kx<'c> {
        self.kx
    }
}

impl<'c, const D: usize, K: Data> VmemBuf<'c, D, K> {
    /// The context the buffer was taken in.
    pub fn kx(&self) -> Kx<'c> {
        self.kx
    }
}

impl<'c, const D: usize, K: Data> HbmView<'c, D, K> {
    /// The `tpu-kernel` view, for a stream's source; `None` once an operation was refused.
    #[track_caller]
    pub(crate) fn raw(&self) -> Option<tpu_kernel::HbmView> {
        if self.kx.check_open(self.scope) { self.view.clone() } else { None }
    }

    /// The context the view was made in.
    pub fn kx(&self) -> Kx<'c> {
        self.kx
    }
}

impl<'c> Kx<'c> {
    /// Input `index` of the kernel, left in HBM, of kind `K` and rank `D`.
    #[track_caller]
    pub fn hbm_input<const D: usize, K: Data>(
        self,
        args: &Args,
        index: usize,
    ) -> Result<Hbm<'c, D, K>, KilnError> {
        self.hbm(args.hbm_input(index)?, index)
    }

    /// Output `index` of the kernel, left in HBM.
    #[track_caller]
    pub fn hbm_output<const D: usize, K: Data>(
        self,
        args: &Args,
        index: usize,
    ) -> Result<Hbm<'c, D, K>, KilnError> {
        self.hbm(args.hbm_output(index)?, index)
    }

    #[track_caller]
    fn hbm<const D: usize, K: Data>(
        self,
        handle: HbmRef,
        index: usize,
    ) -> Result<Hbm<'c, D, K>, KilnError> {
        if !K::admits(handle.dtype()) {
            return Err(KilnError::Declared {
                index,
                expected: K::NAME,
                actual: handle.dtype(),
                location: Location::caller(),
            });
        }
        if handle.rank() != D {
            return Err(KilnError::Kernel(tpu_kernel::KernelError::Shape(format!(
                "operand {index} has {} dimensions, not {D}",
                handle.rank()
            ))));
        }
        Ok(Hbm { kx: self, handle, kind: PhantomData })
    }

    /// Types an HBM operand of `tpu-kernel`: the way a typed function receives the operands of
    /// raw code. Its kind and rank must be `K` and `D`.
    #[track_caller]
    pub fn wrap_hbm<const D: usize, K: Data>(self, handle: HbmRef) -> Hbm<'c, D, K> {
        match self.hbm::<D, K>(handle, 0) {
            Ok(hbm) => hbm,
            Err(error) => {
                self.fail(error);
                Hbm { kx: self, handle, kind: PhantomData }
            }
        }
    }

    /// Types a scratch VMEM buffer of `tpu-kernel`, of kind `K`.
    #[track_caller]
    pub fn wrap_buffer<const D: usize, K: Data>(self, buffer: VmemBuffer) -> VmemBuf<'c, D, K> {
        let location = Location::caller();
        if !K::admits(buffer.dtype()) {
            self.fail(KilnError::Declared {
                index: 0,
                expected: K::NAME,
                actual: buffer.dtype(),
                location,
            });
        }
        let dtype = buffer.dtype();
        VmemBuf { kx: self, buffer: Some(buffer), dtype, scope: self.scope(), kind: PhantomData }
    }

    /// Types a scratch DMA semaphore of `tpu-kernel`.
    pub fn wrap_semaphore(self, semaphore: DmaSemaphore) -> DmaSem<'c> {
        DmaSem { kx: self, semaphore: Some(semaphore), scope: self.scope() }
    }

    /// Scratch VMEM buffer `index` (taken once), of kind `K` and rank `D`.
    #[track_caller]
    pub fn scratch_vmem<const D: usize, K: Data>(
        self,
        args: &mut Args,
        index: usize,
    ) -> Result<VmemBuf<'c, D, K>, KilnError> {
        let buffer = args.take_vmem(index)?;
        if !K::admits(buffer.dtype()) {
            return Err(KilnError::Declared {
                index,
                expected: K::NAME,
                actual: buffer.dtype(),
                location: Location::caller(),
            });
        }
        let dtype = buffer.dtype();
        Ok(VmemBuf {
            kx: self,
            buffer: Some(buffer),
            dtype,
            scope: self.scope(),
            kind: PhantomData,
        })
    }

    /// Scratch DMA semaphore `index` (taken once).
    #[track_caller]
    pub fn dma_semaphore(self, args: &mut Args, index: usize) -> Result<DmaSem<'c>, KilnError> {
        Ok(DmaSem { kx: self, semaphore: Some(args.take_semaphore(index)?), scope: self.scope() })
    }
}

impl<'c, const D: usize, K: Data> Hbm<'c, D, K> {
    /// The size of dimension `axis`, a value of the kernel when the array has a run-time size
    /// there (`memref.dim`).
    #[track_caller]
    pub fn dim(&self, axis: usize) -> Scalar<'c, Int> {
        let handle = self.handle;
        let raw = self.kx.emit(|b| b.dim(&handle.at([]), axis));
        Scalar::device(self.kx, raw)
    }

    /// All of the operand, as the source or target of a DMA.
    pub fn all(&self) -> HbmView<'c, D, K> {
        HbmView { kx: self.kx, view: Some(self.handle.into()), scope: 0, kind: PhantomData }
    }

    /// A part of the operand (`x_hbm.at[index]`); the part has `E` dimensions (a position along
    /// a dimension drops it).
    #[track_caller]
    pub fn view<const E: usize, I: Into<Dim<'c>>>(
        &self,
        index: impl IntoIterator<Item = I>,
    ) -> HbmView<'c, E, K> {
        let view = match lower_window(index) {
            Some(index) => {
                let dropped = index.iter().filter(|ix| matches!(ix, Ix::At(_))).count();
                if D - dropped.min(D) == E {
                    Some(self.handle.at(index))
                } else {
                    self.kx.emit::<()>(|_| {
                        Err(tpu_kernel::KernelError::Shape(format!(
                            "a part with {dropped} positions of a {D}-dimensional operand has \
                             {} dimensions, not {E}",
                            D.saturating_sub(dropped)
                        )))
                    });
                    None
                }
            }
            None => None,
        };
        HbmView { kx: self.kx, view, scope: self.kx.scope(), kind: PhantomData }
    }
}

impl<'c, const D: usize, K: Data> From<Hbm<'c, D, K>> for HbmView<'c, D, K> {
    fn from(hbm: Hbm<'c, D, K>) -> Self {
        hbm.all()
    }
}

impl<'c, const D: usize, K: Data> VmemBuf<'c, D, K> {
    /// The buffer, when it is here: not owned by a DMA, and its scope is open.
    #[track_caller]
    fn held(&self) -> Option<&VmemBuffer> {
        if self.kx.check_open(self.scope) { self.buffer.as_ref() } else { None }
    }

    /// Takes the buffer for a DMA, under the same conditions as [`Self::held`].
    #[track_caller]
    fn take_held(&mut self) -> Option<VmemBuffer> {
        if self.kx.check_open(self.scope) { self.buffer.take() } else { None }
    }

    /// The dtype of the buffer.
    pub fn dtype(&self) -> tpu_types::DType {
        self.dtype
    }

    /// The `tpu-kernel` buffer, for raw code; `None` while a DMA owns it.
    pub fn as_raw(&self) -> Option<&VmemBuffer> {
        self.held()
    }

    /// The whole buffer as a tile.
    #[track_caller]
    pub fn load(&self) -> Tile<'c, D, K> {
        let raw = match self.held() {
            Some(buffer) => self.kx.emit(|b| {
                let tile = b.load(buffer)?;
                check_rank::<D>(b, tile, "load")
            }),
            None => self.in_flight(),
        };
        Tile::wrap(self.kx, raw)
    }

    /// A part of the buffer (`buf.at[index]`) as a tile; the part keeps all `D` dimensions.
    #[track_caller]
    pub fn load_at<I: Into<Dim<'c>>>(&self, index: impl IntoIterator<Item = I>) -> Tile<'c, D, K> {
        let raw = match (self.held(), lower_window(index)) {
            (Some(buffer), Some(index)) => {
                let part = buffer.at(index);
                self.kx.emit(|b| {
                    let tile = b.load(&part)?;
                    check_rank::<D>(b, tile, "load_at")
                })
            }
            (None, _) => self.in_flight(),
            _ => None,
        };
        Tile::wrap(self.kx, raw)
    }

    /// Stores `tile` into a part of the buffer; the part keeps all `D` dimensions.
    #[track_caller]
    pub fn store_at<I: Into<Dim<'c>>>(
        &self,
        index: impl IntoIterator<Item = I>,
        tile: Tile<'c, D, K>,
    ) {
        match (self.held(), lower_window(index), tile.live()) {
            (Some(buffer), Some(index), Some(raw)) => {
                let part = buffer.at(index);
                self.kx.emit(|b| b.store(&part, raw));
            }
            (None, _, _) => {
                self.in_flight::<()>();
            }
            _ => {}
        }
    }

    /// A tile of zeros of the buffer's shape.
    #[track_caller]
    pub fn zeros(&self) -> Tile<'c, D, K> {
        let raw = match self.held() {
            Some(buffer) => self.kx.emit(|b| b.zeros_like(buffer)),
            None => self.in_flight(),
        };
        Tile::wrap(self.kx, raw)
    }

    /// Stores `tile` into the buffer.
    #[track_caller]
    pub fn store(&self, tile: Tile<'c, D, K>) {
        match (self.held(), tile.live()) {
            (Some(buffer), Some(raw)) => {
                self.kx.emit(|b| b.store(buffer, raw));
            }
            (None, _) => {
                self.in_flight::<()>();
            }
            _ => {}
        }
    }

    #[track_caller]
    fn in_flight<R>(&self) -> Option<R> {
        self.kx.fail(KilnError::InFlight { location: Location::caller() });
        None
    }

    /// Copies a part of the buffer into `target` (HBM) and waits for the copy (`sync_copy`).
    #[track_caller]
    pub fn sync_copy_out_part<I: Into<Dim<'c>>, const E: usize>(
        &self,
        index: impl IntoIterator<Item = I>,
        target: &HbmView<'c, E, K>,
    ) {
        match (self.held(), lower_window(index), target.raw()) {
            (Some(buffer), Some(index), Some(view)) => {
                let part = buffer.at(index);
                self.kx.emit(|b| b.sync_copy_out(&part, view));
            }
            (None, _, _) => {
                self.in_flight::<()>();
            }
            _ => {}
        }
    }

    /// Copies `source` (HBM) into the buffer and waits for the copy (`sync_copy`).
    #[track_caller]
    pub fn sync_copy_in(&self, source: &HbmView<'c, D, K>) {
        match (self.held(), source.raw()) {
            (Some(buffer), Some(view)) => {
                self.kx.emit(|b| b.sync_copy_in(view, buffer));
            }
            (None, _) => {
                self.in_flight::<()>();
            }
            _ => {}
        }
    }

    /// Copies the buffer into `target` (HBM) and waits for the copy (`sync_copy`).
    #[track_caller]
    pub fn sync_copy_out(&self, target: &HbmView<'c, D, K>) {
        match (self.held(), target.raw()) {
            (Some(buffer), Some(view)) => {
                self.kx.emit(|b| b.sync_copy_out(buffer, view));
            }
            (None, _) => {
                self.in_flight::<()>();
            }
            _ => {}
        }
    }

    /// Copies `source` (HBM) into the buffer; the buffer and the semaphore are borrowed until
    /// [`Dma::wait`].
    #[track_caller]
    pub fn copy_in<'b, 's>(
        &'b mut self,
        source: &HbmView<'c, D, K>,
        semaphore: &'s mut DmaSem<'c>,
    ) -> Dma<'b, 's, 'c, D, K> {
        self.copy_in_with(source, semaphore, DmaOptions::default())
    }

    /// [`Self::copy_in`] on the queue `options` name.
    #[track_caller]
    pub fn copy_in_with<'b, 's>(
        &'b mut self,
        source: &HbmView<'c, D, K>,
        semaphore: &'s mut DmaSem<'c>,
        options: DmaOptions,
    ) -> Dma<'b, 's, 'c, D, K> {
        let at = Location::caller();
        let kx = self.kx;
        let started = match (self.take_held(), semaphore.take_held(), source.raw()) {
            (Some(buffer), Some(sem), Some(view)) => {
                kx.emit(move |b| b.copy_in_with(view, buffer, sem, options))
            }
            (buffer, sem, _) => {
                // Put back what was not used; an operation was refused or a DMA is in flight.
                self.buffer = buffer;
                semaphore.semaphore = sem;
                if self.buffer.is_none() || semaphore.semaphore.is_none() {
                    kx.fail(KilnError::InFlight { location: at });
                }
                None
            }
        };
        Dma { pending: Pending { kx, started, at }, buffer: self, semaphore, scope: kx.scope() }
    }

    /// Copies the buffer into `target` (HBM); the buffer and the semaphore are borrowed until
    /// [`Dma::wait`].
    #[track_caller]
    pub fn copy_out<'b, 's>(
        &'b mut self,
        target: &HbmView<'c, D, K>,
        semaphore: &'s mut DmaSem<'c>,
    ) -> Dma<'b, 's, 'c, D, K> {
        self.copy_out_with(target, semaphore, DmaOptions::default())
    }

    /// [`Self::copy_out`] on the queue `options` name.
    #[track_caller]
    pub fn copy_out_with<'b, 's>(
        &'b mut self,
        target: &HbmView<'c, D, K>,
        semaphore: &'s mut DmaSem<'c>,
        options: DmaOptions,
    ) -> Dma<'b, 's, 'c, D, K> {
        let at = Location::caller();
        let kx = self.kx;
        let started = match (self.take_held(), semaphore.take_held(), target.raw()) {
            (Some(buffer), Some(sem), Some(view)) => {
                kx.emit(move |b| b.copy_out_with(buffer, view, sem, options))
            }
            (buffer, sem, _) => {
                self.buffer = buffer;
                semaphore.semaphore = sem;
                if self.buffer.is_none() || semaphore.semaphore.is_none() {
                    kx.fail(KilnError::InFlight { location: at });
                }
                None
            }
        };
        Dma { pending: Pending { kx, started, at }, buffer: self, semaphore, scope: kx.scope() }
    }

    /// Copies `source` (HBM) into the buffer and waits for the copy: [`Self::copy_in`] then
    /// [`Dma::wait`], the same operations in the same order (not `sync_copy_in`, which scopes
    /// a semaphore of its own). The result reads the filled buffer.
    #[track_caller]
    pub fn fetch<'b>(
        &'b mut self,
        source: &HbmView<'c, D, K>,
        semaphore: &mut DmaSem<'c>,
    ) -> Filled<'b, 'c, D, K> {
        self.copy_in(source, semaphore).wait()
    }

    /// [`Self::fetch`] on the queue `options` name.
    #[track_caller]
    pub fn fetch_with<'b>(
        &'b mut self,
        source: &HbmView<'c, D, K>,
        semaphore: &mut DmaSem<'c>,
        options: DmaOptions,
    ) -> Filled<'b, 'c, D, K> {
        self.copy_in_with(source, semaphore, options).wait()
    }

    /// Copies the buffer into `target` (HBM) and waits for the copy: [`Self::copy_out`] then
    /// [`Dma::wait`].
    #[track_caller]
    pub fn write_back<'b>(
        &'b mut self,
        target: &HbmView<'c, D, K>,
        semaphore: &mut DmaSem<'c>,
    ) -> Filled<'b, 'c, D, K> {
        self.copy_out(target, semaphore).wait()
    }
}

/// A copy between HBM and a VMEM buffer in flight.
#[must_use = "a DMA must be waited for with `Dma::wait`"]
pub struct Dma<'b, 's, 'c, const D: usize, K: Data> {
    pending: Pending<'c>,
    buffer: &'b mut VmemBuf<'c, D, K>,
    semaphore: &'s mut DmaSem<'c>,
    /// The region that started it: `wait` must be in the same one.
    scope: u32,
}

/// The copy `tpu-kernel` started, reported when dropped without a wait.
struct Pending<'c> {
    kx: Kx<'c>,
    started: Option<tpu_kernel::Dma>,
    at: &'static Location<'static>,
}

impl<'b, 's, 'c, const D: usize, K: Data> Dma<'b, 's, 'c, D, K> {
    /// Waits for the copy; the semaphore can be used again at once, the buffer through the
    /// result, which borrows it (starting another copy on the buffer ends the result).
    #[track_caller]
    pub fn wait(self) -> Filled<'b, 'c, D, K> {
        let Dma { mut pending, buffer, semaphore, scope } = self;
        let kx = pending.kx;
        if kx.scope() != scope {
            kx.fail(KilnError::DmaScope { started: pending.at, waited: Location::caller() });
        } else if let Some(dma) = pending.started.take()
            && let Some((raw, sem)) = kx.emit(|b| Ok(b.wait(dma)))
        {
            buffer.buffer = Some(raw);
            semaphore.semaphore = Some(sem);
        }
        Filled { buffer, scope: kx.scope() }
    }
}

impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if self.started.is_some() {
            self.kx.fail_late(KilnError::Unawaited { location: self.at });
        }
    }
}

/// A buffer after the wait of the copy that filled it (or emptied it): the only value that
/// reads it right after, and it borrows the buffer, so a new copy on the buffer ends it and a
/// tile of an older fill cannot be read through it. It is not `Copy`, and its wait's region
/// must still be open when it is read.
///
/// ```
/// # use tpu_kernel::{Kernel, OperandSpec, ScratchSpec};
/// # use tpu_kiln::{Float, build};
/// # use tpu_types::spec;
/// # let def = Kernel::builder("fetch")
/// #     .input(OperandSpec::hbm(spec::f32([8, 128])))
/// #     .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
/// #     .scratch(ScratchSpec::DmaSemaphore);
/// # build(def, |kx, args| {
/// #     let input = kx.hbm_input::<2, Float>(args, 0)?;
/// #     let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
/// #     let mut sem = kx.dma_semaphore(args, 1)?;
/// let first = buffer.fetch(&input.all(), &mut sem).load(); // the tile of the first fill
/// let second = buffer.fetch(&input.all(), &mut sem).load();
/// # let _ = (first, second);
/// #     Ok(())
/// # }).unwrap();
/// ```
///
/// Reading through a witness after another copy started on the buffer does not compile:
///
/// ```compile_fail,E0499
/// # use tpu_kernel::{Kernel, OperandSpec, ScratchSpec};
/// # use tpu_kiln::{Float, build};
/// # use tpu_types::spec;
/// # let def = Kernel::builder("fetch")
/// #     .input(OperandSpec::hbm(spec::f32([8, 128])))
/// #     .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
/// #     .scratch(ScratchSpec::DmaSemaphore);
/// # build(def, |kx, args| {
/// #     let input = kx.hbm_input::<2, Float>(args, 0)?;
/// #     let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
/// #     let mut sem = kx.dma_semaphore(args, 1)?;
/// let old = buffer.fetch(&input.all(), &mut sem);
/// let new = buffer.fetch(&input.all(), &mut sem); // the buffer is still borrowed by `old`
/// let stale = old.load();
/// # let _ = (new, stale);
/// #     Ok(())
/// # }).unwrap();
/// ```
pub struct Filled<'b, 'c, const D: usize, K: Data> {
    buffer: &'b mut VmemBuf<'c, D, K>,
    /// The region of the wait.
    scope: u32,
}

impl<'b, 'c, const D: usize, K: Data> Filled<'b, 'c, D, K> {
    #[track_caller]
    fn open(&self) -> bool {
        self.buffer.kx.check_open(self.scope)
    }

    /// The whole buffer as a tile.
    #[track_caller]
    pub fn load(&self) -> Tile<'c, D, K> {
        if self.open() { self.buffer.load() } else { Tile::wrap(self.buffer.kx, None) }
    }

    /// A part of the buffer as a tile; the part keeps all `D` dimensions.
    #[track_caller]
    pub fn load_at<I: Into<Dim<'c>>>(&self, index: impl IntoIterator<Item = I>) -> Tile<'c, D, K> {
        if self.open() { self.buffer.load_at(index) } else { Tile::wrap(self.buffer.kx, None) }
    }

    /// Stores `tile` into the buffer.
    #[track_caller]
    pub fn store(&self, tile: Tile<'c, D, K>) {
        if self.open() {
            self.buffer.store(tile);
        }
    }

    /// Stores `tile` into a part of the buffer; the part keeps all `D` dimensions.
    #[track_caller]
    pub fn store_at<I: Into<Dim<'c>>>(
        &self,
        index: impl IntoIterator<Item = I>,
        tile: Tile<'c, D, K>,
    ) {
        if self.open() {
            self.buffer.store_at(index, tile);
        }
    }

    /// Copies the buffer into `target` (HBM), like [`VmemBuf::copy_out`].
    #[track_caller]
    pub fn copy_out<'f, 's>(
        &'f mut self,
        target: &HbmView<'c, D, K>,
        semaphore: &'s mut DmaSem<'c>,
    ) -> Dma<'f, 's, 'c, D, K> {
        self.open();
        self.buffer.copy_out(target, semaphore)
    }
}

/// A scratch buffer with the semaphore of its DMAs: the copies take no semaphore argument, and
/// the semaphore cannot serve another buffer. The two are opened as they were apart, from the
/// same scratch indices, so the kernel records the same operations.
pub struct DmaBuf<'c, const D: usize, K: Data> {
    buffer: VmemBuf<'c, D, K>,
    semaphore: DmaSem<'c>,
}

impl<'c> Kx<'c> {
    /// Scratch VMEM buffer `buffer` and scratch DMA semaphore `semaphore`, as one value.
    #[track_caller]
    pub fn dma_buf<const D: usize, K: Data>(
        self,
        args: &mut Args,
        buffer: usize,
        semaphore: usize,
    ) -> Result<DmaBuf<'c, D, K>, KilnError> {
        Ok(DmaBuf::new(self.scratch_vmem(args, buffer)?, self.dma_semaphore(args, semaphore)?))
    }
}

impl<'c, const D: usize, K: Data> DmaBuf<'c, D, K> {
    /// Pairs a buffer with the semaphore of its DMAs.
    pub fn new(buffer: VmemBuf<'c, D, K>, semaphore: DmaSem<'c>) -> Self {
        DmaBuf { buffer, semaphore }
    }

    /// The buffer and the semaphore, for a call that takes both.
    pub fn parts(&mut self) -> (&mut VmemBuf<'c, D, K>, &mut DmaSem<'c>) {
        (&mut self.buffer, &mut self.semaphore)
    }

    /// Copies `source` (HBM) into the buffer; both are borrowed until [`Dma::wait`].
    #[track_caller]
    pub fn copy_in<'b>(&'b mut self, source: &HbmView<'c, D, K>) -> Dma<'b, 'b, 'c, D, K> {
        self.buffer.copy_in(source, &mut self.semaphore)
    }

    /// [`Self::copy_in`] on the queue `options` name.
    #[track_caller]
    pub fn copy_in_with<'b>(
        &'b mut self,
        source: &HbmView<'c, D, K>,
        options: DmaOptions,
    ) -> Dma<'b, 'b, 'c, D, K> {
        self.buffer.copy_in_with(source, &mut self.semaphore, options)
    }

    /// Copies the buffer into `target` (HBM); both are borrowed until [`Dma::wait`].
    #[track_caller]
    pub fn copy_out<'b>(&'b mut self, target: &HbmView<'c, D, K>) -> Dma<'b, 'b, 'c, D, K> {
        self.buffer.copy_out(target, &mut self.semaphore)
    }

    /// [`Self::copy_out`] on the queue `options` name.
    #[track_caller]
    pub fn copy_out_with<'b>(
        &'b mut self,
        target: &HbmView<'c, D, K>,
        options: DmaOptions,
    ) -> Dma<'b, 'b, 'c, D, K> {
        self.buffer.copy_out_with(target, &mut self.semaphore, options)
    }

    /// [`VmemBuf::fetch`]: a copy into the buffer and its wait.
    #[track_caller]
    pub fn fetch<'b>(&'b mut self, source: &HbmView<'c, D, K>) -> Filled<'b, 'c, D, K> {
        self.buffer.fetch(source, &mut self.semaphore)
    }

    /// [`VmemBuf::write_back`]: a copy out of the buffer and its wait.
    #[track_caller]
    pub fn write_back<'b>(&'b mut self, target: &HbmView<'c, D, K>) -> Filled<'b, 'c, D, K> {
        self.buffer.write_back(target, &mut self.semaphore)
    }
}

/// Reads and writes of the buffer (`load`, `store`, `load_at`...); the copies are the methods
/// of [`DmaBuf`] itself.
impl<'c, const D: usize, K: Data> std::ops::Deref for DmaBuf<'c, D, K> {
    type Target = VmemBuf<'c, D, K>;

    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

/// Tuples of DMAs in flight, waited for in tuple order. The tuple is built in order too, so the
/// copies start and are waited for in the order they are written, as separate calls would; the
/// results are given after the last wait.
pub trait WaitAll {
    /// What the waits give.
    type Filled;

    /// Waits for each DMA in order.
    fn wait(self) -> Self::Filled;
}

impl<'b0, 's0, 'b1, 's1, 'c, const D0: usize, K0: Data, const D1: usize, K1: Data> WaitAll
    for (Dma<'b0, 's0, 'c, D0, K0>, Dma<'b1, 's1, 'c, D1, K1>)
{
    type Filled = (Filled<'b0, 'c, D0, K0>, Filled<'b1, 'c, D1, K1>);

    #[track_caller]
    fn wait(self) -> Self::Filled {
        (self.0.wait(), self.1.wait())
    }
}

impl<
    'b0,
    's0,
    'b1,
    's1,
    'b2,
    's2,
    'c,
    const D0: usize,
    K0: Data,
    const D1: usize,
    K1: Data,
    const D2: usize,
    K2: Data,
> WaitAll for (Dma<'b0, 's0, 'c, D0, K0>, Dma<'b1, 's1, 'c, D1, K1>, Dma<'b2, 's2, 'c, D2, K2>)
{
    type Filled = (Filled<'b0, 'c, D0, K0>, Filled<'b1, 'c, D1, K1>, Filled<'b2, 'c, D2, K2>);

    #[track_caller]
    fn wait(self) -> Self::Filled {
        (self.0.wait(), self.1.wait(), self.2.wait())
    }
}

impl<'c, const D: usize, K: Data> HbmView<'c, D, K> {
    /// Copies this part of HBM into `target`, a part of the same shape and kind, without going
    /// through VMEM. The semaphore is borrowed until [`HbmCopy::wait`].
    #[track_caller]
    pub fn copy_to<'b>(
        &self,
        target: &HbmView<'c, D, K>,
        semaphore: &'b mut DmaSem<'c>,
    ) -> HbmCopy<'b, 'c> {
        self.copy_to_with(target, semaphore, DmaOptions::default())
    }

    /// [`Self::copy_to`] on the queue `options` name.
    #[track_caller]
    pub fn copy_to_with<'b>(
        &self,
        target: &HbmView<'c, D, K>,
        semaphore: &'b mut DmaSem<'c>,
        options: DmaOptions,
    ) -> HbmCopy<'b, 'c> {
        let at = Location::caller();
        let kx = self.kx;
        let started = match (semaphore.take_held(), self.raw(), target.raw()) {
            (Some(sem), Some(source), Some(target)) => {
                kx.emit(move |b| b.copy_hbm_with(source, target, sem, options))
            }
            (sem, _, _) => {
                semaphore.semaphore = sem;
                if semaphore.semaphore.is_none() {
                    kx.fail(KilnError::InFlight { location: at });
                }
                None
            }
        };
        HbmCopy { kx, semaphore, started, at, scope: kx.scope() }
    }
}

/// A copy between two parts of HBM in flight.
#[must_use = "a DMA must be waited for with `HbmCopy::wait`"]
pub struct HbmCopy<'b, 'c> {
    kx: Kx<'c>,
    semaphore: &'b mut DmaSem<'c>,
    started: Option<HbmDma>,
    at: &'static Location<'static>,
    scope: u32,
}

impl HbmCopy<'_, '_> {
    /// Waits for the copy; the semaphore can be used again.
    #[track_caller]
    pub fn wait(mut self) {
        if self.kx.scope() != self.scope {
            self.kx.fail(KilnError::DmaScope { started: self.at, waited: Location::caller() });
            return;
        }
        if let Some(dma) = self.started.take()
            && let Some(semaphore) = self.kx.emit(|b| Ok(b.wait_hbm(dma)))
        {
            self.semaphore.semaphore = Some(semaphore);
        }
    }
}

impl Drop for HbmCopy<'_, '_> {
    fn drop(&mut self) {
        if self.started.is_some() {
            self.kx.fail_late(KilnError::Unawaited { location: self.at });
        }
    }
}

/// A copy between two VMEM buffers in flight.
#[must_use = "a DMA must be waited for with `VmemCopy::wait`"]
pub struct VmemCopy<'b, 'c, const D: usize, K: Data> {
    kx: Kx<'c>,
    source: &'b mut VmemBuf<'c, D, K>,
    target: &'b mut VmemBuf<'c, D, K>,
    semaphore: &'b mut DmaSem<'c>,
    started: Option<VmemDma>,
    at: &'static Location<'static>,
    scope: u32,
}

impl<'c, const D: usize, K: Data> VmemBuf<'c, D, K> {
    /// Copies this buffer into `target`, of the same shape; both and the semaphore are borrowed
    /// until [`VmemCopy::wait`].
    #[track_caller]
    pub fn copy_to<'b>(
        &'b mut self,
        target: &'b mut VmemBuf<'c, D, K>,
        semaphore: &'b mut DmaSem<'c>,
    ) -> VmemCopy<'b, 'c, D, K> {
        let at = Location::caller();
        let kx = self.kx;
        let started = match (self.take_held(), target.take_held(), semaphore.take_held()) {
            (Some(source), Some(destination), Some(sem)) => {
                kx.emit(move |b| b.copy_vmem(source, destination, sem))
            }
            (source, destination, sem) => {
                self.buffer = source;
                target.buffer = destination;
                semaphore.semaphore = sem;
                kx.fail(KilnError::InFlight { location: at });
                None
            }
        };
        VmemCopy { kx, source: self, target, semaphore, started, at, scope: kx.scope() }
    }

    /// Copies this buffer into the SMEM array `target`, of the same shape; the buffer and the
    /// semaphore are borrowed until [`SmemCopy::wait`].
    #[track_caller]
    pub fn copy_to_smem<'b>(
        &'b mut self,
        target: &Smem<'c, D, K>,
        semaphore: &'b mut DmaSem<'c>,
    ) -> SmemCopy<'b, 'c, D, K>
    where
        K: ScalarKind,
    {
        let at = Location::caller();
        let kx = self.kx;
        let started = match (self.take_held(), semaphore.take_held()) {
            (Some(source), Some(sem)) => {
                let handle = target.raw();
                kx.emit(move |b| b.copy_to_smem(source, &handle, sem))
            }
            (source, sem) => {
                self.buffer = source;
                semaphore.semaphore = sem;
                kx.fail(KilnError::InFlight { location: at });
                None
            }
        };
        SmemCopy { kx, buffer: self, semaphore, started, at, scope: kx.scope() }
    }

    /// Copies the SMEM array `source` into this buffer, of the same shape.
    #[track_caller]
    pub fn copy_from_smem<'b>(
        &'b mut self,
        source: &Smem<'c, D, K>,
        semaphore: &'b mut DmaSem<'c>,
    ) -> SmemCopy<'b, 'c, D, K>
    where
        K: ScalarKind,
    {
        let at = Location::caller();
        let kx = self.kx;
        let started = match (self.take_held(), semaphore.take_held()) {
            (Some(destination), Some(sem)) => {
                let handle = source.raw();
                kx.emit(move |b| b.copy_from_smem(&handle, destination, sem))
            }
            (destination, sem) => {
                self.buffer = destination;
                semaphore.semaphore = sem;
                kx.fail(KilnError::InFlight { location: at });
                None
            }
        };
        SmemCopy { kx, buffer: self, semaphore, started, at, scope: kx.scope() }
    }
}

impl<const D: usize, K: Data> VmemCopy<'_, '_, D, K> {
    /// Waits for the copy; both buffers and the semaphore can be used again.
    #[track_caller]
    pub fn wait(mut self) {
        if self.kx.scope() != self.scope {
            self.kx.fail(KilnError::DmaScope { started: self.at, waited: Location::caller() });
            return;
        }
        if let Some(dma) = self.started.take()
            && let Some((source, target, semaphore)) = self.kx.emit(|b| Ok(b.wait_vmem(dma)))
        {
            self.source.buffer = Some(source);
            self.target.buffer = Some(target);
            self.semaphore.semaphore = Some(semaphore);
        }
    }
}

impl<const D: usize, K: Data> Drop for VmemCopy<'_, '_, D, K> {
    fn drop(&mut self) {
        if self.started.is_some() {
            self.kx.fail_late(KilnError::Unawaited { location: self.at });
        }
    }
}

/// A copy between a VMEM buffer and an SMEM array in flight.
#[must_use = "a DMA must be waited for with `SmemCopy::wait`"]
pub struct SmemCopy<'b, 'c, const D: usize, K: Data> {
    kx: Kx<'c>,
    buffer: &'b mut VmemBuf<'c, D, K>,
    semaphore: &'b mut DmaSem<'c>,
    started: Option<SmemDma>,
    at: &'static Location<'static>,
    scope: u32,
}

impl<const D: usize, K: Data> SmemCopy<'_, '_, D, K> {
    /// Waits for the copy; the buffer and the semaphore can be used again.
    #[track_caller]
    pub fn wait(mut self) {
        if self.kx.scope() != self.scope {
            self.kx.fail(KilnError::DmaScope { started: self.at, waited: Location::caller() });
            return;
        }
        if let Some(dma) = self.started.take()
            && let Some((buffer, semaphore)) = self.kx.emit(|b| Ok(b.wait_smem(dma)))
        {
            self.buffer.buffer = Some(buffer);
            self.semaphore.semaphore = Some(semaphore);
        }
    }
}

impl<const D: usize, K: Data> Drop for SmemCopy<'_, '_, D, K> {
    fn drop(&mut self) {
        if self.started.is_some() {
            self.kx.fail_late(KilnError::Unawaited { location: self.at });
        }
    }
}

/// A multi-dimensional array of scratch DMA semaphores. Each position is handed out once (see
/// [`DmaSemGrid::at`]), so two live handles are never one semaphore.
pub struct DmaSemGrid<'c> {
    kx: Kx<'c>,
    raw: DmaSemaphoreGrid,
    scope: u32,
    /// The positions asked for with [`DmaSemGrid::at`], each of which is one semaphore.
    taken: Vec<Vec<i32>>,
}

impl<'c> Kx<'c> {
    /// Scratch DMA semaphore grid `index` (taken once).
    #[track_caller]
    pub fn dma_semaphore_grid(
        self,
        args: &mut Args,
        index: usize,
    ) -> Result<DmaSemGrid<'c>, KilnError> {
        Ok(DmaSemGrid {
            kx: self,
            raw: args.take_dma_semaphore_grid(index)?,
            scope: self.scope(),
            taken: Vec::new(),
        })
    }
}

impl<'c> DmaSemGrid<'c> {
    /// The semaphore at `indices` of the grid, whose positions are known while the kernel is
    /// built. Each position can be taken once: keep the handle and reuse it after the wait of
    /// its DMA. Asking again is refused with the line, because two handles on one semaphore
    /// could have two DMAs in flight on it. Positions the kernel computes go through
    /// [`DmaSemGrid::at_computed`].
    #[track_caller]
    pub fn at<const N: usize>(&mut self, indices: [crate::scalar::Index<'c>; N]) -> DmaSem<'c> {
        let known: Option<Vec<i32>> = indices
            .iter()
            .map(|index| match index {
                crate::scalar::Index::Known(position) => Some(*position),
                crate::scalar::Index::Scalar(scalar) => scalar.known(),
            })
            .collect();
        let at = Location::caller();
        match known {
            Some(position) if self.taken.contains(&position) => {
                self.kx.fail(KilnError::SemaphoreTaken { index: position, location: at });
                DmaSem { kx: self.kx, semaphore: None, scope: self.kx.scope() }
            }
            Some(position) => {
                self.taken.push(position);
                self.lower(indices)
            }
            None => {
                self.kx.fail(KilnError::SemaphoreComputed { location: at });
                DmaSem { kx: self.kx, semaphore: None, scope: self.kx.scope() }
            }
        }
    }

    /// The semaphore at positions the kernel computes (`program_id % 2`). The kernel answers
    /// for two handles never being one semaphore: nothing is checked here, and
    /// `Signature::checked_memory` refuses the aliasing only where it can evaluate the
    /// positions.
    #[track_caller]
    pub fn at_computed<const N: usize>(
        &self,
        indices: [crate::scalar::Index<'c>; N],
    ) -> DmaSem<'c> {
        self.lower(indices)
    }

    #[track_caller]
    fn lower<const N: usize>(&self, indices: [crate::scalar::Index<'c>; N]) -> DmaSem<'c> {
        let open = self.kx.check_open(self.scope);
        let args: Option<Vec<_>> = indices.iter().map(|i| i.arg()).collect();
        let semaphore = match (open, args) {
            (true, Some(args)) => {
                let raw = &self.raw;
                self.kx.emit(|b| b.dma_semaphore_grid_at(raw, &args))
            }
            _ => None,
        };
        DmaSem { kx: self.kx, semaphore, scope: self.kx.scope() }
    }
}
