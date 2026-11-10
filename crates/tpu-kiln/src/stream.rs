//! Streams: HBM arrays moved through VMEM in double-buffered chunks while the kernel works.
//!
//! A [`Stream`] owns pairs of VMEM slots and their semaphores; [`Stream::next`] works on the
//! chunks of the next source, one region recorded once, while the copy of the chunk after it
//! (the first of the following source, for the last) is under way. The copies the kernel
//! overlaps with its own work (`formal/DmaLoop.tla`, variant `guarded`; `DmaLoop.lean`,
//! `pipeline`) are those of `tpu-kernel`; this wraps their regions like any other.

use std::marker::PhantomData;
use std::panic::Location;

use tpu_kernel::{
    Args, Carried, ChunkStream, DmaSemaphores, KernelError, StreamSource, VmemBuffer,
};
use tpu_kernel::{Scratch, ScratchSpec, VmemSlice};

use crate::cx::{KilnError, Kx};
use crate::dma::HbmView;
use crate::kind::{Data, Int};
use crate::region::{Carry, describe};
use crate::scalar::Scalar;
use crate::tile::{Tile, check_rank};

/// A pair of VMEM slots (`[2, rows, ...]`) and the two semaphores of their copies.
pub struct Slots<'c, const D: usize, K: Data> {
    buffer: Option<VmemBuffer>,
    semaphores: Option<DmaSemaphores>,
    kx: PhantomData<Kx<'c>>,
    kind: PhantomData<K>,
}

impl<'c> Kx<'c> {
    /// Scratch buffer `buffer` (the slots) and scratch semaphore array `semaphores` of the
    /// kernel, as a pair of slots of rank `D` and kind `K`.
    #[track_caller]
    pub fn scratch_slots<const D: usize, K: Data>(
        self,
        args: &mut Args,
        buffer: usize,
        semaphores: usize,
    ) -> Result<Slots<'c, D, K>, KilnError> {
        let slots = args.take_vmem(buffer)?;
        if !K::admits(slots.dtype()) {
            return Err(KilnError::Declared {
                index: buffer,
                expected: K::NAME,
                actual: slots.dtype(),
                location: Location::caller(),
            });
        }
        Ok(Slots {
            buffer: Some(slots),
            semaphores: Some(args.take_semaphores(semaphores)?),
            kx: PhantomData,
            kind: PhantomData,
        })
    }

    /// Types the slots of `tpu-kernel`.
    pub fn wrap_slots<const D: usize, K: Data>(
        self,
        buffer: VmemBuffer,
        semaphores: DmaSemaphores,
    ) -> Slots<'c, D, K> {
        Slots {
            buffer: Some(buffer),
            semaphores: Some(semaphores),
            kx: PhantomData,
            kind: PhantomData,
        }
    }
}

/// An array (or a part of one) streamed in chunks of rows along its first dimension.
pub struct Source<'c, const E: usize, K: Data> {
    raw: Option<StreamSource>,
    kx: PhantomData<Kx<'c>>,
    kind: PhantomData<K>,
}

impl<'c, const E: usize, K: Data> Source<'c, E, K> {
    /// `view` in chunks of `rows` rows, through the pair of slots `pair` of the stream.
    pub fn new(view: &HbmView<'c, E, K>, pair: usize, rows: i64) -> Self {
        Self {
            raw: view.raw().map(|view| StreamSource::new(view, pair, rows)),
            kx: PhantomData,
            kind: PhantomData,
        }
    }
}

/// HBM arrays streamed through VMEM one after the other; chunks have `E` dimensions.
pub struct Stream<'c, const D: usize, const E: usize, K: Data> {
    kx: Kx<'c>,
    raw: Option<ChunkStream>,
    kind: PhantomData<K>,
}

impl<'c> Kx<'c> {
    /// Starts streaming `sources` one after the other through `pairs` of slots; the copy of the
    /// first chunk starts now.
    #[track_caller]
    pub fn chunk_stream<const D: usize, const E: usize, K: Data>(
        self,
        pairs: Vec<Slots<'c, D, K>>,
        sources: Vec<Source<'c, E, K>>,
    ) -> Stream<'c, D, E, K> {
        let raw = {
            let sources: Option<Vec<StreamSource>> =
                sources.into_iter().map(|source| source.raw).collect();
            let pairs: Option<Vec<_>> =
                pairs.into_iter().map(|pair| pair.buffer.zip(pair.semaphores)).collect();
            match (pairs, sources) {
                (Some(pairs), Some(sources)) => self.emit(move |b| b.chunk_stream(pairs, sources)),
                _ => None,
            }
        };
        Stream { kx: self, raw, kind: PhantomData }
    }

    /// Runs `body` with scratch buffers that live only during it (`pl.run_scoped`), allocated
    /// from `specs` in order.
    #[track_caller]
    pub fn run_scoped(self, specs: &[ScratchSpec], body: impl FnOnce(&mut Scratch)) {
        let at = Location::caller();
        self.emit(|b| {
            b.run_scoped(specs, |b, scratch| {
                self.within(b, at, || {
                    body(scratch);
                    if self.failed() { Err(Self::refused()) } else { Ok(()) }
                })
            })
        });
    }

    pub(crate) fn refused() -> KernelError {
        KernelError::Operand("an operation of the region was refused".to_owned())
    }
}

/// A chunk of a stream: a part of a slot, `E` dimensions.
pub struct Chunk<'a, 'c, const E: usize, K: Data> {
    kx: Kx<'c>,
    slice: &'a VmemSlice<'a>,
    kind: PhantomData<K>,
}

impl<'a, 'c, const E: usize, K: Data> Chunk<'a, 'c, E, K> {
    pub(crate) fn new(kx: Kx<'c>, slice: &'a VmemSlice<'a>) -> Self {
        Self { kx, slice, kind: PhantomData }
    }

    /// The chunk as a tile.
    #[track_caller]
    pub fn load(&self) -> Tile<'c, E, K> {
        let slice = self.slice;
        Tile::wrap(
            self.kx,
            self.kx.emit(|b| {
                let tile = b.load(slice)?;
                check_rank::<E>(b, tile, "chunk")
            }),
        )
    }
}

impl<'c, const D: usize, const E: usize, K: Data> Stream<'c, D, E, K> {
    /// Works on every chunk of the next source: `body(i, chunk)` gets chunk `i` while the next
    /// chunk is copied. It must be called where the stream was started, not inside a region.
    #[track_caller]
    pub fn next(&mut self, body: impl FnOnce(Scalar<'c, Int>, Chunk<'_, 'c, E, K>)) {
        let at = Location::caller();
        let kx = self.kx;
        let Some(raw) = self.raw.as_mut() else { return };
        kx.emit(|b| {
            b.stream_next(raw, |b, i, chunk| {
                kx.within(b, at, || {
                    let chunk = Chunk { kx, slice: chunk, kind: PhantomData };
                    body(kx.scalar::<Int>(i), chunk);
                    if kx.failed() { Err(Kx::refused()) } else { Ok(()) }
                })
            })
        });
    }

    /// Ends the stream: every source must have been streamed.
    #[track_caller]
    pub fn finish(mut self) {
        let kx = self.kx;
        if let Some(raw) = self.raw.take() {
            kx.emit(|b| b.finish_stream(raw).map(drop));
        }
    }
}

impl<'c> Kx<'c> {
    /// Streams `source` through `slots` in chunks along its first dimension, double-buffered
    /// (`stream_in`): the copy of chunk `i + 1` runs while `body` works on chunk `i`, which it
    /// reads from the view `chunk`; `body` gives the next carry, as in [`Kx::for_range`].
    #[track_caller]
    pub fn stream_in<const D: usize, const E: usize, K: Data, C: Carry<'c>>(
        self,
        source: &HbmView<'c, E, K>,
        slots: &mut Slots<'c, D, K>,
        init: C,
        body: impl FnOnce(Scalar<'c, Int>, Chunk<'_, 'c, E, K>, C) -> C,
    ) -> C {
        let at = Location::caller();
        let mut lowered = Vec::new();
        let starts = init.lower(&mut lowered);
        let (Some(view), Some(buffer), Some(semaphores), true) =
            (source.raw(), slots.buffer.take(), slots.semaphores.take(), starts)
        else {
            return C::poisoned(self);
        };
        let results = self.emit(move |b| {
            let init: Vec<Carried> = lowered.into_iter().map(|l| l.materialize(b)).collect();
            let shape: Vec<String> = init.iter().map(|value| describe(b, value)).collect();
            b.stream_in(view, buffer, semaphores, init, |b, i, chunk, carried| {
                self.within(b, at, || {
                    let chunk = Chunk { kx: self, slice: chunk, kind: PhantomData };
                    let carry = C::raise(self, &mut carried.into_iter());
                    let next = self.finish(body(self.scalar::<Int>(i), chunk, carry))?;
                    self.same_carry(&shape, &next, at)?;
                    Ok(next)
                })
            })
        });
        match results {
            Some((values, buffer, semaphores)) => {
                slots.buffer = Some(buffer);
                slots.semaphores = Some(semaphores);
                C::raise(self, &mut values.into_iter())
            }
            None => C::poisoned(self),
        }
    }

    /// Streams the chunks `body` computes out to `target` in HBM, double-buffered
    /// (`stream_out`): the copy of chunk `i` runs while `body` computes chunk `i + 1`, which it
    /// writes through the view `chunk`.
    #[track_caller]
    pub fn stream_out<const D: usize, const E: usize, K: Data>(
        self,
        target: &HbmView<'c, E, K>,
        slots: &mut Slots<'c, D, K>,
        body: impl FnOnce(Scalar<'c, Int>, Chunk<'_, 'c, E, K>),
    ) {
        let at = Location::caller();
        let (Some(view), Some(buffer), Some(semaphores)) =
            (target.raw(), slots.buffer.take(), slots.semaphores.take())
        else {
            return;
        };
        let done = self.emit(move |b| {
            b.stream_out(view, buffer, semaphores, |b, i, chunk| {
                self.within(b, at, || {
                    let chunk = Chunk { kx: self, slice: chunk, kind: PhantomData };
                    body(self.scalar::<Int>(i), chunk);
                    if self.failed() { Err(Self::refused()) } else { Ok(()) }
                })
            })
        });
        if let Some((buffer, semaphores)) = done {
            slots.buffer = Some(buffer);
            slots.semaphores = Some(semaphores);
        }
    }
}

impl<'a, 'c, const E: usize, K: Data> Chunk<'a, 'c, E, K> {
    /// Stores `tile` into the chunk (the slot a `stream_out` chunk is written to).
    #[track_caller]
    pub fn store(&self, tile: Tile<'c, E, K>) {
        if let Some(raw) = tile.live() {
            let slice = self.slice;
            self.kx.emit(|b| b.store(slice, raw));
        }
    }
}
