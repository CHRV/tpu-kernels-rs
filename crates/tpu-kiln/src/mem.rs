//! Typed handles on the operands a kernel body reads and writes.

use std::marker::PhantomData;
use std::panic::Location;

use tpu_kernel::{Args, Ix, Ref};

use crate::cx::{KilnError, Kx};
use crate::kind::Data;
use crate::tile::{Tile, check_rank};

/// An operand in VMEM holding tiles of `D` dimensions and kind `K`.
#[derive(Clone, Copy)]
pub struct Vmem<'c, const D: usize, K: Data> {
    kx: Kx<'c>,
    handle: Ref,
    kind: PhantomData<K>,
}

impl<'c> Kx<'c> {
    /// Input `index` of the kernel, a VMEM operand of kind `K` and rank `D`; a dtype of
    /// another kind is refused now, a rank other than `D` when it is loaded.
    #[track_caller]
    pub fn input<const D: usize, K: Data>(
        self,
        args: &Args,
        index: usize,
    ) -> Result<Vmem<'c, D, K>, KilnError> {
        self.typed(args.input(index)?, index)
    }

    /// Output `index` of the kernel, as [`Kx::input`] does for inputs.
    #[track_caller]
    pub fn output<const D: usize, K: Data>(
        self,
        args: &Args,
        index: usize,
    ) -> Result<Vmem<'c, D, K>, KilnError> {
        self.typed(args.output(index)?, index)
    }

    #[track_caller]
    fn typed<const D: usize, K: Data>(
        self,
        handle: Ref,
        index: usize,
    ) -> Result<Vmem<'c, D, K>, KilnError> {
        if !K::admits(handle.dtype()) {
            return Err(KilnError::Declared {
                index,
                expected: K::NAME,
                actual: handle.dtype(),
                location: Location::caller(),
            });
        }
        Ok(Vmem { kx: self, handle, kind: PhantomData })
    }
}

impl<'c, const D: usize, K: Data> Vmem<'c, D, K> {
    /// The whole operand as a tile.
    #[track_caller]
    pub fn load(&self) -> Tile<'c, D, K> {
        let handle = self.handle;
        Tile::wrap(
            self.kx,
            self.kx.emit(|b| {
                let tile = b.load(&handle)?;
                check_rank::<D>(b, tile, "load")
            }),
        )
    }

    /// A part of the operand (`x_ref.at[index]`) as a tile; the part must keep all `D`
    /// dimensions.
    #[track_caller]
    pub fn load_at(&self, index: impl Into<Vec<Ix>>) -> Tile<'c, D, K> {
        let part = self.handle.at(index);
        Tile::wrap(
            self.kx,
            self.kx.emit(|b| {
                let tile = b.load(&part)?;
                check_rank::<D>(b, tile, "load_at")
            }),
        )
    }

    /// Stores `tile` into the operand.
    #[track_caller]
    pub fn store(&self, tile: Tile<'c, D, K>) {
        let handle = self.handle;
        if let Some(raw) = tile.raw {
            self.kx.emit(|b| b.store(&handle, raw));
        }
    }
}
