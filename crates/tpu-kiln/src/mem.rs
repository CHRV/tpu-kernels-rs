//! Typed handles on the operands a kernel body reads and writes.

use std::marker::PhantomData;
use std::panic::Location;

use tpu_kernel::{Args, Ix, Ref};

use crate::cx::{KilnError, Kx};
use crate::kind::Data;
use crate::kind::Int;
use crate::scalar::{Index, Scalar};
use crate::tile::{Tile, check_rank};

/// One dimension of a window into an operand: a position or a run of positions that may be
/// computed by the kernel.
#[derive(Clone, Copy)]
pub enum Dim<'c> {
    /// The whole dimension.
    All,
    /// One position; the dimension disappears from the window.
    At(Index<'c>),
    /// `len` positions from the first (`pl.ds`); along the last two dimensions a computed start
    /// should come from [`crate::Scalar::multiple_of`].
    Ds(Index<'c>, i64),
    /// `len` positions from the first where `len` is only known at run time (an HBM view cut
    /// to a computed size; the VMEM buffer is cut to the same size).
    Dynamic(Index<'c>, Scalar<'c, Int>),
    /// A window of `tpu-kernel`, with positions known now.
    Raw(Ix),
}

impl<'c> Dim<'c> {
    /// One position (`x_ref[i]`).
    pub fn at(index: impl Into<Index<'c>>) -> Self {
        Dim::At(index.into())
    }

    /// `len` positions from `start` (`pl.ds(start, len)`).
    pub fn ds(start: impl Into<Index<'c>>, len: i64) -> Self {
        Dim::Ds(start.into(), len)
    }

    /// `len` positions from `start`, `len` a value of the kernel.
    pub fn ds_dynamic(start: impl Into<Index<'c>>, len: Scalar<'c, Int>) -> Self {
        Dim::Dynamic(start.into(), len)
    }

    #[track_caller]
    fn lower(self) -> Option<Ix> {
        match self {
            Dim::All => Some(Ix::All),
            Dim::At(index) => index.arg().map(Ix::at),
            Dim::Ds(start, len) => start.arg().map(|start| Ix::ds(start, len)),
            Dim::Dynamic(start, len) => {
                start.arg().zip(len.device_value()).map(|(start, len)| Ix::ds_dynamic(start, len))
            }
            Dim::Raw(ix) => Some(ix),
        }
    }
}

impl From<Ix> for Dim<'_> {
    fn from(ix: Ix) -> Self {
        Dim::Raw(ix)
    }
}

#[track_caller]
pub(crate) fn lower_window<'c, I: Into<Dim<'c>>>(
    index: impl IntoIterator<Item = I>,
) -> Option<Vec<Ix>> {
    index.into_iter().map(|dim| dim.into().lower()).collect()
}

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
    /// The context the operand was opened in.
    pub fn kx(&self) -> Kx<'c> {
        self.kx
    }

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

    /// A tile of zeros of the operand's shape (`jnp.zeros_like`), without reading it.
    #[track_caller]
    pub fn zeros(&self) -> Tile<'c, D, K> {
        let handle = self.handle;
        Tile::wrap(self.kx, self.kx.emit(|b| b.zeros_like(&handle)))
    }

    /// A part of the operand (`x_ref.at[index]`) as a tile; the part must keep all `D`
    /// dimensions.
    #[track_caller]
    pub fn load_at<I: Into<Dim<'c>>>(&self, index: impl IntoIterator<Item = I>) -> Tile<'c, D, K> {
        let raw = match lower_window(index) {
            Some(index) => {
                let part = self.handle.at(index);
                self.kx.emit(|b| {
                    let tile = b.load(&part)?;
                    check_rank::<D>(b, tile, "load_at")
                })
            }
            None => None,
        };
        Tile::wrap(self.kx, raw)
    }

    /// Stores `tile` into a part of the operand; the part must keep all `D` dimensions.
    #[track_caller]
    pub fn store_at<I: Into<Dim<'c>>>(
        &self,
        index: impl IntoIterator<Item = I>,
        tile: Tile<'c, D, K>,
    ) {
        if let (Some(index), Some(raw)) = (lower_window(index), tile.live()) {
            let part = self.handle.at(index);
            self.kx.emit(|b| b.store(&part, raw));
        }
    }

    /// Stores `tile` into the operand.
    #[track_caller]
    pub fn store(&self, tile: Tile<'c, D, K>) {
        let handle = self.handle;
        if let Some(raw) = tile.live() {
            self.kx.emit(|b| b.store(&handle, raw));
        }
    }
}
