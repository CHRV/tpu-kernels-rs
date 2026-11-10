//! Signalling semaphores, peers and remote DMAs: what kernels that talk to other devices use
//! (the barrier, `signal_remote`, `copy_remote`), over the calls of `tpu-kernel`.

use std::panic::Location;

use tpu_kernel::{Args, RemoteDma, RemoteView, ScalarArg, Semaphore, SemaphoreGrid, Semaphores};

use crate::cx::{KilnError, Kx};
use crate::dma::{DmaSem, HbmView, VmemBuf};
use crate::kind::{Data, Int};
use crate::scalar::{Index, Scalar};

/// A device a kernel talks to: its logical id, or coordinates of a mesh.
#[derive(Clone)]
pub enum Peer<'c> {
    /// A logical id known now or computed.
    Id(Index<'c>),
    /// Coordinates of a `tpu_kernel::Mesh` (`mesh.at(..)`).
    Mesh(tpu_kernel::Peer),
}

impl From<i32> for Peer<'_> {
    fn from(id: i32) -> Self {
        Peer::Id(Index::Known(id))
    }
}

impl<'c> From<Scalar<'c, Int>> for Peer<'c> {
    fn from(id: Scalar<'c, Int>) -> Self {
        Peer::Id(Index::Scalar(id))
    }
}

impl From<tpu_kernel::Peer> for Peer<'_> {
    fn from(peer: tpu_kernel::Peer) -> Self {
        Peer::Mesh(peer)
    }
}

impl Peer<'_> {
    #[track_caller]
    fn lower(self) -> Option<tpu_kernel::Peer> {
        match self {
            Peer::Id(id) => id.arg().map(tpu_kernel::Peer::from),
            Peer::Mesh(peer) => Some(peer),
        }
    }
}

/// A signalling semaphore (`pl.semaphore_signal`, `pl.semaphore_wait`): a counter.
#[derive(Clone, Copy)]
pub struct Sem<'c> {
    kx: Kx<'c>,
    raw: Option<Semaphore>,
    scope: u32,
}

/// An array of scratch signalling semaphores.
pub struct Sems<'c> {
    kx: Kx<'c>,
    raw: Semaphores,
    scope: u32,
}

/// A multi-dimensional array of scratch signalling semaphores.
pub struct SemGrid<'c> {
    kx: Kx<'c>,
    raw: SemaphoreGrid,
    scope: u32,
}

impl<'c> Kx<'c> {
    /// The barrier semaphore shared by every device running the kernel (the kernel declares a
    /// `collective_id`).
    #[track_caller]
    pub fn barrier_semaphore(self) -> Sem<'c> {
        Sem { kx: self, raw: self.emit(|b| b.barrier_semaphore()), scope: self.scope() }
    }

    /// Scratch signalling semaphore `index` (taken once).
    #[track_caller]
    pub fn signal_semaphore(self, args: &mut Args, index: usize) -> Result<Sem<'c>, KilnError> {
        Ok(Sem { kx: self, raw: Some(args.take_signal_semaphore(index)?), scope: self.scope() })
    }

    /// Scratch array of signalling semaphores `index` (taken once).
    #[track_caller]
    pub fn signal_semaphores(self, args: &mut Args, index: usize) -> Result<Sems<'c>, KilnError> {
        Ok(Sems { kx: self, raw: args.take_signal_semaphores(index)?, scope: self.scope() })
    }

    /// Scratch grid of signalling semaphores `index` (taken once).
    #[track_caller]
    pub fn signal_semaphore_grid(
        self,
        args: &mut Args,
        index: usize,
    ) -> Result<SemGrid<'c>, KilnError> {
        Ok(SemGrid { kx: self, raw: args.take_semaphore_grid(index)?, scope: self.scope() })
    }

    /// The logical id of the device running the kernel (`tpu.device_id`).
    #[track_caller]
    pub fn device_id(self) -> Scalar<'c, Int> {
        Scalar::device(self, self.emit(|b| Ok(b.device_id())))
    }

    /// This device's coordinate along `axis` of `mesh`.
    #[track_caller]
    pub fn axis_index(self, mesh: &tpu_kernel::Mesh, axis: &str) -> Scalar<'c, Int> {
        Scalar::device(self, self.emit(|b| b.axis_index(mesh, axis)))
    }

    /// The logical id of `peer`.
    #[track_caller]
    pub fn logical_id(self, peer: impl Into<Peer<'c>>) -> Scalar<'c, Int> {
        let raw = peer.into().lower().and_then(|peer| self.emit(|b| Ok(b.logical_id(peer))));
        Scalar::device(self, raw)
    }

    /// Starts copying `source` to `target` on `peer`: both have one shape and element type, each
    /// in HBM or VMEM. `send` counts what leaves, `receive` what arrives from the peers running
    /// the same kernel. The semaphores and the sides are borrowed until [`RemoteCopy::wait`].
    #[track_caller]
    pub fn copy_remote<'b, S: RemoteSide<'c>, T: RemoteSide<'c>>(
        self,
        source: &'b S,
        target: &'b T,
        send: &'b mut DmaSem<'c>,
        receive: &'b mut DmaSem<'c>,
        peer: impl Into<Peer<'c>>,
    ) -> RemoteCopy<'b, 'c> {
        let at = Location::caller();
        let parts = (
            source.remote(),
            target.remote(),
            send.take_held(),
            receive.take_held(),
            peer.into().lower(),
        );
        let started = match parts {
            (Some(source), Some(target), Some(send_sem), Some(receive_sem), Some(peer)) => {
                self.emit(move |b| b.copy_remote(source, target, send_sem, receive_sem, peer))
            }
            (_, _, send_sem, receive_sem, _) => {
                send.semaphore = send_sem;
                receive.semaphore = receive_sem;
                None
            }
        };
        RemoteCopy { kx: self, send, receive, started, at, scope: self.scope() }
    }
}

/// One side of a remote copy.
pub trait RemoteSide<'c> {
    /// The side as `tpu-kernel` takes it; `None` once an operation was refused.
    #[doc(hidden)]
    fn remote(&self) -> Option<RemoteView<'_>>;
}

impl<'c, const D: usize, K: Data> RemoteSide<'c> for VmemBuf<'c, D, K> {
    fn remote(&self) -> Option<RemoteView<'_>> {
        self.as_raw().map(RemoteView::from)
    }
}

impl<'c, const D: usize, K: Data> RemoteSide<'c> for HbmView<'c, D, K> {
    fn remote(&self) -> Option<RemoteView<'_>> {
        self.raw().map(RemoteView::from)
    }
}

/// A copy to another device in flight.
#[must_use = "a remote DMA must be waited for with `RemoteCopy::wait`"]
pub struct RemoteCopy<'b, 'c> {
    kx: Kx<'c>,
    send: &'b mut DmaSem<'c>,
    receive: &'b mut DmaSem<'c>,
    started: Option<RemoteDma<'b>>,
    at: &'static Location<'static>,
    scope: u32,
}

impl RemoteCopy<'_, '_> {
    /// Waits until the copy has left this device and the peers' data has arrived.
    #[track_caller]
    pub fn wait(mut self) {
        if self.kx.scope() != self.scope {
            self.kx.fail(KilnError::DmaScope { started: self.at, waited: Location::caller() });
            return;
        }
        if let Some(dma) = self.started.take()
            && let Some((send, receive)) = self.kx.emit(|b| Ok(b.wait_remote(dma)))
        {
            self.send.semaphore = Some(send);
            self.receive.semaphore = Some(receive);
        }
    }
}

impl Drop for RemoteCopy<'_, '_> {
    fn drop(&mut self) {
        if self.started.is_some() {
            self.kx.fail_late(KilnError::Unawaited { location: self.at });
        }
    }
}

impl<'c> Sem<'c> {
    /// Adds `amount` (`pl.semaphore_signal`).
    #[track_caller]
    pub fn signal(&self, amount: impl Into<Index<'c>>) {
        if let (true, Some(raw), Some(amount)) =
            (self.kx.check_open(self.scope), self.raw, amount.into().arg())
        {
            self.kx.emit(|b| {
                b.signal(raw, amount);
                Ok(())
            });
        }
    }

    /// Blocks until the semaphore holds at least `amount`, then subtracts it.
    #[track_caller]
    pub fn wait(&self, amount: impl Into<Index<'c>>) {
        if let (true, Some(raw), Some(amount)) =
            (self.kx.check_open(self.scope), self.raw, amount.into().arg())
        {
            self.kx.emit(|b| {
                b.wait_signal(raw, amount);
                Ok(())
            });
        }
    }

    /// The current value (`pl.semaphore_read`).
    #[track_caller]
    pub fn read(&self) -> Scalar<'c, Int> {
        let raw = match (self.kx.check_open(self.scope), self.raw) {
            (true, Some(raw)) => self.kx.emit(|b| Ok(b.read_semaphore(raw))),
            _ => None,
        };
        Scalar::device(self.kx, raw)
    }

    /// Adds `amount` to the semaphore on `peer`.
    #[track_caller]
    pub fn signal_remote(&self, amount: impl Into<Index<'c>>, peer: impl Into<Peer<'c>>) {
        if let (true, Some(raw), Some(amount), Some(peer)) =
            (self.kx.check_open(self.scope), self.raw, amount.into().arg(), peer.into().lower())
        {
            self.kx.emit(|b| {
                b.signal_remote(raw, amount, peer);
                Ok(())
            });
        }
    }
}

impl<'c> Sems<'c> {
    /// Semaphore `index` of the array.
    #[track_caller]
    pub fn at(&self, index: impl Into<Index<'c>>) -> Sem<'c> {
        let raw = match (self.kx.check_open(self.scope), index.into().arg()) {
            (true, Some(index)) => self.kx.emit(|b| b.semaphore_at(self.raw, index)),
            _ => None,
        };
        Sem { kx: self.kx, raw, scope: self.kx.scope() }
    }
}

impl<'c> SemGrid<'c> {
    /// The semaphore at `indices` of the grid.
    #[track_caller]
    pub fn at<const N: usize>(&self, indices: [Index<'c>; N]) -> Sem<'c> {
        let args: Option<Vec<ScalarArg>> = indices.iter().map(|i| i.arg()).collect();
        let raw = match (self.kx.check_open(self.scope), args) {
            (true, Some(args)) => self.kx.emit(|b| b.semaphore_grid_at(&self.raw, &args)),
            _ => None,
        };
        Sem { kx: self.kx, raw, scope: self.kx.scope() }
    }
}
