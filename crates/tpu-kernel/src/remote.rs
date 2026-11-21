//! Talking to other devices: the barrier semaphore, remote semaphore
//! signals and remote DMAs (Kiln's `DeviceId`, `AsyncRemoteCopyDescriptor`
//! and `GetBarrierSemaphore`).
//!
//! Devices are [`Peer`]s: a logical id, the position in the device
//! assignment of the call, or coordinates of a [`crate::Mesh`]. A kernel
//! that uses any of this is marked as communicating, and one that uses the
//! barrier semaphore must declare a [`crate::KernelDef::collective_id`].

use std::marker::PhantomData;

use mosaic_ir::dialects::tpu::{EnqueueDmaOp, SemBarrierOp, SemSignalOp, WaitDma2Op};
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::Ptr;
use mosaic_ir::pliron::value::Value;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::devices::{Peer, RemoteView};
use crate::values::{DmaSemaphore, ScalarArg, Semaphore};

/// A DMA to another device in flight. It owns both semaphores, and borrows
/// its VMEM sides, until [`KernelBuilder::wait_remote`] returns them.
#[must_use = "a remote DMA must be waited for with KernelBuilder::wait_remote"]
#[derive(Debug)]
pub struct RemoteDma<'a> {
    send: DmaSemaphore,
    receive: DmaSemaphore,
    source: Value,
    target: Value,
    peer: Peer,
    // The block the DMA was started in: it must be waited for there.
    block: Option<Ptr<BasicBlock>>,
    _views: PhantomData<&'a ()>,
}

impl KernelBuilder<'_> {
    /// The barrier semaphore shared by all devices running the kernel
    /// (`pltpu.get_barrier_semaphore`). The kernel must declare a
    /// [`crate::KernelDef::collective_id`].
    pub fn barrier_semaphore(&mut self) -> Result<Semaphore, KernelError> {
        if self.collective_id.is_none() {
            return Err(KernelError::Operand(
                "the barrier semaphore needs a collective_id on the kernel".to_owned(),
            ));
        }
        self.communicates = true;
        let op = SemBarrierOp::new(self.ctx);
        Ok(Semaphore { value: self.push(op).result(self.ctx) })
    }

    /// Adds `amount` to `semaphore` on `peer` (`pl.semaphore_signal` with
    /// `device_id`): a logical id, or mesh coordinates.
    pub fn signal_remote(
        &mut self,
        semaphore: Semaphore,
        amount: impl Into<ScalarArg>,
        peer: impl Into<Peer>,
    ) {
        self.communicates = true;
        let amount = self.scalar(amount);
        let device = self.peer_id(&peer.into());
        let op =
            SemSignalOp::remote(self.ctx, semaphore.value, amount.value, Some(device.value), None);
        self.push(op);
    }

    /// Starts copying `source` to `target` on `peer` (`make_async_remote_copy`
    /// then `.start()`). Both have the same shape and element type, each in
    /// HBM or VMEM: `source` is local, `target` the peer's instance of the
    /// memref. `send` counts what leaves, `receive` what arrives from the
    /// peers running the same kernel (the peer's `receive` for this DMA).
    pub fn copy_remote<'a>(
        &mut self,
        source: impl Into<RemoteView<'a>>,
        target: impl Into<RemoteView<'a>>,
        send: DmaSemaphore,
        receive: DmaSemaphore,
        peer: impl Into<Peer>,
    ) -> Result<RemoteDma<'a>, KernelError> {
        let (source, target, peer) = (source.into(), target.into(), peer.into());
        // Pallas computes the peer's id, then slices the refs, the target
        // first.
        let device = self.peer_id(&peer);
        let (target, target_ty) = self.remote_side(&target)?;
        let (source, source_ty) = self.remote_side(&source)?;
        self.check_dma_shapes(source_ty, target_ty)?;
        self.communicates = true;
        let op =
            EnqueueDmaOp::remote(self.ctx, source, send.value, target, receive.value, device.value);
        let block = self.start_dma(op);
        Ok(RemoteDma { send, receive, source, target, peer, block, _views: PhantomData })
    }

    /// Waits until `dma` has left this device and the peers' data has
    /// arrived, and gives back the semaphores (`.wait()` on the descriptor).
    pub fn wait_remote(&mut self, dma: RemoteDma<'_>) -> (DmaSemaphore, DmaSemaphore) {
        // Pallas waits for the send on the local side (device and core 0;
        // the peer's literals are materialized, then dropped), then for the
        // data sent by the peer, naming the peer again.
        self.check_wait_region(dma.block);
        self.peer_literals(&dma.peer);
        let local = self.constant(0).value;
        let op = WaitDma2Op::remote(
            self.ctx,
            dma.send.value,
            dma.target,
            dma.source,
            Some(local),
            Some(local),
        );
        self.push(op);
        let device = self.peer_id(&dma.peer);
        let op = WaitDma2Op::remote(
            self.ctx,
            dma.receive.value,
            dma.source,
            dma.target,
            Some(device.value),
            None,
        );
        self.push(op);
        self.dmas_in_flight -= 1;
        (dma.send, dma.receive)
    }
}
