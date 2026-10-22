//! Talking to other devices: the barrier semaphore, remote semaphore
//! signals and remote DMAs (Kiln's `DeviceId`, `AsyncRemoteCopyDescriptor`
//! and `GetBarrierSemaphore`).
//!
//! Devices are named by their logical id, the position in the device
//! assignment of the call. A kernel that uses any of this is marked as
//! communicating, and one that uses the barrier semaphore must declare a
//! [`crate::KernelDef::collective_id`].

use mosaic_ir::dialects::tpu::{EnqueueDmaOp, SemBarrierOp, SemSignalOp, WaitDma2Op};
use mosaic_ir::pliron::value::Value;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::{DmaSemaphore, HbmView, ScalarArg, Semaphore};

/// A DMA to another device in flight. It owns both semaphores until
/// [`KernelBuilder::wait_remote`] returns them.
#[must_use = "a remote DMA must be waited for with KernelBuilder::wait_remote"]
#[derive(Debug)]
pub struct RemoteDma {
    send: DmaSemaphore,
    receive: DmaSemaphore,
    source: Value,
    target: Value,
    device: Value,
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

    /// Adds `amount` to `semaphore` on `device` (`pl.semaphore_signal` with
    /// `device_id`).
    pub fn signal_remote(
        &mut self,
        semaphore: Semaphore,
        amount: impl Into<ScalarArg>,
        device: impl Into<ScalarArg>,
    ) {
        self.communicates = true;
        let (amount, device) = (self.scalar(amount), self.scalar(device));
        let op =
            SemSignalOp::remote(self.ctx, semaphore.value, amount.value, Some(device.value), None);
        self.push(op);
    }

    /// Starts copying `source` to `target` on `device` (`make_async_remote_copy`
    /// then `.start()`). Both are HBM arrays of the same shape: `source` is
    /// local, `target` is the peer's. `send` counts what leaves, `receive`
    /// what arrives from peers running the same kernel.
    pub fn copy_remote(
        &mut self,
        source: impl Into<HbmView>,
        target: impl Into<HbmView>,
        send: DmaSemaphore,
        receive: DmaSemaphore,
        device: impl Into<ScalarArg>,
    ) -> Result<RemoteDma, KernelError> {
        let (source, source_ty) = {
            let view = source.into();
            self.memref_view(view.base.value, view.base.memref_ty, &view.index)?
        };
        let (target, target_ty) = {
            let view = target.into();
            self.memref_view(view.base.value, view.base.memref_ty, &view.index)?
        };
        self.check_dma_shapes(source_ty, target_ty)?;
        self.communicates = true;
        let device = self.scalar(device).value;
        let op = EnqueueDmaOp::remote(self.ctx, source, send.value, target, receive.value, device);
        self.push(op);
        self.dmas_in_flight += 1;
        Ok(RemoteDma { send, receive, source, target, device })
    }

    /// Waits until `dma` has left this device and the peers' data has
    /// arrived, and gives back the semaphores (`.wait()` on the descriptor).
    pub fn wait_remote(&mut self, dma: RemoteDma) -> (DmaSemaphore, DmaSemaphore) {
        // Pallas waits for the send on the local side, then for the data
        // sent by the peer, which carries the peer's id.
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
        let op = WaitDma2Op::remote(
            self.ctx,
            dma.receive.value,
            dma.source,
            dma.target,
            Some(dma.device),
            None,
        );
        self.push(op);
        self.dmas_in_flight -= 1;
        (dma.send, dma.receive)
    }
}
