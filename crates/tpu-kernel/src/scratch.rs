//! Scratch buffers: declared on the kernel, or scoped with
//! [`crate::KernelBuilder::run_scoped`].

use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{DmaSemaphoreType, MemRefType, MemorySpace, SemaphoreType, scalar_type};
use tpu_types::TensorSpec;

use crate::KernelError;
use crate::spec::ScratchSpec;
use crate::values::{
    DmaSemaphore, DmaSemaphoreGrid, DmaSemaphores, Semaphore, SemaphoreGrid, Semaphores, SmemRef,
    VmemAccess, VmemBuffer,
};

/// A scratch value of the kernel, before the body takes it.
pub(crate) enum ScratchHandle {
    Vmem(VmemBuffer),
    DmaSemaphore(DmaSemaphore),
    DmaSemaphores(DmaSemaphores),
    Semaphore(Semaphore),
    Semaphores(Semaphores),
    DmaSemaphoreGrid(DmaSemaphoreGrid),
    SemaphoreGrid(SemaphoreGrid),
    Smem(SmemRef),
}

/// The scratch buffers of a kernel or of a [`crate::KernelBuilder::run_scoped`]
/// scope, in declaration order. Each is taken once.
pub struct Scratch {
    pub(crate) items: Vec<Option<ScratchHandle>>,
}

/// Defines `take_*`: the scratch of the given variant, or an error naming
/// what the declaration was.
macro_rules! take_scratch {
    ($(#[$doc:meta])* $name:ident, $variant:ident, $ty:ty, $what:literal) => {
        $(#[$doc])*
        pub fn $name(&mut self, index: usize) -> Result<$ty, KernelError> {
            match self.items.get_mut(index).and_then(Option::take) {
                Some(ScratchHandle::$variant(handle)) => Ok(handle),
                Some(other) => {
                    self.items[index] = Some(other);
                    Err(KernelError::Operand(format!("scratch {index} is not {}", $what)))
                }
                None => Err(KernelError::Operand(format!("scratch {index} is absent or taken"))),
            }
        }
    };
}

impl Scratch {
    take_scratch!(
        /// Takes scratch buffer `index`, declared as [`ScratchSpec::Vmem`].
        take_vmem, Vmem, VmemBuffer, "a VMEM buffer"
    );
    take_scratch!(
        /// Takes scratch semaphore `index`, declared as
        /// [`ScratchSpec::DmaSemaphore`].
        take_semaphore, DmaSemaphore, DmaSemaphore, "a DMA semaphore"
    );
    take_scratch!(
        /// Takes scratch semaphore array `index`, declared as
        /// [`ScratchSpec::DmaSemaphores`].
        take_semaphores, DmaSemaphores, DmaSemaphores, "a DMA semaphore array"
    );
    take_scratch!(
        /// Takes scratch semaphore `index`, declared as
        /// [`ScratchSpec::Semaphore`].
        take_signal_semaphore, Semaphore, Semaphore, "a signalling semaphore"
    );
    take_scratch!(
        /// Takes scratch semaphore array `index`, declared as
        /// [`ScratchSpec::Semaphores`].
        take_signal_semaphores, Semaphores, Semaphores, "a signalling semaphore array"
    );
    take_scratch!(
        /// Takes scratch semaphore grid `index`, declared as
        /// [`ScratchSpec::DmaSemaphoreGrid`].
        take_dma_semaphore_grid, DmaSemaphoreGrid, DmaSemaphoreGrid, "a DMA semaphore grid"
    );
    take_scratch!(
        /// Takes scratch semaphore grid `index`, declared as
        /// [`ScratchSpec::SemaphoreGrid`].
        take_semaphore_grid, SemaphoreGrid, SemaphoreGrid, "a signalling semaphore grid"
    );
    take_scratch!(
        /// Takes SMEM buffer `index`, declared as [`ScratchSpec::Smem`].
        take_smem, Smem, SmemRef, "an SMEM buffer"
    );
}

pub(crate) fn memref_type(
    ctx: &Context,
    array: &TensorSpec,
    dims: &[i64],
    space: MemorySpace,
) -> TypeHandle {
    let elem = scalar_type(ctx, array.dtype);
    MemRefType::get(ctx, dims.to_vec(), elem, space).into()
}

fn semaphores_type(ctx: &Context, elem: TypeHandle, dims: Vec<i64>) -> TypeHandle {
    MemRefType::get(ctx, dims, elem, MemorySpace::SemaphoreMem).into()
}

pub(crate) fn vmem_access(
    ctx: &Context,
    value: Value,
    array: &TensorSpec,
    dims: &[i64],
) -> VmemAccess {
    use mosaic_ir::types::VectorType;
    let elem = scalar_type(ctx, array.dtype);
    VmemAccess {
        value,
        dtype: array.dtype,
        tile_ty: VectorType::get(ctx, dims.to_vec(), elem).into(),
    }
}

/// The memref type a scratch declaration has as a function argument.
pub(crate) fn scratch_type(ctx: &Context, spec: &ScratchSpec) -> TypeHandle {
    let dma: TypeHandle = DmaSemaphoreType::get(ctx).into();
    let signal: TypeHandle = SemaphoreType::get(ctx).into();
    match spec {
        ScratchSpec::Vmem(t) => memref_type(ctx, t, &t.dims, MemorySpace::Vmem),
        ScratchSpec::DmaSemaphore => semaphores_type(ctx, dma, vec![]),
        ScratchSpec::DmaSemaphores(len) => semaphores_type(ctx, dma, vec![*len]),
        ScratchSpec::Semaphore => semaphores_type(ctx, signal, vec![]),
        ScratchSpec::Semaphores(len) => semaphores_type(ctx, signal, vec![*len]),
        ScratchSpec::DmaSemaphoreGrid(dims) => semaphores_type(ctx, dma, dims.clone()),
        ScratchSpec::SemaphoreGrid(dims) => semaphores_type(ctx, signal, dims.clone()),
        ScratchSpec::Smem(t) => memref_type(ctx, t, &t.dims, MemorySpace::Smem),
    }
}

/// The handle the body receives for scratch `spec` living in `value`.
pub(crate) fn scratch_handle(ctx: &Context, spec: &ScratchSpec, value: Value) -> ScratchHandle {
    match spec {
        ScratchSpec::Vmem(t) => ScratchHandle::Vmem(VmemBuffer {
            access: vmem_access(ctx, value, t, &t.dims),
            memref_ty: memref_type(ctx, t, &t.dims, MemorySpace::Vmem),
        }),
        ScratchSpec::DmaSemaphore => ScratchHandle::DmaSemaphore(DmaSemaphore { value }),
        ScratchSpec::DmaSemaphores(len) => {
            ScratchHandle::DmaSemaphores(DmaSemaphores { value, len: *len })
        }
        ScratchSpec::Semaphore => ScratchHandle::Semaphore(Semaphore { value }),
        ScratchSpec::Semaphores(len) => ScratchHandle::Semaphores(Semaphores { value, len: *len }),
        ScratchSpec::DmaSemaphoreGrid(dims) => {
            ScratchHandle::DmaSemaphoreGrid(DmaSemaphoreGrid { value, dims: dims.clone() })
        }
        ScratchSpec::SemaphoreGrid(dims) => {
            ScratchHandle::SemaphoreGrid(SemaphoreGrid { value, dims: dims.clone() })
        }
        ScratchSpec::Smem(t) => ScratchHandle::Smem(SmemRef {
            value,
            dtype: t.dtype,
            memref_ty: memref_type(ctx, t, &t.dims, MemorySpace::Smem),
        }),
    }
}
