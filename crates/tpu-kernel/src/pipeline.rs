//! Software pipelining of HBM operands through VMEM (Kiln's `EmitPipeline`,
//! `kiln/lib/pipeline.cc`) and synchronous copies (Kiln's `SyncCopy`).
//!
//! Both are built on the DMA ops the rest of the builder uses. Their copies
//! are not counted by [`KernelBuilder::wait`]'s bookkeeping, because a
//! pipelined copy starts in one loop iteration (or before the loop) and is
//! waited for in the next. They are safe anyway: each function waits for
//! every copy it starts before it returns, and its VMEM blocks and
//! semaphores are allocated in a `tpu.region` of their own, which the kernel
//! body only sees as [`VmemSlice`]s, which no DMA accepts.

use std::fmt;
use std::rc::Rc;

use mosaic_ir::dialects::arith::CmpIPredicate::{Sge, Sgt, Slt};
use mosaic_ir::dialects::tpu::{EnqueueDmaOp, WaitDma2Op};
use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{DmaSemaphoreType, MemRefType, MemorySpace, scalar_type};
use tpu_types::{DType, TensorSpec};

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::spec::ScratchSpec;
use crate::values::{DmaSemaphores, HbmView, Ix, Scalar, ScalarArg, Vmem, VmemBuffer, VmemSlice};

/// Pipelined operands have two slots: the body works on one while the other
/// is being copied.
const SLOTS: i32 = 2;

/// The part of an HBM operand one pipeline step covers (Kiln's
/// `BlockRegion`): an offset and a size per dimension.
///
/// A size may be smaller than the block shape (at the edge of an array); the
/// rest of the VMEM block is then left as it was. A size given as a
/// [`Scalar`] is only known at run time ([`Ix::ds_dynamic`]). As for any
/// DMA, offsets and run-time sizes along the last two dimensions should be
/// provable multiples of the tile size ([`KernelBuilder::multiple_of`]).
#[derive(Clone, Debug)]
pub struct BlockRegion {
    /// First element along each dimension.
    pub offsets: Vec<ScalarArg>,
    /// Number of elements along each dimension.
    pub sizes: Vec<ScalarArg>,
}

impl BlockRegion {
    /// `sizes` elements from `offsets`.
    pub fn new(offsets: impl Into<Vec<ScalarArg>>, sizes: impl Into<Vec<ScalarArg>>) -> Self {
        Self { offsets: offsets.into(), sizes: sizes.into() }
    }
}

/// An HBM operand streamed by [`KernelBuilder::emit_pipeline`] through VMEM
/// blocks of `block_shape` (Kiln's `PipelineOperand`): step `s` copies
/// `region(s)` of `hbm` into a block (inputs), or a block into `region(s)`
/// after the step (outputs).
#[derive(Clone)]
pub struct PipelineOperand {
    /// The array, or a part of it.
    pub hbm: HbmView,
    /// Shape of the VMEM block of one step; the rank of `hbm`.
    pub block_shape: Vec<i64>,
    /// The region of `hbm` step `step` covers. It runs at build time, once
    /// per copy, and may record scalar arithmetic (`step * 128`).
    #[allow(clippy::type_complexity)]
    pub region: Rc<dyn Fn(&mut KernelBuilder<'_>, Scalar) -> Result<BlockRegion, KernelError>>,
}

impl PipelineOperand {
    /// `hbm` in blocks of `block_shape`, step `step` covering
    /// `region(k, step)`.
    pub fn new<F>(hbm: impl Into<HbmView>, block_shape: impl Into<Vec<i64>>, region: F) -> Self
    where
        F: Fn(&mut KernelBuilder<'_>, Scalar) -> Result<BlockRegion, KernelError> + 'static,
    {
        Self { hbm: hbm.into(), block_shape: block_shape.into(), region: Rc::new(region) }
    }

    /// `hbm` in whole blocks of `block_shape` laid end to end along its first
    /// dimension: step `s` covers rows `[s * rows, (s + 1) * rows)`, `rows`
    /// being `block_shape[0]`, and all of the other dimensions.
    pub fn rows(hbm: impl Into<HbmView>, block_shape: impl Into<Vec<i64>>) -> Self {
        let block_shape = block_shape.into();
        let block = block_shape.clone();
        Self::new(hbm, block_shape, move |k, step| {
            let sizes = block
                .iter()
                .map(|&size| i32::try_from(size).map(ScalarArg::Const))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| KernelError::Shape(format!("block {block:?} is too large")))?;
            let rows = match sizes.first() {
                Some(&ScalarArg::Const(rows)) => rows,
                _ => {
                    return Err(KernelError::Shape("a pipelined block is at least 1-D".to_owned()));
                }
            };
            // A multiple of the block by construction; Mosaic needs to know
            // it when the rows are tiled.
            let first = k.imul(step, rows);
            let first = k.multiple_of(first, rows);
            let mut offsets = vec![ScalarArg::Const(0); block.len()];
            offsets[0] = first.into();
            Ok(BlockRegion { offsets, sizes })
        })
    }
}

impl fmt::Debug for PipelineOperand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineOperand")
            .field("hbm", &self.hbm)
            .field("block_shape", &self.block_shape)
            .finish_non_exhaustive()
    }
}

/// What the body of [`KernelBuilder::emit_pipeline`] sees at one step
/// (Kiln's `PipelineStep`).
#[derive(Debug)]
pub struct PipelineStep<'a> {
    /// The step, in `begin..end`.
    pub step: Scalar,
    /// The VMEM block of each input, filled for this step (the whole block,
    /// even where the step's region is smaller). The body may change it, to
    /// mask padding for instance.
    pub inputs: Vec<VmemSlice<'a>>,
    /// The VMEM block of each output. Once the body returns, the part of each
    /// that the step's region covers is copied to HBM, so the body must write
    /// all of that part.
    pub outputs: Vec<VmemSlice<'a>>,
}

/// Which way a pipelined copy goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    /// HBM to VMEM: an input.
    ToVmem,
    /// VMEM to HBM: an output.
    ToHbm,
}

/// A pipelined operand, resolved against its array.
struct Pipelined<'p> {
    operand: &'p PipelineOperand,
    /// The HBM view, as a memref value.
    hbm: Value,
    hbm_ty: TypeHandle,
    /// The slots: `[2, block...]`, or `[2 * block]` for a 1-D block.
    slots: TensorSpec,
}

impl Pipelined<'_> {
    fn block(&self) -> &[i64] {
        &self.operand.block_shape
    }
}

/// The VMEM slots of a pipelined operand and one DMA semaphore per slot.
struct Slots {
    buffer: VmemBuffer,
    semaphores: DmaSemaphores,
}

impl KernelBuilder<'_> {
    /// Software-pipelines a loop over the steps `begin..end` (`0 <= begin`)
    /// that streams HBM operands through double-buffered VMEM blocks (Kiln's
    /// `EmitPipeline`): while `body` works on step `s`, the input copies of
    /// step `s + 1` and the output copies of step `s - 1` may be in flight.
    ///
    /// The VMEM blocks (two per operand) and their DMA semaphores are
    /// allocated in a `tpu.region` that lives for the pipeline; every copy has
    /// finished when this returns. `body` gets the step and the blocks of
    /// the step ([`PipelineStep`]); as in [`Self::fori_loop`], DMAs it starts
    /// must be waited for within the step.
    ///
    /// An output slot is reused two steps later, so the copy out of step
    /// `s - 2` is waited for before `body` runs step `s`; the last two are
    /// waited for after the loop. A single step therefore never prefetches
    /// and never waits for a slot.
    pub fn emit_pipeline(
        &mut self,
        begin: impl Into<ScalarArg>,
        end: impl Into<ScalarArg>,
        inputs: &[PipelineOperand],
        outputs: &[PipelineOperand],
        body: impl FnOnce(&mut Self, &PipelineStep<'_>) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        let (begin, end) = (begin.into(), end.into());
        if let ScalarArg::Const(first) = begin
            && first < 0
        {
            let message = format!("a pipeline starts at a step >= 0, got {first}");
            return Err(KernelError::Grid(message));
        }
        let mut operands = Vec::with_capacity(inputs.len() + outputs.len());
        let mut specs = Vec::with_capacity(2 * (inputs.len() + outputs.len()));
        for operand in inputs.iter().chain(outputs) {
            let pipelined = self.pipelined(operand)?;
            specs.push(ScratchSpec::Vmem(pipelined.slots.clone()));
            specs.push(ScratchSpec::DmaSemaphores(i64::from(SLOTS)));
            operands.push(pipelined);
        }
        let input_count = inputs.len();
        self.run_scoped(&specs, |k, scratch| {
            let mut slots = Vec::with_capacity(operands.len());
            for i in 0..operands.len() {
                let buffer = scratch.take_vmem(2 * i)?;
                let semaphores = scratch.take_semaphores(2 * i + 1)?;
                slots.push(Slots { buffer, semaphores });
            }
            let (in_ops, out_ops) = operands.split_at(input_count);
            let (in_slots, out_slots) = slots.split_at(input_count);
            let nonempty = k.compare(begin, Slt, end);
            k.when(nonempty, |k| {
                if !in_ops.is_empty() {
                    let first = k.scalar(begin);
                    k.start_copies(in_ops, in_slots, first, Way::ToVmem)?;
                }
                k.fori_loop_dynamic(begin, end, 1, (), |k, step, ()| {
                    if !in_ops.is_empty() {
                        let next = k.iadd(step, 1);
                        let more = k.compare(next, Slt, end);
                        k.when(more, |k| k.start_copies(in_ops, in_slots, next, Way::ToVmem))?;
                        k.wait_copies(in_ops, in_slots, step, Way::ToVmem)?;
                    }
                    if !out_ops.is_empty() {
                        // The output slots of this step were last copied out
                        // at step - 2.
                        let reuse_from = k.shifted(begin, SLOTS);
                        let reused = k.compare(step, Sge, reuse_from);
                        k.when(reused, |k| {
                            let previous = k.isub(step, SLOTS);
                            k.wait_copies(out_ops, out_slots, previous, Way::ToHbm)
                        })?;
                    }
                    let slot = k.irem(step, SLOTS);
                    let blocks = PipelineStep {
                        step,
                        inputs: k.slot_views(in_ops, in_slots, slot)?,
                        outputs: k.slot_views(out_ops, out_slots, slot)?,
                    };
                    body(k, &blocks)?;
                    k.start_copies(out_ops, out_slots, step, Way::ToHbm)
                })?;
                if !out_ops.is_empty() {
                    // The loop waited for every output copy but the last two.
                    let last = k.isub(end, 1);
                    let two_or_more = k.compare(last, Sgt, begin);
                    k.when(two_or_more, |k| {
                        let before_last = k.isub(end, 2);
                        k.wait_copies(out_ops, out_slots, before_last, Way::ToHbm)
                    })?;
                    k.wait_copies(out_ops, out_slots, last, Way::ToHbm)?;
                }
                Ok(())
            })
        })
    }

    /// Copies `src` (an HBM array or part of one) into `dst` (a VMEM ref,
    /// buffer or part of one) and waits for the copy (Kiln's `SyncCopy`,
    /// `pltpu.sync_copy`). The semaphore lives in a `tpu.region` around the
    /// copy.
    pub fn sync_copy_in(
        &mut self,
        src: impl Into<HbmView>,
        dst: &impl Vmem,
    ) -> Result<(), KernelError> {
        let src = src.into();
        self.sync_copy(&src, dst, Way::ToVmem)
    }

    /// Copies `src` (a VMEM ref, buffer or part of one) into `dst` (an HBM
    /// array or part of one) and waits for the copy, like
    /// [`Self::sync_copy_in`].
    pub fn sync_copy_out(
        &mut self,
        src: &impl Vmem,
        dst: impl Into<HbmView>,
    ) -> Result<(), KernelError> {
        let dst = dst.into();
        self.sync_copy(&dst, src, Way::ToHbm)
    }

    fn sync_copy(&mut self, hbm: &HbmView, vmem: &impl Vmem, way: Way) -> Result<(), KernelError> {
        let access = vmem.access();
        let index = vmem.index().to_vec();
        let elem = scalar_type(self.ctx, access.dtype);
        let dims = self.dims_of(access.tile_ty);
        let vmem_ty: TypeHandle = MemRefType::get(self.ctx, dims, elem, MemorySpace::Vmem).into();
        self.run_scoped(&[ScratchSpec::DmaSemaphore], |k, scratch| {
            let semaphore = scratch.take_semaphore(0)?;
            let (remote, remote_ty) =
                k.memref_view(hbm.base.value, hbm.base.memref_ty, &hbm.index)?;
            let (local, local_ty) = k.memref_view(access.value, vmem_ty, &index)?;
            k.check_dma_shapes(remote_ty, local_ty)?;
            let (src, dst) = match way {
                Way::ToVmem => (remote, local),
                Way::ToHbm => (local, remote),
            };
            let op = EnqueueDmaOp::new(k.ctx, src, dst, semaphore.value);
            k.push(op);
            let op = WaitDma2Op::new(k.ctx, semaphore.value, src, dst);
            k.push(op);
            Ok(())
        })
    }

    /// Checks `operand` against its array and works out its slots.
    fn pipelined<'p>(
        &mut self,
        operand: &'p PipelineOperand,
    ) -> Result<Pipelined<'p>, KernelError> {
        let view = &operand.hbm;
        let (hbm, hbm_ty) = self.memref_view(view.base.value, view.base.memref_ty, &view.index)?;
        let (dims, elem) = match hbm_ty.deref(self.ctx).downcast_ref::<MemRefType>() {
            Some(memref) => (memref.shape().to_vec(), memref.elem()),
            None => {
                let message = "pipelined operands must be HBM arrays";
                return Err(KernelError::Operand(message.to_owned()));
            }
        };
        let block = &operand.block_shape;
        if block.is_empty() || block.len() != dims.len() {
            return Err(KernelError::Shape(format!(
                "block {block:?} and array {dims:?} differ in rank (pipelined arrays are at least \
                 1-D)"
            )));
        }
        if block.iter().any(|&size| size <= 0 || i32::try_from(size).is_err()) {
            return Err(KernelError::Shape(format!("block {block:?} must have positive sizes")));
        }
        let dtype = element_dtype(self.ctx, elem)?;
        let slot_dims = if let [size] = block.as_slice() {
            // A `[2, B]` buffer would be tiled two rows at a time, so one row
            // (one slot) could not be the target of a DMA. The slots go side
            // by side in a flat `[2 B]` buffer instead, as in Pallas'
            // `BufferedRef` and Kiln.
            let flat = size
                .checked_mul(i64::from(SLOTS))
                .filter(|&flat| i32::try_from(flat).is_ok())
                .ok_or_else(|| KernelError::Shape(format!("block {block:?} is too large")))?;
            vec![flat]
        } else {
            let mut slot_dims = vec![i64::from(SLOTS)];
            slot_dims.extend_from_slice(block);
            slot_dims
        };
        Ok(Pipelined { operand, hbm, hbm_ty, slots: TensorSpec::new(dtype, slot_dims) })
    }

    /// `arg + by`, folded when `arg` is a constant.
    fn shifted(&mut self, arg: ScalarArg, by: i32) -> ScalarArg {
        match arg {
            ScalarArg::Const(value) => ScalarArg::Const(value.saturating_add(by)),
            ScalarArg::Value(value) => self.iadd(value, by).into(),
        }
    }

    /// The whole slot `slot` of each operand, as the body sees it.
    fn slot_views<'s>(
        &mut self,
        operands: &[Pipelined<'_>],
        slots: &'s [Slots],
        slot: Scalar,
    ) -> Result<Vec<VmemSlice<'s>>, KernelError> {
        let mut views = Vec::with_capacity(operands.len());
        for (operand, slots) in operands.iter().zip(slots) {
            let view = match operand.block() {
                &[size] => {
                    let start = self.flat_slot_start(slot, size)?;
                    slots.buffer.at([Ix::ds(start, size)])
                }
                _ => slots.buffer.at([Ix::at(slot)]),
            };
            views.push(view);
        }
        Ok(views)
    }

    /// First element of slot `slot` in a flat buffer of 1-D blocks of `size`.
    fn flat_slot_start(&mut self, slot: Scalar, size: i64) -> Result<Scalar, KernelError> {
        let size = i32::try_from(size)
            .map_err(|_| KernelError::Shape(format!("a block of {size} is too large")))?;
        let start = self.imul(slot, size);
        Ok(self.multiple_of(start, size))
    }

    /// The two sides and the semaphore of the copy of step `step` of
    /// `operand`: (HBM region, VMEM slot or its leading part, semaphore).
    fn block_copy(
        &mut self,
        operand: &Pipelined<'_>,
        slots: &Slots,
        step: Scalar,
    ) -> Result<(Value, Value, Value), KernelError> {
        let region = (operand.operand.region)(self, step)?;
        let block = operand.block();
        let rank = block.len();
        if region.offsets.len() != rank || region.sizes.len() != rank {
            return Err(KernelError::Index(format!(
                "a block region of a rank {rank} array needs {rank} offsets and sizes, got {} \
                 and {}",
                region.offsets.len(),
                region.sizes.len()
            )));
        }
        let slot = self.irem(step, SLOTS);
        let mut hbm_index = Vec::with_capacity(rank);
        let mut slot_index = Vec::with_capacity(rank + 1);
        if rank > 1 {
            slot_index.push(Ix::at(slot));
        }
        for (axis, (&offset, &size)) in region.offsets.iter().zip(&region.sizes).enumerate() {
            hbm_index.push(sized(offset, size, block[axis])?);
            let start = if rank == 1 {
                self.flat_slot_start(slot, block[0])?.into()
            } else {
                ScalarArg::Const(0)
            };
            slot_index.push(sized(start, size, block[axis])?);
        }
        let (hbm, hbm_ty) = self.memref_view(operand.hbm, operand.hbm_ty, &hbm_index)?;
        let (vmem, vmem_ty) =
            self.memref_view(slots.buffer.access.value, slots.buffer.memref_ty, &slot_index)?;
        self.check_dma_shapes(hbm_ty, vmem_ty)?;
        let semaphore = self.slot_semaphore(&slots.semaphores, slot)?;
        Ok((hbm, vmem, semaphore))
    }

    /// Starts the copy of step `step` of each of `operands`.
    fn start_copies(
        &mut self,
        operands: &[Pipelined<'_>],
        slots: &[Slots],
        step: Scalar,
        way: Way,
    ) -> Result<(), KernelError> {
        for (operand, slots) in operands.iter().zip(slots) {
            let (hbm, vmem, semaphore) = self.block_copy(operand, slots, step)?;
            let (src, dst) = if way == Way::ToVmem { (hbm, vmem) } else { (vmem, hbm) };
            let op = EnqueueDmaOp::new(self.ctx, src, dst, semaphore);
            self.push(op);
        }
        Ok(())
    }

    /// Waits for the copy of step `step` of each of `operands`.
    fn wait_copies(
        &mut self,
        operands: &[Pipelined<'_>],
        slots: &[Slots],
        step: Scalar,
        way: Way,
    ) -> Result<(), KernelError> {
        for (operand, slots) in operands.iter().zip(slots) {
            let (hbm, vmem, semaphore) = self.block_copy(operand, slots, step)?;
            let (src, dst) = if way == Way::ToVmem { (hbm, vmem) } else { (vmem, hbm) };
            let op = WaitDma2Op::new(self.ctx, semaphore, src, dst);
            self.push(op);
        }
        Ok(())
    }

    /// Semaphore `slot` of `semaphores` (`sems.at[slot]`).
    fn slot_semaphore(
        &mut self,
        semaphores: &DmaSemaphores,
        slot: Scalar,
    ) -> Result<Value, KernelError> {
        let elem: TypeHandle = DmaSemaphoreType::get(self.ctx).into();
        let ty: TypeHandle =
            MemRefType::get(self.ctx, vec![semaphores.len], elem, MemorySpace::SemaphoreMem).into();
        Ok(self.memref_view(semaphores.value, ty, &[Ix::at(slot)])?.0)
    }
}

/// `size` elements from `start` along a dimension whose blocks have `block`
/// elements.
fn sized(start: ScalarArg, size: ScalarArg, block: i64) -> Result<Ix, KernelError> {
    match size {
        ScalarArg::Const(size) if size <= 0 || i64::from(size) > block => Err(KernelError::Index(
            format!("a block region of {size} elements along a block of {block}"),
        )),
        ScalarArg::Const(size) => Ok(Ix::ds(start, i64::from(size))),
        ScalarArg::Value(size) => Ok(Ix::ds_dynamic(start, size)),
    }
}

/// The element type of an array, from its MLIR type. Mosaic integers are
/// signless, so an integer array is seen as signed.
fn element_dtype(ctx: &Context, elem: TypeHandle) -> Result<DType, KernelError> {
    [DType::F32, DType::BF16, DType::F16, DType::S32, DType::S16, DType::S8]
        .into_iter()
        .find(|&dtype| scalar_type(ctx, dtype) == elem)
        .ok_or_else(|| {
            KernelError::Operand(
                "pipelined arrays have 32-, 16- or 8-bit float or integer elements".to_owned(),
            )
        })
}
