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

use mosaic_ir::dialects::arith::CmpIPredicate::{Eq, Ne, Sge, Sgt, Slt};
use mosaic_ir::dialects::tpu::{EnqueueDmaOp, WaitDma2Op};
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{MemRefType, MemorySpace, scalar_type};
use tpu_types::{DType, TensorSpec};

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::spec::ScratchSpec;
use crate::values::{
    DmaSemaphores, HbmView, Ix, Pred, Scalar, ScalarArg, Vmem, VmemAccess, VmemBuffer, VmemSlice,
    private,
};

/// Pipelined operands have two slots by default, and outputs always: the
/// body works on one while the other is being copied.
const SLOTS: i32 = 2;

/// The part of an HBM operand one pipeline block covers (Kiln's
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

/// The region of an operand a block covers, recorded at build time.
type RegionFn<'f> = dyn Fn(&mut KernelBuilder<'_>, Scalar) -> Result<BlockRegion, KernelError> + 'f;

/// The block an output step works on, recorded at build time.
type BlockIndexFn<'f> = dyn Fn(&mut KernelBuilder<'_>, Scalar) -> Result<Scalar, KernelError> + 'f;

/// An HBM operand streamed by [`KernelBuilder::emit_pipeline`] through VMEM
/// blocks of `block_shape` (Kiln's `PipelineOperand`): step `s` works on
/// block `block_index(s)` (by default `s`), which covers `region(block)` of
/// `hbm`. An input block is copied in before its step; an output block is
/// copied out after the last of the consecutive steps that work on it.
///
/// The closures may borrow (`'f`) what outlives the pipeline, such as the
/// context of a typed front end.
#[derive(Clone)]
pub struct PipelineOperand<'f> {
    /// The array, or a part of it.
    pub hbm: HbmView,
    /// Shape of the VMEM block of one step; the rank of `hbm`.
    pub block_shape: Vec<i64>,
    /// The region of `hbm` block `block` covers. It runs at build time, once
    /// per copy, and may record scalar arithmetic (`block * 128`).
    pub region: Rc<RegionFn<'f>>,
    /// The block of each step, for outputs only (Kiln's `block_index`);
    /// `None` gives every step a block of its own, the step itself. It runs
    /// at build time, once before the loop and once per step.
    pub block_index: Option<Rc<BlockIndexFn<'f>>>,
    /// The number of VMEM slots (and DMA semaphores), at least 2 (Kiln's
    /// `num_slots`): an input is copied up to `num_slots - 1` steps ahead.
    /// Outputs have 2.
    pub num_slots: i32,
}

impl<'f> PipelineOperand<'f> {
    /// `hbm` in blocks of `block_shape`, block `block` covering
    /// `region(k, block)`.
    pub fn new<F>(hbm: impl Into<HbmView>, block_shape: impl Into<Vec<i64>>, region: F) -> Self
    where
        F: Fn(&mut KernelBuilder<'_>, Scalar) -> Result<BlockRegion, KernelError> + 'f,
    {
        Self {
            hbm: hbm.into(),
            block_shape: block_shape.into(),
            region: Rc::new(region),
            block_index: None,
            num_slots: SLOTS,
        }
    }

    /// `hbm` in whole blocks of `block_shape` laid end to end along its first
    /// dimension: block `b` covers rows `[b * rows, (b + 1) * rows)`, `rows`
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

    /// The same output, step `s` working on block `index(k, s)` (Kiln's
    /// `block_index`): consecutive steps with the same block share its VMEM
    /// slot, whose contents carry over from one to the next, and the block is
    /// copied out once, after the last of them (the `k` steps of a matmul
    /// block). Blocks may come in any order; coming back to a block starts it
    /// afresh (it is not copied back in) and copies it out again. Two
    /// consecutive blocks must cover disjoint parts of the array, since the
    /// copy out of one may still run while the next is written.
    pub fn block_index<F>(mut self, index: F) -> Self
    where
        F: Fn(&mut KernelBuilder<'_>, Scalar) -> Result<Scalar, KernelError> + 'f,
    {
        self.block_index = Some(Rc::new(index));
        self
    }

    /// The same input with `slots` VMEM slots (Kiln's `num_slots`, Pallas'
    /// `pl.Buffered(slots)`): the copies of the next `slots - 1` steps run
    /// while the body works on one, which helps when the blocks are small and
    /// each copy is short next to its latency.
    pub fn num_slots(mut self, slots: i32) -> Self {
        self.num_slots = slots;
        self
    }
}

impl fmt::Debug for PipelineOperand<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PipelineOperand")
            .field("hbm", &self.hbm)
            .field("block_shape", &self.block_shape)
            .field("accumulates", &self.block_index.is_some())
            .field("num_slots", &self.num_slots)
            .finish_non_exhaustive()
    }
}

/// One operand's block at one step of [`KernelBuilder::emit_pipeline`]
/// (Kiln's `PipelineBlock`). It can be loaded and stored like the
/// [`VmemSlice`] it holds.
#[derive(Clone, Debug)]
pub struct PipelineBlock<'a> {
    /// The VMEM block (Kiln's `ref`): the whole block, even where the
    /// region of the block is smaller.
    pub vmem: VmemSlice<'a>,
    /// The block index: `block_index(step)`, or the step.
    pub index: Scalar,
    /// Whether this step is the first of the block, `None` when every step
    /// is (inputs, and outputs without a block index): then nothing is
    /// recorded for it.
    pub is_first_step: Option<Pred>,
    /// Whether this step is the last of the block, after which the block is
    /// copied out; `None` when every step is.
    pub is_last_step: Option<Pred>,
}

impl PipelineBlock<'_> {
    /// Element type.
    pub fn dtype(&self) -> DType {
        self.vmem.dtype()
    }
}

impl Vmem for PipelineBlock<'_> {}

impl private::Sealed for PipelineBlock<'_> {
    fn access(&self) -> VmemAccess {
        self.vmem.access
    }

    fn index(&self) -> &[Ix] {
        &self.vmem.index
    }
}

/// What the body of [`KernelBuilder::emit_pipeline`] sees at one step
/// (Kiln's `PipelineStep`).
#[derive(Debug)]
pub struct PipelineStep<'a> {
    /// The step, in `begin..end`.
    pub step: Scalar,
    /// The block of each input, filled for this step. The body may change
    /// it, to mask padding for instance.
    pub inputs: Vec<PipelineBlock<'a>>,
    /// The block of each output. Its contents carry over between the steps
    /// of one block; after the last of them, the part of it that the block's
    /// region covers is copied to HBM, so the body must write all of that
    /// part.
    pub outputs: Vec<PipelineBlock<'a>>,
}

/// Which way a pipelined copy goes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    /// HBM to VMEM: an input.
    ToVmem,
    /// VMEM to HBM: an output.
    ToHbm,
}

/// Which slot a copy uses.
#[derive(Clone, Copy)]
enum Slot {
    /// The slot of step `s` of a pipeline starting at `begin`, of `slots`
    /// slots: `(s - begin) % slots`, computed after the region of the copy.
    OfStep { begin: ScalarArg, slots: i32 },
    /// This slot (an accumulating output, whose slot is carried, or a
    /// prologue copy).
    Is(Scalar),
}

/// A pipelined operand, resolved against its array.
struct Pipelined<'p, 'f> {
    operand: &'p PipelineOperand<'f>,
    /// The HBM view, as a memref value.
    hbm: Value,
    hbm_ty: TypeHandle,
    /// The slots: `[n, block...]`, or `[n * block]` for a 1-D block.
    slots: TensorSpec,
}

impl Pipelined<'_, '_> {
    fn block(&self) -> &[i64] {
        &self.operand.block_shape
    }

    fn accumulates(&self) -> bool {
        self.operand.block_index.is_some()
    }

    fn slot_count(&self) -> i32 {
        self.operand.num_slots
    }

    /// The slot of step `step` of a pipeline starting at `begin`.
    fn of_step(&self, begin: ScalarArg) -> Slot {
        Slot::OfStep { begin, slots: self.slot_count() }
    }
}

/// The VMEM slots of a pipelined operand and one DMA semaphore per slot.
struct Slots {
    buffer: VmemBuffer,
    semaphores: DmaSemaphores,
}

/// The slot bookkeeping of an output with a block index, carried from step
/// to step (Kiln's `OutputState`). Blocks alternate between the two slots,
/// switching whenever the block index changes.
#[derive(Clone, Copy)]
struct OutputState {
    /// The block of the previous step, and its slot.
    block: Scalar,
    slot: Scalar,
    /// The block of the step about to run, computed by the step before (or
    /// before the loop), so that each block index is computed once.
    next: Scalar,
    /// The block before `block`, whose copy out of the other slot may still
    /// be running; meaningful only when `has_previous` is 1.
    previous: Scalar,
    has_previous: Scalar,
}

/// The number of `i32` loop carries of an [`OutputState`].
const STATE_LEN: usize = 5;

impl OutputState {
    fn carries(states: &[OutputState]) -> Vec<Scalar> {
        states.iter().flat_map(|s| [s.block, s.slot, s.next, s.previous, s.has_previous]).collect()
    }

    fn from_carries(carries: &[Scalar]) -> Vec<OutputState> {
        carries
            .chunks_exact(STATE_LEN)
            .map(|c| OutputState {
                block: c[0],
                slot: c[1],
                next: c[2],
                previous: c[3],
                has_previous: c[4],
            })
            .collect()
    }
}

impl KernelBuilder<'_> {
    /// Software-pipelines a loop over the steps `begin..end` that streams
    /// HBM operands through buffered VMEM blocks (Kiln's `EmitPipeline`):
    /// while `body` works on step `s`, the input copies of the next
    /// `num_slots - 1` steps (step `s + 1` with the default two slots) and the
    /// copy out of the previous output block may be in flight. `begin` may be
    /// negative.
    ///
    /// The VMEM blocks (`num_slots` per input, two per output) and their DMA
    /// semaphores are allocated in a `tpu.region` that lives for the pipeline;
    /// every copy has finished when this returns. `body` gets the step and the
    /// blocks of the step ([`PipelineStep`]); as in [`Self::fori_loop`], DMAs
    /// it starts must be waited for within the step. Slots are used in turn
    /// from `begin`.
    ///
    /// An output without a block index has a block per step: its slot is
    /// reused two steps later, so the copy out of step `s - 2` is waited for
    /// before `body` runs step `s`, and the last two after the loop (a single
    /// step therefore never prefetches and never waits for a slot). An
    /// output with a block index ([`PipelineOperand::block_index`]) carries
    /// its slots through the loop: entering a new block flips its slot and
    /// waits for the copy out of the block before the previous one, which
    /// used that slot; the block is copied out after its last step.
    pub fn emit_pipeline(
        &mut self,
        begin: impl Into<ScalarArg>,
        end: impl Into<ScalarArg>,
        inputs: &[PipelineOperand<'_>],
        outputs: &[PipelineOperand<'_>],
        body: impl FnOnce(&mut Self, &PipelineStep<'_>) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        let (begin, end) = (begin.into(), end.into());
        if let Some(i) = inputs.iter().position(|input| input.block_index.is_some()) {
            return Err(KernelError::Operand(format!(
                "pipeline input {i} has a block index; only outputs span several steps"
            )));
        }
        if let Some(input) = inputs.iter().find(|input| input.num_slots < SLOTS) {
            return Err(KernelError::Operand(format!(
                "a pipeline input needs at least 2 slots, got {}",
                input.num_slots
            )));
        }
        if let Some(output) = outputs.iter().find(|output| output.num_slots != SLOTS) {
            return Err(KernelError::Operand(format!(
                "a pipeline output has 2 slots, got {}",
                output.num_slots
            )));
        }
        let mut operands = Vec::with_capacity(inputs.len() + outputs.len());
        let mut specs = Vec::with_capacity(2 * (inputs.len() + outputs.len()));
        for operand in inputs.iter().chain(outputs) {
            let pipelined = self.pipelined(operand)?;
            specs.push(ScratchSpec::Vmem(pipelined.slots.clone()));
            specs.push(ScratchSpec::DmaSemaphores(i64::from(operand.num_slots)));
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
            let per_step = out_ops.iter().any(|o| !o.accumulates());
            let accumulating = out_ops.iter().any(Pipelined::accumulates);
            let nonempty = k.compare(begin, Slt, end);
            k.when(nonempty, |k| {
                let initial = k.initial_states(out_ops, begin)?;
                if !in_ops.is_empty() {
                    k.start_prologue(in_ops, in_slots, begin, end)?;
                }
                let carried = OutputState::carries(&initial);
                let carried = k.fori_loop_dynamic(begin, end, 1, carried, |k, step, carried| {
                    if !in_ops.is_empty() {
                        k.start_prefetches(in_ops, in_slots, step, begin, end)?;
                        k.wait_copies(in_ops, in_slots, step, begin)?;
                    }
                    if per_step {
                        // The output slots of this step were last copied out
                        // at step - 2.
                        let reuse_from = k.shifted(begin, SLOTS);
                        let reused = k.compare(step, Sge, reuse_from);
                        k.when(reused, |k| {
                            let previous = k.isub(step, SLOTS);
                            k.wait_per_step(out_ops, out_slots, previous, begin)
                        })?;
                    }
                    // The slot of the step in two slots, shared by the inputs
                    // of two slots and the outputs without a block index.
                    let two_slot_inputs = in_ops.iter().any(|i| i.slot_count() == SLOTS);
                    let slot = if two_slot_inputs || per_step || in_ops.is_empty() && !accumulating
                    {
                        Some(k.step_slot(step, begin, SLOTS))
                    } else {
                        None
                    };
                    let mut input_blocks = Vec::with_capacity(in_ops.len());
                    for (operand, slots) in in_ops.iter().zip(in_slots) {
                        let slot = match operand.slot_count() {
                            SLOTS => slot.ok_or_else(missing_slot)?,
                            n => k.step_slot(step, begin, n),
                        };
                        let vmem = k.slot_view(operand, slots, slot)?;
                        input_blocks.push(PipelineBlock {
                            vmem,
                            index: step,
                            is_first_step: None,
                            is_last_step: None,
                        });
                    }
                    let states = OutputState::from_carries(&carried);
                    let (output_blocks, next_states) =
                        k.output_blocks(out_ops, out_slots, &states, step, slot, begin, end)?;
                    let blocks =
                        PipelineStep { step, inputs: input_blocks, outputs: output_blocks };
                    body(k, &blocks)?;
                    k.end_output_blocks(out_ops, out_slots, &blocks, &next_states, step, begin)?;
                    Ok(OutputState::carries(&next_states))
                })?;
                if per_step {
                    // The loop waited for every output copy but the last two.
                    let last = k.isub(end, 1);
                    let two_or_more = k.compare(last, Sgt, begin);
                    k.when(two_or_more, |k| {
                        let before_last = k.isub(end, 2);
                        k.wait_per_step(out_ops, out_slots, before_last, begin)
                    })?;
                    k.wait_per_step(out_ops, out_slots, last, begin)?;
                }
                // The loop waited for every copy of an accumulating output
                // but those of its last two blocks.
                let finals = OutputState::from_carries(&carried);
                let accumulating_outputs =
                    out_ops.iter().zip(out_slots).filter(|(operand, _)| operand.accumulates());
                for ((operand, slots), state) in accumulating_outputs.zip(finals) {
                    let had_previous = k.compare(state.has_previous, Eq, 1);
                    k.when(had_previous, |k| {
                        let other = k.isub(1, state.slot);
                        k.wait_block(operand, slots, state.previous, Slot::Is(other), Way::ToHbm)
                    })?;
                    k.wait_block(operand, slots, state.block, Slot::Is(state.slot), Way::ToHbm)?;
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
    fn pipelined<'p, 'f>(
        &mut self,
        operand: &'p PipelineOperand<'f>,
    ) -> Result<Pipelined<'p, 'f>, KernelError> {
        let view = &operand.hbm;
        let (hbm, hbm_ty) = self.memref_view(view.base.value, view.base.memref_ty, &view.index)?;
        let dims = match hbm_ty.deref(self.ctx).downcast_ref::<MemRefType>() {
            Some(memref) => memref.shape().to_vec(),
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
        // The array's own dtype, not one read back from the memref: Mosaic
        // integers are signless, so `i32` would not tell `u32` from `s32`, and
        // the slots' dtype picks the signed or unsigned ops on loaded tiles.
        let dtype = view.base.dtype;
        // There are no 64-bit tiles (as in Pallas) to load a block into.
        if dtype.bit_width() > 32 {
            return Err(KernelError::Operand(format!(
                "pipelined arrays have elements of at most 32 bits, got {dtype:?}"
            )));
        }
        let count = i64::from(operand.num_slots);
        let slot_dims = if let [size] = block.as_slice() {
            // A `[n, B]` buffer would be tiled several rows at a time, so one
            // row (one slot) could not be the target of a DMA. The slots go
            // side by side in a flat `[n B]` buffer instead, as in Pallas'
            // `BufferedRef` and Kiln.
            let flat = size
                .checked_mul(count)
                .filter(|&flat| i32::try_from(flat).is_ok())
                .ok_or_else(|| KernelError::Shape(format!("block {block:?} is too large")))?;
            vec![flat]
        } else {
            let mut slot_dims = vec![count];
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

    /// The slot of step `step` of a pipeline starting at `begin`, of `slots`
    /// slots: `(step - begin) % slots`, slot 0 at `begin` and never negative.
    /// From `begin = 0` that is `step % slots`. With two slots and a constant
    /// `begin > 0`, `step % 2` alternates as well (slot 1 at an odd `begin`);
    /// more slots have their first copies put in slots `0, 1, ..` before the
    /// loop, which only `(step - begin) % slots` agrees with.
    fn step_slot(&mut self, step: Scalar, begin: ScalarArg, slots: i32) -> Scalar {
        match begin {
            ScalarArg::Const(0) => self.irem(step, slots),
            ScalarArg::Const(first) if first > 0 && slots == SLOTS => self.irem(step, slots),
            _ => {
                let from_begin = self.isub(step, begin);
                self.irem(from_begin, slots)
            }
        }
    }

    /// The whole slot `slot` of `operand`, as the body sees it.
    fn slot_view<'s>(
        &mut self,
        operand: &Pipelined<'_, '_>,
        slots: &'s Slots,
        slot: Scalar,
    ) -> Result<VmemSlice<'s>, KernelError> {
        Ok(match operand.block() {
            &[size] => {
                let start = self.flat_slot_start(slot, size)?;
                slots.buffer.at([Ix::ds(start, size)])
            }
            _ => slots.buffer.at([Ix::at(slot)]),
        })
    }

    /// First element of slot `slot` in a flat buffer of 1-D blocks of `size`.
    fn flat_slot_start(&mut self, slot: Scalar, size: i64) -> Result<Scalar, KernelError> {
        let size = i32::try_from(size)
            .map_err(|_| KernelError::Shape(format!("a block of {size} is too large")))?;
        let start = self.imul(slot, size);
        Ok(self.multiple_of(start, size))
    }

    /// The state of each output with a block index before the first step,
    /// whose block takes slot 0.
    fn initial_states(
        &mut self,
        outputs: &[Pipelined<'_, '_>],
        begin: ScalarArg,
    ) -> Result<Vec<OutputState>, KernelError> {
        let mut states = Vec::new();
        let mut zero = None;
        for output in outputs {
            let Some(block_index) = &output.operand.block_index else {
                continue;
            };
            let first = self.scalar(begin);
            let block = block_index(self, first)?;
            let zero = *zero.get_or_insert_with(|| self.constant(0));
            states.push(OutputState {
                block,
                slot: zero,
                next: block,
                previous: zero,
                has_previous: zero,
            });
        }
        Ok(states)
    }

    /// The block of each output at step `step`, given the states of the
    /// outputs with a block index after the step before, and their states
    /// after this step. Entering a new block first waits for the copy out of
    /// the block before the previous one, whose slot it reuses.
    #[allow(clippy::too_many_arguments)]
    fn output_blocks<'s>(
        &mut self,
        outputs: &[Pipelined<'_, '_>],
        slots: &'s [Slots],
        states: &[OutputState],
        step: Scalar,
        step_slot: Option<Scalar>,
        begin: ScalarArg,
        end: ScalarArg,
    ) -> Result<(Vec<PipelineBlock<'s>>, Vec<OutputState>), KernelError> {
        // The block of the next step (the last step's own at the end), for
        // `is_last_step` and the next step's state.
        let mut next_blocks = Vec::with_capacity(states.len());
        if !states.is_empty() {
            let after = self.iadd(step, 1);
            let last = self.isub(end, 1);
            let probe = self.imin(after, last);
            for output in outputs {
                if let Some(block_index) = &output.operand.block_index {
                    next_blocks.push(block_index(self, probe)?);
                }
            }
        }
        let mut blocks = Vec::with_capacity(outputs.len());
        let mut next_states = Vec::with_capacity(states.len());
        let mut accumulating = states.iter().zip(next_blocks);
        for (output, slots) in outputs.iter().zip(slots) {
            if !output.accumulates() {
                let slot = step_slot.ok_or_else(missing_slot)?;
                let vmem = self.slot_view(output, slots, slot)?;
                blocks.push(PipelineBlock {
                    vmem,
                    index: step,
                    is_first_step: None,
                    is_last_step: None,
                });
                continue;
            }
            let (previous, next) = accumulating.next().ok_or_else(missing_slot)?;
            let block = previous.next;
            // False at the first step, whose block is the initial one.
            let changed = self.compare(block, Ne, previous.block);
            let flipped = self.isub(1, previous.slot);
            let slot = self.select(changed, flipped, previous.slot);
            let had_previous = self.compare(previous.has_previous, Eq, 1);
            let reuse = self.and(changed, had_previous);
            self.when(reuse, |k| {
                k.wait_block(output, slots, previous.previous, Slot::Is(slot), Way::ToHbm)
            })?;
            let vmem = self.slot_view(output, slots, slot)?;
            let at_begin = self.compare(step, Eq, begin);
            let is_first_step = self.or(at_begin, changed);
            let after = self.iadd(step, 1);
            let at_end = self.compare(after, Eq, end);
            let leaving = self.compare(next, Ne, block);
            let is_last_step = self.or(at_end, leaving);
            blocks.push(PipelineBlock {
                vmem,
                index: block,
                is_first_step: Some(is_first_step),
                is_last_step: Some(is_last_step),
            });
            let before = self.select(changed, previous.block, previous.previous);
            let has_previous = self.select(changed, 1, previous.has_previous);
            next_states.push(OutputState { block, slot, next, previous: before, has_previous });
        }
        Ok((blocks, next_states))
    }

    /// Starts the copies out of the output blocks that end at `step`: every
    /// block of an output without a block index, the block of an output with
    /// one after its last step.
    fn end_output_blocks(
        &mut self,
        outputs: &[Pipelined<'_, '_>],
        slots: &[Slots],
        blocks: &PipelineStep<'_>,
        states: &[OutputState],
        step: Scalar,
        begin: ScalarArg,
    ) -> Result<(), KernelError> {
        let mut states = states.iter();
        for ((output, slots), block) in outputs.iter().zip(slots).zip(&blocks.outputs) {
            match (output.accumulates(), block.is_last_step) {
                (true, Some(last)) => {
                    let state = *states.next().ok_or_else(missing_slot)?;
                    self.when(last, |k| {
                        k.start_block(output, slots, state.block, Slot::Is(state.slot), Way::ToHbm)
                    })?;
                }
                _ => self.start_block(output, slots, step, output.of_step(begin), Way::ToHbm)?,
            }
        }
        Ok(())
    }

    /// The two sides and the semaphore of the copy of block `block` of
    /// `operand` through slot `slot`: (HBM region, VMEM slot or its leading
    /// part, semaphore).
    fn block_copy(
        &mut self,
        operand: &Pipelined<'_, '_>,
        slots: &Slots,
        block: Scalar,
        slot: Slot,
    ) -> Result<(Value, Value, Value), KernelError> {
        let region = (operand.operand.region)(self, block)?;
        let shape = operand.block();
        let rank = shape.len();
        if region.offsets.len() != rank || region.sizes.len() != rank {
            return Err(KernelError::Index(format!(
                "a block region of a rank {rank} array needs {rank} offsets and sizes, got {} \
                 and {}",
                region.offsets.len(),
                region.sizes.len()
            )));
        }
        let slot = match slot {
            Slot::OfStep { begin, slots } => self.step_slot(block, begin, slots),
            Slot::Is(slot) => slot,
        };
        let mut hbm_index = Vec::with_capacity(rank);
        let mut slot_index = Vec::with_capacity(rank + 1);
        if rank > 1 {
            slot_index.push(Ix::at(slot));
        }
        for (axis, (&offset, &size)) in region.offsets.iter().zip(&region.sizes).enumerate() {
            hbm_index.push(sized(offset, size, shape[axis])?);
            let start = if rank == 1 {
                self.flat_slot_start(slot, shape[0])?.into()
            } else {
                ScalarArg::Const(0)
            };
            slot_index.push(sized(start, size, shape[axis])?);
        }
        let (hbm, hbm_ty) = self.memref_view(operand.hbm, operand.hbm_ty, &hbm_index)?;
        let (vmem, vmem_ty) =
            self.memref_view(slots.buffer.access.value, slots.buffer.memref_ty, &slot_index)?;
        self.check_dma_shapes(hbm_ty, vmem_ty)?;
        let semaphore = self.dma_semaphore_at(&slots.semaphores, slot.into())?;
        Ok((hbm, vmem, semaphore))
    }

    /// Starts the copy of block `block` of `operand` through `slot`.
    fn start_block(
        &mut self,
        operand: &Pipelined<'_, '_>,
        slots: &Slots,
        block: Scalar,
        slot: Slot,
        way: Way,
    ) -> Result<(), KernelError> {
        let (hbm, vmem, semaphore) = self.block_copy(operand, slots, block, slot)?;
        let (src, dst) = if way == Way::ToVmem { (hbm, vmem) } else { (vmem, hbm) };
        let op = EnqueueDmaOp::new(self.ctx, src, dst, semaphore);
        self.push(op);
        Ok(())
    }

    /// Waits for the copy of block `block` of `operand` through `slot`.
    fn wait_block(
        &mut self,
        operand: &Pipelined<'_, '_>,
        slots: &Slots,
        block: Scalar,
        slot: Slot,
        way: Way,
    ) -> Result<(), KernelError> {
        let (hbm, vmem, semaphore) = self.block_copy(operand, slots, block, slot)?;
        let (src, dst) = if way == Way::ToVmem { (hbm, vmem) } else { (vmem, hbm) };
        let op = WaitDma2Op::new(self.ctx, semaphore, src, dst);
        self.push(op);
        Ok(())
    }

    /// Starts the copies before the first step: step `begin` of every input,
    /// then, for an input of `n` slots, steps `begin + p` for `0 < p < n - 1`
    /// into slot `p` (Kiln's `StartInitialInputCopies`), those of one `p`
    /// under one guard `end - begin > p`, which cannot overflow.
    fn start_prologue(
        &mut self,
        inputs: &[Pipelined<'_, '_>],
        slots: &[Slots],
        begin: ScalarArg,
        end: ScalarArg,
    ) -> Result<(), KernelError> {
        let first = self.scalar(begin);
        let mut zero = None;
        for (input, slots) in inputs.iter().zip(slots) {
            // Two slots keep the slot of the step, which is slot 0 only from
            // an even `begin`.
            let slot = if input.slot_count() == SLOTS {
                input.of_step(begin)
            } else {
                Slot::Is(*zero.get_or_insert_with(|| self.constant(0)))
            };
            self.start_block(input, slots, first, slot, Way::ToVmem)?;
        }
        let most = inputs.iter().map(Pipelined::slot_count).max().unwrap_or(SLOTS);
        for ahead in 1..most - 1 {
            let span = self.isub(end, begin);
            let more = self.compare(span, Sgt, ahead);
            self.when(more, |k| {
                let step = k.iadd(first, ahead);
                let slot = k.constant(ahead);
                for (input, slots) in inputs.iter().zip(slots) {
                    if ahead < input.slot_count() - 1 {
                        k.start_block(input, slots, step, Slot::Is(slot), Way::ToVmem)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Starts, at step `step`, the copy of step `step + n - 1` of each input
    /// of `n` slots, those of one `n` under one guard (Kiln's
    /// `StartPrefetchInputCopies`): `step + 1 < end` for two slots,
    /// `end - step > n - 1` for more, which cannot overflow.
    fn start_prefetches(
        &mut self,
        inputs: &[Pipelined<'_, '_>],
        slots: &[Slots],
        step: Scalar,
        begin: ScalarArg,
        end: ScalarArg,
    ) -> Result<(), KernelError> {
        let mut counts: Vec<i32> = Vec::new();
        for input in inputs {
            if !counts.contains(&input.slot_count()) {
                counts.push(input.slot_count());
            }
        }
        for count in counts {
            let (next, more) = if count == SLOTS {
                let next = self.iadd(step, 1);
                (Some(next), self.compare(next, Slt, end))
            } else {
                let left = self.isub(end, step);
                (None, self.compare(left, Sgt, count - 1))
            };
            self.when(more, |k| {
                let target = match next {
                    Some(next) => next,
                    None => k.iadd(step, count - 1),
                };
                for (input, slots) in inputs.iter().zip(slots) {
                    if input.slot_count() == count {
                        k.start_block(input, slots, target, input.of_step(begin), Way::ToVmem)?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Waits for the copy of step `step` of each of `inputs`.
    fn wait_copies(
        &mut self,
        inputs: &[Pipelined<'_, '_>],
        slots: &[Slots],
        step: Scalar,
        begin: ScalarArg,
    ) -> Result<(), KernelError> {
        for (input, slots) in inputs.iter().zip(slots) {
            self.wait_block(input, slots, step, input.of_step(begin), Way::ToVmem)?;
        }
        Ok(())
    }

    /// Waits for the copy out of step `step` of each of `outputs` that has a
    /// block per step.
    fn wait_per_step(
        &mut self,
        outputs: &[Pipelined<'_, '_>],
        slots: &[Slots],
        step: Scalar,
        begin: ScalarArg,
    ) -> Result<(), KernelError> {
        for (output, slots) in outputs.iter().zip(slots) {
            if !output.accumulates() {
                self.wait_block(output, slots, step, output.of_step(begin), Way::ToHbm)?;
            }
        }
        Ok(())
    }
}

/// A slot asked for where none was worked out: a bug of this module.
fn missing_slot() -> KernelError {
    KernelError::Operand("emit_pipeline lost track of a slot".to_owned())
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
