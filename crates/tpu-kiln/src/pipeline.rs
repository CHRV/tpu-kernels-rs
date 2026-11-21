//! `emit_pipeline`: HBM operands streamed through buffered VMEM blocks (two slots, or more for
//! an input given [`Piped::num_slots`]).

use std::marker::PhantomData;
use std::ops::Deref;
use std::panic::Location;

use tpu_kernel::{PipelineOperand, ScalarArg};

use crate::cx::Kx;
use crate::dma::HbmView;
use crate::kind::{Data, Int, Mask};
use crate::scalar::{Index, Scalar};
use crate::stream::Chunk;

/// An HBM operand streamed by [`Kx::emit_pipeline`] in blocks of `rows` rows along its first
/// dimension (and whole along the others): block `b` covers rows `b * rows..(b + 1) * rows`,
/// and step `s` works on block `s` unless the operand is an output given a
/// [`Piped::block_index`].
pub struct Piped<'c, const E: usize, K: Data> {
    raw: Option<PipelineOperand<'c>>,
    kx: Kx<'c>,
    kind: PhantomData<K>,
}

impl<'c, const E: usize, K: Data> Piped<'c, E, K> {
    /// `view` in whole blocks of `block_shape` laid end to end along its first dimension.
    pub fn rows(view: &HbmView<'c, E, K>, block_shape: [i64; E]) -> Self {
        Self {
            raw: view.raw().map(|view| PipelineOperand::rows(view, block_shape)),
            kx: view.kx(),
            kind: PhantomData,
        }
    }

    /// The same output, step `s` working on block `index(s)` (Kiln's `block_index`):
    /// consecutive steps with the same block share it, its contents carrying over, and it is
    /// copied out after the last of them, as the `k` steps of a matmul block. `index` runs
    /// while the kernel is built, once before the loop and once per step; blocks may come in
    /// any order, and two consecutive blocks must not overlap.
    #[track_caller]
    pub fn block_index(self, index: impl Fn(Scalar<'c, Int>) -> Scalar<'c, Int> + 'c) -> Self {
        let (at, kx) = (Location::caller(), self.kx);
        let raw = self.raw.map(|raw| {
            raw.block_index(move |b, step| {
                kx.within(b, at, || {
                    // A block known while building is materialized here, in the region of
                    // the step that asked for it.
                    let block = index(kx.scalar::<Int>(step)).arg().and_then(|arg| {
                        kx.emit(|b| {
                            Ok(match arg {
                                ScalarArg::Value(block) => block,
                                ScalarArg::Const(block) => b.constant(block),
                            })
                        })
                    });
                    kx.region_done()?;
                    block.ok_or_else(Kx::refused)
                })
            })
        });
        Self { raw, kx, kind: PhantomData }
    }

    /// The same input through `slots` VMEM slots (at least 2; Kiln's `num_slots`): its copies
    /// run up to `slots - 1` steps ahead of the step the body works on. Outputs have 2.
    pub fn num_slots(self, slots: i32) -> Self {
        Self { raw: self.raw.map(|raw| raw.num_slots(slots)), ..self }
    }
}

/// One operand's block at one step of [`Kx::emit_pipeline`] (Kiln's `PipelineBlock`): a
/// [`Chunk`] (it dereferences to one, to be loaded and stored), its block index, and whether
/// the step is the first or the last of the block.
pub struct PipelineBlock<'a, 'c, const E: usize, K: Data> {
    chunk: Chunk<'a, 'c, E, K>,
    index: Scalar<'c, Int>,
    first: Scalar<'c, Mask>,
    last: Scalar<'c, Mask>,
}

impl<'a, 'c, const E: usize, K: Data> PipelineBlock<'a, 'c, E, K> {
    /// The block index: `block_index(step)`, or the step.
    pub fn index(&self) -> Scalar<'c, Int> {
        self.index
    }

    /// Whether this step is the first of the block: known `true` for inputs and for outputs
    /// without a block index, where every step has a block of its own.
    pub fn is_first_step(&self) -> Scalar<'c, Mask> {
        self.first
    }

    /// Whether this step is the last of the block, after which an output block is copied out:
    /// known `true` where every step has a block of its own.
    pub fn is_last_step(&self) -> Scalar<'c, Mask> {
        self.last
    }
}

impl<'a, 'c, const E: usize, K: Data> Deref for PipelineBlock<'a, 'c, E, K> {
    type Target = Chunk<'a, 'c, E, K>;

    fn deref(&self) -> &Self::Target {
        &self.chunk
    }
}

impl<'c> Kx<'c> {
    /// Runs `body(step, inputs, outputs)` for the steps `begin..end`, the inputs' blocks filled
    /// by DMAs started at earlier steps, the outputs' blocks copied to HBM after the last step of
    /// each (`emit_pipeline`). `inputs` and `outputs` are the blocks of the step, in the order
    /// of the operands.
    #[track_caller]
    pub fn emit_pipeline<const E: usize, K: Data>(
        self,
        begin: impl Into<Index<'c>>,
        end: impl Into<Index<'c>>,
        inputs: &[Piped<'c, E, K>],
        outputs: &[Piped<'c, E, K>],
        body: impl FnOnce(
            Scalar<'c, Int>,
            &[PipelineBlock<'_, 'c, E, K>],
            &[PipelineBlock<'_, 'c, E, K>],
        ),
    ) {
        let at = Location::caller();
        let (begin, end) = (begin.into().arg(), end.into().arg());
        let gather = |operands: &[Piped<'c, E, K>]| -> Option<Vec<PipelineOperand<'c>>> {
            operands.iter().map(|operand| operand.raw.clone()).collect()
        };
        let (Some(begin), Some(end), Some(inputs), Some(outputs)) =
            (begin, end, gather(inputs), gather(outputs))
        else {
            return;
        };
        self.emit(|b| {
            b.emit_pipeline(begin, end, &inputs, &outputs, |b, step| {
                self.within(b, at, || {
                    let (inputs, outputs) =
                        (blocks(self, &step.inputs), blocks(self, &step.outputs));
                    body(self.scalar::<Int>(step.step), &inputs, &outputs);
                    self.region_done()
                })
            })
        });
    }
}

/// The blocks of one step, typed.
fn blocks<'a, 'c, const E: usize, K: Data>(
    kx: Kx<'c>,
    raw: &'a [tpu_kernel::PipelineBlock<'a>],
) -> Vec<PipelineBlock<'a, 'c, E, K>> {
    let flag = |flag: Option<tpu_kernel::Pred>| match flag {
        Some(pred) => kx.scalar::<Mask>(pred),
        None => kx.bool(true),
    };
    raw.iter()
        .map(|block| PipelineBlock {
            chunk: Chunk::new(kx, &block.vmem),
            index: kx.scalar::<Int>(block.index),
            first: flag(block.is_first_step),
            last: flag(block.is_last_step),
        })
        .collect()
}
