//! `emit_pipeline`: HBM operands streamed through double-buffered VMEM blocks.

use std::marker::PhantomData;
use std::panic::Location;

use tpu_kernel::{PipelineOperand, VmemSlice};

use crate::cx::Kx;
use crate::dma::HbmView;
use crate::kind::{Data, Int};
use crate::scalar::{Index, Scalar};
use crate::stream::Chunk;

/// An HBM operand streamed by [`Kx::emit_pipeline`] in blocks of `rows` rows along its first
/// dimension (and whole along the others): step `s` covers rows `s * rows..(s + 1) * rows`.
pub struct Piped<'c, const E: usize, K: Data> {
    raw: Option<PipelineOperand>,
    kx: PhantomData<Kx<'c>>,
    kind: PhantomData<K>,
}

impl<'c, const E: usize, K: Data> Piped<'c, E, K> {
    /// `view` in whole blocks of `block_shape` laid end to end along its first dimension.
    pub fn rows(view: &HbmView<'c, E, K>, block_shape: [i64; E]) -> Self {
        Self {
            raw: view.raw().map(|view| PipelineOperand::rows(view, block_shape)),
            kx: PhantomData,
            kind: PhantomData,
        }
    }
}

impl<'c> Kx<'c> {
    /// Runs `body(step, inputs, outputs)` for the steps `begin..end`, the inputs' blocks filled
    /// by the DMA of the step before, the outputs' blocks copied to HBM after it
    /// (`emit_pipeline`). `inputs` and `outputs` are the blocks of the step, in the order of the
    /// operands.
    #[track_caller]
    pub fn emit_pipeline<const E: usize, K: Data>(
        self,
        begin: impl Into<Index<'c>>,
        end: impl Into<Index<'c>>,
        inputs: &[Piped<'c, E, K>],
        outputs: &[Piped<'c, E, K>],
        body: impl FnOnce(Scalar<'c, Int>, &[Chunk<'_, 'c, E, K>], &[Chunk<'_, 'c, E, K>]),
    ) {
        let at = Location::caller();
        let (begin, end) = (begin.into().arg(), end.into().arg());
        let gather = |operands: &[Piped<'c, E, K>]| -> Option<Vec<PipelineOperand>> {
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
                    if self.failed() { Err(Self::refused()) } else { Ok(()) }
                })
            })
        });
    }
}

/// The blocks of one step, as chunks.
fn blocks<'a, 'c, const E: usize, K: Data>(
    kx: Kx<'c>,
    slices: &'a [VmemSlice<'a>],
) -> Vec<Chunk<'a, 'c, E, K>> {
    slices.iter().map(|slice| Chunk::new(kx, slice)).collect()
}
