//! The contract of an op: what it computes, on which data, and how closely.
use tpu_kernel::Kernel;
use tpu_transformer_kernels::Numerics;
use tpu_types::HostArray;

use crate::Result;
use crate::check::{Fault, generic_faults};

/// A kernel, its inputs, and the outputs it must produce.
pub struct Case {
    /// The kernel of the TPU backend.
    pub kernel: Kernel,
    /// The kernel's operands: inputs first, then the outputs it updates in place.
    pub inputs: Vec<HostArray>,
    /// The leading values of each output, in `f32`, computed on the host in
    /// `f64` from the same inputs. An output may be longer: its padding rows
    /// are not checked.
    pub expected: Vec<Vec<f32>>,
    /// The largest error allowed: `|got - want| / max(|want|, 1)`, so a value
    /// above 1 is compared relatively and a smaller one absolutely.
    pub tolerance: f32,
}

/// What the decoding of a model asks of an op, the phase tokamax calls a
/// benchmark `tag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// One token repeated on 16 rows: the weights bound the kernel.
    Decode,
    /// A chunk of 128 tokens, one per row.
    Chunk,
    /// Continuous batching: one row per slot.
    Batch,
}

/// An operation of the model as a contract. Implemented once per op and
/// shape; the TPU kernel is the backend, the host computation the oracle.
pub trait Op {
    /// Builds the kernel and the data: random inputs from a fixed seed and the
    /// host's `f64` result, which is what every backend is checked against.
    ///
    /// # Errors
    ///
    /// Fails if the kernel does not accept the shape.
    fn case(&self) -> Result<Case>;

    /// Wrong results the check must reject (the fault control). The default
    /// is [`generic_faults`] on the expected outputs; an op adds the faults of
    /// its own, such as a wrong mask, computed by a deliberately wrong host
    /// computation.
    ///
    /// # Errors
    ///
    /// Fails if a faulty computation cannot be built.
    fn faults(&self, case: &Case) -> Result<Vec<Fault>> {
        Ok(generic_faults(case))
    }
}

/// An op at a named shape, like a tokamax `ArgSpec`: the test and the check
/// on a TPU both iterate over these, so they cannot disagree on shapes.
pub struct Spec {
    /// A unique name: `rmsnorm/decode/f32`.
    pub name: String,
    /// The phase of the model that runs it.
    pub phase: Phase,
    /// The number format of its activations.
    pub numerics: Numerics,
    /// The op.
    pub op: Box<dyn Op>,
}

impl Spec {
    /// A spec of `op`.
    pub fn new(
        name: impl Into<String>,
        phase: Phase,
        numerics: Numerics,
        op: impl Op + 'static,
    ) -> Self {
        Self { name: name.into(), phase, numerics, op: Box::new(op) }
    }
}
