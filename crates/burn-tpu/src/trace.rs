//! Running the operations a client has collected: they become one program
//! ([`crate::lower`]), whose arguments are the tensors they read that have a
//! value, and whose results are the tensors they compute that are still
//! alive; then the tensors they dropped are freed. An operation that cannot
//! be lowered, or that reads such an operation's result, leaves its results
//! without a value (`State::failed`, reported when they are read) and the
//! others run.

use std::collections::HashSet;
use std::sync::Arc;

use burn_ir::{IrVisitorMut, OperationIr, TensorId, TensorIr};

use crate::client::{Place, State, Stored};
use crate::engine::{BufferId, Engine, Program};
use crate::lower::{self, Lowering};
use crate::{Error, dtype};

/// Replaces aliases by the tensors they stand for.
struct Resolve<'a>(&'a State);

impl IrVisitorMut for Resolve<'_> {
    fn visit_tensor_mut(&mut self, tensor: &mut TensorIr) {
        tensor.id = self.0.resolve(tensor.id);
    }
}

/// Runs `state.pending` on `engine`.
pub(crate) fn run(state: &mut State, engine: &dyn Engine) -> Result<(), Error> {
    let mut operations = std::mem::take(&mut state.pending);
    for op in &mut operations {
        op.visit_mut(&mut Resolve(state));
    }
    let dropped: HashSet<TensorId> = operations
        .iter()
        .filter_map(|op| match op {
            OperationIr::Drop(tensor) => Some(tensor.id),
            _ => None,
        })
        .collect();
    let result = execute(state, engine, &operations, &dropped);
    if let Err(error) = &result {
        // Nothing these operations compute has a value: later reads say why.
        let reason = error.to_string();
        for op in &operations {
            fail(state, op, &reason);
        }
    }
    for id in dropped {
        state.failed.remove(&id);
        if let Some(Stored { place: Place::Engine(buffer), .. }) = state.stored.remove(&id) {
            engine.free(buffer);
        }
    }
    result
}

fn execute(
    state: &mut State,
    engine: &dyn Engine,
    operations: &[OperationIr],
    dropped: &HashSet<TensorId>,
) -> Result<(), Error> {
    let mut cx = Lowering::default();
    for op in operations {
        // An operation that reads a tensor without a value, or that cannot be
        // lowered, gives no value either; the others still run.
        let failed = op.inputs().find_map(|t| state.failed.get(&t.id).cloned());
        let reason = match failed {
            Some(reason) => reason,
            None => match lower::lower(&mut cx, op) {
                Ok(()) => continue,
                Err(error) => error.to_string(),
            },
        };
        fail(state, op, &reason);
    }
    let results: Vec<TensorIr> =
        cx.defined.iter().filter(|t| !dropped.contains(&t.id)).cloned().collect();
    if results.is_empty() {
        return Ok(());
    }
    let mut inputs = Vec::with_capacity(cx.arguments.len());
    for tensor in &cx.arguments {
        inputs.push(buffer(state, engine, tensor)?);
    }
    for tensor in &results {
        // `defined` holds every output once (`Lowering::output`).
        let value = cx.values_of(tensor)?;
        cx.g.output(value)?;
    }
    let program = Arc::new(Program {
        text: cx.g.to_stablehlo("burn"),
        inputs: cx.g.arguments().to_vec(),
        outputs: cx.g.output_specs(),
    });
    let buffers = engine.run(&program, &inputs)?;
    for (tensor, buffer) in results.iter().zip(buffers) {
        let stored = Stored {
            place: Place::Engine(buffer),
            shape: tensor.shape.clone(),
            dtype: tensor.dtype,
        };
        state.stored.insert(tensor.id, stored);
    }
    Ok(())
}

/// Records that the results of `op` have no value, for `reason`.
fn fail(state: &mut State, op: &OperationIr, reason: &str) {
    for tensor in op.outputs() {
        state.failed.insert(tensor.id, reason.to_owned());
    }
}

/// The engine's array of the argument `tensor`, uploading its value if it
/// is still on the host.
fn buffer(state: &mut State, engine: &dyn Engine, tensor: &TensorIr) -> Result<BufferId, Error> {
    if let Some(reason) = state.failed.get(&tensor.id) {
        return Err(Error::Failed(reason.clone()));
    }
    let stored = state
        .stored
        .get_mut(&tensor.id)
        .ok_or_else(|| Error::Lowering(format!("tensor {} is read but has no value", tensor.id)))?;
    match &stored.place {
        Place::Engine(buffer) => Ok(*buffer),
        Place::Host(data) => {
            let buffer = engine.upload(dtype::to_host(data)?)?;
            stored.place = Place::Engine(buffer);
            Ok(buffer)
        }
    }
}
