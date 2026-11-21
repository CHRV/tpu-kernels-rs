//! Running the operations a client has collected (those a read needs, in
//! canonical order: [`crate::schedule`]): they become one program
//! ([`crate::lower`]), whose arguments are the tensors they read that have a
//! value, and whose results are the tensors they compute that are still
//! alive; then the tensors they dropped are freed. An operation that cannot
//! be lowered, or that reads such an operation's result, leaves its results
//! without a value (`State::failed`, reported when they are read) and the
//! others run.
//!
//! A run with the structure of an earlier one ([`crate::cache`]) does not
//! lower or print anything: it runs the earlier run's program on its arrays.

use std::collections::HashSet;
use std::sync::Arc;

use burn_ir::{IrVisitorMut, OperationIr, TensorId, TensorIr, TensorStatus};
use burn_std::id::StreamId;
use tpu_types::{DType, HostArray, TensorSpec};

use crate::cache::{self, Entry, Run};
use crate::client::{Place, State, Stored};
use crate::engine::{BufferId, Engine, Program, note_stand_in};
use crate::lower::{self, Lowering};
use crate::operands::Operands;
use crate::schedule;
use crate::{Error, dtype};

/// Replaces aliases by the tensors they stand for.
struct Resolve<'a>(&'a State);

impl IrVisitorMut for Resolve<'_> {
    fn visit_tensor_mut(&mut self, tensor: &mut TensorIr) {
        tensor.id = self.0.resolve(tensor.id);
    }
}

/// Runs `state.pending` on `engine`: all of it, or what a read of `target`
/// on the current stream runs ([`schedule::split`]), the rest waiting for a
/// later run.
pub(crate) fn run(
    state: &mut State,
    engine: &dyn Engine,
    target: Option<TensorId>,
) -> Result<(), Error> {
    // Waiting operations keep the ids they were registered with: a `Drop` or
    // a `ReadWrite` read of an alias ends that alias, not its source
    // (`Views`). Dependencies go through what the ids stand for.
    let pending = std::mem::take(&mut state.pending);
    let now = match target {
        Some(target) => {
            let stream = StreamId::current().value;
            let targets = [state.resolve(target)];
            let (now, later) = schedule::split(pending, &targets, stream, |id| state.resolve(id));
            state.pending = later;
            now
        }
        None => pending,
    };
    let mut operations = match schedule::canonical(now, |id| state.resolve(id)) {
        Ok(operations) => operations,
        Err(selected) => {
            // Each selected stream is a prefix of the corresponding later
            // stream. Restore it so an invalid dependency cycle loses no work.
            state.pending.splice(0..0, selected);
            return Err(Error::Lowering("cyclic stream or tensor dependencies".to_owned()));
        }
    };
    // The tensors whose last use these operations are: those they drop, and
    // those they read for the last time (`ReadWrite`), which no `Drop`
    // follows (Burn's `HandleContainer` frees them at that read too).
    for op in &operations {
        match op {
            OperationIr::Drop(tensor) => {
                state.dead.insert(tensor.id);
            }
            _ => state
                .dead
                .extend(op.inputs().filter(|t| t.status == TensorStatus::ReadWrite).map(|t| t.id)),
        }
    }
    // The program sees the tensors that have the values, before `freeable`
    // forgets the aliases that end here.
    for op in &mut operations {
        op.visit_mut(&mut Resolve(state));
    }
    let dropped = freeable(state);
    let operands = Operands::of(&mut operations, &mut state.keys);
    let result = execute(state, engine, &operations, &operands, &dropped);
    if let Err(error) = &result {
        // Nothing these operations compute has a value: later reads say why.
        let reason = error.to_string();
        for op in &operations {
            fail(state, op, &reason);
        }
    }
    free(state, engine, dropped);
    result
}

/// The tensors whose values can be freed: the dead handles (`State::dead`)
/// that no waiting operation reads leave `State::dead` and are forgotten
/// (`Views::release`), and a value goes when its last handle does. The other
/// dead handles stay until the operations that read them have run.
///
/// Waiting operations have the ids they were registered with, so a handle is
/// waited for by its own id; an alias that waits keeps its source's value.
pub(crate) fn freeable(state: &mut State) -> HashSet<TensorId> {
    let waited_for: HashSet<TensorId> = state
        .pending
        .iter()
        .flat_map(|entry| entry.op.inputs().chain(entry.op.outputs()).map(|t| t.id))
        .collect();
    let (ended, kept): (HashSet<_>, HashSet<_>) =
        std::mem::take(&mut state.dead).into_iter().partition(|id| !waited_for.contains(id));
    state.dead = kept;
    ended.into_iter().filter_map(|id| state.views.release(id)).collect()
}

/// Forgets `tensors` and frees their arrays.
pub(crate) fn free(state: &mut State, engine: &dyn Engine, tensors: HashSet<TensorId>) {
    for id in tensors {
        state.failed.remove(&id);
        if let Some(Stored { place: Place::Engine(buffer), .. }) = state.stored.remove(&id) {
            engine.free(buffer);
        }
    }
}

fn execute(
    state: &mut State,
    engine: &dyn Engine,
    operations: &[OperationIr],
    operands: &Operands,
    dropped: &HashSet<TensorId>,
) -> Result<(), Error> {
    // A run that reads a tensor whose program failed is not looked up or kept:
    // the lowering below fails that operation alone, as it always did.
    let reads_failed =
        operations.iter().any(|op| op.inputs().any(|t| state.failed.contains_key(&t.id)));
    let mut run = (!reads_failed).then(|| Run::new(operations, dropped));
    if let Some(keyed) = &run
        && let Some(entry) = cache::get(keyed.key())
    {
        return replay(state, engine, keyed, &entry, operands);
    }
    let mut cx = Lowering::with_operands(operands.values.len());
    for (op, &slot) in operations.iter().zip(&operands.slots) {
        cx.slot = slot;
        // An operation that reads a tensor without a value, or that cannot be
        // lowered, gives no value either; the others still run.
        let failed = op.inputs().find_map(|t| state.failed.get(&t.id).cloned());
        let reason = match failed {
            Some(reason) => reason,
            None => match lower::lower(&mut cx, op) {
                // The key leaves this operation's scalar out: a program that
                // baked it in would be wrong for the next run. A bug of the
                // lowering, so the whole run fails.
                Ok(()) if cx.slot.is_some() => {
                    let name = lower::name(op);
                    return Err(Error::Lowering(format!(
                        "{name}: its scalar operand was baked in"
                    )));
                }
                Ok(()) => continue,
                Err(Error::Unsupported(what)) if engine.stands_in() => {
                    note_stand_in(&what);
                    cx.zeros_for(op)?;
                    // Not kept: the cache is shared with TPU devices.
                    run = None;
                    continue;
                }
                Err(error) => error.to_string(),
            },
        };
        // A run where something failed is not kept.
        run = None;
        fail(state, op, &reason);
    }
    let results: Vec<TensorIr> =
        cx.defined.iter().filter(|t| !dropped.contains(&t.id)).cloned().collect();
    if results.is_empty() {
        if let Some(keyed) = run {
            let entry = Entry { program: None, arguments: Vec::new(), results: Vec::new() };
            cache::insert(keyed.into_key(), entry);
        }
        return Ok(());
    }
    let inputs = argument_buffers(state, engine, &cx.arguments, operands)?;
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
    let buffers = run_program(engine, &program, &inputs, operands)?;
    if let Some(keyed) = run {
        let arguments = positions(&keyed, &cx.arguments);
        let at = positions(&keyed, &results);
        if let (Some(arguments), Some(at)) = (arguments, at) {
            let entry = Entry { program: Some(program), arguments, results: at };
            cache::insert(keyed.into_key(), entry);
        }
    }
    let tensors: Vec<&TensorIr> = results.iter().collect();
    store(state, &tensors, buffers);
    Ok(())
}

/// Runs the program of `entry`, a cached run with the structure of `keyed`,
/// on the arrays of this run, and stores its results.
fn replay(
    state: &mut State,
    engine: &dyn Engine,
    keyed: &Run,
    entry: &Entry,
    operands: &Operands,
) -> Result<(), Error> {
    let Some(program) = &entry.program else {
        return Ok(());
    };
    let arguments = entry
        .arguments
        .iter()
        .map(|&position| keyed.tensor(position).cloned())
        .collect::<Result<Vec<_>, _>>()?;
    let inputs = argument_buffers(state, engine, &arguments, operands)?;
    let buffers = run_program(engine, program, &inputs, operands)?;
    let tensors = entry
        .results
        .iter()
        .map(|&position| keyed.tensor(position))
        .collect::<Result<Vec<_>, _>>()?;
    store(state, &tensors, buffers);
    Ok(())
}

/// The renumbered positions of `tensors` in `run`, if all of them have one.
fn positions(run: &Run, tensors: &[TensorIr]) -> Option<Vec<usize>> {
    tensors.iter().map(|tensor| run.position(tensor)).collect()
}

/// Records `buffers` as the values of `tensors`, in order.
fn store(state: &mut State, tensors: &[&TensorIr], buffers: Vec<BufferId>) {
    for (tensor, buffer) in tensors.iter().zip(buffers) {
        let stored = Stored {
            place: Place::Engine(buffer),
            shape: tensor.shape.clone(),
            dtype: tensor.dtype,
        };
        state.stored.insert(tensor.id, stored);
    }
}

/// Records that the results of `op` have no value, for `reason`.
fn fail(state: &mut State, op: &OperationIr, reason: &str) {
    for tensor in op.outputs() {
        state.failed.insert(tensor.id, reason.to_owned());
    }
}

/// Runs `program` on `inputs`, then frees the array of the scalar operands,
/// its first argument if `operands` has any, which no tensor holds.
fn run_program(
    engine: &dyn Engine,
    program: &Arc<Program>,
    inputs: &[BufferId],
    operands: &Operands,
) -> Result<Vec<BufferId>, Error> {
    let result = engine.run(program, inputs);
    if !operands.values.is_empty()
        && let Some(&array) = inputs.first()
    {
        engine.free(array);
    }
    result
}

/// The engine's arrays of the arguments of a program: the scalar
/// `operands`, if there are any, then the tensors `tensors`. The operands and
/// the values still on the host are uploaded together, in one call; each
/// tensor keeps its host place until that upload has succeeded.
fn argument_buffers(
    state: &mut State,
    engine: &dyn Engine,
    tensors: &[TensorIr],
    operands: &Operands,
) -> Result<Vec<BufferId>, Error> {
    let mut hosted = Vec::new();
    for tensor in tensors {
        if let Some(reason) = state.failed.get(&tensor.id) {
            return Err(Error::Failed(reason.clone()));
        }
        let stored = state.stored.get(&tensor.id).ok_or_else(|| missing(tensor))?;
        if let Place::Host(data) = &stored.place {
            hosted.push((tensor.id, dtype::to_host(data)?));
        }
    }
    let (ids, mut arrays): (Vec<_>, Vec<_>) = hosted.into_iter().unzip();
    let scalars = (!operands.values.is_empty()).then(|| operand_array(&operands.values));
    if let Some(scalars) = scalars {
        arrays.insert(0, scalars?);
    }
    let mut buffers = if arrays.is_empty() { Vec::new() } else { engine.upload_all(arrays)? };
    let scalars = if operands.values.is_empty() { None } else { Some(buffers.remove(0)) };
    for (id, buffer) in ids.into_iter().zip(buffers) {
        if let Some(stored) = state.stored.get_mut(&id) {
            stored.place = Place::Engine(buffer);
        }
    }
    let tensors = tensors
        .iter()
        .map(|tensor| match state.stored.get(&tensor.id).map(|stored| &stored.place) {
            Some(Place::Engine(buffer)) => Ok(*buffer),
            _ => Err(missing(tensor)),
        })
        .collect::<Result<Vec<_>, _>>();
    match tensors {
        Ok(tensors) => Ok(scalars.into_iter().chain(tensors).collect()),
        Err(error) => {
            if let Some(scalars) = scalars {
                engine.free(scalars);
            }
            Err(error)
        }
    }
}

/// `values` as the `f32` array a program takes its scalar operands in.
fn operand_array(values: &[f64]) -> Result<HostArray, Error> {
    let bytes: Vec<u8> = values.iter().flat_map(|&v| (v as f32).to_le_bytes()).collect();
    let spec = TensorSpec::new(DType::F32, vec![values.len() as i64]);
    HostArray::from_bytes(spec, bytes).map_err(|e| Error::Data(e.0))
}

/// The error of an argument that has no value.
fn missing(tensor: &TensorIr) -> Error {
    Error::Lowering(format!("tensor {} is read but has no value", tensor.id))
}
