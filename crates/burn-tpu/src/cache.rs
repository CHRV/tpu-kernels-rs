//! The programs of runs, kept by the structure of their operations. A run
//! whose operations have the structure of an earlier run's (the same
//! operations on tensors of the same shapes and types, the same tensors
//! dropped and computed as results, with the same scalars) is the same
//! program: the cache gives it back, so the run lowers and prints nothing and
//! only feeds the program its own arrays ([`crate::trace`]).
//!
//! Scalars are part of the key, because kernels bake their constants in,
//! except those the program takes as an operand ([`crate::operands`]): the
//! scalars of float `+`, `-`, `*` and `/`, which a training loop changes at
//! each step. Another scalar that changes is a new program each time, lowered
//! and printed again.
//!
//! The cache is process-wide: a program is text, whichever device runs it.
//! It holds at most [`CAPACITY`] programs, so shapes that keep changing
//! cannot grow it without limit.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};

use burn_ir::{IrVisitorMut, OperationIr, ScalarIr, TensorId, TensorIr, TensorStatus};

use crate::engine::Program;
use crate::operands::operand_mut;
use crate::{Error, lock};

/// The most programs kept. The least recently used one is dropped to make
/// room.
const CAPACITY: usize = 256;

/// The structure of a run, which the cache looks programs up by.
#[derive(Clone, Debug, Hash, PartialEq)]
pub(crate) struct Key {
    /// The operations of the run that compute something, in order, their
    /// tensors renumbered. `Init`s and `Drop`s are left out: an `Init` gives
    /// an argument, which the operations that read it name; a drop of a
    /// tensor the run computes is in [`Key::results`], and the others only
    /// free arrays. Both arrive in an order that changes from one step of a
    /// loop to the next (a data loader's threads upload batches, tensors are
    /// dropped as they go out of scope), and the program depends on neither.
    operations: Vec<OperationIr>,
    /// Renumbered tensors that the run computes and keeps, in order.
    results: Vec<usize>,
}

// `ScalarIr` compares floats by value and hashes them by bits, and NaN is not
// equal to itself. Such a run misses; a hit needs equal keys, so this costs
// no wrong hit, which is all the map needs from `Eq`.
impl Eq for Key {}

/// The operations of a run with their tensors renumbered in order of first
/// appearance, and what the cache needs to map them back to this run.
pub(crate) struct Run {
    key: Key,
    /// This run's tensors by renumbered position: `tensors[p]` is the tensor
    /// the key calls `p`, with this run's id and shape.
    tensors: Vec<TensorIr>,
    /// Renumbered positions by this run's tensor id.
    positions: HashMap<TensorId, usize>,
}

impl Run {
    /// The run of `operations`, which frees the tensors of `dropped`.
    pub(crate) fn new(operations: &[OperationIr], dropped: &HashSet<TensorId>) -> Self {
        let computing: Vec<&OperationIr> = operations
            .iter()
            .filter(|op| !matches!(op, OperationIr::Init(_) | OperationIr::Drop(_)))
            .collect();
        let mut numbering = Numbering::default();
        let mut renumbered: Vec<OperationIr> = computing.iter().map(|&op| op.clone()).collect();
        for op in &mut renumbered {
            op.visit_mut(&mut numbering);
            // The program takes these as an argument: their values do not make
            // another program.
            if let Some(scalar) = operand_mut(op) {
                *scalar = ScalarIr::Float(0.0);
            }
        }
        let mut results = Vec::new();
        for op in computing {
            for tensor in op.outputs() {
                if !dropped.contains(&tensor.id) {
                    results.push(numbering.position(tensor));
                }
            }
        }
        Self {
            key: Key { operations: renumbered, results },
            tensors: numbering.tensors,
            positions: numbering.positions,
        }
    }

    /// The key the cache looks this run up by.
    pub(crate) fn key(&self) -> &Key {
        &self.key
    }

    /// The key, for the cache to keep the run's program under.
    pub(crate) fn into_key(self) -> Key {
        self.key
    }

    /// The renumbered position of `tensor` (of this run), if the run has it.
    pub(crate) fn position(&self, tensor: &TensorIr) -> Option<usize> {
        self.positions.get(&tensor.id).copied()
    }

    /// This run's tensor at renumbered `position`.
    pub(crate) fn tensor(&self, position: usize) -> Result<&TensorIr, Error> {
        self.tensors
            .get(position)
            .ok_or_else(|| Error::Lowering(format!("cached program has no tensor {position}")))
    }
}

/// Renumbers the tensors of operations in order of first appearance.
#[derive(Default)]
struct Numbering {
    /// This run's tensors, by position, as they were first seen.
    tensors: Vec<TensorIr>,
    positions: HashMap<TensorId, usize>,
}

impl Numbering {
    /// The position of `tensor`, new if this is the first time it is seen.
    fn position(&mut self, tensor: &TensorIr) -> usize {
        if let Some(&position) = self.positions.get(&tensor.id) {
            return position;
        }
        let position = self.tensors.len();
        self.tensors.push(tensor.clone());
        self.positions.insert(tensor.id, position);
        position
    }
}

impl IrVisitorMut for Numbering {
    fn visit_tensor_mut(&mut self, tensor: &mut TensorIr) {
        let position = self.position(tensor);
        tensor.id = TensorId::new(position as u64);
        // The status says what handles may do with the tensor, not what the
        // program computes: it must not tell two runs apart.
        tensor.status = TensorStatus::NotInit;
    }
}

/// What the cache keeps of a run: its program and the positions of the
/// tensors the program takes and gives, in order.
#[derive(Debug)]
pub(crate) struct Entry {
    /// The program; `None` for a run that computes no result.
    pub(crate) program: Option<Arc<Program>>,
    /// Positions of the arguments of `program`.
    pub(crate) arguments: Vec<usize>,
    /// Positions of the results of `program`.
    pub(crate) results: Vec<usize>,
}

/// An entry and when it was last used.
struct Slot {
    used: u64,
    entry: Arc<Entry>,
}

#[derive(Default)]
struct Cache {
    entries: HashMap<Key, Slot>,
    /// Counts uses, so that the least recently used entry is the one with the
    /// smallest `used`.
    clock: u64,
}

static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(Mutex::default);

#[cfg(test)]
thread_local! {
    /// Hits of this thread, for the tests: a run is on the thread that reads
    /// or syncs, so tests running side by side count their own.
    static HITS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The hits of the current thread so far.
#[cfg(test)]
pub(crate) fn hits() -> u64 {
    HITS.with(std::cell::Cell::get)
}

/// The entry kept for a run with `key`, which becomes the most recently
/// used.
pub(crate) fn get(key: &Key) -> Option<Arc<Entry>> {
    let mut cache = lock(&CACHE);
    cache.clock += 1;
    let clock = cache.clock;
    let slot = cache.entries.get_mut(key)?;
    slot.used = clock;
    #[cfg(test)]
    HITS.with(|hits| hits.set(hits.get() + 1));
    Some(Arc::clone(&slot.entry))
}

/// Keeps `entry` for runs with `key`, dropping the least recently used
/// entry if the cache is full.
pub(crate) fn insert(key: Key, entry: Entry) {
    let mut cache = lock(&CACHE);
    if !cache.entries.contains_key(&key) && cache.entries.len() >= CAPACITY {
        let oldest = cache.entries.iter().min_by_key(|(_, slot)| slot.used).map(|(k, _)| k.clone());
        if let Some(oldest) = oldest {
            cache.entries.remove(&oldest);
        }
    }
    cache.clock += 1;
    let used = cache.clock;
    cache.entries.insert(key, Slot { used, entry: Arc::new(entry) });
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use burn_backend::ops::FloatTensorOps;
    use burn_backend::{Backend, TensorData};

    use crate::{Tpu, TpuDevice};

    /// One run: `x`, `exp(x)`, synced. The result is dropped at the end of
    /// the step, so the next run starts with that drop.
    fn step(device: &TpuDevice, values: [f32; 2]) {
        let x = Tpu::float_from_data(TensorData::from(values), device);
        let _y = Tpu::float_exp(x);
        Tpu::sync(device).expect("sync");
    }

    #[test]
    fn a_run_of_the_same_structure_is_a_hit() {
        let device = TpuDevice::Check(0);
        // The first run has no drop before it, the second and third both start
        // with the drop of the previous result: they have one structure, and
        // the third is a hit.
        let mut counted = Vec::new();
        for values in [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]] {
            let before = super::hits();
            step(&device, values);
            counted.push(super::hits() - before);
        }
        assert_eq!(counted[2], 1, "the third run has the structure of the second");
    }

    #[test]
    fn uploads_and_drops_in_another_order_are_a_hit() {
        let device = TpuDevice::Check(1);
        let run = |early: bool| {
            // The same product; the operand that is not used is uploaded and
            // dropped before it in one run, after it in the other.
            let x = Tpu::float_from_data(TensorData::from([1.0f32, 2.0]), &device);
            if early {
                drop(Tpu::float_from_data(TensorData::from([0.0f32]), &device));
            }
            let y = Tpu::float_exp(x);
            if !early {
                drop(Tpu::float_from_data(TensorData::from([0.0f32]), &device));
            }
            Tpu::sync(&device).expect("sync");
            y
        };
        let _first = run(true);
        let before = super::hits();
        let _second = run(false);
        assert_eq!(super::hits() - before, 1, "the order of uploads and drops does not matter");
    }

    #[test]
    fn another_scalar_of_float_arithmetic_is_a_hit() {
        let device = TpuDevice::Check(2);
        let run = |scale: f32| {
            let x = Tpu::float_from_data(TensorData::from([1.0f32, 2.0, 3.0]), &device);
            let y = Tpu::float_div_scalar(Tpu::float_mul_scalar(x, scale.into()), 7.0.into());
            Tpu::sync(&device).expect("sync");
            y
        };
        let _first = run(2.0);
        let before = super::hits();
        let _second = run(3.0);
        assert_eq!(super::hits() - before, 1, "the scale is an operand of the program");
    }
}
