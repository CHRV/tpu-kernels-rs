//! Which waiting operations a run takes, and in which order.
//!
//! Operations arrive from several streams at once: Burn's training loop, a
//! data loader's threads building the next batches, a thread computing
//! metrics. Their operations interleave differently at every step, and a
//! run that took them as they came would be a new program each time
//! ([`crate::cache`]). So a read runs the operations of its own stream and,
//! of the other streams, what they and the tensor read depend on, each
//! stream in its order ([`split`]): the batch a loader's thread is still
//! building waits. The reading stream's operations all run, even those
//! nothing reads yet (a batch norm's running statistics, updated at each step
//! and read only at the end), else they would wait forever and keep their
//! tensors. A tensor whose last use ran while another stream's operation
//! that reads it waits is freed after that one (`State::dead`). And a run's
//! operations are put in an order that does not depend on how the streams
//! interleaved ([`canonical`]): each stream's operations keep their order,
//! the streams go by their number, and an operation still comes after those
//! whose results it reads.
//!
//! The stream of an operation is Burn's (`burn_std::id::StreamId`): one per
//! thread, or the client's stream when Burn's remote server registers it.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use burn_ir::{OperationIr, TensorId};
use burn_std::id::StreamId;

/// An operation waiting to run, and the stream that registered it.
#[derive(Debug, Clone)]
pub(crate) struct Pending {
    /// The stream (`StreamId::value`).
    pub(crate) stream: u64,
    /// The operation.
    pub(crate) op: OperationIr,
}

impl Pending {
    /// `op`, registered by the current stream.
    pub(crate) fn new(op: OperationIr) -> Self {
        Self { stream: StreamId::current().value, op }
    }
}

/// The operations of `pending` that a read of `targets` on `stream` runs,
/// and the others, each in their order. Each stream's operations run in
/// order, as in Burn's other backends: those of `stream` all, those of
/// another stream up to the last one that a target or an operation run
/// depends on (a stream's prefix, as `burn-fusion` drains the stream that
/// produced a tensor another stream reads). An operation depends on the
/// tensors its inputs stand for (`resolve`: the source of an alias);
/// `targets` are such tensors already.
pub(crate) fn split(
    pending: Vec<Pending>,
    targets: &[TensorId],
    stream: u64,
    resolve: impl Fn(TensorId) -> TensorId,
) -> (Vec<Pending>, Vec<Pending>) {
    // The last position each stream runs to, inclusive.
    let mut until: HashMap<u64, usize> = HashMap::new();
    if let Some(last) = pending.iter().rposition(|entry| entry.stream == stream) {
        until.insert(stream, last);
    }
    let runs = |until: &HashMap<u64, usize>, index: usize, entry: &Pending| {
        until.get(&entry.stream).is_some_and(|&last| index <= last)
    };
    loop {
        let wanted: HashSet<TensorId> = pending
            .iter()
            .enumerate()
            .filter(|&(index, entry)| runs(&until, index, entry))
            .flat_map(|(_, entry)| entry.op.inputs().map(|t| resolve(t.id)))
            .chain(targets.iter().copied())
            .collect();
        let mut grew = false;
        for (index, entry) in pending.iter().enumerate() {
            if !runs(&until, index, entry) && entry.op.outputs().any(|t| wanted.contains(&t.id)) {
                until.insert(entry.stream, index);
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    let taken: Vec<bool> =
        pending.iter().enumerate().map(|(index, entry)| runs(&until, index, entry)).collect();
    let (now, later): (Vec<_>, Vec<_>) =
        pending.into_iter().zip(taken).partition(|(_, taken)| *taken);
    (now.into_iter().map(|(p, _)| p).collect(), later.into_iter().map(|(p, _)| p).collect())
}

/// The operations of `pending` in canonical order: among the operations
/// whose inputs are computed, the first one of the stream with the smallest
/// number, again and again. An input depends on the operation that computes
/// what it stands for (`resolve`: the source of an alias).
pub(crate) fn canonical(
    pending: Vec<Pending>,
    resolve: impl Fn(TensorId) -> TensorId,
) -> Result<Vec<OperationIr>, Vec<Pending>> {
    let producers: HashMap<TensorId, usize> = pending
        .iter()
        .enumerate()
        .filter(|(_, entry)| !matches!(entry.op, OperationIr::Drop(_)))
        .flat_map(|(index, entry)| entry.op.outputs().map(move |t| (t.id, index)))
        .collect();
    let mut waiting = vec![0usize; pending.len()];
    let mut readers: Vec<Vec<usize>> = vec![Vec::new(); pending.len()];
    let mut previous = HashMap::new();
    for (index, entry) in pending.iter().enumerate() {
        let mut sources: HashSet<usize> = entry
            .op
            .inputs()
            .filter_map(|t| producers.get(&resolve(t.id)).copied())
            .filter(|&source| source != index)
            .collect();
        // Data dependencies alone do not preserve a stream's order: a later
        // independent op could otherwise pass one waiting on another stream.
        if let Some(source) = previous.insert(entry.stream, index) {
            sources.insert(source);
        }
        waiting[index] = sources.len();
        for source in sources {
            readers[source].push(index);
        }
    }
    let mut ready: BinaryHeap<Reverse<(u64, usize)>> = pending
        .iter()
        .enumerate()
        .filter(|(index, _)| waiting[*index] == 0)
        .map(|(index, entry)| Reverse((entry.stream, index)))
        .collect();
    let mut order = Vec::with_capacity(pending.len());
    while let Some(Reverse((_, index))) = ready.pop() {
        order.push(index);
        for &reader in &readers[index] {
            waiting[reader] -= 1;
            if waiting[reader] == 0 {
                ready.push(Reverse((pending[reader].stream, reader)));
            }
        }
    }
    if order.len() != pending.len() {
        return Err(pending);
    }
    let mut slots: Vec<Option<OperationIr>> = pending.into_iter().map(|p| Some(p.op)).collect();
    Ok(order.into_iter().filter_map(|index| slots[index].take()).collect())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    use burn_backend::DType;
    use burn_backend::ops::FloatTensorOps;
    use burn_backend::{Backend, TensorData};
    use burn_ir::{FloatOperationIr, OperationIr, TensorId, TensorIr, UnaryOpIr};
    use burn_std::id::StreamId;

    use crate::{Tpu, TpuDevice, take_checked_programs};

    type Tensor = <Tpu as burn_backend::BackendTypes>::FloatTensorPrimitive;

    fn unary(stream: u64, input: u64, output: u64) -> super::Pending {
        let tensor = |id| TensorIr::uninit(TensorId::new(id), [1].into(), DType::F32);
        super::Pending {
            stream,
            op: OperationIr::Float(
                DType::F32,
                FloatOperationIr::Exp(UnaryOpIr { input: tensor(input), out: tensor(output) }),
            ),
        }
    }

    #[test]
    fn later_independent_operation_does_not_pass_waiting_stream_predecessor() {
        // Stream 1's first op needs stream 2. Its second op is independent.
        let ordered =
            super::canonical(vec![unary(2, 10, 11), unary(1, 11, 12), unary(1, 20, 21)], |id| id)
                .expect("acyclic");
        let outputs: Vec<_> =
            ordered.iter().flat_map(|op| op.outputs().map(|t| t.id.value())).collect();
        assert_eq!(outputs, [11, 12, 21]);
    }

    #[test]
    fn cycle_is_reported_without_discarding_operations() {
        let pending = vec![unary(1, 11, 12), unary(1, 10, 11)];
        assert_eq!(super::canonical(pending, |id| id).expect_err("cycle").len(), 2);
    }

    /// The output of a read, which is ready at once.
    fn ready<T>(future: impl Future<Output = T>) -> T {
        let mut future = std::pin::pin!(future);
        match future.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(value) => value,
            Poll::Pending => panic!("the read is not ready"),
        }
    }

    /// An `exp` on one stream and a `log` on another, the `exp` registered
    /// first or second, then a sync. The results are kept, not dropped.
    fn interleaved(device: &TpuDevice, exp_first: bool) -> (Tensor, Tensor) {
        let (one, two) = (StreamId { value: 1 << 40 }, StreamId { value: (1 << 40) + 1 });
        let x = Tpu::float_from_data(TensorData::from([1.0f32, 2.0]), device);
        let y = Tpu::float_from_data(TensorData::from([3.0f32, 4.0]), device);
        let exp = || one.executes(|| Tpu::float_exp(x.clone()));
        let log = || two.executes(|| Tpu::float_log(y.clone()));
        let results = if exp_first {
            let a = exp();
            (a, log())
        } else {
            let b = log();
            (exp(), b)
        };
        Tpu::sync(device).expect("sync");
        results
    }

    #[test]
    fn streams_interleaved_otherwise_are_one_program() {
        // Numbers no other test takes: a device's client is shared.
        let device = TpuDevice::Check(101);
        let _first = interleaved(&device, true);
        let before = crate::cache::hits();
        let _second = interleaved(&device, false);
        assert_eq!(crate::cache::hits() - before, 1, "the interleaving does not matter");
    }

    #[test]
    fn a_read_leaves_other_streams_waiting() {
        let device = TpuDevice::Check(102);
        let x = Tpu::float_from_data(TensorData::from([1.0f32, 2.0]), &device);
        let needed = Tpu::float_exp(x.clone());
        let other = StreamId { value: (1 << 40) + 2 };
        let _waiting = other.executes(|| Tpu::float_log(x));
        take_checked_programs();
        ready(Tpu::float_into_data(needed)).expect("read");
        let programs = take_checked_programs();
        assert_eq!(programs.len(), 1);
        assert!(programs[0].contains("map_exp"), "{}", programs[0]);
        assert!(!programs[0].contains("map_log"), "the log waits for a later run");
    }
}
