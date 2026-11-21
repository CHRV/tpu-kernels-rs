//! The router channel and client: Burn's operations arrive one by one as
//! [`OperationIr`] and wait until a tensor is read (or the device synced);
//! then the waiting ones run as one program ([`crate::trace`]).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use burn_backend::{DType, DTypeUsage, DTypeUsageSet, ExecutionError, Shape, TensorData};
use burn_ir::{GraphBindings, GraphId, OperationIr, TensorId, TensorIr, TensorStatus};
use burn_router::{Graph, MultiBackendBridge, RouterChannel, RouterClient, RouterTensor};
use burn_std::future::DynFut;

use crate::engine::{self, BufferId, Engine};
use crate::operands::Keys;
use crate::schedule::Pending;
use crate::{Error, TpuDevice, dtype, lock, trace};

/// Ids of tensors, unique in the process (router tensors of every client).
static TENSOR_COUNTER: AtomicU64 = AtomicU64::new(0);
/// Runs so far, for the diagnostics.
static DIAGNOSTIC_RUNS: AtomicU64 = AtomicU64::new(0);

/// Every 50 runs, logs the sizes of `state` and of the structural cache.
fn log_state(state: &State) {
    let runs = DIAGNOSTIC_RUNS.fetch_add(1, Ordering::Relaxed) + 1;
    if !runs.is_multiple_of(50) {
        return;
    }
    let cache = crate::cache::stats();
    eprintln!(
        "burn-tpu state runs={runs} pending={} stored={} dead={} aliases={} graphs={} failed={} cache_entries={} cache_hits={} cache_misses={} cache_evictions={}",
        state.pending.len(),
        state.stored.len(),
        state.dead.len(),
        state.views.len(),
        state.graphs.len(),
        state.failed.len(),
        cache.entries,
        cache.hits,
        cache.misses,
        cache.evictions,
    );
}

fn fresh_id() -> TensorId {
    TensorId::new(TENSOR_COUNTER.fetch_add(1, Ordering::Relaxed))
}

/// The router channel of [`crate::Tpu`].
#[derive(Clone, Debug)]
pub struct TpuChannel;

impl RouterChannel for TpuChannel {
    type Device = TpuDevice;
    type Bridge = TpuBridge;
    type Client = TpuClient;

    fn name(device: &Self::Device) -> String {
        format!("tpu<{device:?}>")
    }

    fn init_client(device: &Self::Device) -> Self::Client {
        TpuClient::new(*device)
    }

    fn get_tensor_handle(tensor: &TensorIr, client: &Self::Client) -> TensorData {
        // The router's interface cannot fail here: a tensor whose value cannot
        // be read has nothing to hand over.
        match client.read(tensor) {
            Ok(data) => data,
            Err(e) => panic!("burn-tpu: cannot read tensor {}: {e}", tensor.id),
        }
    }

    fn register_tensor(
        client: &Self::Client,
        handle: TensorData,
        _shape: Shape,
        _dtype: DType,
    ) -> RouterTensor<Self::Client> {
        client.register_tensor_data(handle)
    }
}

/// Moves tensors between devices through the host.
#[derive(Debug)]
pub struct TpuBridge;

impl MultiBackendBridge for TpuBridge {
    type TensorHandle = TensorData;
    type Device = TpuDevice;

    fn change_backend_float(tensor: TensorData, _shape: Shape, _target: &TpuDevice) -> TensorData {
        tensor
    }

    fn change_backend_int(tensor: TensorData, _shape: Shape, _target: &TpuDevice) -> TensorData {
        tensor
    }

    fn change_backend_bool(tensor: TensorData, _shape: Shape, _target: &TpuDevice) -> TensorData {
        tensor
    }
}

/// Where the value of a tensor is.
#[derive(Debug, Clone)]
pub(crate) enum Place {
    /// Given by the program, not uploaded yet.
    Host(TensorData),
    /// In the engine.
    Engine(BufferId),
}

/// The value of a tensor.
#[derive(Debug, Clone)]
pub(crate) struct Stored {
    pub(crate) place: Place,
    pub(crate) shape: Shape,
    pub(crate) dtype: DType,
}

/// What a client knows: the operations waiting to run and the values of
/// tensors.
#[derive(Debug, Default)]
pub(crate) struct State {
    /// Operations registered and not run yet, in order.
    pub(crate) pending: Vec<Pending>,
    /// Values of the tensors that have one.
    pub(crate) stored: HashMap<TensorId, Stored>,
    /// Why tensors have no value: their program failed.
    pub(crate) failed: HashMap<TensorId, String>,
    /// Tensors whose last use ran (a drop, a `ReadWrite` read) that an
    /// operation of another stream still waiting reads: they are freed once
    /// it has run ([`crate::schedule`]).
    pub(crate) dead: HashSet<TensorId>,
    /// Tensors that stand for others (fusion aliases).
    pub(crate) views: Views,
    /// Graphs registered by `register_and_execute_graph`.
    graphs: HashMap<GraphId, Graph>,
    /// Where the keys of random operations come from.
    pub(crate) keys: Keys,
}

impl State {
    /// The tensor `id` stands for.
    pub(crate) fn resolve(&self, id: TensorId) -> TensorId {
        self.views.resolve(id)
    }
}

/// Handles that stand for the value of another tensor, their source: the
/// aliases `burn-fusion` makes when a tensor crosses streams
/// (`RouterClient::register_alias`). Each handle dies on its own (a drop, a
/// `ReadWrite` read), and the source's value lives until the source and all
/// its aliases are dead, as Burn's other backends share a buffer between
/// handles.
#[derive(Debug, Default)]
pub(crate) struct Views {
    /// The source of each live alias (never an alias itself).
    sources: HashMap<TensorId, TensorId>,
    /// How many live aliases each source has.
    counts: HashMap<TensorId, usize>,
    /// Sources whose own handle is dead, kept for their aliases.
    released: HashSet<TensorId>,
}

impl Views {
    /// The tensor whose value `id` has: its source, or itself.
    pub(crate) fn resolve(&self, id: TensorId) -> TensorId {
        self.sources.get(&id).copied().unwrap_or(id)
    }

    /// Makes `alias` a handle of the value of `source` (or of what `source`
    /// stands for).
    fn add(&mut self, alias: TensorId, source: TensorId) {
        let source = self.resolve(source);
        if alias == source || self.sources.contains_key(&alias) {
            return;
        }
        self.sources.insert(alias, source);
        *self.counts.entry(source).or_default() += 1;
    }

    /// Forgets the handle `id`, whose last use has run (no waiting operation
    /// reads it): the tensor whose value can be freed, if `id` was the last
    /// handle of that value.
    pub(crate) fn release(&mut self, id: TensorId) -> Option<TensorId> {
        let Some(source) = self.sources.remove(&id) else {
            if self.counts.contains_key(&id) {
                self.released.insert(id);
                return None;
            }
            return Some(id);
        };
        let count = self.counts.entry(source).or_default();
        *count = count.saturating_sub(1);
        if *count > 0 {
            return None;
        }
        self.counts.remove(&source);
        self.released.remove(&source).then_some(source)
    }

    /// How many aliases are alive.
    pub(crate) fn len(&self) -> usize {
        self.sources.len()
    }
}

struct Inner {
    device: TpuDevice,
    /// The engine, opened on the first run; or why it could not be.
    engine: Mutex<Option<Result<Arc<dyn Engine>, String>>>,
    state: Mutex<State>,
}

/// The router client of one device.
#[derive(Clone)]
pub struct TpuClient {
    inner: Arc<Inner>,
}

impl TpuClient {
    fn new(device: TpuDevice) -> Self {
        Self {
            inner: Arc::new(Inner {
                device,
                engine: Mutex::new(None),
                state: Mutex::new(State::default()),
            }),
        }
    }

    fn engine(&self) -> Result<Arc<dyn Engine>, Error> {
        let mut engine = lock(&self.inner.engine);
        let opened = engine
            .get_or_insert_with(|| engine::open(self.inner.device).map_err(|e| e.to_string()));
        opened.clone().map_err(Error::Engine)
    }

    /// Runs the waiting operations, or only those `target` depends on.
    fn run_pending(&self, target: Option<TensorId>) -> Result<(), Error> {
        let mut state = lock(&self.inner.state);
        if state.pending.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        let result = trace::run(&mut state, engine.as_ref(), target);
        if crate::diagnostics() {
            log_state(&state);
        }
        result
    }

    /// The value of `tensor`, after running what it waits for.
    fn read(&self, tensor: &TensorIr) -> Result<TensorData, Error> {
        self.run_pending(Some(tensor.id))?;
        let state = lock(&self.inner.state);
        let id = state.resolve(tensor.id);
        let value = match state.failed.get(&id) {
            Some(reason) => Err(Error::Failed(reason.clone())),
            None => state
                .stored
                .get(&id)
                .cloned()
                .ok_or_else(|| Error::Engine(format!("tensor {id} has no value"))),
        };
        drop(state);
        let data = value.and_then(|stored| match stored.place {
            Place::Host(data) => Ok(data),
            Place::Engine(buffer) => {
                let array = self.engine()?.download(buffer)?;
                dtype::from_host(array, stored.shape, stored.dtype)
            }
        });
        // A read that consumes the tensor (`ReadWrite`: `into_data`) is its
        // last use, which no `Drop` follows. It ends this handle only, not
        // the others of the value (`Views`).
        if tensor.status == TensorStatus::ReadWrite {
            let mut state = lock(&self.inner.state);
            state.dead.insert(tensor.id);
            let freeable = trace::freeable(&mut state);
            trace::free(&mut state, self.engine()?.as_ref(), freeable);
        }
        data
    }
}

fn execution(error: Error) -> ExecutionError {
    ExecutionError::WithContext { reason: error.to_string() }
}

impl RouterClient for TpuClient {
    type Device = TpuDevice;

    fn register_op(&self, op: OperationIr) {
        lock(&self.inner.state).pending.push(Pending::new(op));
    }

    fn read_tensor_async(&self, tensor: TensorIr) -> DynFut<Result<TensorData, ExecutionError>> {
        let result = self.read(&tensor).map_err(execution);
        Box::pin(async move { result })
    }

    fn sync(&self) -> Result<(), ExecutionError> {
        self.run_pending(None).map_err(execution)
    }

    fn flush(&self) {
        // Errors surface at the next read or sync, which runs nothing new.
        let _ = self.run_pending(None);
    }

    fn create_empty_handle(&self) -> TensorId {
        fresh_id()
    }

    fn register_tensor_data(&self, data: TensorData) -> RouterTensor<Self> {
        let id = fresh_id();
        let (shape, dtype) = (data.shape().clone(), data.dtype());
        let stored = Stored { place: Place::Host(data), shape: shape.clone(), dtype };
        lock(&self.inner.state).stored.insert(id, stored);
        RouterTensor::new(id, shape, dtype, self.clone())
    }

    fn device(&self) -> Self::Device {
        self.inner.device
    }

    fn seed(&self, seed: u64) {
        lock(&self.inner.state).keys = Keys::seeded(seed);
    }

    fn dtype_usage(&self, dtype: DType) -> DTypeUsageSet {
        match dtype::element(dtype) {
            Ok(_) => DTypeUsage::general(),
            Err(_) => DTypeUsageSet::empty(),
        }
    }

    fn register_and_execute_graph(
        &self,
        graph_id: GraphId,
        relative_graph: Vec<OperationIr>,
        bindings: GraphBindings,
    ) {
        let graph = Graph::new(relative_graph);
        let bound = graph.bind(bindings);
        let mut state = lock(&self.inner.state);
        state.graphs.insert(graph_id, graph);
        state.pending.extend(bound.operations.into_iter().map(Pending::new));
    }

    fn execute_graph(&self, graph_id: GraphId, bindings: GraphBindings) {
        let mut state = lock(&self.inner.state);
        // The router registers a graph before executing it again.
        let Some(graph) = state.graphs.get(&graph_id).cloned() else {
            panic!("burn-tpu: graph {graph_id:?} was not registered");
        };
        state.pending.extend(graph.bind(bindings).operations.into_iter().map(Pending::new));
    }

    fn register_alias(&self, new_id: TensorId, src_id: TensorId) {
        lock(&self.inner.state).views.add(new_id, src_id);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use burn_backend::ops::FloatTensorOps;
    use burn_backend::{Backend, TensorData, TensorMetadata};
    use burn_router::{RouterClient, RouterTensor};

    use crate::{Tpu, TpuDevice, lock};

    #[test]
    fn the_last_handle_of_a_value_frees_it_and_forgets_the_others() {
        // A number no other test takes: a device's client is shared.
        let device = TpuDevice::Check(103);
        let x = Tpu::float_from_data(TensorData::from([1.0f32, 2.0]), &device);
        let client = x.client.clone();
        let (source, view) = (x.id(), client.create_empty_handle());
        client.register_alias(view, source);
        let view = RouterTensor::new(view, x.shape(), x.dtype(), client.clone());
        drop(x);
        Tpu::sync(&device).expect("sync");
        {
            let state = lock(&client.inner.state);
            assert!(state.stored.contains_key(&source), "the other handle keeps the value");
            assert_eq!(state.views.len(), 1);
        }
        drop(view);
        Tpu::sync(&device).expect("sync");
        let state = lock(&client.inner.state);
        assert!(!state.stored.contains_key(&source), "freed with its last handle");
        assert_eq!(state.views.len(), 0);
        assert!(state.views.counts.is_empty() && state.views.released.is_empty());
        assert!(state.dead.is_empty());
    }
}
