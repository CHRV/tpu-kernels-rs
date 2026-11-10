//! The router channel and client: Burn's operations arrive one by one as
//! [`OperationIr`] and wait until a tensor is read (or the device synced);
//! then the waiting ones run as one program ([`crate::trace`]).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use burn_backend::{DType, DTypeUsage, DTypeUsageSet, ExecutionError, Shape, TensorData};
use burn_ir::{GraphBindings, GraphId, OperationIr, TensorId, TensorIr};
use burn_router::{Graph, MultiBackendBridge, RouterChannel, RouterClient, RouterTensor};
use burn_std::future::DynFut;

use crate::engine::{self, BufferId, Engine};
use crate::{Error, TpuDevice, dtype, trace};

/// Ids of tensors, unique in the process (router tensors of every client).
static TENSOR_COUNTER: AtomicU64 = AtomicU64::new(0);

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
    /// Operations registered since the last run, in order.
    pub(crate) pending: Vec<OperationIr>,
    /// Values of the tensors that have one.
    pub(crate) stored: HashMap<TensorId, Stored>,
    /// Why tensors have no value: their program failed.
    pub(crate) failed: HashMap<TensorId, String>,
    /// Tensors that stand for others (fusion aliases).
    pub(crate) aliases: HashMap<TensorId, TensorId>,
    /// Graphs registered by `register_and_execute_graph`.
    graphs: HashMap<GraphId, Graph>,
    /// The seed of random operations, if one was given.
    pub(crate) seed: Option<u64>,
}

impl State {
    /// The tensor `id` stands for.
    pub(crate) fn resolve(&self, mut id: TensorId) -> TensorId {
        while let Some(&source) = self.aliases.get(&id) {
            id = source;
        }
        id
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

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic while holding the lock leaves the state as the panicking
    // operation left it; later operations report their own errors.
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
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

    /// Runs the waiting operations.
    fn run_pending(&self) -> Result<(), Error> {
        let mut state = lock(&self.inner.state);
        if state.pending.is_empty() {
            return Ok(());
        }
        let engine = self.engine()?;
        trace::run(&mut state, engine.as_ref())
    }

    /// The value of `tensor`, after running what it waits for.
    fn read(&self, tensor: &TensorIr) -> Result<TensorData, Error> {
        self.run_pending()?;
        let state = lock(&self.inner.state);
        let id = state.resolve(tensor.id);
        if let Some(reason) = state.failed.get(&id) {
            return Err(Error::Failed(reason.clone()));
        }
        let stored = state
            .stored
            .get(&id)
            .cloned()
            .ok_or_else(|| Error::Engine(format!("tensor {id} has no value")))?;
        drop(state);
        match stored.place {
            Place::Host(data) => Ok(data),
            Place::Engine(buffer) => {
                let array = self.engine()?.download(buffer)?;
                dtype::from_host(array, stored.shape, stored.dtype)
            }
        }
    }
}

fn execution(error: Error) -> ExecutionError {
    ExecutionError::WithContext { reason: error.to_string() }
}

impl RouterClient for TpuClient {
    type Device = TpuDevice;

    fn register_op(&self, op: OperationIr) {
        lock(&self.inner.state).pending.push(op);
    }

    fn read_tensor_async(&self, tensor: TensorIr) -> DynFut<Result<TensorData, ExecutionError>> {
        let result = self.read(&tensor).map_err(execution);
        Box::pin(async move { result })
    }

    fn sync(&self) -> Result<(), ExecutionError> {
        self.run_pending().map_err(execution)
    }

    fn flush(&self) {
        // Errors surface at the next read or sync, which runs nothing new.
        let _ = self.run_pending();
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
        lock(&self.inner.state).seed = Some(seed);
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
        state.pending.extend(bound.operations);
    }

    fn execute_graph(&self, graph_id: GraphId, bindings: GraphBindings) {
        let mut state = lock(&self.inner.state);
        // The router registers a graph before executing it again.
        let Some(graph) = state.graphs.get(&graph_id).cloned() else {
            panic!("burn-tpu: graph {graph_id:?} was not registered");
        };
        state.pending.extend(graph.bind(bindings).operations);
    }

    fn register_alias(&self, new_id: TensorId, src_id: TensorId) {
        let mut state = lock(&self.inner.state);
        let source = state.resolve(src_id);
        if source != new_id {
            state.aliases.insert(new_id, source);
        }
    }
}
