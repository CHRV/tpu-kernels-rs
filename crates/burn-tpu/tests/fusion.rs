//! The entry points `burn-fusion` uses on the check device: tensors that
//! stand for others (`RouterClient::register_alias`, which `Fusion<Tpu>`
//! calls when a tensor crosses streams), and graphs registered once and
//! executed again with other bindings (`register_and_execute_graph`,
//! `execute_graph`).
//!
//! The check device keeps uploaded data as it is, so a tensor made from data
//! reads back its values as long as its array is alive.

#![allow(clippy::expect_used)]

mod common;

use burn_backend::ops::FloatTensorOps;
use burn_backend::{Backend, DType, Shape, TensorData, TensorMetadata};
use burn_ir::{
    BinaryOpIr, FloatOperationIr, GraphBindings, GraphId, NumericOperationIr, OperationIr,
    TensorId, TensorIr, TensorStatus, UnaryOpIr,
};
use burn_router::{RouterClient, RouterTensor};
use burn_std::id::StreamId;
use burn_tpu::{Tpu, TpuClient, TpuDevice, take_checked_programs};
use common::{ready, verify};

type Tensor = RouterTensor<TpuClient>;

/// A new handle over the value of `tensor`, as `Fusion<Tpu>` makes one for
/// a tensor shared with another stream (`RouterFusionRuntime::alias_handle`).
fn view_of(tensor: &Tensor) -> Tensor {
    let client = tensor.client.clone();
    let id = client.create_empty_handle();
    client.register_alias(id, tensor.id());
    RouterTensor::new(id, tensor.shape(), tensor.dtype(), client)
}

fn values() -> TensorData {
    TensorData::from([1.0f32, 2.0, 3.0])
}

fn read(tensor: Tensor) -> TensorData {
    ready(Tpu::float_into_data(tensor)).expect("read")
}

#[test]
fn dropping_a_view_keeps_its_source() {
    let device = TpuDevice::Check(300);
    let x = Tpu::float_from_data(values(), &device);
    drop(view_of(&x));
    Tpu::sync(&device).expect("sync");
    assert_eq!(read(x), values());
}

#[test]
fn dropping_a_source_keeps_its_view() {
    let device = TpuDevice::Check(301);
    let x = Tpu::float_from_data(values(), &device);
    let view = view_of(&x);
    drop(x);
    Tpu::sync(&device).expect("sync");
    assert_eq!(read(view), values());
}

#[test]
fn consuming_a_view_keeps_its_source_and_other_views() {
    let device = TpuDevice::Check(302);
    let x = Tpu::float_from_data(values(), &device);
    let (first, second) = (view_of(&x), view_of(&x));
    // A read of the only handle of `first` is its last use (`ReadWrite`).
    assert_eq!(read(first), values());
    assert_eq!(read(second), values());
    assert_eq!(read(x), values());
}

#[test]
fn an_operation_consuming_a_view_keeps_its_source() {
    let device = TpuDevice::Check(307);
    let x = Tpu::float_from_data(values(), &device);
    // The view's only handle goes into the operation: its input is
    // `ReadWrite`, the last use of the view.
    let y = Tpu::float_exp(view_of(&x));
    assert_eq!(read(y).shape().as_slice(), &[3]);
    assert_eq!(read(x), values());
}

#[test]
fn a_view_of_a_result_dropped_in_its_run_keeps_the_value() {
    let device = TpuDevice::Check(303);
    let x = Tpu::float_from_data(values(), &device);
    let y = Tpu::float_exp(x);
    let view = view_of(&y);
    // `y` is computed and dropped by the same run: the view still needs it.
    drop(y);
    let data = read(view);
    assert_eq!(data.shape().as_slice(), &[3]);
}

#[test]
fn a_view_of_a_view_outlives_both() {
    let device = TpuDevice::Check(304);
    let x = Tpu::float_from_data(values(), &device);
    let first = view_of(&x);
    let second = view_of(&first);
    drop(x);
    drop(first);
    Tpu::sync(&device).expect("sync");
    assert_eq!(read(second), values());
}

#[test]
fn a_view_read_on_another_stream_outlives_its_source() {
    let device = TpuDevice::Check(305);
    let x = Tpu::float_from_data(values(), &device);
    let view = view_of(&x);
    let other = StreamId { value: (1 << 40) + 300 };
    let waiting = other.executes(|| Tpu::float_exp(view.clone()));
    // A run of this stream drops `x` while the other stream's `exp` waits.
    drop(x);
    let y = Tpu::float_from_data(values(), &device);
    read(Tpu::float_log(y));
    let data = other.executes(|| read(waiting));
    assert_eq!(data.shape().as_slice(), &[3]);
    assert_eq!(other.executes(|| read(view)), values());
}

/// A tensor of a relative graph: id `id`, dimensions the relative ids 0 and
/// 1 (`GraphBindings::shapes`).
fn relative(id: u64, status: TensorStatus) -> TensorIr {
    TensorIr { id: TensorId::new(id), shape: Shape::from([0, 1]), status, dtype: DType::F32 }
}

/// `exp(x) + x`, relative: `x` is 0, `exp(x)` 1 (an intermediate, read for
/// the last time by the addition) and the result 2.
fn relative_graph() -> Vec<OperationIr> {
    let exp = FloatOperationIr::Exp(UnaryOpIr {
        input: relative(0, TensorStatus::ReadOnly),
        out: relative(1, TensorStatus::NotInit),
    });
    let add = NumericOperationIr::Add(BinaryOpIr {
        lhs: relative(1, TensorStatus::ReadWrite),
        rhs: relative(0, TensorStatus::ReadOnly),
        out: relative(2, TensorStatus::NotInit),
    });
    vec![OperationIr::Float(DType::F32, exp), OperationIr::NumericFloat(DType::F32, add)]
}

/// The bindings of [`relative_graph`] to `x` and a new tensor of `dims`,
/// returned with them.
fn bind(x: &Tensor, dims: [usize; 2]) -> (GraphBindings, Tensor) {
    let client = x.client.clone();
    let out = RouterTensor::new(client.create_empty_handle(), dims.into(), DType::F32, client);
    let bindings = GraphBindings {
        tensors: vec![(TensorId::new(0), x.id()), (TensorId::new(2), out.id())],
        shapes: dims.to_vec(),
        scalars: Vec::new(),
        ranges: Vec::new(),
    };
    (bindings, out)
}

#[test]
fn a_graph_registered_once_runs_with_other_bindings() {
    let device = TpuDevice::Check(306);
    let graph = GraphId(1 << 40);
    take_checked_programs();

    let x = Tpu::float_from_data(TensorData::new(vec![0.5f32; 6], [2, 3]), &device);
    let (bindings, out) = bind(&x, [2, 3]);
    x.client.register_and_execute_graph(graph, relative_graph(), bindings);
    assert_eq!(read(out).shape().as_slice(), &[2, 3]);

    let x2 = Tpu::float_from_data(TensorData::new(vec![0.25f32; 20], [4, 5]), &device);
    let (bindings, out) = bind(&x2, [4, 5]);
    x2.client.execute_graph(graph, bindings);
    assert_eq!(read(out).shape().as_slice(), &[4, 5]);
    // Each execution reads its own input, which stays alive.
    assert_eq!(read(x), TensorData::new(vec![0.5f32; 6], [2, 3]));
    assert_eq!(read(x2), TensorData::new(vec![0.25f32; 20], [4, 5]));

    let programs = take_checked_programs();
    assert_eq!(programs.len(), 2, "one program per execution");
    assert!(programs[0].contains("tensor<2x3xf32>"), "{}", programs[0]);
    assert!(programs[1].contains("tensor<4x5xf32>"), "{}", programs[1]);
    for program in &programs {
        assert!(program.contains("map_exp"), "{program}");
    }
    verify(&programs);
}
