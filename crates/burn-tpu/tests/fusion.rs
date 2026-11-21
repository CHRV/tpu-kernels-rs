//! The entry points `burn-fusion` uses on the check device: tensors that
//! stand for others (`RouterClient::register_alias`, which `Fusion<Tpu>`
//! calls when a tensor crosses streams).
//!
//! The check device keeps uploaded data as it is, so a tensor made from data
//! reads back its values as long as its array is alive.

#![allow(clippy::expect_used)]

mod common;

use burn_backend::ops::FloatTensorOps;
use burn_backend::{Backend, TensorData, TensorMetadata};
use burn_router::{RouterClient, RouterTensor};
use burn_std::id::StreamId;
use burn_tpu::{Tpu, TpuClient, TpuDevice};
use common::ready;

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
