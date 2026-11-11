//! Cases of `src/lower/activation.rs`.

#[allow(unused_imports)]
use burn_backend::{Backend, BoolStore, TensorData};

#[allow(unused_imports)]
use crate::{boolean, case_list, float, int, matrix};

case_list!(
    softmax,
    softmin,
    log_softmax = crate::TRANSCENDENTAL,
    sigmoid,
    leaky_relu,
    hard_sigmoid,
    log_sigmoid = crate::TRANSCENDENTAL,
    gelu = crate::TRANSCENDENTAL,
    prelu,
    relu_backward,
    sigmoid_backward,
    gelu_backward = crate::TRANSCENDENTAL,
    log_sigmoid_backward = crate::TRANSCENDENTAL,
);

fn softmax<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(7, 200, 13), d);
    vec![float::<B>(B::softmax(x.clone(), 1)), float::<B>(B::softmax(x, 0))]
}

fn softmin<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 3), d);
    vec![float::<B>(B::softmin(x.clone(), 1)), float::<B>(B::softmin(x, 0))]
}

fn log_softmax<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 5), d);
    vec![float::<B>(B::log_softmax(x.clone(), 1)), float::<B>(B::log_softmax(x, 0))]
}

fn sigmoid<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 7), d);
    vec![float::<B>(B::sigmoid(x))]
}

fn leaky_relu<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 9), d);
    vec![float::<B>(B::leaky_relu(x, 0.1f64.into()))]
}

fn hard_sigmoid<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 11), d);
    vec![float::<B>(B::hard_sigmoid(x, 0.2f64.into(), 0.5f64.into()))]
}

fn log_sigmoid<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 15), d);
    vec![float::<B>(B::log_sigmoid(x))]
}

fn gelu<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 17), d);
    vec![float::<B>(B::gelu(x))]
}

fn prelu<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 19), d);
    let alpha = B::float_from_data(matrix(1, 37, 21), d);
    vec![float::<B>(B::prelu(x, alpha))]
}

fn relu_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let output = B::float_from_data(matrix(5, 37, 23), d);
    let grad = B::float_from_data(matrix(5, 37, 25), d);
    vec![float::<B>(B::relu_backward(output, grad))]
}

fn sigmoid_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let output = B::sigmoid(B::float_from_data(matrix(5, 37, 27), d));
    let grad = B::float_from_data(matrix(5, 37, 29), d);
    vec![float::<B>(B::sigmoid_backward(output, grad))]
}

fn gelu_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 31), d);
    let grad = B::float_from_data(matrix(5, 37, 33), d);
    vec![float::<B>(B::gelu_backward(x, grad))]
}

fn log_sigmoid_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 37, 35), d);
    let grad = B::float_from_data(matrix(5, 37, 37), d);
    vec![float::<B>(B::log_sigmoid_backward(x, grad))]
}
