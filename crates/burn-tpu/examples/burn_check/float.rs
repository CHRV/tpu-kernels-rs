//! Cases of `src/lower/float.rs`.

#[allow(unused_imports)]
use burn_backend::{Backend, BoolStore, TensorData};

#[allow(unused_imports)]
use crate::{boolean, case_list, float, int, matrix};

case_list!(exp, matmul, matmul_batched);

fn exp<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    vec![float::<B>(B::float_exp(B::float_from_data(matrix(5, 300, 1), d)))]
}

fn matmul<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(37, 300, 9), d);
    let w = B::float_from_data(matrix(300, 129, 10), d);
    vec![float::<B>(B::float_matmul(x, w))]
}

fn matmul_batched<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_reshape(B::float_from_data(matrix(6, 20, 11), d), [3, 2, 20].into());
    let w = B::float_reshape(B::float_from_data(matrix(20, 5, 12), d), [1, 20, 5].into());
    vec![float::<B>(B::float_matmul(x, w))]
}
