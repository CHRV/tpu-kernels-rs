//! Cases of `src/lower/activation.rs`.

#[allow(unused_imports)]
use burn_backend::{Backend, BoolStore, TensorData};

#[allow(unused_imports)]
use crate::{boolean, case_list, float, int, matrix};

case_list!(softmax);

fn softmax<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(7, 200, 13), d);
    vec![float::<B>(B::softmax(x.clone(), 1)), float::<B>(B::softmax(x, 0))]
}
