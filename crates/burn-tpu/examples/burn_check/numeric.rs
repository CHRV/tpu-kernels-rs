//! Cases of `src/lower/numeric.rs`.

#[allow(unused_imports)]
use burn_backend::{Backend, BoolStore, TensorData};

#[allow(unused_imports)]
use crate::{boolean, case_list, float, int, matrix};

case_list!(add_broadcast, add_scalar, sums, max_min_dim, lower, int_add);

fn add_broadcast<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(4, 7, 2), d);
    let row = B::float_from_data(matrix(1, 7, 3), d);
    vec![float::<B>(B::float_add(x, row))]
}

fn add_scalar<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    vec![float::<B>(B::float_add_scalar(B::float_from_data(matrix(3, 3, 4), d), 0.75.into()))]
}

fn sums<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(33, 1000, 5), d);
    vec![
        float::<B>(B::float_sum_dim(x.clone(), 1)),
        float::<B>(B::float_sum_dim(x.clone(), 0)),
        float::<B>(B::float_sum(x)),
    ]
}

fn max_min_dim<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(9, 130, 6), d);
    vec![float::<B>(B::float_max_dim(x.clone(), 1)), float::<B>(B::float_min_dim(x, 0))]
}

fn lower<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(6, 6, 7), d);
    let y = B::float_from_data(matrix(6, 6, 8), d);
    vec![boolean::<B>(B::float_lower(x, y, BoolStore::Native))]
}

fn int_add<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let n = B::int_from_data(TensorData::from([[3i32, -4, 5], [7, 0, -9]]), d);
    let m = B::int_from_data(TensorData::from([[10i32, 20, 30]]), d);
    vec![int::<B>(B::int_add(n, m))]
}
