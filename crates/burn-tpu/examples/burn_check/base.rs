//! Cases of `src/lower/base.rs`.

use burn_backend::{Backend, BoolStore, Shape, Slice, TensorData};
use burn_std::IndexingUpdateOp;

use crate::{boolean, float, int, matrix};

case_list!(
    permute_flip,
    expand,
    slice_steps,
    slice_assign,
    repeat_dim,
    cat,
    not_equal,
    equal_elem,
    mask_where,
    mask_fill,
    all_any,
    gather_scatter
);

/// A `[a, b, c]` float array of the values of [`matrix`].
fn cube(shape: [usize; 3], seed: u32) -> TensorData {
    let values = matrix(shape[0] * shape[1], shape[2], seed).try_into_vec::<f32>().expect("floats");
    TensorData::new(values, shape)
}

/// Float values rounded to whole numbers, so that equal ones are common.
fn snapped(shape: &[usize], seed: u32) -> TensorData {
    let count: usize = shape.iter().product();
    let values = matrix(count, 1, seed).try_into_vec::<f32>().expect("floats");
    TensorData::new(values.iter().map(|x| x.round()).collect::<Vec<f32>>(), shape.to_vec())
}

/// Integers of `-6..=6`, zero among them.
fn ints(shape: &[usize], seed: u32) -> TensorData {
    let count: usize = shape.iter().product();
    let values = matrix(count, 1, seed).try_into_vec::<f32>().expect("floats");
    let values: Vec<i32> = values.iter().map(|x| (x * 3.0).round() as i32).collect();
    TensorData::new(values, shape.to_vec())
}

/// Booleans, about half true.
fn flags(shape: &[usize], seed: u32) -> TensorData {
    let count: usize = shape.iter().product();
    let values = matrix(count, 1, seed).try_into_vec::<f32>().expect("floats");
    TensorData::new(values.iter().map(|&x| x > 0.0).collect::<Vec<bool>>(), shape.to_vec())
}

fn permute_flip<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(cube([5, 3, 7], 1), d);
    let n = B::int_from_data(ints(&[5, 3, 7], 2), d);
    let b = B::bool_from_data(flags(&[5, 3, 7], 3), d);
    vec![
        float::<B>(B::float_permute(x.clone(), &[2, 0, 1])),
        float::<B>(B::float_flip(x, &[0, 2])),
        int::<B>(B::int_permute(n.clone(), &[1, 2, 0])),
        int::<B>(B::int_flip(n, &[1])),
        boolean::<B>(B::bool_permute(b.clone(), &[2, 1, 0])),
        boolean::<B>(B::bool_flip(b, &[0, 1])),
    ]
}

fn expand<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let row = B::float_from_data(matrix(1, 7, 4), d);
    let column = B::int_from_data(ints(&[3, 1], 5), d);
    let flag = B::bool_from_data(flags(&[1, 7], 6), d);
    vec![
        float::<B>(B::float_expand(row, Shape::new([5, 7]))),
        int::<B>(B::int_expand(column, Shape::new([3, 6]))),
        boolean::<B>(B::bool_expand(flag, Shape::new([4, 7]))),
    ]
}

fn slice_steps<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(9, 13, 7), d);
    let n = B::int_from_data(ints(&[9, 13], 8), d);
    let b = B::bool_from_data(flags(&[9, 13], 9), d);
    vec![
        // Positive steps, an end past the dimension, a negative start.
        float::<B>(B::float_slice(
            x.clone(),
            &[Slice::new(1, Some(8), 2), Slice::new(-6, Some(-1), 3)],
        )),
        float::<B>(B::float_slice(x.clone(), &[Slice::new(3, Some(20), 1)])),
        // Negative steps: the whole dimension, and a part of it.
        float::<B>(B::float_slice(
            x.clone(),
            &[Slice::new(0, None, -1), Slice::new(2, Some(-2), -3)],
        )),
        float::<B>(B::float_slice(x, &[Slice::new(1, Some(-2), -2)])),
        int::<B>(B::int_slice(n.clone(), &[Slice::new(0, None, -2), Slice::new(-1, None, -4)])),
        int::<B>(B::int_slice(n, &[Slice::new(4, Some(9), 1), Slice::new(1, Some(12), 5)])),
        boolean::<B>(B::bool_slice(b.clone(), &[Slice::new(1, None, -3)])),
        boolean::<B>(B::bool_slice(b, &[Slice::new(2, Some(7), 1), Slice::new(5, None, 1)])),
    ]
}

fn slice_assign<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(9, 13, 10), d);
    let value = B::float_from_data(matrix(4, 8, 11), d);
    let n = B::int_from_data(ints(&[3, 7], 12), d);
    let n_value = B::int_from_data(ints(&[2, 4], 13), d);
    let b = B::bool_from_data(flags(&[5, 6], 14), d);
    let b_value = B::bool_from_data(flags(&[2, 6], 15), d);
    vec![
        float::<B>(B::float_slice_assign(
            x,
            &[Slice::new(2, Some(6), 1), Slice::new(3, Some(11), 1)],
            value,
        )),
        int::<B>(B::int_slice_assign(
            n,
            &[Slice::new(1, None, 1), Slice::new(-4, None, 1)],
            n_value,
        )),
        boolean::<B>(B::bool_slice_assign(
            b,
            &[Slice::new(0, Some(2), 1), Slice::new(0, None, 1)],
            b_value,
        )),
    ]
}

fn repeat_dim<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 7, 16), d);
    let n = B::int_from_data(ints(&[3, 7], 17), d);
    let b = B::bool_from_data(flags(&[5, 7], 18), d);
    vec![
        float::<B>(B::float_repeat_dim(x.clone(), 0, 3)),
        float::<B>(B::float_repeat_dim(x, 1, 2)),
        int::<B>(B::int_repeat_dim(n, 1, 3)),
        boolean::<B>(B::bool_repeat_dim(b, 0, 2)),
    ]
}

fn cat<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let a = B::float_from_data(matrix(5, 7, 19), d);
    let c = B::float_from_data(matrix(5, 4, 20), d);
    let e = B::float_from_data(matrix(2, 7, 21), d);
    let n = B::int_from_data(ints(&[3, 7], 22), d);
    let m = B::int_from_data(ints(&[2, 7], 23), d);
    let b = B::bool_from_data(flags(&[5, 7], 24), d);
    let f = B::bool_from_data(flags(&[5, 2], 25), d);
    vec![
        float::<B>(B::float_cat(vec![a.clone(), c], 1)),
        float::<B>(B::float_cat(vec![a, e], 0)),
        int::<B>(B::int_cat(vec![n, m], 0)),
        boolean::<B>(B::bool_cat(vec![b, f], 1)),
    ]
}

fn not_equal<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(snapped(&[6, 7], 26), d);
    let y = B::float_from_data(snapped(&[6, 7], 27), d);
    let n = B::int_from_data(ints(&[6, 7], 28), d);
    let m = B::int_from_data(ints(&[6, 7], 29), d);
    let b = B::bool_from_data(flags(&[6, 7], 30), d);
    let c = B::bool_from_data(flags(&[6, 7], 31), d);
    vec![
        boolean::<B>(B::float_not_equal(x, y, BoolStore::Native)),
        boolean::<B>(B::int_not_equal(n, m, BoolStore::Native)),
        boolean::<B>(B::bool_not_equal(b, c)),
    ]
}

fn equal_elem<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(snapped(&[6, 7], 32), d);
    let n = B::int_from_data(ints(&[6, 7], 33), d);
    let b = B::bool_from_data(flags(&[6, 7], 34), d);
    vec![
        boolean::<B>(B::float_equal_elem(x.clone(), 1.0.into(), BoolStore::Native)),
        boolean::<B>(B::float_not_equal_elem(x, 0.0.into(), BoolStore::Native)),
        boolean::<B>(B::int_equal_elem(n.clone(), 0.into(), BoolStore::Native)),
        boolean::<B>(B::int_not_equal_elem(n, 3.into(), BoolStore::Native)),
        boolean::<B>(B::bool_equal_elem(b.clone(), true.into())),
        boolean::<B>(B::bool_not_equal_elem(b, false.into())),
    ]
}

fn mask_where<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 7, 35), d);
    let y = B::float_from_data(matrix(5, 7, 36), d);
    let mask = B::bool_from_data(flags(&[5, 7], 37), d);
    let n = B::int_from_data(ints(&[5, 7], 38), d);
    let m = B::int_from_data(ints(&[5, 7], 39), d);
    let b = B::bool_from_data(flags(&[5, 7], 40), d);
    let c = B::bool_from_data(flags(&[5, 7], 41), d);
    vec![
        float::<B>(B::float_mask_where(x, mask.clone(), y)),
        int::<B>(B::int_mask_where(n, mask.clone(), m)),
        boolean::<B>(B::bool_mask_where(b, mask, c)),
    ]
}

fn mask_fill<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 7, 42), d);
    let mask = B::bool_from_data(flags(&[5, 7], 43), d);
    let n = B::int_from_data(ints(&[5, 7], 44), d);
    let b = B::bool_from_data(flags(&[5, 7], 45), d);
    vec![
        float::<B>(B::float_mask_fill(x, mask.clone(), 0.5.into())),
        int::<B>(B::int_mask_fill(n, mask.clone(), 7.into())),
        boolean::<B>(B::bool_mask_fill(b, mask, true.into())),
    ]
}

fn all_any<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let b = B::bool_from_data(flags(&[5, 7], 46), d);
    let n = B::int_from_data(ints(&[5, 7], 47), d);
    vec![
        boolean::<B>(B::bool_all(b.clone())),
        boolean::<B>(B::bool_any(b.clone())),
        boolean::<B>(B::bool_all_dim(b.clone(), 1)),
        boolean::<B>(B::bool_any_dim(b, 0)),
        boolean::<B>(B::int_all(n.clone(), BoolStore::Native)),
        boolean::<B>(B::int_any(n.clone(), BoolStore::Native)),
        boolean::<B>(B::int_all_dim(n.clone(), 1, BoolStore::Native)),
        boolean::<B>(B::int_any_dim(n, 0, BoolStore::Native)),
    ]
}

/// Indices in `0..bound` (of the values of [`matrix`], so repeats are common
/// when `bound` is small).
fn indices(shape: &[usize], bound: i32, seed: u32) -> TensorData {
    let count: usize = shape.iter().product();
    let values = matrix(count, 1, seed).try_into_vec::<f32>().expect("floats");
    let values: Vec<i32> = values
        .iter()
        .map(|x| (((x + 2.0) / 4.0 * bound as f32) as i32).clamp(0, bound - 1))
        .collect();
    TensorData::new(values, shape.to_vec())
}

fn gather_scatter<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(4, 6, 60), d);
    let n = B::int_from_data(ints(&[4, 6], 61), d);
    let x3 = B::float_from_data(cube([3, 4, 5], 62), d);
    let rows = B::int_from_data(indices(&[3, 6], 4, 63), d);
    let columns = B::int_from_data(indices(&[4, 5], 6, 64), d);
    let planes = B::int_from_data(indices(&[3, 2, 5], 4, 65), d);
    let depths = B::int_from_data(indices(&[3, 4, 2], 5, 66), d);
    // Few targets, so that the sources repeat them.
    let repeated = B::int_from_data(indices(&[3, 6], 2, 67), d);
    let repeated_columns = B::int_from_data(indices(&[4, 3], 2, 68), d);
    let updates = B::float_from_data(matrix(3, 6, 69), d);
    let updates_columns = B::float_from_data(matrix(4, 3, 70), d);
    let counts = B::int_from_data(ints(&[3, 6], 71), d);
    let counts_columns = B::int_from_data(ints(&[4, 3], 72), d);
    vec![
        float::<B>(B::float_gather(0, x.clone(), rows.clone())),
        float::<B>(B::float_gather(1, x.clone(), columns)),
        int::<B>(B::int_gather(0, n.clone(), rows)),
        float::<B>(B::float_gather(1, x3.clone(), planes)),
        float::<B>(B::float_gather(2, x3, depths)),
        // Repeated indices: `Add` sums the values, `Assign` keeps the last.
        float::<B>(B::float_scatter(
            0,
            x.clone(),
            repeated.clone(),
            updates.clone(),
            IndexingUpdateOp::Add,
        )),
        float::<B>(B::float_scatter(
            1,
            x.clone(),
            repeated_columns.clone(),
            updates_columns.clone(),
            IndexingUpdateOp::Add,
        )),
        float::<B>(B::float_scatter(
            0,
            x.clone(),
            repeated.clone(),
            updates.clone(),
            IndexingUpdateOp::Assign,
        )),
        float::<B>(B::float_scatter(
            1,
            x,
            repeated_columns.clone(),
            updates_columns,
            IndexingUpdateOp::Assign,
        )),
        int::<B>(B::int_scatter(
            0,
            n.clone(),
            repeated.clone(),
            counts.clone(),
            IndexingUpdateOp::Add,
        )),
        int::<B>(B::int_scatter(0, n.clone(), repeated, counts, IndexingUpdateOp::Assign)),
        int::<B>(B::int_scatter(1, n, repeated_columns, counts_columns, IndexingUpdateOp::Assign)),
    ]
}
