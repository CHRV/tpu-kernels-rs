//! Cases of `src/lower/numeric.rs`.

use burn_backend::{Backend, BoolStore, DType, FloatDType, IntDType, TensorData};
use burn_std::PadMode;

use crate::{bf16, boolean, float, hashed, int, matrix};

case_list!(
    add_broadcast,
    add_scalar,
    sums,
    max_min_dim,
    lower,
    int_add,
    sub_mul_div,
    rem,
    float_rem_signs,
    signs,
    compares,
    clamps,
    full,
    means,
    max_min_all,
    arg_extremes,
    pad,
    bf16_elementwise = 2e-2,
    f16_elementwise = 2e-2,
    bf16_reductions = 5e-2,
);

/// A `[rows, columns]` integer matrix of values in `[-100, 100]`.
fn ints(rows: usize, columns: usize, seed: u32) -> TensorData {
    let values: Vec<i32> = hashed(rows * columns, seed).map(|h| (h % 201) as i32 - 100).collect();
    TensorData::new(values, [rows, columns])
}

/// [`matrix`] with its zeros replaced, for divisors.
fn nonzero(rows: usize, columns: usize, seed: u32) -> TensorData {
    let values: Vec<f32> =
        matrix(rows, columns, seed).iter::<f32>().map(|v| if v == 0.0 { 0.5 } else { v }).collect();
    TensorData::new(values, [rows, columns])
}

/// [`ints`] with few distinct values, so that ties are common.
fn ties(rows: usize, columns: usize, seed: u32) -> TensorData {
    let values: Vec<i32> = hashed(rows * columns, seed).map(|h| (h % 5) as i32 - 2).collect();
    TensorData::new(values, [rows, columns])
}

/// [`ints`] without zeros, for divisors.
fn ints_nonzero(rows: usize, columns: usize, seed: u32) -> TensorData {
    let values: Vec<i32> =
        ints(rows, columns, seed).iter::<i32>().map(|v| if v == 0 { 3 } else { v }).collect();
    TensorData::new(values, [rows, columns])
}

/// Elementwise operations on `bf16` tensors: the results are `bf16`, the
/// comparison a boolean one, and `f16` tensors keep their own path.
fn bf16_elementwise<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(bf16(matrix(5, 300, 61)), d);
    let y = B::float_from_data(bf16(nonzero(5, 300, 62)), d);
    vec![
        float::<B>(B::float_add(x.clone(), y.clone())),
        float::<B>(B::float_mul_scalar(x.clone(), (-1.5f32).into())),
        float::<B>(B::float_div(x.clone(), y.clone())),
        float::<B>(B::float_exp(x.clone())),
        boolean::<B>(B::float_lower(x, y, BoolStore::Native)),
    ]
}

fn f16_elementwise<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 300, 63).convert_dtype(DType::F16), d);
    let y = B::float_from_data(matrix(5, 300, 64).convert_dtype(DType::F16), d);
    vec![float::<B>(B::float_add(x.clone(), y.clone())), float::<B>(B::float_mul(x, y))]
}

/// Sums and maxima of `bf16` tensors, along a dimension and over all of them.
fn bf16_reductions<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(bf16(matrix(33, 300, 65)), d);
    vec![
        float::<B>(B::float_sum_dim(x.clone(), 1)),
        float::<B>(B::float_max_dim(x.clone(), 0)),
        float::<B>(B::float_sum(x)),
    ]
}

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

fn sub_mul_div<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 300, 21), d);
    let y = B::float_from_data(nonzero(5, 300, 22), d);
    let mut out = vec![
        float::<B>(B::float_sub(x.clone(), y.clone())),
        float::<B>(B::float_sub_scalar(x.clone(), 0.5.into())),
        float::<B>(B::float_mul(x.clone(), y.clone())),
        float::<B>(B::float_mul_scalar(x.clone(), (-1.5f32).into())),
        float::<B>(B::float_div(x.clone(), y)),
        float::<B>(B::float_div_scalar(x, 3.0.into())),
    ];
    let n = B::int_from_data(ints(33, 7, 23), d);
    let m = B::int_from_data(ints_nonzero(33, 7, 24), d);
    out.extend([
        int::<B>(B::int_sub(n.clone(), m.clone())),
        int::<B>(B::int_sub_scalar(n.clone(), 7.into())),
        int::<B>(B::int_mul(n.clone(), m.clone())),
        int::<B>(B::int_mul_scalar(n.clone(), (-3).into())),
        // Truncating toward zero, for negative dividends and divisors alike.
        int::<B>(B::int_div(n.clone(), m)),
        int::<B>(B::int_div_scalar(n, (-7).into())),
    ]);
    out
}

fn rem<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 300, 25), d);
    let y = B::float_from_data(nonzero(5, 300, 26), d);
    let mut out = vec![
        float::<B>(B::float_remainder(x.clone(), y)),
        float::<B>(B::float_remainder_scalar(x, 0.7.into())),
    ];
    let n = B::int_from_data(ints(33, 7, 27), d);
    let m = B::int_from_data(ints_nonzero(33, 7, 28), d);
    out.extend([
        // The sign of the divisor, as Python's `%`.
        int::<B>(B::int_remainder(n.clone(), m)),
        int::<B>(B::int_remainder_scalar(n.clone(), (-7).into())),
        int::<B>(B::int_remainder_scalar(n, 7.into())),
    ]);
    out
}

/// Float remainders with the sign of the divisor (Python's `%`), of both
/// signs on each side, and quotients that are whole or nearly so.
fn float_rem_signs<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(
        TensorData::new(
            vec![5.5f32, -5.5, 5.5, -5.5, 0.35, -0.35, 7.0, -7.0, 2.3, -2.1, 1.0, -1.0],
            [3, 4],
        ),
        d,
    );
    let y = B::float_from_data(
        TensorData::new(
            vec![2.0f32, 2.0, -2.0, -2.0, 0.1, 0.1, 3.0, 3.0, -0.75, -0.75, 4.0, -4.0],
            [3, 4],
        ),
        d,
    );
    vec![
        float::<B>(B::float_remainder(x.clone(), y)),
        float::<B>(B::float_remainder_scalar(x, (-0.75).into())),
    ]
}

fn signs<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(33, 7, 29), d);
    let n = B::int_from_data(ints(33, 7, 30), d);
    vec![
        float::<B>(B::float_abs(x.clone())),
        float::<B>(B::float_neg(x.clone())),
        float::<B>(B::float_sign(x)),
        int::<B>(B::int_abs(n.clone())),
        int::<B>(B::int_neg(n.clone())),
        int::<B>(B::int_sign(n)),
    ]
}

fn compares<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(33, 7, 31), d);
    let y = B::float_from_data(matrix(33, 7, 32), d);
    let n = B::int_from_data(ints(33, 7, 33), d);
    let m = B::int_from_data(ints(33, 7, 34), d);
    vec![
        boolean::<B>(B::float_greater(x.clone(), y.clone(), BoolStore::Native)),
        boolean::<B>(B::float_greater_equal(x.clone(), y.clone(), BoolStore::Native)),
        boolean::<B>(B::float_lower_equal(x.clone(), y, BoolStore::Native)),
        boolean::<B>(B::float_greater_elem(x.clone(), 0.25.into(), BoolStore::Native)),
        boolean::<B>(B::float_greater_equal_elem(x.clone(), 0.25.into(), BoolStore::Native)),
        boolean::<B>(B::float_lower_elem(x.clone(), (-0.25f32).into(), BoolStore::Native)),
        boolean::<B>(B::float_lower_equal_elem(x, (-0.25f32).into(), BoolStore::Native)),
        boolean::<B>(B::int_greater(n.clone(), m.clone(), BoolStore::Native)),
        boolean::<B>(B::int_greater_equal(n.clone(), m.clone(), BoolStore::Native)),
        boolean::<B>(B::int_lower_equal(n.clone(), m, BoolStore::Native)),
        boolean::<B>(B::int_greater_elem(n.clone(), 10.into(), BoolStore::Native)),
        boolean::<B>(B::int_greater_equal_elem(n.clone(), 10.into(), BoolStore::Native)),
        boolean::<B>(B::int_lower_elem(n.clone(), (-10).into(), BoolStore::Native)),
        boolean::<B>(B::int_lower_equal_elem(n, (-10).into(), BoolStore::Native)),
    ]
}

fn clamps<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(33, 7, 35), d);
    let n = B::int_from_data(ints(33, 7, 36), d);
    vec![
        float::<B>(B::float_clamp_min(x.clone(), 0.0.into())),
        float::<B>(B::float_clamp_max(x.clone(), 0.0.into())),
        float::<B>(B::float_clamp(x, (-0.5f32).into(), 0.5.into())),
        int::<B>(B::int_clamp_min(n.clone(), 0.into())),
        int::<B>(B::int_clamp_max(n.clone(), 0.into())),
        int::<B>(B::int_clamp(n, (-20).into(), 20.into())),
    ]
}

fn full<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    vec![
        float::<B>(B::float_full([33, 7].into(), 1.5.into(), d, FloatDType::F32)),
        int::<B>(B::int_full([5, 300].into(), (-4).into(), d, IntDType::I32)),
    ]
}

fn means<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(33, 7, 37), d);
    let n = B::int_from_data(ints(33, 7, 38), d);
    vec![
        float::<B>(B::float_mean(x.clone())),
        float::<B>(B::float_mean_dim(x.clone(), 1)),
        float::<B>(B::float_mean_dim(x.clone(), 0)),
        float::<B>(B::float_sum_dims(x, &[0, 1])),
        // Integer means truncate toward zero.
        int::<B>(B::int_mean(n.clone())),
        int::<B>(B::int_mean_dim(n, 0)),
    ]
}

fn max_min_all<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 300, 39), d);
    let n = B::int_from_data(ints(33, 7, 40), d);
    vec![
        float::<B>(B::float_max(x.clone())),
        float::<B>(B::float_min(x.clone())),
        float::<B>(B::float_max_abs(x.clone())),
        float::<B>(B::float_max_abs_dim(x, 1)),
        int::<B>(B::int_max(n.clone())),
        int::<B>(B::int_min(n.clone())),
        int::<B>(B::int_max_abs(n.clone())),
        int::<B>(B::int_max_abs_dim(n, 0)),
    ]
}

fn arg_extremes<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(33, 7, 41), d);
    // NaNs: burn-flex gives the first one along the axis.
    let nan: Vec<f32> = matrix(5, 7, 42)
        .iter::<f32>()
        .enumerate()
        .map(|(i, v)| if i % 11 == 3 || i % 13 == 5 { f32::NAN } else { v })
        .collect();
    let with_nan = B::float_from_data(TensorData::new(nan, [5, 7]), d);
    let t = B::int_from_data(ties(33, 7, 43), d);
    let (values, indices) = B::float_max_dim_with_indices(x.clone(), 1, IntDType::I32);
    let (low, low_indices) = B::int_min_dim_with_indices(t.clone(), 0);
    vec![
        int::<B>(B::float_argmax(x.clone(), 1, IntDType::I32)),
        int::<B>(B::float_argmin(x.clone(), 0, IntDType::I32)),
        int::<B>(B::float_argmax(with_nan.clone(), 1, IntDType::I32)),
        int::<B>(B::float_argmin(with_nan, 0, IntDType::I32)),
        int::<B>(B::int_argmax(t.clone(), 0)),
        int::<B>(B::int_argmin(t, 1)),
        float::<B>(values),
        int::<B>(indices),
        int::<B>(low),
        int::<B>(low_indices),
    ]
}

fn pad<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 300, 44), d);
    let n = B::int_from_data(ints(33, 7, 45), d);
    vec![
        float::<B>(B::float_pad(x, &[(1, 2), (0, 3)], PadMode::Constant(0.5))),
        int::<B>(B::int_pad(n, &[(2, 0), (1, 1)], PadMode::Constant(-3.0))),
    ]
}
