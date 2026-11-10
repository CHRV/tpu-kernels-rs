//! Cases of `src/lower/float.rs`.

#[allow(unused_imports)]
use burn_backend::{Backend, BoolStore, IntDType, TensorData};

#[allow(unused_imports)]
use crate::{boolean, case_list, float, int, matrix};

case_list!(
    exp,
    matmul,
    matmul_batched,
    log_sqrt_recip,
    log1p,
    tanh_erf,
    into_int,
    hypot,
    powf_scalar,
    powf_tensor,
    powi_scalar,
    nan_inf,
);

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

/// Strictly positive floats (the `exp` of a matrix), in the domain of `log` and `sqrt`.
fn positive<B: Backend>(
    rows: usize,
    columns: usize,
    seed: u32,
    d: &B::Device,
) -> B::FloatTensorPrimitive {
    B::float_exp(B::float_from_data(matrix(rows, columns, seed), d))
}

/// `[5, 7]` floats of both signs, never zero, from 0.25 to 3.7 in magnitude.
fn signed<B: Backend>(d: &B::Device) -> B::FloatTensorPrimitive {
    let values: Vec<f32> = (0..35)
        .map(|i| {
            let v = 0.25 + i as f32 * 0.1;
            if i % 2 == 0 { -v } else { v }
        })
        .collect();
    B::float_from_data(TensorData::new(values, [5, 7]), d)
}

fn log_sqrt_recip<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = positive::<B>(5, 7, 14, d);
    vec![
        float::<B>(B::float_log(x.clone())),
        float::<B>(B::float_sqrt(x.clone())),
        float::<B>(B::float_recip(x)),
    ]
}

fn log1p<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // Tiny inputs, where `1 + x` loses digits, and inputs above 1 in magnitude
    // (`exp(m) - 1` is above -1).
    let values: Vec<f32> = (0..15).map(|i| 1e-3 * (i as f32 - 7.0)).collect();
    let tiny = B::float_from_data(TensorData::new(values, [3, 5]), d);
    let shifted =
        B::float_add_scalar(B::float_exp(B::float_from_data(matrix(3, 5, 16), d)), (-1.0).into());
    vec![float::<B>(B::float_log1p(tiny)), float::<B>(B::float_log1p(shifted))]
}

fn tanh_erf<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(4, 9, 16), d);
    vec![float::<B>(B::float_tanh(x.clone())), float::<B>(B::float_erf(x))]
}

fn into_int<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // Truncation towards zero of both signs, and fractions of 1/10.
    let values: Vec<f32> = (0..42).map(|i| (i as f32 - 20.0) * 1.37).collect();
    let x = B::float_from_data(TensorData::new(values, [6, 7]), d);
    vec![int::<B>(B::float_into_int(x, IntDType::I32))]
}

fn hypot<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let a = B::float_from_data(matrix(5, 9, 18), d);
    let b = B::float_from_data(matrix(5, 9, 19), d);
    vec![float::<B>(B::float_hypot(a, b))]
}

/// Non-integer exponents (the integers go to `PowiScalar`): `sqrt`, a
/// reciprocal power and general ones, on positive bases.
fn powf_scalar<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = positive::<B>(5, 7, 20, d);
    vec![
        float::<B>(B::float_powf_scalar(x.clone(), 2.5.into())),
        float::<B>(B::float_powf_scalar(x.clone(), 0.5.into())),
        float::<B>(B::float_powf_scalar(x, (-1.5).into())),
    ]
}

fn powf_tensor<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // Positive bases with any exponent, and signed bases with integer
    // exponents of both signs, odd and even.
    let exponents: Vec<f32> = (0..35).map(|i| (i % 8) as f32 - 2.0).collect();
    let integers = B::float_from_data(TensorData::new(exponents, [5, 7]), d);
    vec![
        float::<B>(B::float_powf(
            positive::<B>(5, 7, 22, d),
            B::float_from_data(matrix(5, 7, 23), d),
        )),
        float::<B>(B::float_powf(signed::<B>(d), integers)),
    ]
}

fn powi_scalar<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(5, 9, 21), d);
    [2.0, -2.0, 3.0, 11.0]
        .into_iter()
        .map(|p| float::<B>(B::float_powf_scalar(x.clone(), p.into())))
        .collect()
}

fn nan_inf<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let values =
        TensorData::new(vec![1.0f32, f32::NAN, f32::INFINITY, -f32::INFINITY, -0.0, 3.5], [2, 3]);
    let x = B::float_from_data(values, d);
    vec![
        boolean::<B>(B::float_is_nan(x.clone(), BoolStore::Native)),
        boolean::<B>(B::float_is_inf(x, BoolStore::Native)),
    ]
}
