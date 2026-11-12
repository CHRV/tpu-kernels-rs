//! Cases of `src/lower/float.rs`.

use burn_backend::{Backend, BoolStore, IntDType, TensorData};

use crate::{bf16, boolean, float, int, matrix};

case_list!(
    exp,
    matmul = 1e-4,
    matmul_batched,
    matmul_bf16 = 2e-2,
    log_sqrt_recip = crate::TRANSCENDENTAL,
    log1p = crate::TRANSCENDENTAL,
    tanh_erf = crate::TRANSCENDENTAL,
    into_int,
    hypot,
    powf_scalar = crate::POWER,
    powf_tensor = crate::POWER,
    powi_scalar = crate::POWER,
    nan_inf,
    rounding,
    trig = crate::TRANSCENDENTAL,
    hyperbolic = crate::TRANSCENDENTAL,
    arc_sin_cos = crate::TRANSCENDENTAL,
    arc_domain = crate::TRANSCENDENTAL,
    arc_edges = crate::TRANSCENDENTAL,
    arc_tan_sinh = crate::TRANSCENDENTAL,
    arc_hyperbolic = crate::TRANSCENDENTAL,
    atan2 = crate::TRANSCENDENTAL,
);

fn exp<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    vec![float::<B>(B::float_exp(B::float_from_data(matrix(5, 300, 1), d)))]
}

/// Sums of 300 products of up to 4 in magnitude, which cancel: their `f32`
/// rounding grows with the sum of the products' magnitudes, not with the
/// result. On a v5e, element 26 (0.66834, 310 in magnitudes) is within 1.2e-6
/// of its `f64` value on the TPU and 2.7e-5 on `burn-flex`.
fn matmul<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(37, 300, 9), d);
    let w = B::float_from_data(matrix(300, 129, 10), d);
    vec![float::<B>(B::float_matmul(x, w))]
}

/// `bf16` operands are multiplied as they are, in one `bf16` pass with `f32`
/// sums; the result is `bf16`.
fn matmul_bf16<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(bf16(matrix(37, 300, 83)), d);
    let w = B::float_from_data(bf16(matrix(300, 129, 84)), d);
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

/// `[3, 7]` values with halves (ties to even for `round`), zeros and both
/// signs.
fn halves<B: Backend>(d: &B::Device) -> B::FloatTensorPrimitive {
    let values = vec![
        -2.5f32, -1.5, -0.5, 0.5, 1.5, 2.5, 2.7, -2.7, 0.2, -0.2, 3.0, -3.0, 0.0, -0.0, 1.0, -1.0,
        4.5, -4.5, 5.25, -5.75, 7.0,
    ];
    B::float_from_data(TensorData::new(values, [3, 7]), d)
}

fn rounding<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = halves::<B>(d);
    vec![
        float::<B>(B::float_floor(x.clone())),
        float::<B>(B::float_ceil(x.clone())),
        float::<B>(B::float_round(x.clone())),
        float::<B>(B::float_trunc(x)),
    ]
}

/// `[3, 7]` values in `[-1.2, 1.2]`, away from the poles of `tan`.
fn tangent_range<B: Backend>(d: &B::Device) -> B::FloatTensorPrimitive {
    let values: Vec<f32> = (0..21).map(|i| (i as f32 - 10.0) * 0.12).collect();
    B::float_from_data(TensorData::new(values, [3, 7]), d)
}

fn trig<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(3, 7, 30), d);
    vec![
        float::<B>(B::float_sin(x.clone())),
        float::<B>(B::float_cos(x)),
        float::<B>(B::float_tan(tangent_range::<B>(d))),
    ]
}

/// `[3, 7]` values in `[-0.2, 0.2]` (where `sinh` is a series, and `cosh`
/// close to 1) and in `[-2, 2]`.
fn hyperbolic<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let small: Vec<f32> = (0..21).map(|i| (i as f32 - 10.0) * 0.02).collect();
    let s = B::float_from_data(TensorData::new(small, [3, 7]), d);
    let y = B::float_from_data(matrix(3, 7, 31), d);
    vec![
        float::<B>(B::float_sinh(s.clone())),
        float::<B>(B::float_cosh(s)),
        float::<B>(B::float_sinh(y.clone())),
        float::<B>(B::float_cosh(y)),
    ]
}

/// `[3, 7]` values in `[-0.95, 0.95]`, inside the domains of `asin` and `acos`.
fn unit<B: Backend>(d: &B::Device) -> B::FloatTensorPrimitive {
    let values: Vec<f32> = (0..21).map(|i| (i as f32 - 10.0) * 0.095).collect();
    B::float_from_data(TensorData::new(values, [3, 7]), d)
}

fn arc_sin_cos<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = unit::<B>(d);
    vec![float::<B>(B::float_asin(x.clone())), float::<B>(B::float_acos(x))]
}

/// Outside the domains, NaN: checked as booleans (NaN never equals itself).
fn arc_domain<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let values = vec![1.5f32, -1.25, 2.0, -3.0, 1.0001, -1.0001];
    let x = B::float_from_data(TensorData::new(values, [2, 3]), d);
    vec![
        boolean::<B>(B::float_is_nan(B::float_asin(x.clone()), BoolStore::Native)),
        boolean::<B>(B::float_is_nan(B::float_acos(x.clone()), BoolStore::Native)),
        boolean::<B>(B::float_is_nan(B::float_atanh(x.clone()), BoolStore::Native)),
        boolean::<B>(B::float_is_nan(B::float_acosh(x), BoolStore::Native)),
    ]
}

/// The edges of the domains: `atanh` infinite at +-1, `acosh` at 1 is 0 and
/// NaN below it.
fn arc_edges<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let values = vec![1.0f32, -1.0, 0.5, -0.5, 1.0, -1.0];
    let x = B::float_from_data(TensorData::new(values, [2, 3]), d);
    vec![
        boolean::<B>(B::float_is_inf(B::float_atanh(x.clone()), BoolStore::Native)),
        boolean::<B>(B::float_is_nan(B::float_acosh(x), BoolStore::Native)),
    ]
}

fn arc_tan_sinh<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(3, 7, 32), d);
    let small: Vec<f32> = (0..21).map(|i| (i as f32 - 10.0) * 0.01).collect();
    let s = B::float_from_data(TensorData::new(small, [3, 7]), d);
    vec![
        float::<B>(B::float_atan(x.clone())),
        float::<B>(B::float_asinh(x)),
        float::<B>(B::float_asinh(s)),
    ]
}

/// `[3, 5]` values from 1 up, in the domain of `acosh`.
fn arc_hyperbolic<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let values: Vec<f32> = (0..15).map(|i| 1.0 + i as f32 * 0.37).collect();
    let x = B::float_from_data(TensorData::new(values, [3, 5]), d);
    vec![float::<B>(B::float_acosh(x))]
}

fn atan2<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let y = B::float_from_data(matrix(3, 7, 33), d);
    let x = B::float_from_data(matrix(3, 7, 34), d);
    vec![float::<B>(B::float_atan2(y, x))]
}
