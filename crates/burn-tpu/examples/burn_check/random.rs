//! Cases of `src/lower/random.rs`. The TPU and `burn-flex` draw different
//! numbers, so the cases compare statistics of a few thousand draws (mean,
//! variance, min, max; for Bernoulli the fraction of ones, its mean), not
//! values.

use burn_backend::{Backend, DType, Distribution, FloatDType, IntDType, Shape, TensorData};

use crate::{float, int};

case_list!(
    uniform = crate::RANDOM,
    uniform_range = crate::RANDOM,
    uniform_bf16 = crate::RANDOM,
    bernoulli = crate::RANDOM,
    normal = crate::RANDOM,
    int_default = crate::RANDOM,
    int_uniform = crate::RANDOM,
    int_bernoulli = crate::RANDOM,
    draws_differ,
);

/// The mean, variance, min and max of the values of `data` (read as `f32`),
/// after dividing them by `scale` (so that the full range of `i32` is
/// compared as `[-1, 1)`).
fn summary(data: TensorData, scale: f32) -> TensorData {
    let values: Vec<f32> = data
        .convert_dtype(DType::F32)
        .try_to_vec::<f32>()
        .expect("values")
        .into_iter()
        .map(|x| x / scale)
        .collect();
    let n = values.len() as f64;
    let mean = values.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let variance = values.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n;
    let min = values.iter().copied().fold(f32::INFINITY, f32::min);
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    TensorData::from([mean as f32, variance as f32, min, max])
}

/// Each case draws 4096 values, a `[64, 64]` tensor: the standard error of
/// a mean of 4096 unit normals is 0.016, of a variance 0.022, so
/// [`crate::RANDOM`] is several standard errors wide for two independent
/// draws.
fn shape() -> Shape {
    [64, 64].into()
}

/// The default distribution: uniform in `[0, 1)`, mean 0.5, variance 1/12.
fn uniform<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_random(shape(), Distribution::Default, d, FloatDType::F32);
    vec![summary(float::<B>(x), 1.0)]
}

/// Uniform in `[-2, 3)`: mean 0.5, variance 25/12, min near -2, max near 3.
fn uniform_range<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_random(shape(), Distribution::Uniform(-2.0, 3.0), d, FloatDType::F32);
    vec![summary(float::<B>(x), 1.0)]
}

/// The default distribution stored as `bf16`: the same statistics, rounded.
fn uniform_bf16<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_random(shape(), Distribution::Default, d, FloatDType::BF16);
    vec![summary(float::<B>(x), 1.0)]
}

/// Bernoulli with p = 0.3: the mean is the fraction of ones (0.3), the
/// variance 0.21, min 0 and max 1.
fn bernoulli<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_random(shape(), Distribution::Bernoulli(0.3), d, FloatDType::F32);
    vec![summary(float::<B>(x), 1.0)]
}

/// Normal with mean 1 and standard deviation 2: mean 1, variance 4. Min and
/// max are not compared: their spread is about the standard deviation, too
/// wide for the tolerance.
fn normal<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_random(shape(), Distribution::Normal(1.0, 2.0), d, FloatDType::F32);
    let data = summary(float::<B>(x), 1.0);
    let values = data.try_to_vec::<f32>().expect("summary");
    vec![TensorData::from([values[0], values[1]])]
}

/// The full range of `i32`, scaled to `[-1, 1)`: mean 0 (variance 1/3).
fn int_default<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::int_random(shape(), Distribution::Default, d, IntDType::I32);
    vec![summary(int::<B>(x), 2_147_483_648.0)]
}

/// Integers in `[-5, 7)`, divided by 6: mean 1/12, variance 143 / 432, min
/// -5/6, max 1. Undivided, their standard deviation (3.5) made the means of
/// the two backends differ by 2 standard errors of the tolerance.
fn int_uniform<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::int_random(shape(), Distribution::Uniform(-5.0, 7.0), d, IntDType::I32);
    vec![summary(int::<B>(x), 6.0)]
}

/// Integers from Bernoulli p = 0.5: 0 and 1, mean 0.5.
fn int_bernoulli<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::int_random(shape(), Distribution::Bernoulli(0.5), d, IntDType::I32);
    vec![summary(int::<B>(x), 1.0)]
}

/// Two draws of the same operation differ: their absolute differences sum
/// to a non-zero value (true on both backends).
fn draws_differ<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let a = B::float_random(shape(), Distribution::Default, d, FloatDType::F32);
    let b = B::float_random(shape(), Distribution::Default, d, FloatDType::F32);
    let a = float::<B>(a).try_to_vec::<f32>().expect("first draw");
    let b = float::<B>(b).try_to_vec::<f32>().expect("second draw");
    let sum: f32 = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).sum();
    vec![TensorData::from([sum > 0.0])]
}
