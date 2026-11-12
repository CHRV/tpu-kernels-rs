//! Cases of `src/lower/module.rs`.

use burn_backend::{Backend, TensorData, ops::AttentionModuleOptions};

use crate::{float, matrix};

case_list!(
    linear,
    linear_x_backward,
    linear_weight_backward,
    linear_bias_backward,
    layer_norm,
    attention,
    // The softcap is a `tanh`.
    attention_causal = crate::TRANSCENDENTAL,
    attention_masked,
);

/// A float tensor of `shape` with the values of [`matrix`].
fn tensor<const N: usize>(shape: [usize; N], seed: u32) -> TensorData {
    let count: usize = shape.iter().product();
    let values = matrix(count, 1, seed).try_into_vec::<f32>().expect("float values");
    TensorData::new(values, shape)
}

/// Attention options with the given scale, softcap and causality.
fn options(scale: Option<f64>, softcap: Option<f64>, is_causal: bool) -> AttentionModuleOptions {
    AttentionModuleOptions { scale, softcap, is_causal }
}

fn linear<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 5, 37], 1), d);
    let weight = B::float_from_data(matrix(37, 11, 2), d);
    let bias = B::float_from_data(matrix(1, 11, 3), d);
    let with_bias = B::linear(x.clone(), weight.clone(), Some(bias));
    vec![float::<B>(with_bias), float::<B>(B::linear(x, weight, None))]
}

fn linear_x_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let weight = B::float_from_data(matrix(37, 11, 4), d);
    let grad = B::float_from_data(tensor([2, 5, 11], 5), d);
    vec![float::<B>(B::linear_x_backward(weight, grad))]
}

fn linear_weight_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 5, 37], 6), d);
    let grad = B::float_from_data(tensor([2, 5, 11], 7), d);
    vec![float::<B>(B::linear_weight_backward(x, grad))]
}

fn linear_bias_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let grad = B::float_from_data(tensor([2, 5, 11], 8), d);
    vec![float::<B>(B::linear_bias_backward(grad))]
}

fn layer_norm<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 5, 37], 9), d);
    // Burn's `gamma` and `beta` are 1-D, of the length of the last dimension.
    let gamma = B::float_from_data(tensor([37], 10), d);
    let beta = B::float_from_data(tensor([37], 11), d);
    let with_beta = B::layer_norm(x.clone(), gamma.clone(), Some(beta), 1e-5);
    vec![float::<B>(with_beta), float::<B>(B::layer_norm(x, gamma, None, 1e-5))]
}

fn attention<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let query = B::float_from_data(tensor([2, 3, 5, 7], 12), d);
    let key = B::float_from_data(tensor([2, 3, 11, 7], 13), d);
    let value = B::float_from_data(tensor([2, 3, 11, 9], 14), d);
    let plain = B::attention(query, key, value, None, None, options(None, None, false));
    vec![float::<B>(plain)]
}

fn attention_causal<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // Five queries over eleven keys: the causal mask is bottom-right aligned.
    let query = B::float_from_data(tensor([2, 3, 5, 7], 15), d);
    let key = B::float_from_data(tensor([2, 3, 11, 7], 16), d);
    let value = B::float_from_data(tensor([2, 3, 11, 9], 17), d);
    let causal = B::attention(
        query.clone(),
        key.clone(),
        value.clone(),
        None,
        None,
        options(Some(0.3), None, true),
    );
    let capped = B::attention(query, key, value, None, None, options(None, Some(2.0), true));
    vec![float::<B>(causal), float::<B>(capped)]
}

fn attention_masked<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let query = B::float_from_data(tensor([2, 3, 5, 7], 18), d);
    let key = B::float_from_data(tensor([2, 3, 11, 7], 19), d);
    let value = B::float_from_data(tensor([2, 3, 11, 9], 20), d);
    let bias = B::float_from_data(tensor([2, 3, 5, 11], 21), d);
    // Every fifth position is masked; the first row of the second batch is
    // masked everywhere, which gives zeros.
    let first_row = 3 * 5 * 11..3 * 5 * 11 + 11;
    let mask: Vec<bool> =
        (0..2 * 3 * 5 * 11).map(|i| i % 5 == 0 || first_row.contains(&i)).collect();
    let mask = B::bool_from_data(TensorData::new(mask, [2, 3, 5, 11]), d);
    let masked =
        B::attention(query, key, value, Some(mask), Some(bias), options(None, None, false));
    vec![float::<B>(masked)]
}
