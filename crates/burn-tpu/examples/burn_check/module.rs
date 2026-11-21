//! Cases of `src/lower/module.rs`.

use burn_backend::{
    Backend, IntDType, TensorData,
    ops::{AttentionModuleOptions, ConvOptions},
};

use crate::{float, int, matrix};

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
    conv2d,
    conv2d_padded_strided,
    conv2d_dilated,
    conv2d_x_backward,
    conv2d_x_backward_dilated,
    conv2d_weight_backward,
    // Sums of 72 products of up to 4 in magnitude.
    conv2d_weight_backward_dilated = 1e-4,
    conv2d_bias_backward,
    max_pool_2x2,
    max_pool_3x3,
    max_pool_ceil,
    max_pool_dilated,
    max_pool_plain,
    max_pool_backward_2x2,
    max_pool_backward_3x3,
    max_pool_backward_ceil,
    max_pool_backward_dilated,
    avg_pool_global,
);

fn avg_pool_global<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(matrix(2 * 3 * 13, 13, 84), d);
    let x = B::float_reshape(x, [2, 3, 13, 13].into());
    vec![float::<B>(B::avg_pool2d(x, [13, 13], [13, 13], [0, 0], false, false))]
}

/// A window of max pooling: kernel, stride, padding and dilation.
type Window = ([usize; 2], [usize; 2], [usize; 2], [usize; 2]);

/// A float tensor of `shape` whose values are multiples of a half, so that
/// windows hold ties: the first maximum of a window must win.
fn tied<const N: usize>(shape: [usize; N], seed: u32) -> TensorData {
    let count: usize = shape.iter().product();
    let values: Vec<f32> = matrix(count, 1, seed)
        .try_into_vec::<f32>()
        .expect("float values")
        .into_iter()
        .map(|v| (v * 2.0).round() / 2.0)
        .collect();
    TensorData::new(values, shape)
}

/// Max pooling of `x` with `window` and ceil mode: the values and the
/// indices (`i64`).
fn pool<B: Backend>(
    x: B::FloatTensorPrimitive,
    window: Window,
    ceil_mode: bool,
) -> (B::FloatTensorPrimitive, B::IntTensorPrimitive) {
    let (kernel, stride, padding, dilation) = window;
    let pooled =
        B::max_pool2d_with_indices(x, kernel, stride, padding, dilation, ceil_mode, IntDType::I64);
    (pooled.output, pooled.indices)
}

fn max_pool_2x2<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // MNIST's pooling: 2x2 windows, stride 2.
    let x = B::float_from_data(tied([2, 3, 6, 6], 30), d);
    let (values, indices) = pool::<B>(x, ([2, 2], [2, 2], [0, 0], [1, 1]), false);
    vec![float::<B>(values), int::<B>(indices)]
}

fn max_pool_3x3<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // Overlapping windows with padding: the padding never wins.
    let x = B::float_from_data(tied([2, 3, 7, 8], 33), d);
    let (values, indices) = pool::<B>(x, ([3, 3], [1, 1], [1, 1], [1, 1]), false);
    vec![float::<B>(values), int::<B>(indices)]
}

fn max_pool_ceil<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // Ceil mode: 8 to 5, the last window reaching past the input.
    let x = B::float_from_data(tied([2, 3, 8, 8], 36), d);
    let (values, indices) = pool::<B>(x, ([3, 3], [2, 2], [1, 1], [1, 1]), true);
    vec![float::<B>(values), int::<B>(indices)]
}

fn max_pool_dilated<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    // Dilation 2: the window's taps are two apart, padding among them.
    let x = B::float_from_data(tied([2, 3, 7, 8], 39), d);
    let (values, indices) = pool::<B>(x, ([3, 3], [1, 1], [1, 1], [2, 2]), true);
    vec![float::<B>(values), int::<B>(indices)]
}

fn max_pool_plain<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tied([2, 3, 8, 8], 42), d);
    let values = B::max_pool2d(x, [3, 3], [2, 2], [1, 1], [1, 1], true);
    vec![float::<B>(values)]
}

/// The gradient of max pooling of an input of `x_shape`: the output gradient
/// placed at the indices the forward pass chose, summed where windows overlap.
fn backward<B: Backend>(
    x_shape: [usize; 2],
    grad_shape: [usize; 4],
    window: Window,
    ceil_mode: bool,
    seeds: (u32, u32),
    d: &B::Device,
) -> Vec<TensorData> {
    let (kernel, stride, padding, dilation) = window;
    let x = B::float_from_data(tied([2, 3, x_shape[0], x_shape[1]], seeds.0), d);
    let grad = B::float_from_data(tensor(grad_shape, seeds.1), d);
    let (_, indices) = pool::<B>(x.clone(), window, ceil_mode);
    let x_grad = B::max_pool2d_with_indices_backward(
        x, kernel, stride, padding, dilation, ceil_mode, grad, indices,
    );
    vec![float::<B>(x_grad.x_grad)]
}

fn max_pool_backward_2x2<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    backward::<B>([6, 6], [2, 3, 3, 3], ([2, 2], [2, 2], [0, 0], [1, 1]), false, (43, 44), d)
}

fn max_pool_backward_3x3<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    backward::<B>([7, 8], [2, 3, 7, 8], ([3, 3], [1, 1], [1, 1], [1, 1]), false, (45, 46), d)
}

fn max_pool_backward_ceil<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    backward::<B>([8, 8], [2, 3, 5, 5], ([3, 3], [2, 2], [1, 1], [1, 1]), true, (47, 48), d)
}

fn max_pool_backward_dilated<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    backward::<B>([7, 8], [2, 3, 5, 6], ([3, 3], [1, 1], [1, 1], [2, 2]), true, (49, 50), d)
}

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

/// Options of a convolution with per-side padding, `[(begin, end); 2]`.
fn conv_options(
    stride: [usize; 2],
    padding: [(usize, usize); 2],
    dilation: [usize; 2],
) -> ConvOptions<2> {
    ConvOptions::new_with_padding(stride, padding, dilation, 1)
}

/// The MNIST-like layer: one input channel, eight output channels, 3x3
/// kernels, stride 1 and no padding; with and without bias.
fn conv2d<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 1, 12, 10], 30), d);
    let weight = B::float_from_data(tensor([8, 1, 3, 3], 31), d);
    let bias = B::float_from_data(tensor([8], 32), d);
    let options = conv_options([1, 1], [(0, 0), (0, 0)], [1, 1]);
    let with_bias = B::conv2d(x.clone(), weight.clone(), Some(bias), options.clone());
    vec![float::<B>(with_bias), float::<B>(B::conv2d(x, weight, None, options))]
}

/// Three input channels, asymmetric padding (one row before, two columns
/// after) and stride 2: the padding side and the stride offsets both show.
fn conv2d_padded_strided<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 3, 9, 8], 33), d);
    let weight = B::float_from_data(tensor([4, 3, 3, 3], 34), d);
    let bias = B::float_from_data(tensor([4], 35), d);
    let options = conv_options([2, 2], [(1, 0), (0, 2)], [1, 1]);
    vec![float::<B>(B::conv2d(x, weight, Some(bias), options))]
}

/// Dilation 2 on both axes, with padding on both sides of one axis and one
/// side of the other, and a stride of 2 on the width only.
fn conv2d_dilated<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 2, 11, 9], 36), d);
    let weight = B::float_from_data(tensor([3, 2, 3, 2], 37), d);
    let bias = B::float_from_data(tensor([3], 38), d);
    let options = conv_options([1, 2], [(1, 1), (0, 1)], [2, 2]);
    vec![float::<B>(B::conv2d(x, weight, Some(bias), options))]
}

/// The input gradient of the padded, strided case (same geometry).
fn conv2d_x_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 3, 9, 8], 39), d);
    let weight = B::float_from_data(tensor([4, 3, 3, 3], 40), d);
    let grad = B::float_from_data(tensor([2, 4, 4, 4], 41), d);
    let options = conv_options([2, 2], [(1, 0), (0, 2)], [1, 1]);
    vec![float::<B>(B::conv2d_x_backward(x, weight, grad, options))]
}

/// The input gradient of the dilated case: the windows overlap and the
/// padding is cropped on both sides.
fn conv2d_x_backward_dilated<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 2, 11, 9], 42), d);
    let weight = B::float_from_data(tensor([3, 2, 3, 2], 43), d);
    let grad = B::float_from_data(tensor([2, 3, 9, 4], 44), d);
    let options = conv_options([1, 2], [(1, 1), (0, 1)], [2, 2]);
    vec![float::<B>(B::conv2d_x_backward(x, weight, grad, options))]
}

/// The weight gradient of the padded, strided case.
fn conv2d_weight_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 3, 9, 8], 45), d);
    let weight = B::float_from_data(tensor([4, 3, 3, 3], 46), d);
    let grad = B::float_from_data(tensor([2, 4, 4, 4], 47), d);
    let options = conv_options([2, 2], [(1, 0), (0, 2)], [1, 1]);
    vec![float::<B>(B::conv2d_weight_backward(x, weight, grad, options))]
}

/// The weight gradient of the dilated case.
fn conv2d_weight_backward_dilated<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 2, 11, 9], 48), d);
    let weight = B::float_from_data(tensor([3, 2, 3, 2], 49), d);
    let grad = B::float_from_data(tensor([2, 3, 9, 4], 50), d);
    let options = conv_options([1, 2], [(1, 1), (0, 1)], [2, 2]);
    vec![float::<B>(B::conv2d_weight_backward(x, weight, grad, options))]
}

/// The bias gradient: the sum of the output gradient over the batch and
/// the spatial dimensions (the input is only read for its shape).
fn conv2d_bias_backward<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::float_from_data(tensor([2, 3, 9, 8], 51), d);
    let bias = B::float_from_data(tensor([4], 52), d);
    let grad = B::float_from_data(tensor([2, 4, 4, 4], 53), d);
    vec![float::<B>(B::conv2d_bias_backward(x, bias, grad))]
}
