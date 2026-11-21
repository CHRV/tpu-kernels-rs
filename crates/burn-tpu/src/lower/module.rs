//! Neural-network modules (`ModuleOperationIr`): linear layers, layer
//! normalization, attention, convolutions (in `conv`) and max pooling (in
//! `pool`). Global average pooling is supported; other average pooling,
//! interpolation, embeddings and the rest stay unsupported.

use burn_ir::{AttentionOpIr, AvgPool2dOpIr, LayerNormOpIr, ModuleOperationIr as Op, TensorIr};
use tpu_kiln::{Float, FloatDType, Tile};
use tpu_types::{DType, TensorSpec};

use super::activation::softmax;
use super::conv;
use super::numeric::mean_value;
use super::pool;
use super::{Lowering, dims, key, scalar, unsupported};
use crate::Error;
use crate::kernels::{self, Combine};

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::Linear(op) => linear(cx, &op.x, &op.weight, op.bias.as_ref(), &op.out),
        Op::LinearXBackward(op) => linear_x_backward(cx, &op.weight, &op.output_grad, &op.out),
        Op::LinearWeightBackward(op) => linear_weight_backward(cx, &op.x, &op.output_grad, &op.out),
        Op::LinearBiasBackward(op) => linear_bias_backward(cx, &op.output_grad, &op.out),
        Op::LayerNorm(op) => layer_norm(cx, op),
        Op::Attention(op) => attention(cx, op),
        Op::Conv2d(op) => conv::conv2d(cx, op),
        Op::Conv2dXBackward(op) => conv::conv2d_x_backward(cx, op),
        Op::Conv2dWeightBackward(op) => conv::conv2d_weight_backward(cx, op),
        Op::Conv2dBiasBackward(op) => conv::conv2d_bias_backward(cx, op),
        Op::MaxPool2d(op) => pool::max_pool2d(cx, op),
        Op::MaxPool2dWithIndices(op) => pool::max_pool2d_with_indices(cx, op),
        Op::MaxPool2dWithIndicesBackward(op) => pool::max_pool2d_with_indices_backward(cx, op),
        Op::AvgPool2d(op) => global_avg_pool2d(cx, op),
        _ => Err(unsupported(op)),
    }
}

/// A single unpadded window covering the whole spatial plane, the 13x13
/// average pool of SqueezeNet: a mean over the plane, summed in `f32` and
/// cast to its declared storage type once. General windows and the backward
/// are not implemented.
fn global_avg_pool2d(cx: &mut Lowering, op: &AvgPool2dOpIr) -> Result<(), Error> {
    let input = dims(&op.x);
    let &[_, _, h, w] = &input[..] else {
        return Err(Error::Unsupported(format!("avg_pool2d of {input:?}")));
    };
    if op.padding != [0, 0] || op.kernel_size != [h as usize, w as usize] {
        return Err(Error::Unsupported(
            "avg_pool2d: only a single unpadded global window is supported".to_owned(),
        ));
    }
    let x = cx.input_as(&op.x, DType::F32)?;
    let average = mean_value::<Float>(cx, x, &[2, 3])?;
    cx.output(&op.out, average)
}

/// The rows of a tensor of `dims` (the product of all but its last
/// dimension) and its last dimension.
fn rows_and_last(dims: &[i64]) -> Result<(i64, i64), Error> {
    let Some((&last, leading)) = dims.split_last() else {
        return Err(Error::Lowering("a matrix product of a scalar".to_owned()));
    };
    Ok((leading.iter().product(), last))
}

/// `x @ weight + bias`, where `weight` is `[d_input, d_output]`, as Burn
/// stores it, and `out` has the leading dimensions of `x`.
fn linear(
    cx: &mut Lowering,
    x: &TensorIr,
    weight: &TensorIr,
    bias: Option<&TensorIr>,
    out: &TensorIr,
) -> Result<(), Error> {
    let out_dims = dims(out);
    let (rows, _) = rows_and_last(&out_dims)?;
    let (_, k) = rows_and_last(&dims(x))?;
    let x = cx.input(x)?;
    let x = cx.g.reshape(x, &[rows, k])?;
    let w = cx.input(weight)?;
    let product = cx.matmul_values(x, w)?;
    let product = cx.g.reshape(product, &out_dims)?;
    let value = match bias {
        Some(bias) => {
            let bias = cx.input(bias)?;
            cx.map::<Float, Float>("add", &[product, bias], &out_dims, |_, t| t[0] + t[1])?
        }
        None => product,
    };
    cx.output(out, value)
}

/// `grad_output @ weight^T`: the gradient of the input of [`linear`].
fn linear_x_backward(
    cx: &mut Lowering,
    weight: &TensorIr,
    output_grad: &TensorIr,
    out: &TensorIr,
) -> Result<(), Error> {
    let out_dims = dims(out);
    let (rows, _) = rows_and_last(&out_dims)?;
    let (_, n) = rows_and_last(&dims(output_grad))?;
    let grad = cx.input_as(output_grad, DType::F32)?;
    let grad = cx.g.reshape(grad, &[rows, n])?;
    let w = cx.input_as(weight, DType::F32)?;
    let w = cx.g.transpose(w, &[1, 0])?;
    let product = cx.matmul_values(grad, w)?;
    let value = cx.g.reshape(product, &out_dims)?;
    cx.output(out, value)
}

/// `x^T @ grad_output`, summed over the rows: the gradient of the weight of
/// [`linear`], `[d_input, d_output]`.
fn linear_weight_backward(
    cx: &mut Lowering,
    x: &TensorIr,
    output_grad: &TensorIr,
    out: &TensorIr,
) -> Result<(), Error> {
    let (rows, k) = rows_and_last(&dims(x))?;
    let (_, n) = rows_and_last(&dims(output_grad))?;
    let x = cx.input_as(x, DType::F32)?;
    let x = cx.g.reshape(x, &[rows, k])?;
    let x = cx.g.transpose(x, &[1, 0])?;
    let grad = cx.input_as(output_grad, DType::F32)?;
    let grad = cx.g.reshape(grad, &[rows, n])?;
    let product = cx.matmul_values(x, grad)?;
    cx.output(out, product)
}

/// The sum of `output_grad` over every dimension but the last: the gradient
/// of the bias of [`linear`].
fn linear_bias_backward(
    cx: &mut Lowering,
    output_grad: &TensorIr,
    out: &TensorIr,
) -> Result<(), Error> {
    let (rows, n) = rows_and_last(&dims(output_grad))?;
    let grad = cx.input(output_grad)?;
    let grad = cx.g.reshape(grad, &[rows, n])?;
    let sum = cx.reduce_value::<Float>(grad, &[0], Combine::Sum)?;
    cx.output(out, sum)
}

/// Layer normalization over the last dimension, `(x - mean) / sqrt(var +
/// eps) * gamma + beta`, with the biased variance, as Burn defines it.
fn layer_norm(cx: &mut Lowering, op: &LayerNormOpIr) -> Result<(), Error> {
    let dims = dims(&op.input);
    let Some(axis) = dims.len().checked_sub(1) else {
        return Err(Error::Lowering("layer_norm of a scalar".to_owned()));
    };
    let d = dims[axis] as f64;
    let x = cx.input(&op.input)?;
    let sum = cx.reduce_value::<Float>(x, &[axis], Combine::Sum)?;
    let mean = cx.map::<Float, Float>(&key("div_scalar", &[d]), &[sum], &dims, |_, t| {
        t[0] / t[0].splat(d)
    })?;
    let centered = cx.map::<Float, Float>("sub", &[x, mean], &dims, |_, t| t[0] - t[1])?;
    let squares = cx.map::<Float, Float>("square", &[centered], &dims, |_, t| t[0] * t[0])?;
    let squares_sum = cx.reduce_value::<Float>(squares, &[axis], Combine::Sum)?;
    let var = cx.map::<Float, Float>(&key("div_scalar", &[d]), &[squares_sum], &dims, |_, t| {
        t[0] / t[0].splat(d)
    })?;
    let gamma = cx.input(&op.gamma)?;
    let eps = scalar(op.epsilon);
    let key = key("layer_norm", &[eps]);
    let value = match &op.beta {
        Some(beta) => {
            let beta = cx.input(beta)?;
            cx.map::<Float, Float>(
                &format!("{key}_beta"),
                &[centered, var, gamma, beta],
                &dims,
                |_, t| (t[0] / (t[1] + t[1].splat(eps)).sqrt()) * t[2] + t[3],
            )?
        }
        None => cx.map::<Float, Float>(&key, &[centered, var, gamma], &dims, |_, t| {
            (t[0] / (t[1] + t[1].splat(eps)).sqrt()) * t[2]
        })?,
    };
    cx.output(&op.out, value)
}

/// `-inf` of the shape of the 2-D tile `x`.
fn neg_inf<'c>(x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    x.kx().neg_inf(x.dims(), FloatDType::F32)
}

/// Attention over 4-D tensors `[batch, heads, seq, dim]`, as Burn's
/// fallback computes it: `softmax(query @ key^T * scale + bias)` masked,
/// then `@ value`.
///
/// The steps run in Burn's and burn-flex's order: scale, softcap
/// (`cap * tanh(scores / cap)`), the boolean mask (true masks), the causal
/// mask (column above row plus `seq_kv - seq_q`), the additive bias, and a
/// softmax whose rows that are all masked give zeros. The products are
/// [`kernels::matmul`] on the `batch * heads` matrices.
fn attention(cx: &mut Lowering, op: &AttentionOpIr) -> Result<(), Error> {
    let (q_dims, k_dims, v_dims) = (dims(&op.query), dims(&op.key), dims(&op.value));
    let (Ok([b, h, sq, d]), Ok([kb, kh, sk, kd]), Ok([vb, vh, vsk, dv])) = (
        <[i64; 4]>::try_from(&q_dims[..]),
        <[i64; 4]>::try_from(&k_dims[..]),
        <[i64; 4]>::try_from(&v_dims[..]),
    ) else {
        return Err(Error::Unsupported(format!(
            "attention of {q_dims:?}, {k_dims:?} and {v_dims:?}: only 4-D tensors"
        )));
    };
    if (kb, kh, kd) != (b, h, d) || (vb, vh, vsk) != (b, h, sk) {
        return Err(Error::Unsupported(format!(
            "attention of {q_dims:?}, {k_dims:?} and {v_dims:?}: shapes do not match"
        )));
    }
    let bh = b * h;
    let score_dims = vec![b, h, sq, sk];

    let q = cx.input_as(&op.query, DType::F32)?;
    let q = cx.g.reshape(q, &[bh, sq, d])?;
    let k = cx.input_as(&op.key, DType::F32)?;
    let k = cx.g.reshape(k, &[bh, sk, d])?;
    let k = cx.g.transpose(k, &[0, 2, 1])?;
    let scores = kernels::matmul(&mut cx.g, q, k)?;
    let mut scores = cx.g.reshape(scores, &score_dims)?;

    let scale = op.options.scale.map(scalar).unwrap_or_else(|| 1.0 / (d as f64).sqrt());
    let scaled = key("attn_scale", &[scale]);
    scores =
        cx.map::<Float, Float>(&scaled, &[scores], &score_dims, |_, t| t[0] * t[0].splat(scale))?;
    if let Some(cap) = op.options.softcap.map(scalar) {
        let capped = key("attn_softcap", &[cap]);
        scores = cx.map::<Float, Float>(&capped, &[scores], &score_dims, |_, t| {
            let c = t[0].splat(cap);
            c * (t[0] / c).tanh()
        })?;
    }
    if let Some(mask) = &op.mask {
        let mask = cx.input_as(mask, DType::F32)?;
        scores = cx.map::<Float, Float>("attn_mask", &[scores, mask], &score_dims, |_, t| {
            let masked = t[1].ne_tile(t[1].splat(0.0));
            masked.select(neg_inf(t[0]), t[0])
        })?;
    }
    if op.options.is_causal {
        // Row r sees the columns up to r + (sk - sq), the bottom-right
        // alignment of Burn's causal mask. Indices are exact in f32.
        let offset = (sk - sq) as f64;
        let spec = TensorSpec::new(DType::F32, [sq, sk]);
        let rows = cx.g.iota(spec.clone(), 0)?;
        let cols = cx.g.iota(spec, 1)?;
        let key = format!("attn_causal_{offset}");
        scores = cx.map::<Float, Float>(&key, &[scores, rows, cols], &score_dims, |_, t| {
            let masked = (t[2] - t[1]).gt(t[0].splat(offset));
            masked.select(neg_inf(t[0]), t[0])
        })?;
    }
    if let Some(bias) = &op.attn_bias {
        let bias = cx.input_as(bias, DType::F32)?;
        scores = cx.map::<Float, Float>("add", &[scores, bias], &score_dims, |_, t| t[0] + t[1])?;
    }

    let probabilities = softmax(cx, scores, &score_dims, 3, true)?;
    let probabilities = cx.g.reshape(probabilities, &[bh, sq, sk])?;
    let v = cx.input_as(&op.value, DType::F32)?;
    let v = cx.g.reshape(v, &[bh, sk, dv])?;
    let context = kernels::matmul(&mut cx.g, probabilities, v)?;
    cx.output(&op.out, context)
}
