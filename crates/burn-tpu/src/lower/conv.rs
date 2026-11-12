//! Two-dimensional convolutions and their backward operations, as im2col:
//! one strided slice of the padded input per kernel offset gives the
//! windows, stacked into the rows of a matrix that multiplies the reshaped
//! weight. The moves of elements (pads, slices, reshapes, transposes) are
//! graph operations; the products and sums are kernels.
//!
//! Burn's semantics (burn-backend's default conv backward, which burn-flex
//! uses): the forward is a cross-correlation of the input padded by
//! `options.padding` (begin, end) per dimension; the input gradient is
//! the transposed convolution, here the scatter-add of the window
//! gradients (col2im); the weight gradient is the correlation of the input
//! with the output gradient; the bias gradient sums the output gradient
//! over the batch and the spatial dimensions.

use burn_ir::{
    Conv2dBiasBackwardOpIr, Conv2dOpIr, Conv2dOptionsIr, Conv2dWeightBackwardOpIr,
    Conv2dXBackwardOpIr, TensorIr,
};
use tpu_hlo::{Graph, Value};
use tpu_kiln::Float;
use tpu_types::DType;

use super::{Lowering, dims};
use crate::Error;
use crate::kernels::Combine;

/// The sizes of one convolution: the input `[n, c, h, w]`, the kernel `[o,
/// c, kh, kw]` and the output `[n, o, oh, ow]`, with the stride, dilation
/// and padding (before and after) of each spatial dimension.
#[derive(Clone, Copy, Debug)]
struct Geometry {
    n: i64,
    c: i64,
    h: i64,
    w: i64,
    o: i64,
    kh: i64,
    kw: i64,
    oh: i64,
    ow: i64,
    stride: [i64; 2],
    dilation: [i64; 2],
    before: [i64; 2],
    after: [i64; 2],
}

/// The output size along one dimension: `input` padded, the kernel dilated.
/// `None` when the kernel does not fit.
fn output_size(input: i64, kernel: i64, stride: i64, dilation: i64) -> Option<i64> {
    let extent = dilation * (kernel - 1) + 1;
    (input >= extent).then(|| (input - extent) / stride + 1)
}

impl Geometry {
    /// The geometry of a convolution of `x` with `weight` giving `out`,
    /// checked against each other. Groups other than one are refused.
    fn new(
        x: &TensorIr,
        weight: &TensorIr,
        out: &TensorIr,
        options: &Conv2dOptionsIr,
    ) -> Result<Self, Error> {
        if options.groups != 1 {
            return Err(Error::Unsupported("conv2d with groups > 1".to_owned()));
        }
        let (x_dims, w_dims, out_dims) = (dims(x), dims(weight), dims(out));
        let (&[n, c, h, w], &[o, wc, kh, kw], &[on, oo, oh, ow]) =
            (&x_dims[..], &w_dims[..], &out_dims[..])
        else {
            return Err(Error::Unsupported(format!(
                "conv2d of {x_dims:?} with {w_dims:?} giving {out_dims:?}: only 4-D tensors"
            )));
        };
        let stride = options.stride.map(|s| s as i64);
        let dilation = options.dilation.map(|d| d as i64);
        let before = options.padding.map(|(b, _)| b as i64);
        let after = options.padding.map(|(_, a)| a as i64);
        let (hp, wp) = (h + before[0] + after[0], w + before[1] + after[1]);
        let fits = wc == c
            && on == n
            && oo == o
            && output_size(hp, kh, stride[0], dilation[0]) == Some(oh)
            && output_size(wp, kw, stride[1], dilation[1]) == Some(ow);
        if !fits || oh <= 0 || ow <= 0 || kh <= 0 || kw <= 0 {
            return Err(Error::Unsupported(format!(
                "conv2d of {x_dims:?} with {w_dims:?} giving {out_dims:?} with {options:?}"
            )));
        }
        Ok(Self { n, c, h, w, o, kh, kw, oh, ow, stride, dilation, before, after })
    }

    /// The padded input's dimensions, `[n, c, h + padding, w + padding]`.
    fn padded_dims(&self) -> Vec<i64> {
        let hp = self.h + self.before[0] + self.after[0];
        let wp = self.w + self.before[1] + self.after[1];
        vec![self.n, self.c, hp, wp]
    }

    /// The output's dimensions, `[n, o, oh, ow]`.
    fn out_dims(&self) -> Vec<i64> {
        vec![self.n, self.o, self.oh, self.ow]
    }

    /// Rows of the im2col matrix: one per output position of each image.
    fn rows(&self) -> i64 {
        self.n * self.oh * self.ow
    }

    /// Columns of the im2col matrix (and of the reshaped weight): one per
    /// input channel and kernel offset, channel-major.
    fn taps(&self) -> i64 {
        self.c * self.kh * self.kw
    }
}

/// The windows of `x` (`[n, c, h, w]`, `f32`) at each kernel offset, as the
/// rows `[n * oh * ow, c * kh * kw]` of a matrix: column `c * kh * kw + i *
/// kw + j` is the input channel `c` at offset `(i, j)`, the order in which a
/// weight `[o, c, kh, kw]` reshapes to `[o, c * kh * kw]`.
fn columns(cx: &mut Lowering, x: Value, geo: &Geometry) -> Result<Value, Error> {
    let g = &mut cx.g;
    let padded =
        g.pad(x, &[0, 0, geo.before[0], geo.before[1]], &[0, 0, geo.after[0], geo.after[1]], 0.0)?;
    let mut windows = Vec::with_capacity((geo.kh * geo.kw) as usize);
    for i in 0..geo.kh {
        for j in 0..geo.kw {
            let (top, left) = (i * geo.dilation[0], j * geo.dilation[1]);
            // The last element of the window, one stride per output position.
            let limit = [
                geo.n,
                geo.c,
                top + (geo.oh - 1) * geo.stride[0] + 1,
                left + (geo.ow - 1) * geo.stride[1] + 1,
            ];
            let stride = [1, 1, geo.stride[0], geo.stride[1]];
            let window = g.slice(padded, &[0, 0, top, left], &limit, &stride)?;
            windows.push(g.reshape(window, &[geo.n, geo.c, 1, geo.oh, geo.ow])?);
        }
    }
    let stacked = g.concatenate(&windows, 2)?;
    let rows = g.transpose(stacked, &[0, 3, 4, 1, 2])?;
    Ok(g.reshape(rows, &[geo.rows(), geo.taps()])?)
}

/// `grad` of the output dimensions `[n, o, oh, ow]` (`f32`) as rows
/// `[n * oh * ow, o]`.
fn output_rows(g: &mut Graph, grad: Value, out: &[i64]) -> Result<Value, Error> {
    let &[n, o, oh, ow] = out else {
        return Err(Error::Lowering(format!("convolution output of {out:?}")));
    };
    let grad = g.transpose(grad, &[0, 2, 3, 1])?;
    Ok(g.reshape(grad, &[n * oh * ow, o])?)
}

/// The weight `[o, c, kh, kw]` (`f32`) as the matrix `[o, c * kh * kw]`.
fn weight_matrix(g: &mut Graph, weight: Value, geo: &Geometry) -> Result<Value, Error> {
    Ok(g.reshape(weight, &[geo.o, geo.taps()])?)
}

/// `x` convolved with `weight` (with `bias`), as `out`:
/// `out[n, o] = sum over c, i, j of x[n, c, i * s + di * d, j * s + dj * d]
/// * weight[o, c, i, j]` on the padded `x`, plus `bias[o]`.
pub(crate) fn conv2d(cx: &mut Lowering, op: &Conv2dOpIr) -> Result<(), Error> {
    let geo = Geometry::new(&op.x, &op.weight, &op.out, &op.options)?;
    let x = cx.input_as(&op.x, DType::F32)?;
    let cols = columns(cx, x, &geo)?;
    let w = cx.input_as(&op.weight, DType::F32)?;
    let w = weight_matrix(&mut cx.g, w, &geo)?;
    let w = cx.g.transpose(w, &[1, 0])?;
    let product = cx.matmul_values(cols, w)?;
    let product = cx.g.reshape(product, &[geo.n, geo.oh, geo.ow, geo.o])?;
    let product = cx.g.transpose(product, &[0, 3, 1, 2])?;
    let value = match &op.bias {
        Some(bias) => {
            let bias = cx.input_as(bias, DType::F32)?;
            // `[o, 1, 1]` lines up with the last three dimensions of the output.
            let bias = cx.g.reshape(bias, &[geo.o, 1, 1])?;
            let dims = geo.out_dims();
            cx.map::<Float, Float>("add", &[product, bias], &dims, |_, t| t[0] + t[1])?
        }
        None => product,
    };
    cx.output(&op.out, value)
}

/// The gradient of the input of [`conv2d`]: each output gradient times the
/// weight gives the gradient of every window, which is scattered back to the
/// positions of the input it was read from and summed over the kernel
/// offsets; the padding is then cropped.
pub(crate) fn conv2d_x_backward(cx: &mut Lowering, op: &Conv2dXBackwardOpIr) -> Result<(), Error> {
    let geo = Geometry::new(&op.x, &op.weight, &op.output_grad, &op.options)?;
    let grad = cx.input_as(&op.output_grad, DType::F32)?;
    let grad = output_rows(&mut cx.g, grad, &geo.out_dims())?;
    let w = cx.input_as(&op.weight, DType::F32)?;
    let w = weight_matrix(&mut cx.g, w, &geo)?;
    // rows [n * oh * ow, c * kh * kw]
    let window_grads = cx.matmul_values(grad, w)?;
    let window_grads =
        cx.g.reshape(window_grads, &[geo.n, geo.oh, geo.ow, geo.c, geo.kh * geo.kw])?;
    let window_grads = cx.g.transpose(window_grads, &[0, 3, 4, 1, 2])?;

    let padded_dims = geo.padded_dims();
    let mut total: Option<Value> = None;
    for i in 0..geo.kh {
        for j in 0..geo.kw {
            let tap = i * geo.kw + j;
            let limit = [geo.n, geo.c, tap + 1, geo.oh, geo.ow];
            let one = cx.g.slice(window_grads, &[0, 0, tap, 0, 0], &limit, &[1; 5])?;
            let one = cx.g.reshape(one, &[geo.n, geo.c, geo.oh, geo.ow])?;
            let placed = scatter(&mut cx.g, one, &geo, i, j)?;
            total = Some(match total {
                None => placed,
                Some(sum) => {
                    cx.map::<Float, Float>("add", &[sum, placed], &padded_dims, |_, t| t[0] + t[1])?
                }
            });
        }
    }
    let Some(total) = total else {
        return Err(Error::Lowering("conv2d without kernel offsets".to_owned()));
    };
    let crop = [geo.n, geo.c, geo.before[0] + geo.h, geo.before[1] + geo.w];
    let value = cx.g.slice(total, &[0, 0, geo.before[0], geo.before[1]], &crop, &[1; 4])?;
    cx.output(&op.out, value)
}

/// Puts `window` (`[n, c, oh, ow]`) back at the positions the kernel offset
/// `(i, j)` read in the padded input: every `stride`-th position from the
/// offset `(i * dilation, j * dilation)`, zeros elsewhere. The stride is an
/// interior padding, which the graph lacks: the window is reshaped to
/// `[.., oh, 1, ow, 1]`, padded to `[.., oh, s, ow, s]` and merged back.
fn scatter(g: &mut Graph, window: Value, geo: &Geometry, i: i64, j: i64) -> Result<Value, Error> {
    let [sh, sw] = geo.stride;
    let spread = g.reshape(window, &[geo.n, geo.c, geo.oh, 1, geo.ow, 1])?;
    let spread = g.pad(spread, &[0, 0, 0, 0, 0, 0], &[0, 0, 0, sh - 1, 0, sw - 1], 0.0)?;
    let spread = g.reshape(spread, &[geo.n, geo.c, geo.oh * sh, geo.ow * sw])?;
    let (extent_h, extent_w) = ((geo.oh - 1) * sh + 1, (geo.ow - 1) * sw + 1);
    let spread = g.slice(spread, &[0, 0, 0, 0], &[geo.n, geo.c, extent_h, extent_w], &[1; 4])?;
    let (top, left) = (i * geo.dilation[0], j * geo.dilation[1]);
    let (hp, wp) = (geo.h + geo.before[0] + geo.after[0], geo.w + geo.before[1] + geo.after[1]);
    let low = [0, 0, top, left];
    let high = [0, 0, hp - top - extent_h, wp - left - extent_w];
    Ok(g.pad(spread, &low, &high, 0.0)?)
}

/// The gradient of the weight of [`conv2d`]: the output gradient, as rows
/// `[o, n * oh * ow]`, times the im2col matrix `[n * oh * ow, c * kh * kw]`.
pub(crate) fn conv2d_weight_backward(
    cx: &mut Lowering,
    op: &Conv2dWeightBackwardOpIr,
) -> Result<(), Error> {
    let geo = Geometry::new(&op.x, &op.weight, &op.output_grad, &op.options)?;
    let x = cx.input_as(&op.x, DType::F32)?;
    let cols = columns(cx, x, &geo)?;
    let grad = cx.input_as(&op.output_grad, DType::F32)?;
    let grad = output_rows(&mut cx.g, grad, &geo.out_dims())?;
    let grad = cx.g.transpose(grad, &[1, 0])?;
    let product = cx.matmul_values(grad, cols)?;
    cx.output(&op.out, product)
}

/// The sum of the output gradient over the batch and the spatial
/// dimensions: the gradient of the bias of [`conv2d`].
pub(crate) fn conv2d_bias_backward(
    cx: &mut Lowering,
    op: &Conv2dBiasBackwardOpIr,
) -> Result<(), Error> {
    let grad_dims = dims(&op.output_grad);
    if grad_dims.len() != 4 {
        return Err(Error::Unsupported(format!(
            "conv2d bias gradient of {grad_dims:?}: only 4-D tensors"
        )));
    }
    let grad = cx.input_as(&op.output_grad, DType::F32)?;
    let rows = output_rows(&mut cx.g, grad, &grad_dims)?;
    let sum = cx.reduce_value::<Float>(rows, &[0], Combine::Sum)?;
    cx.output(&op.out, sum)
}
