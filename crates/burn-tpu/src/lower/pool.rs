//! Max pooling over `[batch, channels, height, width]`: `MaxPool2d`,
//! `MaxPool2dWithIndices` and its backward, as `burn-flex` computes them.
//!
//! Each window offset `(kh, kw)` is one strided slice of the input padded
//! with `-inf`, and the offsets are folded in raster order by kernels that
//! keep the winner: the first maximum (a strict `>`), a NaN winning as in
//! `burn-flex`. An offset's index is the flat `h * width + w` of its input
//! element in the unpadded plane, or `-1` where the window reads padding,
//! so padding never wins and a window of padding alone gives `-inf` and
//! `-1`. The backward places each offset's gradient back in a padded frame
//! (the graph's `pad` has no interior padding, so a dilation is a reshape,
//! a concatenation of zeros and a slice) and sums the frames.

use burn_ir::{
    MaxPool2dOpIr, MaxPool2dWithIndicesBackwardOpIr, MaxPool2dWithIndicesOpIr, TensorIr,
};
use tpu_hlo::Value;
use tpu_kiln::{Float, Mask, Tile};
use tpu_types::{DType, TensorSpec};

use super::{Lowering, dims, key};
use crate::Error;

/// The window of a pooling: kernel, stride, padding and dilation, per axis
/// (height, width).
#[derive(Clone, Copy, Debug)]
struct Window {
    kernel: [i64; 2],
    stride: [i64; 2],
    padding: [i64; 2],
    dilation: [i64; 2],
}

/// The sizes a pooling works with: the input's and the output's spatial
/// dimensions, and the padded frame the windows are read from (large enough
/// for the last window, which ceil mode can put past the input).
#[derive(Clone, Copy, Debug)]
struct Plane {
    input: [i64; 2],
    output: [i64; 2],
    frame: [i64; 2],
}

impl Window {
    fn new(
        kernel: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
    ) -> Result<Self, Error> {
        let to = |v: [usize; 2]| [v[0] as i64, v[1] as i64];
        let window = Self {
            kernel: to(kernel),
            stride: to(stride),
            padding: to(padding),
            dilation: to(dilation),
        };
        if window.kernel.iter().chain(&window.stride).chain(&window.dilation).any(|&v| v < 1) {
            return Err(Error::Unsupported(format!("max pooling with {window:?}")));
        }
        Ok(window)
    }

    /// The offsets `(kh, kw)` of the kernel, in the raster order of
    /// `burn-flex` (the first is the top-left window element).
    fn offsets(&self) -> impl Iterator<Item = [i64; 2]> + use<> {
        let (kh, kw) = (self.kernel[0], self.kernel[1]);
        (0..kh).flat_map(move |h| (0..kw).map(move |w| [h, w]))
    }

    /// The sizes of a pooling of `input` (`[batch, channels, height,
    /// width]`) to `output`, which must be the size `burn-flex` gives:
    /// `floor` or ceil mode of `(size + 2 padding - effective kernel) /
    /// stride + 1`, the last ceil window dropped when it starts in the
    /// trailing padding.
    fn plane(&self, input: &[i64], output: &[i64], ceil_mode: bool) -> Result<Plane, Error> {
        let (Ok([b, c, h, w]), Ok([ob, oc, oh, ow])) =
            (<[i64; 4]>::try_from(input), <[i64; 4]>::try_from(output))
        else {
            return Err(Error::Unsupported(format!("max pooling of {input:?} to {output:?}")));
        };
        if (ob, oc) != (b, c) || oh < 1 || ow < 1 {
            return Err(Error::Unsupported(format!("max pooling of {input:?} to {output:?}")));
        }
        let mut frame = [0; 2];
        let mut expected = [0; 2];
        for axis in 0..2 {
            let size = [h, w][axis];
            let out = [oh, ow][axis];
            let (k, s, p, d) =
                (self.kernel[axis], self.stride[axis], self.padding[axis], self.dilation[axis]);
            expected[axis] = output_size(size, k, p, s, d, ceil_mode);
            let needed = (k - 1) * d + (out - 1) * s + 1;
            frame[axis] = (size + p).max(needed);
        }
        if expected != [oh, ow] {
            return Err(Error::Unsupported(format!(
                "max pooling of {input:?} with {self:?} gives {expected:?}, not {output:?}"
            )));
        }
        Ok(Plane { input: [h, w], output: [oh, ow], frame })
    }
}

/// The output size of a pooling along one axis, as `burn-flex` computes it.
fn output_size(
    input: i64,
    kernel: i64,
    padding: i64,
    stride: i64,
    dilation: i64,
    ceil_mode: bool,
) -> i64 {
    let effective = dilation * (kernel - 1) + 1;
    let padded = input + 2 * padding;
    if padded < effective {
        return i64::from(ceil_mode);
    }
    let numerator = padded - effective;
    if !ceil_mode {
        return numerator / stride + 1;
    }
    let out = (numerator + stride - 1) / stride + 1;
    // The last window starts at or past the end of the input and its
    // padding: it is dropped (PyTorch and ONNX do the same).
    if (out - 1) * stride >= input + padding { out - 1 } else { out }
}

/// `MaxPool2d`: the maxima of the windows.
pub(crate) fn max_pool2d(cx: &mut Lowering, op: &MaxPool2dOpIr) -> Result<(), Error> {
    let window = Window::new(op.kernel_size, op.stride, op.padding, op.dilation)?;
    let (values, _) = fold(cx, &op.x, &op.out, window, op.ceil_mode)?;
    cx.output(&op.out, values)
}

/// `MaxPool2dWithIndices`: the maxima of the windows and the flat index of
/// each (see the module's docs).
pub(crate) fn max_pool2d_with_indices(
    cx: &mut Lowering,
    op: &MaxPool2dWithIndicesOpIr,
) -> Result<(), Error> {
    let window = Window::new(op.kernel_size, op.stride, op.padding, op.dilation)?;
    let (values, indices) = fold(cx, &op.x, &op.out, window, op.ceil_mode)?;
    cx.output(&op.out, values)?;
    cx.output(&op.out_indices, indices)
}

/// `MaxPool2dWithIndicesBackward`: the gradient of each input element is the
/// sum of the output gradients whose window chose it, added up in the
/// input's shape.
pub(crate) fn max_pool2d_with_indices_backward(
    cx: &mut Lowering,
    op: &MaxPool2dWithIndicesBackwardOpIr,
) -> Result<(), Error> {
    let window = Window::new(op.kernel_size, op.stride, op.padding, op.dilation)?;
    let x_dims = dims(&op.x);
    let out_dims = dims(&op.grad);
    let plane = window.plane(&x_dims, &out_dims, op.ceil_mode)?;
    let [b, c] = [x_dims[0], x_dims[1]];
    let frame_dims = vec![b, c, plane.frame[0], plane.frame[1]];

    let grad = cx.input_as(&op.grad, DType::F32)?;
    let chosen = cx.input_as(&op.indices, DType::F32)?;
    let mut total: Option<Value> = None;
    for offset in window.offsets() {
        let index = window_index(cx, &window, &plane, offset, &out_dims)?;
        let picked =
            cx.map::<Float, Float>("pool_grad_pick", &[grad, chosen, index], &out_dims, |_, t| {
                // Padding (index -1) never received the gradient; the window
                // that chose this element is the one whose index is equal.
                let hit = t[1].eq_tile(t[2]) & t[2].ge(t[2].splat(0.0));
                hit.select(t[0], t[0].splat(0.0))
            })?;
        let placed = place(cx, &window, &plane, offset, picked)?;
        total = Some(match total {
            None => placed,
            Some(sum) => {
                cx.map::<Float, Float>("add", &[sum, placed], &frame_dims, |_, t| t[0] + t[1])?
            }
        });
    }
    let Some(total) = total else {
        return Err(Error::Unsupported("max pooling with an empty kernel".to_owned()));
    };
    // The input's own elements are the frame without its leading padding.
    let (top, left) = (window.padding[0], window.padding[1]);
    let (h, w) = (plane.input[0], plane.input[1]);
    let value = cx.g.slice(total, &[0, 0, top, left], &[b, c, top + h, left + w], &[1, 1, 1, 1])?;
    cx.output(&op.out, value)
}

/// The shared forward pass: the maxima and the indices (as `f32`) of the
/// windows of `x`, of the size of `out`.
fn fold(
    cx: &mut Lowering,
    x: &TensorIr,
    out: &TensorIr,
    window: Window,
    ceil_mode: bool,
) -> Result<(Value, Value), Error> {
    let x_dims = dims(x);
    let out_dims = dims(out);
    let plane = window.plane(&x_dims, &out_dims, ceil_mode)?;
    let input = cx.input_as(x, DType::F32)?;
    let [b, c] = [x_dims[0], x_dims[1]];
    let frame = [b, c, plane.frame[0], plane.frame[1]];
    // Padding with `-inf` is harmless: those elements never win, their index
    // being `-1`.
    let padded = cx.g.pad(
        input,
        &[0, 0, window.padding[0], window.padding[1]],
        &[
            0,
            0,
            plane.frame[0] - plane.input[0] - window.padding[0],
            plane.frame[1] - plane.input[1] - window.padding[1],
        ],
        f64::NEG_INFINITY,
    )?;
    debug_assert_eq!(cx.g.spec(padded)?.dims, frame);

    let (oh, ow) = (plane.output[0], plane.output[1]);
    let mut best: Option<(Value, Value)> = None;
    for offset in window.offsets() {
        let start = [0, 0, offset[0] * window.dilation[0], offset[1] * window.dilation[1]];
        let limit = [
            b,
            c,
            start[2] + (oh - 1) * window.stride[0] + 1,
            start[3] + (ow - 1) * window.stride[1] + 1,
        ];
        let strides = [1, 1, window.stride[0], window.stride[1]];
        let candidate = cx.g.slice(padded, &start, &limit, &strides)?;
        let index = window_index(cx, &window, &plane, offset, &out_dims)?;
        best = Some(match best {
            None => (candidate, index),
            Some((value, chosen)) => {
                let values = cx.map::<Float, Float>(
                    "pool_best",
                    &[value, chosen, candidate, index],
                    &out_dims,
                    |_, t| takes(t[0], t[1], t[2], t[3]).select(t[2], t[0]),
                )?;
                let indices = cx.map::<Float, Float>(
                    "pool_best_index",
                    &[value, chosen, candidate, index],
                    &out_dims,
                    |_, t| takes(t[0], t[1], t[2], t[3]).select(t[3], t[1]),
                )?;
                (values, indices)
            }
        });
    }
    best.ok_or_else(|| Error::Unsupported("max pooling with an empty kernel".to_owned()))
}

/// Whether a candidate replaces the best so far: it reads the input (its
/// index is not `-1`) and the best has none yet, or it is larger, or it is
/// NaN (the last NaN wins, as in `burn-flex`).
fn takes<'c>(
    best: Tile<'c, 2, Float>,
    best_index: Tile<'c, 2, Float>,
    candidate: Tile<'c, 2, Float>,
    candidate_index: Tile<'c, 2, Float>,
) -> Tile<'c, 2, Mask> {
    let zero = best.splat(0.0);
    let none_yet = best_index.lt(zero);
    let larger = candidate.gt(best);
    let nan = candidate.ne_tile(candidate);
    candidate_index.ge(zero) & (none_yet | larger | nan)
}

/// The flat index `h * width + w` of the input element that window `offset`
/// reads for each output position, `-1` where it is padding. Its key names
/// the window's constants, which the kernel's body compiles in.
fn window_index(
    cx: &mut Lowering,
    window: &Window,
    plane: &Plane,
    offset: [i64; 2],
    out_dims: &[i64],
) -> Result<Value, Error> {
    let (oh, ow) = (plane.output[0], plane.output[1]);
    let spec = TensorSpec::new(DType::S32, vec![oh, ow]);
    let rows = cx.g.iota(spec.clone(), 0)?;
    let cols = cx.g.iota(spec, 1)?;
    let [h_size, w_size] = plane.input.map(|v| v as f64);
    let (sh, sw) = (window.stride[0] as f64, window.stride[1] as f64);
    // The input row of output row `r` for this offset is `r * stride + shift`.
    let shift_h = (offset[0] * window.dilation[0] - window.padding[0]) as f64;
    let shift_w = (offset[1] * window.dilation[1] - window.padding[1]) as f64;
    let name = key("pool_index", &[h_size, w_size, sh, sw, shift_h, shift_w]);
    cx.map::<Float, Float>(&name, &[rows, cols], out_dims, |_, t| {
        let h = t[0] * t[0].splat(sh) + t[0].splat(shift_h);
        let w = t[1] * t[1].splat(sw) + t[1].splat(shift_w);
        let zero = t[0].splat(0.0);
        let inside = h.ge(zero)
            & h.lt(t[0].splat(h_size))
            & w.ge(t[1].splat(0.0))
            & w.lt(t[1].splat(w_size));
        let flat = h * t[0].splat(w_size) + w;
        inside.select(flat, t[0].splat(-1.0))
    })
}

/// `input` (of the output's shape) with `stride - 1` zeros between its
/// elements along `axis`: the dilation a window's gradient needs. The graph's
/// `pad` has no interior padding, so this concatenates zeros and reshapes.
fn dilate(cx: &mut Lowering, input: Value, axis: usize, stride: i64) -> Result<Value, Error> {
    if stride == 1 {
        return Ok(input);
    }
    let dims = cx.g.spec(input)?.dims.clone();
    let n = dims[axis];
    let before: i64 = dims[..axis].iter().product();
    let after: i64 = dims[axis + 1..].iter().product();
    let grouped = cx.g.reshape(input, &[before, n, 1, after])?;
    let zeros =
        cx.g.constant(TensorSpec::new(DType::F32, vec![before, n, stride - 1, after]), 0.0)?;
    let spaced = cx.g.concatenate(&[grouped, zeros], 2)?;
    let flat = cx.g.reshape(spaced, &[before, n * stride, after])?;
    let len = (n - 1) * stride + 1;
    let cut = cx.g.slice(flat, &[0, 0, 0], &[before, len, after], &[1, 1, 1])?;
    let mut shape = dims;
    shape[axis] = len;
    Ok(cx.g.reshape(cut, &shape)?)
}

/// The gradient `picked` (of the output's shape) of window `offset` placed
/// at the input positions the window reads, in the padded frame.
fn place(
    cx: &mut Lowering,
    window: &Window,
    plane: &Plane,
    offset: [i64; 2],
    picked: Value,
) -> Result<Value, Error> {
    let spaced = dilate(cx, picked, 3, window.stride[1])?;
    let spaced = dilate(cx, spaced, 2, window.stride[0])?;
    let dims = cx.g.spec(spaced)?.dims.clone();
    let low = [0, 0, offset[0] * window.dilation[0], offset[1] * window.dilation[1]];
    let high = [0, 0, plane.frame[0] - low[2] - dims[2], plane.frame[1] - low[3] - dims[3]];
    Ok(cx.g.pad(spaced, &low, &high, 0.0)?)
}
