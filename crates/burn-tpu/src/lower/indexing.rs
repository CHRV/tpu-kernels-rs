//! Gather and scatter along one dimension (`BaseOperationIr::Gather` and
//! `Scatter`), with PyTorch's meaning: `out[i][j][k] = tensor[i][indices[i][j][k]][k]`
//! for `dim = 1`.
//!
//! The graph has no gather or scatter: an element move with data-dependent
//! positions must be a kernel. Here every (target, source) pair along `dim`
//! is compared once: `indices[source] == target` is a one-hot mask over an
//! array with the target and source positions as two axes, the kernels
//! select the elements the mask hits, and a reduction along the source (or,
//! for `Assign`, the last hit source) gives each target's value. The masks
//! have one element per pair, so the cost grows with the square of the
//! indexed dimension.
//!
//! Indices outside the tensor match no target: a gather gives zero there and
//! a scatter ignores them, where `burn-flex` panics. Duplicate indices add
//! up for `Add`; for `Assign` the last of them wins, as in `burn-flex`.

use burn_ir::{GatherOpIr, ScatterOpIr, TensorIr};
use burn_std::IndexingUpdateOp;
use tpu_hlo::Value;
use tpu_kiln::{Arith, Float, Int, IntDType};
use tpu_types::{DType, TensorSpec};

use super::{Class, Lowering, class, dims};
use crate::Error;
use crate::kernels::{Combine, Compute, Reducible};

/// `out` = `tensor` gathered along `op.dim` at `op.indices`.
pub(crate) fn gather(cx: &mut Lowering, op: &GatherOpIr) -> Result<(), Error> {
    let layout = Layout::new(&op.tensor, &op.indices, op.dim)?;
    match class(op.tensor.dtype) {
        Class::Float => gather_as::<Float>(cx, op, &layout),
        Class::Int | Class::Bool => gather_as::<Int>(cx, op, &layout),
        Class::UInt => Err(Error::Unsupported("gather of unsigned integers".to_owned())),
    }
}

/// [`gather`] in the kind `K`: the hits of each output element are selected
/// from the tensor and summed along the target axis, which has one hit at
/// most.
fn gather_as<K: Reducible + Arith>(
    cx: &mut Lowering,
    op: &GatherOpIr,
    layout: &Layout,
) -> Result<(), Error> {
    let indices = cx.input_as(&op.indices, DType::S32)?;
    let indices = cx.g.broadcast_in_dim(indices, &layout.index_map, &layout.q)?;
    let target = cx.g.iota(TensorSpec::new(DType::S32, layout.q.clone()), layout.dim)?;
    let hit = hits(cx, indices, target, &layout.q)?;
    let tensor = cx.input(&op.tensor)?;
    let tensor = cx.g.broadcast_in_dim(tensor, &layout.tensor_map, &layout.q)?;
    let picked = pick::<K>(cx, hit, tensor, &layout.q)?;
    let gathered = cx.reduce_value::<K>(picked, &[layout.dim], Combine::Sum)?;
    cx.output(&op.out, gathered)
}

/// `out` = `tensor` with `op.value` scattered along `op.dim` at `op.indices`,
/// combined by `op.update` (`Add` or `Assign`).
pub(crate) fn scatter(cx: &mut Lowering, op: &ScatterOpIr) -> Result<(), Error> {
    let layout = Layout::new(&op.tensor, &op.indices, op.dim)?;
    if dims(&op.value) != dims(&op.indices) {
        return Err(Error::Lowering(format!(
            "scatter of values {:?} at indices {:?}",
            dims(&op.value),
            dims(&op.indices)
        )));
    }
    match (op.update, class(op.tensor.dtype)) {
        (IndexingUpdateOp::Add | IndexingUpdateOp::Assign, Class::Float) => {
            scatter_as::<Float>(cx, op, &layout)
        }
        (IndexingUpdateOp::Add | IndexingUpdateOp::Assign, Class::Int | Class::Bool) => {
            scatter_as::<Int>(cx, op, &layout)
        }
        (update, Class::UInt) => {
            Err(Error::Unsupported(format!("scatter {update:?} of unsigned integers")))
        }
        (update, _) => Err(Error::Unsupported(format!("scatter {update:?}"))),
    }
}

/// [`scatter`] in the kind `K`.
fn scatter_as<K: Reducible + Arith>(
    cx: &mut Lowering,
    op: &ScatterOpIr,
    layout: &Layout,
) -> Result<(), Error> {
    let q = &layout.q;
    let tensor_dims = dims(&op.tensor);
    let indices = cx.input_as(&op.indices, DType::S32)?;
    let indices = cx.g.broadcast_in_dim(indices, &layout.index_map, q)?;
    let value = cx.input(&op.value)?;
    let value = cx.g.broadcast_in_dim(value, &layout.index_map, q)?;
    let target = cx.g.iota(TensorSpec::new(DType::S32, q.clone()), layout.dim)?;
    // `hit` is 1 where the source (on the axis after the target one) points
    // at the target.
    let hit = hits(cx, indices, target, q)?;
    let tensor = cx.input(&op.tensor)?;
    match op.update {
        IndexingUpdateOp::Assign => {
            // Each target takes the value of the last source that hits it,
            // as `burn-flex` writes them in order.
            let source = cx.g.iota(TensorSpec::new(DType::S32, q.clone()), layout.dim + 1)?;
            let last_candidates =
                cx.map::<Int, Int>("scatter_source", &[hit, source], q, |_, t| {
                    t[0].ne_tile(t[0].splat(0.0)).select(t[1], t[1].splat(-1.0))
                })?;
            let last = cx.reduce_value::<Int>(last_candidates, &[layout.dim + 1], Combine::Max)?;
            let winner =
                cx.map::<Int, Int>("scatter_winner", &[hit, source, last], q, |_, t| {
                    (t[0].ne_tile(t[0].splat(0.0)) & t[1].eq_tile(t[2])).cast(IntDType::S32)
                })?;
            let written = pick::<K>(cx, winner, value, q)?;
            let written = cx.reduce_value::<K>(written, &[layout.dim + 1], Combine::Sum)?;
            let written = cx.g.reshape(written, &tensor_dims)?;
            let last = cx.g.reshape(last, &tensor_dims)?;
            let result = cx.map::<K, K>(
                "scatter_assign",
                &[last, written, tensor],
                &tensor_dims,
                |_, t| t[0].ne_tile(t[0].splat(-1.0)).select(t[1], t[2]),
            )?;
            cx.output(&op.out, result)
        }
        _ => {
            let added = pick::<K>(cx, hit, value, q)?;
            let added = cx.reduce_value::<K>(added, &[layout.dim + 1], Combine::Sum)?;
            let added = cx.g.reshape(added, &tensor_dims)?;
            let result =
                cx.map::<K, K>("scatter_add", &[tensor, added], &tensor_dims, |_, t| t[0] + t[1])?;
            cx.output(&op.out, result)
        }
    }
}

/// The shapes of a gather or scatter along `dim`. The array `q` has the
/// target dimension at `dim` and the index dimension after it, the other
/// dimensions as they are. The tensor and the indices are broadcast to `q`
/// through the maps, which keep their dimensions in order.
struct Layout {
    /// The dimension indexed (the target dimension of the tensor).
    dim: usize,
    /// The shape of the one-hot arrays, `[.., target, index, ..]`.
    q: Vec<i64>,
    /// Where each dimension of the tensor goes in `q`.
    tensor_map: Vec<usize>,
    /// Where each dimension of the indices (and of the values) goes in `q`.
    index_map: Vec<usize>,
}

impl Layout {
    fn new(tensor: &TensorIr, indices: &TensorIr, dim: usize) -> Result<Self, Error> {
        let rank = tensor.shape.rank();
        let (t, i) = (dims(tensor), dims(indices));
        let same_elsewhere = (0..rank).all(|k| k == dim || t[k] == i.get(k).copied().unwrap_or(-1));
        if dim >= rank || i.len() != rank || !same_elsewhere {
            return Err(Error::Lowering(format!(
                "indexing dimension {dim} of {t:?} with indices {i:?}"
            )));
        }
        let mut q = t[..dim].to_vec();
        q.extend([t[dim], i[dim]]);
        q.extend_from_slice(&t[dim + 1..]);
        Ok(Self {
            dim,
            q,
            tensor_map: (0..rank).map(|k| if k <= dim { k } else { k + 1 }).collect(),
            index_map: (0..rank).map(|k| if k < dim { k } else { k + 1 }).collect(),
        })
    }
}

/// `1` where `indices` equals `position` (both `s32`), else `0`, over `q`.
fn hits(cx: &mut Lowering, indices: Value, position: Value, q: &[i64]) -> Result<Value, Error> {
    cx.map::<Int, Int>("index_hit", &[indices, position], q, |_, t| {
        t[0].eq_tile(t[1]).cast(IntDType::S32)
    })
}

/// `value` where `hit` is not zero, else zero, over `q`, in the kind `K`.
fn pick<K: Compute + Arith>(
    cx: &mut Lowering,
    hit: Value,
    value: Value,
    q: &[i64],
) -> Result<Value, Error> {
    cx.map::<K, K>("index_pick", &[hit, value], q, |_, t| {
        t[0].ne_tile(t[0].splat(0.0)).select(t[1], t[1].splat(0.0))
    })
}
