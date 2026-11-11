//! One kernel for sums, maxima and minima along any dimensions.

use tpu_hlo::{Graph, Value};
use tpu_kernel::DimensionSemantics::{Arbitrary, Parallel};
use tpu_kernel::{Grid, IndexMap};
use tpu_kiln::{Float, Int, Signature, Spec, Tile};
use tpu_types::{DType, TensorSpec};

use super::{Compute, LANES, cached, kernel_name, round_up, sublanes};
use crate::Error;

/// How [`reduce`] combines elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Combine {
    /// Their sum.
    Sum,
    /// The largest.
    Max,
    /// The smallest.
    Min,
}

/// A kind of tile [`reduce`] can reduce.
pub(crate) trait Reducible: Compute {
    /// The element `combine` starts from, as a value of the storage type
    /// `dtype` (the padding of the input is stored in it): the smallest value
    /// of the type for `max`, the largest for `min`.
    fn identity(combine: Combine, dtype: DType) -> f64;
    /// `x` combined along its last dimension, kept with size 1.
    fn along_lanes<'c>(combine: Combine, x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
    /// `a` and `b` combined elementwise.
    fn pair<'c>(combine: Combine, a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
}

/// The identity of `combine` for floats: infinities, whatever the storage.
fn float_identity(combine: Combine, _dtype: DType) -> f64 {
    match combine {
        Combine::Sum => 0.0,
        Combine::Max => f64::NEG_INFINITY,
        Combine::Min => f64::INFINITY,
    }
}

/// The identity of `combine` for integers stored as `dtype`: the bounds of
/// that type (`i8` padding must fit in `i8`).
fn int_identity(combine: Combine, dtype: DType) -> f64 {
    let (least, greatest) = match dtype {
        DType::S8 => (f64::from(i8::MIN), f64::from(i8::MAX)),
        DType::S16 => (f64::from(i16::MIN), f64::from(i16::MAX)),
        _ => (f64::from(i32::MIN), f64::from(i32::MAX)),
    };
    match combine {
        Combine::Sum => 0.0,
        Combine::Max => least,
        Combine::Min => greatest,
    }
}

/// The kinds whose tiles have sums, maxima and minima: `identity` gives the
/// identity of each, the rest is the same for every kind.
macro_rules! reducible {
    ($($kind:ident: $identity:ident;)*) => {$(
        impl Reducible for $kind {
            fn identity(combine: Combine, dtype: DType) -> f64 {
                $identity(combine, dtype)
            }

            fn along_lanes<'c>(combine: Combine, x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
                match combine {
                    Combine::Sum => x.sum(1),
                    Combine::Max => x.reduce_max(1),
                    Combine::Min => x.reduce_min(1),
                }
            }

            fn pair<'c>(
                combine: Combine,
                a: Tile<'c, 2, Self>,
                b: Tile<'c, 2, Self>,
            ) -> Tile<'c, 2, Self> {
                match combine {
                    Combine::Sum => a + b,
                    Combine::Max => a.max(b),
                    Combine::Min => a.min(b),
                }
            }
        }
    )*};
}

reducible! {
    Float: float_identity;
    Int: int_identity;
}

/// Rows of a block of the reduction kernel.
const MAX_ROWS: i64 = 256;
/// Columns of a block of the reduction kernel.
const MAX_COLUMNS: i64 = 2048;

/// `input` (stored as a dtype of the kind of `K`) combined along `axes`,
/// which keep size 1: the result has the dimensions of `input` with each of
/// `axes` made 1, in the 32-bit type of `K`.
///
/// The program moves `axes` last and makes `input` a matrix `[m, k]`, one
/// row per element of the result, padded with the identity of `combine` in
/// the storage type; the kernel loads each block, casts it to `K` and goes
/// over the columns in blocks, accumulating each row's value in every lane of
/// its output row.
pub(crate) fn reduce<K: Reducible>(
    g: &mut Graph,
    input: Value,
    axes: &[usize],
    combine: Combine,
) -> Result<Value, Error> {
    let spec = g.spec(input)?.clone();
    let rank = spec.dims.len();
    let Some(storage) = K::storage(spec.dtype) else {
        return Err(Error::Lowering(format!("cannot reduce {spec:?} as {}", K::NAME)));
    };
    if axes.iter().any(|&a| a >= rank) {
        return Err(Error::Lowering(format!("cannot reduce {spec:?} along {axes:?}")));
    }
    let kept: Vec<usize> = (0..rank).filter(|d| !axes.contains(d)).collect();
    let mut order = kept.clone();
    order.extend_from_slice(axes);
    let mut result_dims = spec.dims.clone();
    for &axis in axes {
        result_dims[axis] = 1;
    }
    let m: i64 = kept.iter().map(|&d| spec.dims[d]).product();
    let k: i64 = spec.dims.iter().product::<i64>() / m.max(1);
    if m == 0 || k == 0 {
        return Ok(
            g.constant(TensorSpec::new(K::DTYPE, result_dims), K::identity(combine, K::DTYPE))?
        );
    }
    let moved = g.transpose(input, &order)?;
    let matrix = g.reshape(moved, &[m, k])?;
    let rows = round_up(m, sublanes(spec.dtype)).min(MAX_ROWS);
    let columns = round_up(k, LANES).min(MAX_COLUMNS);
    let (m_padded, k_padded) = (round_up(m, rows), round_up(k, columns));
    let padded =
        g.pad(matrix, &[0, 0], &[m_padded - m, k_padded - k], K::identity(combine, spec.dtype))?;
    let widen = spec.dtype != K::DTYPE;
    let key = format!("reduce_{combine:?}_{}_{m_padded}x{k_padded}", spec.dtype.stablehlo_name());
    let call = cached(&key, || {
        let mut kernel = Signature::new(kernel_name(&key));
        kernel.grid(
            Grid::new([m_padded / rows, k_padded / columns]).semantics([Parallel, Arbitrary]),
        );
        let x = kernel.input_blocked(
            Spec::new(storage, [m_padded, k_padded]),
            [rows, columns],
            IndexMap::new(|_, grid| Ok(vec![grid[0], grid[1]])),
        );
        let out = kernel.output_blocked(
            Spec::new(K::name(), [m_padded, LANES]),
            [rows, LANES],
            IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)])),
        );
        kernel.build(move |kx, args| {
            let out = kx.open_out(args, out)?;
            let first = kx.program_id(1).eq_scalar(kx.int(0));
            let identity = K::identity(combine, K::DTYPE);
            kx.when(first, || out.store(kx.full([rows, LANES], K::name(), identity)));
            let block = kx.open_in(args, x)?.load();
            let block = if widen { K::cast_tile(block, K::name()) } else { block };
            let part = K::along_lanes(combine, block);
            out.store(K::pair(combine, out.load(), part.broadcast_to([rows, LANES])));
            Ok(())
        })
    })?;
    let lanes = g.call(&call, &[padded])?[0];
    let column = g.slice(lanes, &[0, 0], &[m, 1], &[1, 1])?;
    Ok(g.reshape(column, &result_dims)?)
}
