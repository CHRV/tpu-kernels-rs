//! One kernel for sums, maxima and minima along any dimensions.

use tpu_hlo::{Graph, Value};
use tpu_kernel::DimensionSemantics::{Arbitrary, Parallel};
use tpu_kernel::{Grid, IndexMap};
use tpu_kiln::{Float, Int, Signature, Spec, Tile};

use super::{Compute, LANES, cached, kernel_name, round_up};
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
    /// The element `combine` starts from.
    fn identity(combine: Combine) -> f64;
    /// `x` combined along its last dimension, kept with size 1.
    fn along_lanes<'c>(combine: Combine, x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
    /// `a` and `b` combined elementwise.
    fn pair<'c>(combine: Combine, a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self>;
}

impl Reducible for Float {
    fn identity(combine: Combine) -> f64 {
        match combine {
            Combine::Sum => 0.0,
            Combine::Max => f64::NEG_INFINITY,
            Combine::Min => f64::INFINITY,
        }
    }

    fn along_lanes<'c>(combine: Combine, x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        match combine {
            Combine::Sum => x.sum(1),
            Combine::Max => x.reduce_max(1),
            Combine::Min => x.reduce_min(1),
        }
    }

    fn pair<'c>(combine: Combine, a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        match combine {
            Combine::Sum => a + b,
            Combine::Max => a.max(b),
            Combine::Min => a.min(b),
        }
    }
}

impl Reducible for Int {
    fn identity(combine: Combine) -> f64 {
        match combine {
            Combine::Sum => 0.0,
            Combine::Max => f64::from(i32::MIN),
            Combine::Min => f64::from(i32::MAX),
        }
    }

    fn along_lanes<'c>(combine: Combine, x: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        match combine {
            Combine::Sum => x.sum(1),
            Combine::Max => x.reduce_max(1),
            Combine::Min => x.reduce_min(1),
        }
    }

    fn pair<'c>(combine: Combine, a: Tile<'c, 2, Self>, b: Tile<'c, 2, Self>) -> Tile<'c, 2, Self> {
        match combine {
            Combine::Sum => a + b,
            Combine::Max => a.max(b),
            Combine::Min => a.min(b),
        }
    }
}

/// Rows of a block of the reduction kernel.
const MAX_ROWS: i64 = 256;
/// Columns of a block of the reduction kernel.
const MAX_COLUMNS: i64 = 2048;

/// `input` (of the dtype of `K`) combined along `axes`, which keep size 1:
/// the result has the dimensions of `input` with each of `axes` made 1.
///
/// The program moves `axes` last and makes `input` a matrix `[m, k]`, one
/// row per element of the result, padded with the identity of `combine`;
/// the kernel goes over the columns in blocks, accumulating each row's
/// value in every lane of its output row.
pub(crate) fn reduce<K: Reducible>(
    g: &mut Graph,
    input: Value,
    axes: &[usize],
    combine: Combine,
) -> Result<Value, Error> {
    let spec = g.spec(input)?.clone();
    let rank = spec.dims.len();
    if spec.dtype != K::DTYPE || axes.iter().any(|&a| a >= rank) {
        return Err(Error::Lowering(format!("cannot reduce {spec:?} along {axes:?}")));
    }
    let kept: Vec<usize> = (0..rank).filter(|d| !axes.contains(d)).collect();
    let mut order = kept.clone();
    order.extend(axes.iter().copied().filter(|a| !kept.contains(a)));
    let mut result_dims = spec.dims.clone();
    for &axis in axes {
        result_dims[axis] = 1;
    }
    let m: i64 = kept.iter().map(|&d| spec.dims[d]).product();
    let k: i64 = spec.dims.iter().product::<i64>() / m.max(1);
    if m == 0 || k == 0 {
        return Ok(
            g.constant(tpu_types::TensorSpec::new(K::DTYPE, result_dims), K::identity(combine))?
        );
    }
    let moved = g.transpose(input, &order)?;
    let matrix = g.reshape(moved, &[m, k])?;
    let rows = round_up(m, 8).min(MAX_ROWS);
    let columns = round_up(k, LANES).min(MAX_COLUMNS);
    let (m_padded, k_padded) = (round_up(m, rows), round_up(k, columns));
    let padded = g.pad(matrix, &[0, 0], &[m_padded - m, k_padded - k], K::identity(combine))?;
    let key = format!("reduce_{combine:?}_{}_{m_padded}x{k_padded}", K::DTYPE.stablehlo_name());
    let call = cached(&key, || {
        let mut kernel = Signature::new(kernel_name(&key));
        kernel.grid(
            Grid::new([m_padded / rows, k_padded / columns]).semantics([Parallel, Arbitrary]),
        );
        let x = kernel.input_blocked(
            Spec::new(K::name(), [m_padded, k_padded]),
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
            kx.when(first, || out.store(kx.full([rows, LANES], K::name(), K::identity(combine))));
            let part = K::along_lanes(combine, kx.open_in(args, x)?.load());
            out.store(K::pair(combine, out.load(), part.broadcast_to([rows, LANES])));
            Ok(())
        })
    })?;
    let lanes = g.call(&call, &[padded])?[0];
    let column = g.slice(lanes, &[0, 0], &[m, 1], &[1, 1])?;
    Ok(g.reshape(column, &result_dims)?)
}
