//! Tiles typed by kind and rank.

use std::marker::PhantomData;
use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Div, DivAssign,
    Mul, MulAssign, Neg, Not, Rem, RemAssign, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};

use tpu_kernel::{
    Comparison, DotOptions, KernelBuilder, KernelError, Mask as RawMask, Tile as RawTile,
};

use crate::cx::Kx;
use crate::kind::{
    Arith, CastTo, Data, Dotted, Float, FloatDType, Int, IntDType, Kind, Mask, Signed, Summable,
    Target, UInt, UIntDType,
};
use crate::scalar::Scalar;

/// The limits of the v5e that `formal/KilnTypes.lean` calls `targetLimit`: 8-bit `add` and `mul`
/// do not compile (cast to `s32` first) and unsigned `max` / `min` compute a signed one.
fn target_limit(op: &'static str, dtype: tpu_types::DType) -> Result<(), KernelError> {
    use tpu_types::DType;
    let limited = match op {
        "add" | "mul" => matches!(dtype, DType::S8 | DType::U8),
        "max" | "min" => matches!(dtype, DType::U8 | DType::U16 | DType::U32),
        _ => false,
    };
    if limited { Err(KernelError::UnsupportedDType { op, dtype }) } else { Ok(()) }
}

/// A vector value of kind `K` and `D` dimensions. The dimensions and the dtype are run-time
/// values of the builder; `D` and `K` are checked by the Rust compiler.
///
/// A tile whose operation was refused is poisoned: it holds nothing, and so does every
/// tile computed from it (see [`crate::build`]).
pub struct Tile<'c, const D: usize, K: Kind> {
    kx: Kx<'c>,
    pub(crate) raw: Option<K::Raw>,
    /// The region that defined it: usable while that region is open.
    scope: u32,
    kind: PhantomData<K>,
}

impl<const D: usize, K: Kind> Clone for Tile<'_, D, K> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<const D: usize, K: Kind> Copy for Tile<'_, D, K> {}

/// Fails with `Shape` when a tile loaded or built by `op` does not have `D` dimensions.
pub(crate) fn check_rank<const D: usize>(
    b: &mut KernelBuilder<'_>,
    tile: RawTile,
    op: &str,
) -> Result<RawTile, KernelError> {
    let dims = b.dims(tile);
    if dims.len() == D {
        Ok(tile)
    } else {
        Err(KernelError::Shape(format!("{op}: expected {D} dimensions, got {dims:?}")))
    }
}

impl<'c, const D: usize, K: Kind> Tile<'c, D, K> {
    pub(crate) fn wrap(kx: Kx<'c>, raw: Option<K::Raw>) -> Self {
        Self { kx, raw, scope: kx.scope(), kind: PhantomData }
    }

    /// The context the tile was recorded in.
    pub fn kx(self) -> Kx<'c> {
        self.kx
    }

    /// The `tpu-kernel` value as an operand: `None` when poisoned, or when the region that
    /// defined it is closed (the kernel is then poisoned with the line of the use).
    #[track_caller]
    pub(crate) fn live(self) -> Option<K::Raw> {
        let raw = self.raw?;
        self.kx.check_open(self.scope).then_some(raw)
    }

    /// The `tpu-kernel` value, `None` once an operation was refused.
    #[track_caller]
    pub fn into_raw(self) -> Option<K::Raw> {
        self.live()
    }

    /// Whether an earlier operation was refused.
    pub fn is_poisoned(&self) -> bool {
        self.raw.is_none()
    }

    /// Converts to the dtype `to`; the kind of the result is the kind of `to`
    /// (`x.cast(FloatDType::F32)`). Between kinds the conversion is the one of Pallas
    /// (`extf`, `trunci`, `fptosi`...); a mask widens to a 32-bit integer only.
    #[track_caller]
    pub fn cast<T: Target>(self, to: T) -> Tile<'c, D, T::Kind>
    where
        K: CastTo<T>,
    {
        self.map(|b, raw| K::lower(b, raw, to.dtype()))
    }

    /// Records `f` on this tile, giving a tile of kind `O`.
    #[track_caller]
    fn map<const E: usize, O: Kind>(
        self,
        f: impl FnOnce(&mut KernelBuilder<'_>, K::Raw) -> Result<O::Raw, KernelError>,
    ) -> Tile<'c, E, O> {
        // A `match`, not `and_then`: `#[track_caller]` does not cross a closure.
        let raw = match self.live() {
            Some(a) => self.kx.emit(|b| f(b, a)),
            None => None,
        };
        Tile::wrap(self.kx, raw)
    }

    /// Records `f` on this tile and a tile of another kind, giving a tile of this kind.
    #[track_caller]
    fn zip_with<J: Kind<Raw = RawTile>>(
        self,
        other: Tile<'c, D, J>,
        f: impl FnOnce(&mut KernelBuilder<'_>, RawTile, RawTile) -> Result<RawTile, KernelError>,
    ) -> Tile<'c, D, K>
    where
        K: Kind<Raw = RawTile>,
    {
        let raw = match (self.live(), other.live()) {
            (Some(a), Some(c)) => self.kx.emit(|b| f(b, a, c)),
            _ => None,
        };
        Tile::wrap(self.kx, raw)
    }

    /// Records `f` on this tile and `rhs`, giving a tile of kind `O`.
    #[track_caller]
    fn zip<O: Kind>(
        self,
        rhs: Self,
        f: impl FnOnce(&mut KernelBuilder<'_>, K::Raw, K::Raw) -> Result<O::Raw, KernelError>,
    ) -> Tile<'c, D, O> {
        let raw = match (self.live(), rhs.live()) {
            (Some(a), Some(c)) => self.kx.emit(|b| f(b, a, c)),
            _ => None,
        };
        Tile::wrap(self.kx, raw)
    }
}

impl<'c, const D: usize, K: Data> Tile<'c, D, K> {
    /// The dimensions the builder gave this tile (ones when poisoned: host code that divides by a
    /// dimension or loops over it then goes on to the error that poisoned the tile, instead of
    /// panicking on a zero).
    #[track_caller]
    pub fn dims(self) -> [i64; D] {
        let mut out = [1; D];
        if let Some(a) = self.live() {
            // `emit` cannot fail here: `dims` is infallible, and a poisoned context is
            // reported by the next recorded operation.
            let dims = self.kx.emit(|b| Ok(b.dims(a)));
            if let Some(dims) = dims.filter(|dims| dims.len() == D) {
                out.copy_from_slice(&dims);
            }
        }
        out
    }

    /// Reinterprets the bits as `to` of the same width.
    #[track_caller]
    pub fn bitcast<T: Target>(self, to: T) -> Tile<'c, D, T::Kind> {
        self.map(|b, raw| b.bitcast(raw, to.dtype()))
    }

    /// A tile of this shape and dtype with every element `value`.
    #[track_caller]
    pub fn splat(self, value: f64) -> Self {
        self.map(|b, raw| b.splat(value, raw))
    }

    /// Repeats size-1 dimensions to `dims` (`jnp.broadcast_to`); the other dimensions must agree.
    #[track_caller]
    pub fn broadcast_to(self, dims: [i64; D]) -> Self {
        self.map(|b, raw| b.broadcast_to(raw, &dims))
    }

    /// Rotates the elements along `axis` by `shift` positions (`pltpu.roll`).
    #[track_caller]
    pub fn roll(self, shift: Scalar<'c, Int>, axis: usize) -> Self {
        let raw = match (self.live(), shift.arg()) {
            (Some(raw), Some(shift)) => self.kx.emit(|b| b.roll(raw, shift, axis)),
            _ => None,
        };
        Self::wrap(self.kx, raw)
    }

    /// Resizes the last dimension to `n`, by slicing it, by repeating a size-1 lane, or by tiling
    /// it a whole number of times (the idiom for a row statistic kept as `[rows, 128]`).
    #[track_caller]
    pub fn lanes(self, n: i64) -> Self {
        self.map(|b, raw| b.lanes(raw, n))
    }

    /// `out[.., i, ..] = self[.., indices[.., i, ..], ..]` along `axis` (`jnp.take_along_axis`);
    /// `self` is a 2-D tile and `indices` an integer tile of its shape.
    #[track_caller]
    pub fn take_along_axis(self, indices: Tile<'c, D, Int>, axis: usize) -> Self {
        self.zip_with(indices, |b, x, i| b.take_along_axis(x, i, axis))
    }

    /// `out[.., i, ..] = self[.., indices[.., i, ..], ..]` along `dimensions` (`tpu.dynamic_gather`;
    /// one dimension on libtpu 0.0.50).
    #[track_caller]
    pub fn gather(self, indices: Tile<'c, D, Int>, dimensions: &[usize]) -> Self {
        self.zip_with(indices, |b, x, i| b.gather(x, i, dimensions))
    }

    /// The static window of this tile at `offsets` of shape `sizes`.
    #[track_caller]
    pub fn slice(self, offsets: [i64; D], sizes: [i64; D]) -> Self {
        self.map(|b, raw| b.slice(raw, &offsets, &sizes))
    }
}

impl<'c> Kx<'c> {
    /// The `s32` tile of `dims` whose element at `axis` is its index along it.
    #[track_caller]
    pub fn iota<const D: usize>(self, dims: [i64; D], axis: usize) -> Tile<'c, D, Int> {
        Tile::wrap(self, self.emit(|b| b.iota(&dims, axis)))
    }

    /// A tile of `dims` with every element `value`, of the dtype `dtype` names.
    #[track_caller]
    pub fn full<const D: usize, T: Target>(
        self,
        dims: [i64; D],
        dtype: T,
        value: f64,
    ) -> Tile<'c, D, T::Kind> {
        Tile::wrap(self, self.emit(|b| b.full(&dims, dtype.dtype(), value)))
    }

    /// A float tile of `dims` filled with negative infinity.
    #[track_caller]
    pub fn neg_inf<const D: usize>(self, dims: [i64; D], dtype: FloatDType) -> Tile<'c, D, Float> {
        Tile::wrap(self, self.emit(|b| b.neg_inf(&dims, dtype.dtype())))
    }

    /// Types a `tpu-kernel` tile: it must be of kind `K` and have `D` dimensions, else
    /// the kernel is poisoned. The way a typed helper receives the tiles of raw code.
    #[track_caller]
    pub fn wrap<const D: usize, K: Data>(self, raw: RawTile) -> Tile<'c, D, K> {
        let checked = self.emit(|b| {
            if !K::admits(raw.dtype()) {
                return Err(KernelError::UnsupportedDType { op: K::NAME, dtype: raw.dtype() });
            }
            check_rank::<D>(b, raw, "wrap")
        });
        Tile::wrap(self, checked)
    }

    /// Joins `tiles` along `axis`; they agree on the other dimensions.
    #[track_caller]
    pub fn concat<const D: usize, K: Data>(
        self,
        tiles: &[Tile<'c, D, K>],
        axis: usize,
    ) -> Tile<'c, D, K> {
        let raws: Option<Vec<RawTile>> = tiles.iter().map(|t| t.live()).collect();
        let raw = match raws {
            Some(raws) => self.emit(|b| b.concatenate(&raws, axis)),
            None => None,
        };
        Tile::wrap(self, raw)
    }
}

impl<'c, const D: usize, K: Arith> Tile<'c, D, K> {
    /// Elementwise maximum.
    #[track_caller]
    pub fn max(self, rhs: Self) -> Self {
        self.zip(rhs, |b, x, y| {
            target_limit("max", x.dtype())?;
            b.max(x, y)
        })
    }

    /// Elementwise minimum.
    #[track_caller]
    pub fn min(self, rhs: Self) -> Self {
        self.zip(rhs, |b, x, y| {
            target_limit("min", x.dtype())?;
            b.min(x, y)
        })
    }

    #[track_caller]
    fn compare(self, rhs: Self, comparison: Comparison) -> Tile<'c, D, Mask> {
        self.zip(rhs, |b, x, y| b.compare_tiles(x, comparison, y))
    }

    /// `self < rhs`, elementwise.
    #[track_caller]
    pub fn lt(self, rhs: Self) -> Tile<'c, D, Mask> {
        self.compare(rhs, Comparison::Lt)
    }

    /// `self <= rhs`, elementwise.
    #[track_caller]
    pub fn le(self, rhs: Self) -> Tile<'c, D, Mask> {
        self.compare(rhs, Comparison::Le)
    }

    /// `self > rhs`, elementwise.
    #[track_caller]
    pub fn gt(self, rhs: Self) -> Tile<'c, D, Mask> {
        self.compare(rhs, Comparison::Gt)
    }

    /// `self >= rhs`, elementwise.
    #[track_caller]
    pub fn ge(self, rhs: Self) -> Tile<'c, D, Mask> {
        self.compare(rhs, Comparison::Ge)
    }

    /// `self == rhs`, elementwise.
    #[track_caller]
    pub fn eq_tile(self, rhs: Self) -> Tile<'c, D, Mask> {
        self.compare(rhs, Comparison::Eq)
    }

    /// `self != rhs`, elementwise.
    #[track_caller]
    pub fn ne_tile(self, rhs: Self) -> Tile<'c, D, Mask> {
        self.compare(rhs, Comparison::Ne)
    }
}

impl<'c, const D: usize> Tile<'c, D, Mask> {
    /// The mask as `s32` zeros and ones.
    #[track_caller]
    pub fn to_int(self) -> Tile<'c, D, Int> {
        self.cast(IntDType::S32)
    }

    /// The mask as `u32` zeros and ones.
    #[track_caller]
    pub fn to_uint(self) -> Tile<'c, D, UInt> {
        self.cast(UIntDType::U32)
    }

    /// `self ? on_true : on_false`, elementwise; the tiles are of one kind with data.
    #[track_caller]
    pub fn select<K: Arith>(
        self,
        on_true: Tile<'c, D, K>,
        on_false: Tile<'c, D, K>,
    ) -> Tile<'c, D, K> {
        let raw = match (self.live(), on_true.live(), on_false.live()) {
            (Some(m), Some(t), Some(f)) => self.kx.emit(|b| b.select_tiles(m, t, f)),
            _ => None,
        };
        Tile::wrap(self.kx, raw)
    }
}

impl<'c, const D: usize> Tile<'c, D, Float> {
    /// `1 / sqrt(x)`.
    #[track_caller]
    pub fn rsqrt(self) -> Self {
        self.map(|b, raw| b.rsqrt(raw))
    }

    /// `e^x`.
    #[track_caller]
    pub fn exp(self) -> Self {
        self.map(|b, raw| b.exp(raw))
    }

    /// `sqrt(x)`.
    #[track_caller]
    pub fn sqrt(self) -> Self {
        self.map(|b, raw| b.sqrt(raw))
    }

    /// Hyperbolic tangent.
    #[track_caller]
    pub fn tanh(self) -> Self {
        self.map(|b, raw| b.tanh(raw))
    }

    /// Natural logarithm.
    #[track_caller]
    pub fn ln(self) -> Self {
        self.map(|b, raw| b.log(raw))
    }

    /// Sine.
    #[track_caller]
    pub fn sin(self) -> Self {
        self.map(|b, raw| b.sin(raw))
    }

    /// Cosine.
    #[track_caller]
    pub fn cos(self) -> Self {
        self.map(|b, raw| b.cos(raw))
    }

    /// Tangent.
    #[track_caller]
    pub fn tan(self) -> Self {
        self.map(|b, raw| b.tan(raw))
    }

    /// The largest integer not above `x`.
    #[track_caller]
    pub fn floor(self) -> Self {
        self.map(|b, raw| b.floor(raw))
    }

    /// The smallest integer not below `x`.
    #[track_caller]
    pub fn ceil(self) -> Self {
        self.map(|b, raw| b.ceil(raw))
    }

    /// The nearest integer, halves to even (`jnp.round`).
    #[track_caller]
    pub fn round_even(self) -> Self {
        self.map(|b, raw| b.round_even(raw))
    }

    /// The error function.
    #[track_caller]
    pub fn erf(self) -> Self {
        self.map(|b, raw| b.erf(raw))
    }

    /// `ln(1 + x)`, exact near 0.
    #[track_caller]
    pub fn ln_1p(self) -> Self {
        self.map(|b, raw| b.log1p(raw))
    }

    /// `self` to the power `exponent`.
    #[track_caller]
    pub fn powf(self, exponent: Self) -> Self {
        self.zip(exponent, |b, x, y| b.powf(x, y))
    }

    /// The angle of the point `(x, self)`: `atan(self / x)` in the right
    /// quadrant, as `f32::atan2`.
    #[track_caller]
    pub fn atan2(self, x: Self) -> Self {
        self.zip(x, |b, y, x| b.atan2(y, x))
    }
}

impl<'c, K: Data> Tile<'c, 2, K> {
    /// Swaps the two dimensions.
    #[track_caller]
    pub fn transpose(self) -> Self {
        self.map(|b, raw| b.transpose(raw))
    }
}

impl<'c, const D: usize, K: Data> Tile<'c, D, K> {
    /// The same elements in the dimensions `dims` (`jnp.reshape`); the rank of the result is the
    /// length of `dims`, and the product of the sizes must not change.
    #[track_caller]
    pub fn reshape<const E: usize>(self, dims: [i64; E]) -> Tile<'c, E, K> {
        self.map(|b, raw| b.reshape(raw, &dims))
    }

    /// The dimensions in the order `permutation` (`jnp.transpose`).
    #[track_caller]
    pub fn permute(self, permutation: [i64; D]) -> Self {
        self.map(|b, raw| b.permute(raw, &permutation))
    }
}

impl<'c, K: Dotted> Tile<'c, 2, K> {
    /// [`Tile::dot`] with transposed operands and an MXU precision.
    #[track_caller]
    pub fn dot_with(self, rhs: Self, options: DotOptions) -> Self {
        self.zip(rhs, |b, x, y| b.dot_with(x, y, options))
    }

    /// The matrix product, accumulated in `f32` (`s32` for `s8`).
    #[track_caller]
    pub fn dot(self, rhs: Self) -> Self {
        self.zip(rhs, |b, x, y| b.dot(x, y))
    }
}

/// `sum`, `max` and `min` along an axis keep the rank (the axis gets size 1) and exist
/// from rank 2, as in `tpu-kernel`.
macro_rules! reductions {
    ($($rank:literal),+) => {$(
        impl<'c, K: Summable> Tile<'c, $rank, K> {
            /// Sum along `axis`, kept with size 1.
            #[track_caller]
            pub fn sum(self, axis: usize) -> Self {
                self.map(|b, raw| b.reduce_sum(raw, axis))
            }

            /// Maximum along `axis`, kept with size 1.
            #[track_caller]
            pub fn reduce_max(self, axis: usize) -> Self {
                self.map(|b, raw| b.reduce_max(raw, axis))
            }

            /// Minimum along `axis`, kept with size 1.
            #[track_caller]
            pub fn reduce_min(self, axis: usize) -> Self {
                self.map(|b, raw| b.reduce_min(raw, axis))
            }
        }
    )+};
}
reductions!(2, 3, 4);

/// Rank-changing shapes: one impl per source rank, since the result rank is `D - 1`
/// or `D + 1` and stable Rust cannot compute it.
macro_rules! squeeze_expand {
    ($($from:literal => $to:literal),+) => {$(
        impl<'c, K: Data> Tile<'c, $from, K> {
            /// Drops the size-1 dimension `axis`.
            #[track_caller]
            pub fn squeeze(self, axis: usize) -> Tile<'c, $to, K> {
                let dims = self.dims();
                let mut kept = Vec::with_capacity($to);
                kept.extend(dims.iter().enumerate().filter(|&(i, _)| i != axis).map(|(_, &d)| d));
                if axis >= $from || dims[axis] != 1 || kept.len() != $to {
                    self.kx_fail("squeeze", &format!("axis {axis} of {dims:?} is not a size-1 dimension"));
                    return Tile::wrap(self.kx, None);
                }
                self.map(|b, raw| b.reshape(raw, &kept))
            }
        }
        impl<'c, K: Data> Tile<'c, $to, K> {
            /// Inserts a size-1 dimension at `axis`.
            #[track_caller]
            pub fn expand(self, axis: usize) -> Tile<'c, $from, K> {
                let mut dims = self.dims().to_vec();
                if axis > $to {
                    self.kx_fail("expand", &format!("axis {axis} is past the {} dimensions", $to));
                    return Tile::wrap(self.kx, None);
                }
                dims.insert(axis, 1);
                self.map(|b, raw| b.reshape(raw, &dims))
            }
        }
    )+};
}
squeeze_expand!(2 => 1, 3 => 2, 4 => 3);

impl<'c, const D: usize, K: Data> Tile<'c, D, K> {
    #[track_caller]
    fn kx_fail(self, op: &str, message: &str) {
        self.kx.emit::<()>(|_| Err(KernelError::Shape(format!("{op}: {message}"))));
    }
}

// Operators. The rule table is `formal/KilnTypes.lean`: arithmetic on the kinds with
// arithmetic, both sides of one kind and one rank; the dtype and the dimensions are
// checked when the kernel is built.
macro_rules! binary_operators {
    ($($trait:ident, $method:ident, $raw:ident);+) => {$(
        impl<'c, const D: usize, K: Arith> $trait for Tile<'c, D, K> {
            type Output = Self;
            #[track_caller]
            fn $method(self, rhs: Self) -> Self {
                self.zip(rhs, |b, x, y| {
                    target_limit(stringify!($raw), x.dtype())?;
                    b.$raw(x, y)
                })
            }
        }
    )+};
}
binary_operators!(Add, add, add; Sub, sub, sub; Mul, mul, mul; Div, div, div);

// `tile op literal` and `literal op tile`: the literal is splat to the tile's shape and
// dtype first, so the recorded operations are `splat` then the operation.
macro_rules! literal_operators {
    ($kind:ident, $lit:ty; $($trait:ident, $method:ident, $raw:ident);+) => {$(
        impl<'c, const D: usize> $trait<$lit> for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn $method(self, rhs: $lit) -> Self {
                self.map(|b, x| {
                    target_limit(stringify!($raw), x.dtype())?;
                    let literal = b.splat(f64::from(rhs), x)?;
                    b.$raw(x, literal)
                })
            }
        }
        impl<'c, const D: usize> $trait<Tile<'c, D, $kind>> for $lit {
            type Output = Tile<'c, D, $kind>;
            #[track_caller]
            fn $method(self, rhs: Tile<'c, D, $kind>) -> Tile<'c, D, $kind> {
                rhs.map(|b, x| {
                    target_limit(stringify!($raw), x.dtype())?;
                    let literal = b.splat(f64::from(self), x)?;
                    b.$raw(literal, x)
                })
            }
        }
    )+};
}
literal_operators!(Float, f32; Add, add, add; Sub, sub, sub; Mul, mul, mul; Div, div, div);
literal_operators!(Int, i32; Add, add, add; Sub, sub, sub; Mul, mul, mul; Div, div, div);
literal_operators!(UInt, u32; Add, add, add; Sub, sub, sub; Mul, mul, mul; Div, div, div);

// `x += y`: `x = x + y` for the arithmetic operators, with a tile or a literal.
macro_rules! assign_operators {
    ($($trait:ident, $method:ident, $op:ident, $fn:ident);+) => {$(
        impl<'c, const D: usize, K: Arith> $trait for Tile<'c, D, K> {
            #[track_caller]
            fn $method(&mut self, rhs: Self) {
                *self = $op::$fn(*self, rhs);
            }
        }
    )+};
}
assign_operators!(
    AddAssign, add_assign, Add, add;
    SubAssign, sub_assign, Sub, sub;
    MulAssign, mul_assign, Mul, mul;
    DivAssign, div_assign, Div, div
);

macro_rules! assign_literals {
    ($kind:ident, $lit:ty) => {
        impl<'c, const D: usize> AddAssign<$lit> for Tile<'c, D, $kind> {
            #[track_caller]
            fn add_assign(&mut self, rhs: $lit) {
                *self = *self + rhs;
            }
        }
        impl<'c, const D: usize> SubAssign<$lit> for Tile<'c, D, $kind> {
            #[track_caller]
            fn sub_assign(&mut self, rhs: $lit) {
                *self = *self - rhs;
            }
        }
        impl<'c, const D: usize> MulAssign<$lit> for Tile<'c, D, $kind> {
            #[track_caller]
            fn mul_assign(&mut self, rhs: $lit) {
                *self = *self * rhs;
            }
        }
        impl<'c, const D: usize> DivAssign<$lit> for Tile<'c, D, $kind> {
            #[track_caller]
            fn div_assign(&mut self, rhs: $lit) {
                *self = *self / rhs;
            }
        }
    };
}
assign_literals!(Float, f32);
assign_literals!(Int, i32);
assign_literals!(UInt, u32);

// `tile op scalar`: the scalar is broadcast to the tile's shape first.
macro_rules! scalar_operators {
    ($kind:ident; $($trait:ident, $method:ident, $op:ident);+) => {$(
        impl<'c, const D: usize> $trait<Scalar<'c, $kind>> for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn $method(self, rhs: Scalar<'c, $kind>) -> Self {
                $trait::$method(self, rhs.broadcast_like(self))
            }
        }
    )+};
}
scalar_operators!(Float; Add, add, add; Sub, sub, sub; Mul, mul, mul; Div, div, div);
scalar_operators!(Int; Add, add, add; Sub, sub, sub; Mul, mul, mul; Div, div, div);

impl<'c, const D: usize, K: Signed> Tile<'c, D, K> {
    /// Absolute value.
    #[track_caller]
    pub fn abs(self) -> Self {
        self.map(|b, x| b.abs(x))
    }
}

impl<'c, const D: usize, K: Signed> Neg for Tile<'c, D, K> {
    type Output = Self;
    #[track_caller]
    fn neg(self) -> Self {
        self.map(|b, x| b.neg(x))
    }
}

/// Shifts exist on the integer kinds only; `>>` is arithmetic on [`Int`] and logical on [`UInt`].
macro_rules! shifts {
    ($($kind:ident),+) => {$(
        impl<'c, const D: usize> Shl for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn shl(self, rhs: Self) -> Self {
                self.zip(rhs, |b, x, y| b.shift_left(x, y))
            }
        }
        impl<'c, const D: usize> Shr for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn shr(self, rhs: Self) -> Self {
                self.zip(rhs, |b, x, y| b.shift_right(x, y))
            }
        }
    )+};
}
shifts!(Int, UInt);

/// Bitwise operators on the integer kinds (the masks have their own below).
macro_rules! bit_operators {
    ($($kind:ident),+) => {$(
        impl<'c, const D: usize> BitAnd for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn bitand(self, rhs: Self) -> Self {
                self.zip(rhs, |b, x, y| b.bit_and(x, y))
            }
        }
        impl<'c, const D: usize> BitOr for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn bitor(self, rhs: Self) -> Self {
                self.zip(rhs, |b, x, y| b.bit_or(x, y))
            }
        }
        impl<'c, const D: usize> BitXor for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn bitxor(self, rhs: Self) -> Self {
                self.zip(rhs, |b, x, y| b.bit_xor(x, y))
            }
        }
    )+};
}
bit_operators!(Int, UInt);

// The integer kinds also take a literal on the right (splat to the tile's shape and dtype first,
// as for the arithmetic operators) and the assignment forms. `%` is the remainder of Rust and C
// (the sign of the dividend).
macro_rules! integer_operators {
    ($kind:ident, $lit:ty) => {
        impl<'c, const D: usize> Rem for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn rem(self, rhs: Self) -> Self {
                self.zip(rhs, |b, x, y| b.rem(x, y))
            }
        }
        integer_operators!(@literal $kind, $lit;
            Rem, rem, rem; Shl, shl, shift_left; Shr, shr, shift_right;
            BitAnd, bitand, bit_and; BitOr, bitor, bit_or; BitXor, bitxor, bit_xor);
        integer_operators!(@assign $kind, $lit;
            RemAssign, rem_assign, Rem, rem; ShlAssign, shl_assign, Shl, shl;
            ShrAssign, shr_assign, Shr, shr; BitAndAssign, bitand_assign, BitAnd, bitand;
            BitOrAssign, bitor_assign, BitOr, bitor; BitXorAssign, bitxor_assign, BitXor, bitxor);
    };
    (@literal $kind:ident, $lit:ty; $($trait:ident, $method:ident, $raw:ident);+) => {$(
        impl<'c, const D: usize> $trait<$lit> for Tile<'c, D, $kind> {
            type Output = Self;
            #[track_caller]
            fn $method(self, rhs: $lit) -> Self {
                self.map(|b, x| {
                    let literal = b.splat(f64::from(rhs), x)?;
                    b.$raw(x, literal)
                })
            }
        }
    )+};
    (@assign $kind:ident, $lit:ty; $($trait:ident, $method:ident, $op:ident, $fn:ident);+) => {$(
        impl<'c, const D: usize> $trait for Tile<'c, D, $kind> {
            #[track_caller]
            fn $method(&mut self, rhs: Self) {
                *self = $op::$fn(*self, rhs);
            }
        }
        impl<'c, const D: usize> $trait<$lit> for Tile<'c, D, $kind> {
            #[track_caller]
            fn $method(&mut self, rhs: $lit) {
                *self = $op::$fn(*self, rhs);
            }
        }
    )+};
}
integer_operators!(Int, i32);
integer_operators!(UInt, u32);

impl<'c, const D: usize> BitAnd for Tile<'c, D, Mask> {
    type Output = Self;
    #[track_caller]
    fn bitand(self, rhs: Self) -> Self {
        self.zip(rhs, |b, x, y| b.mask_and(x, y))
    }
}

impl<'c, const D: usize> BitOr for Tile<'c, D, Mask> {
    type Output = Self;
    #[track_caller]
    fn bitor(self, rhs: Self) -> Self {
        self.zip(rhs, |b, x, y| b.mask_or(x, y))
    }
}

impl<'c, const D: usize> Not for Tile<'c, D, Mask> {
    type Output = Self;
    #[track_caller]
    fn not(self) -> Self {
        self.map(|b, x: RawMask| Ok(b.mask_not(x)))
    }
}

/// Applies a typed helper to a `tpu-kernel` tile: the way raw code calls a helper written
/// with typed tiles (`silu`, `sigmoid`).
pub fn lift1<const D: usize, K: Data>(
    builder: &mut KernelBuilder<'_>,
    x: RawTile,
    f: impl for<'c> FnOnce(Tile<'c, D, K>) -> Tile<'c, D, K>,
) -> Result<RawTile, KernelError> {
    let y = crate::cx::with_builder(builder, |k| f(k.wrap::<D, K>(x)).into_raw())?;
    y.ok_or_else(|| KernelError::Shape("a tile was refused".to_owned()))
}

/// [`lift1`] for a helper of two tiles of one type.
pub fn lift2<const D: usize, K: Data>(
    builder: &mut KernelBuilder<'_>,
    x: RawTile,
    y: RawTile,
    f: impl for<'c> FnOnce(Tile<'c, D, K>, Tile<'c, D, K>) -> Tile<'c, D, K>,
) -> Result<RawTile, KernelError> {
    let z =
        crate::cx::with_builder(builder, |k| f(k.wrap::<D, K>(x), k.wrap::<D, K>(y)).into_raw())?;
    z.ok_or_else(|| KernelError::Shape("a tile was refused".to_owned()))
}
