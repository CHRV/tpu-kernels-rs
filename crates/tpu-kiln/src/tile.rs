//! Tiles typed by kind and rank.

use std::marker::PhantomData;
use std::ops::{Add, BitAnd, BitOr, Div, Mul, Neg, Not, Shl, Shr, Sub};

use tpu_kernel::{Comparison, KernelBuilder, KernelError, Mask as RawMask, Tile as RawTile};

use crate::cx::Kx;
use crate::kind::{
    Arith, CastTo, Data, Dotted, Float, Int, IntDType, Kind, Mask, Signed, Summable, Target, UInt,
    UIntDType,
};

/// A vector value of kind `K` and `D` dimensions. The dimensions and the dtype are run-time
/// values of the builder; `D` and `K` are checked by the Rust compiler.
///
/// A tile whose operation was refused is poisoned: it holds nothing, and so does every
/// tile computed from it (see [`crate::build`]).
pub struct Tile<'c, const D: usize, K: Kind> {
    kx: Kx<'c>,
    pub(crate) raw: Option<K::Raw>,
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
        Self { kx, raw, kind: PhantomData }
    }

    /// The `tpu-kernel` value, `None` once an operation was refused.
    pub fn into_raw(self) -> Option<K::Raw> {
        self.raw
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
        let raw = match self.raw {
            Some(a) => self.kx.emit(|b| f(b, a)),
            None => None,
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
        let raw = match (self.raw, rhs.raw) {
            (Some(a), Some(c)) => self.kx.emit(|b| f(b, a, c)),
            _ => None,
        };
        Tile::wrap(self.kx, raw)
    }
}

impl<'c, const D: usize, K: Data> Tile<'c, D, K> {
    /// The dimensions the builder gave this tile (zeros when poisoned).
    pub fn dims(self) -> [i64; D] {
        let mut out = [0; D];
        if let Some(a) = self.raw {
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

    /// The static window of this tile at `offsets` of shape `sizes`.
    #[track_caller]
    pub fn slice(self, offsets: [i64; D], sizes: [i64; D]) -> Self {
        self.map(|b, raw| b.slice(raw, &offsets, &sizes))
    }
}

impl<'c> Kx<'c> {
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
        let raws: Option<Vec<RawTile>> = tiles.iter().map(|t| t.raw).collect();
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
        self.zip(rhs, |b, x, y| b.max(x, y))
    }

    /// Elementwise minimum.
    #[track_caller]
    pub fn min(self, rhs: Self) -> Self {
        self.zip(rhs, |b, x, y| b.min(x, y))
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
        let raw = match (self.raw, on_true.raw, on_false.raw) {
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
}

impl<'c, K: Dotted> Tile<'c, 2, K> {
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
                self.zip(rhs, |b, x, y| b.$raw(x, y))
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
