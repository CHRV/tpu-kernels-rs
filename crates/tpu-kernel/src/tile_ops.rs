//! Tile operations beyond arithmetic: constants, math functions,
//! comparisons and masks, conversions, reductions and broadcasts.

use mosaic_ir::attributes::CombiningKind;
use mosaic_ir::dialects::arith::{
    AndIOp, CmpFOp, CmpFPredicate, CmpIOp, CmpIPredicate, ConstantOp, ExtFOp, ExtSIOp, ExtUIOp,
    FPToSIOp, FPToUIOp, OrIOp, SIToFPOp, SelectOp, TruncFOp, TruncIOp, UIToFPOp, XOrIOp,
};
use mosaic_ir::dialects::math::{
    AbsFOp, Atan2Op, CeilOp, CosOp, ErfOp, ExpOp, FloorOp, Log1pOp, LogOp, PowFOp, RoundEvenOp,
    RsqrtOp, SinOp, SqrtOp, TanOp, TanhOp,
};
use mosaic_ir::dialects::tpu::IotaOp;
use mosaic_ir::dialects::vector::{BroadcastOp, MultiReductionOp, ShapeCastOp};
use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{VectorType, same_shape, scalar_type};
use tpu_types::DType;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::{Mask, Scalar, Tile};

/// An elementwise comparison of [`KernelBuilder::compare_tiles`].
///
/// On floats every comparison but [`Comparison::Ne`] is false when an
/// operand is NaN, as in JAX.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    /// `==`.
    Eq,
    /// `!=`.
    Ne,
    /// `<`.
    Lt,
    /// `<=`.
    Le,
    /// `>`.
    Gt,
    /// `>=`.
    Ge,
}

impl Comparison {
    pub(crate) fn float(self) -> CmpFPredicate {
        match self {
            Comparison::Eq => CmpFPredicate::Oeq,
            Comparison::Ne => CmpFPredicate::Une,
            Comparison::Lt => CmpFPredicate::Olt,
            Comparison::Le => CmpFPredicate::Ole,
            Comparison::Gt => CmpFPredicate::Ogt,
            Comparison::Ge => CmpFPredicate::Oge,
        }
    }

    /// The predicate that compares float vectors, and whether to negate
    /// it: libtpu 0.0.50 cannot legalize `cmpf une` on vectors
    /// ("Unsupported comparison direction"), so `Ne` is `not(oeq)`, the same
    /// predicate, NaN included. Scalars keep [`Comparison::float`].
    pub(crate) fn float_vector(self) -> (CmpFPredicate, bool) {
        match self {
            Comparison::Ne => (CmpFPredicate::Oeq, true),
            other => (other.float(), false),
        }
    }

    pub(crate) fn integer(self, signed: bool) -> CmpIPredicate {
        match (self, signed) {
            (Comparison::Eq, _) => CmpIPredicate::Eq,
            (Comparison::Ne, _) => CmpIPredicate::Ne,
            (Comparison::Lt, true) => CmpIPredicate::Slt,
            (Comparison::Le, true) => CmpIPredicate::Sle,
            (Comparison::Gt, true) => CmpIPredicate::Sgt,
            (Comparison::Ge, true) => CmpIPredicate::Sge,
            (Comparison::Lt, false) => CmpIPredicate::Ult,
            (Comparison::Le, false) => CmpIPredicate::Ule,
            (Comparison::Gt, false) => CmpIPredicate::Ugt,
            (Comparison::Ge, false) => CmpIPredicate::Uge,
        }
    }
}

#[derive(Clone, Copy)]
enum Reduction {
    Sum,
    Max,
    Min,
}

/// Initial accumulator of a reduction.
enum Identity {
    Float(f64),
    Int(i64),
}

impl KernelBuilder<'_> {
    fn vector_ty(&self, dims: Vec<i64>, dtype: DType) -> TypeHandle {
        let elem = scalar_type(self.ctx, dtype);
        VectorType::get(self.ctx, dims, elem).into()
    }

    // Constants.

    /// A `dtype` tile of shape `dims` filled with `value` (`jnp.full`).
    ///
    /// Integer tiles need an integral `value` in the range of the type.
    /// 64-bit tiles do not exist (Mosaic TPU has no 64-bit types).
    pub fn full(&mut self, dims: &[i64], dtype: DType, value: f64) -> Result<Tile, KernelError> {
        let elem = scalar_type(self.ctx, dtype);
        let scalar = if dtype.is_float() {
            ConstantOp::float(self.ctx, value, elem)
        } else if dtype.is_integer() && dtype.bit_width() < 64 {
            let bits = dtype.bit_width();
            let (low, high) = if dtype.is_signed_integer() {
                (-(2f64.powi(bits as i32 - 1)), 2f64.powi(bits as i32 - 1) - 1.0)
            } else {
                (0.0, 2f64.powi(bits as i32) - 1.0)
            };
            if value.fract() != 0.0 || value < low || value > high {
                return Err(KernelError::Shape(format!("{value} is not a {dtype} value")));
            }
            // Signless in MLIR: the bits of the value, as a signed integer
            // of the same width.
            let signed = match bits {
                8 => i64::from(value as i64 as i8),
                16 => i64::from(value as i64 as i16),
                _ => i64::from(value as i64 as i32),
            };
            ConstantOp::int(self.ctx, signed, elem)
        } else {
            return Err(KernelError::UnsupportedDType { op: "full", dtype });
        };
        let scalar = self.push(scalar).result(self.ctx);
        let ty = self.vector_ty(dims.to_vec(), dtype);
        let op = BroadcastOp::new(self.ctx, scalar, ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, dtype, ty })
    }

    /// A tile of the shape and type of `like`, filled with `value`.
    pub fn splat(&mut self, value: f64, like: Tile) -> Result<Tile, KernelError> {
        let dims = self.dims_of(like.ty);
        self.full(&dims, like.dtype, value)
    }

    /// A float tile of shape `dims` filled with negative infinity, the
    /// identity of a maximum (Kiln's `NInf`).
    pub fn neg_inf(&mut self, dims: &[i64], dtype: DType) -> Result<Tile, KernelError> {
        if !dtype.is_float() {
            return Err(KernelError::UnsupportedDType { op: "neg_inf", dtype });
        }
        self.full(dims, dtype, f64::NEG_INFINITY)
    }

    /// An `s32` tile of shape `dims` whose elements are their index along
    /// `axis` (`lax.broadcasted_iota`).
    pub fn iota(&mut self, dims: &[i64], axis: usize) -> Result<Tile, KernelError> {
        if axis >= dims.len() {
            return Err(KernelError::Shape(format!("iota axis {axis} out of range for {dims:?}")));
        }
        let ty = self.vector_ty(dims.to_vec(), DType::S32);
        let op = IotaOp::new(self.ctx, ty, vec![axis as i64]);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, dtype: DType::S32, ty })
    }

    // Unary math.

    fn float_unary<T: Op>(
        &mut self,
        name: &'static str,
        tile: Tile,
        make: fn(&mut Context, Value) -> T,
    ) -> Result<Tile, KernelError> {
        if !tile.dtype.is_float() {
            return Err(KernelError::UnsupportedDType { op: name, dtype: tile.dtype });
        }
        let op = make(self.ctx, tile.value).get_operation();
        let value = self.push_operation(op);
        Ok(Tile { value, ..tile })
    }

    fn float_binary<T: Op>(
        &mut self,
        name: &'static str,
        lhs: Tile,
        rhs: Tile,
        make: fn(&mut Context, Value, Value) -> T,
    ) -> Result<Tile, KernelError> {
        self.check_same(name, lhs, rhs)?;
        if !lhs.dtype.is_float() {
            return Err(KernelError::UnsupportedDType { op: name, dtype: lhs.dtype });
        }
        let op = make(self.ctx, lhs.value, rhs.value).get_operation();
        let value = self.push_operation(op);
        Ok(Tile { value, ..lhs })
    }

    /// `base` to the power `exponent`, elementwise (`math.powf`).
    pub fn powf(&mut self, base: Tile, exponent: Tile) -> Result<Tile, KernelError> {
        self.float_binary("powf", base, exponent, PowFOp::new)
    }

    /// The angle of `(x, y)`, elementwise: `atan(y / x)` in the right
    /// quadrant (`math.atan2`, `jnp.arctan2(y, x)`).
    pub fn atan2(&mut self, y: Tile, x: Tile) -> Result<Tile, KernelError> {
        self.float_binary("atan2", y, x, Atan2Op::new)
    }

    /// Elementwise negation.
    pub fn neg(&mut self, tile: Tile) -> Result<Tile, KernelError> {
        // `0 - x`, as JAX lowers it.
        let zero = self.splat(0.0, tile)?;
        self.sub(zero, tile)
    }

    // Comparisons and masks.

    /// Compares two tiles elementwise.
    pub fn compare_tiles(
        &mut self,
        lhs: Tile,
        comparison: Comparison,
        rhs: Tile,
    ) -> Result<Mask, KernelError> {
        self.check_same("compare_tiles", lhs, rhs)?;
        let (value, negate) = if lhs.dtype.is_float() {
            let (predicate, negate) = comparison.float_vector();
            let op = CmpFOp::new(self.ctx, predicate, lhs.value, rhs.value);
            (self.push(op).result(self.ctx), negate)
        } else if lhs.dtype.is_integer() {
            let predicate = comparison.integer(lhs.dtype.is_signed_integer());
            let op = CmpIOp::new(self.ctx, predicate, lhs.value, rhs.value);
            (self.push(op).result(self.ctx), false)
        } else {
            return Err(KernelError::UnsupportedDType { op: "compare_tiles", dtype: lhs.dtype });
        };
        let i1 = scalar_type(self.ctx, DType::Pred);
        let mask = Mask { value, ty: same_shape(self.ctx, lhs.ty, i1) };
        Ok(if negate { self.mask_not(mask) } else { mask })
    }

    /// `mask ? on_true : on_false`, elementwise (`jnp.where`).
    pub fn select_tiles(
        &mut self,
        mask: Mask,
        on_true: Tile,
        on_false: Tile,
    ) -> Result<Tile, KernelError> {
        self.check_same("select_tiles", on_true, on_false)?;
        if self.dims_of(mask.ty) != self.dims_of(on_true.ty) {
            return Err(KernelError::Shape(format!(
                "select_tiles: mask {:?} and tiles {:?} differ in shape",
                self.dims_of(mask.ty),
                self.dims_of(on_true.ty)
            )));
        }
        let op = SelectOp::new(self.ctx, mask.value, on_true.value, on_false.value);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ..on_true })
    }

    /// `mask ? on_true : literal`, with the literal in `on_true`'s type
    /// (`jnp.where(mask, x, 0.0)`).
    pub fn select_or_literal(
        &mut self,
        mask: Mask,
        on_true: Tile,
        on_false: f64,
    ) -> Result<Tile, KernelError> {
        let literal = self.splat(on_false, on_true)?;
        self.select_tiles(mask, on_true, literal)
    }

    /// `mask ? literal : on_false`, with the literal in `on_false`'s type.
    pub fn select_literal_or(
        &mut self,
        mask: Mask,
        on_true: f64,
        on_false: Tile,
    ) -> Result<Tile, KernelError> {
        let literal = self.splat(on_true, on_false)?;
        self.select_tiles(mask, literal, on_false)
    }

    /// `mask ? on_true : on_false` with two `i32` scalars: an `s32` tile of
    /// the shape of `mask`.
    pub fn select_scalars(
        &mut self,
        mask: Mask,
        on_true: Scalar,
        on_false: Scalar,
    ) -> Result<Tile, KernelError> {
        let dims = self.dims_of(mask.ty);
        let like = self.full(&dims, DType::S32, 0.0)?;
        let on_true = self.broadcast(on_true, like)?;
        let on_false = self.broadcast(on_false, like)?;
        self.select_tiles(mask, on_true, on_false)
    }

    fn check_masks(&self, lhs: Mask, rhs: Mask) -> Result<(), KernelError> {
        if lhs.ty == rhs.ty {
            return Ok(());
        }
        Err(KernelError::Shape(format!(
            "masks {:?} and {:?} differ in shape",
            self.dims_of(lhs.ty),
            self.dims_of(rhs.ty)
        )))
    }

    /// Elementwise logical and.
    pub fn mask_and(&mut self, lhs: Mask, rhs: Mask) -> Result<Mask, KernelError> {
        self.check_masks(lhs, rhs)?;
        let op = AndIOp::new(self.ctx, lhs.value, rhs.value);
        Ok(Mask { value: self.push(op).result(self.ctx), ..lhs })
    }

    /// Elementwise logical or.
    pub fn mask_or(&mut self, lhs: Mask, rhs: Mask) -> Result<Mask, KernelError> {
        self.check_masks(lhs, rhs)?;
        let op = OrIOp::new(self.ctx, lhs.value, rhs.value);
        Ok(Mask { value: self.push(op).result(self.ctx), ..lhs })
    }

    /// A mask of shape `dims` holding `value` everywhere (Kiln's
    /// `Splat(Bool(value), dims)`).
    pub fn mask_full(&mut self, dims: &[i64], value: bool) -> Mask {
        let ty = self.vector_ty(dims.to_vec(), DType::Pred);
        let op = ConstantOp::int_splat(self.ctx, i64::from(value), ty);
        Mask { value: self.push(op).result(self.ctx), ty }
    }

    /// Elementwise logical exclusive or.
    pub fn mask_xor(&mut self, lhs: Mask, rhs: Mask) -> Result<Mask, KernelError> {
        self.check_masks(lhs, rhs)?;
        let op = XOrIOp::new(self.ctx, lhs.value, rhs.value);
        Ok(Mask { value: self.push(op).result(self.ctx), ..lhs })
    }

    /// Where two masks agree (`lhs == rhs` on booleans): `!(lhs ^ rhs)`, as
    /// Kiln lowers it, which keeps `arith.cmpi` off `i1` vectors.
    pub fn mask_eq(&mut self, lhs: Mask, rhs: Mask) -> Result<Mask, KernelError> {
        let differ = self.mask_xor(lhs, rhs)?;
        Ok(self.mask_not(differ))
    }

    /// Where two masks differ (`lhs != rhs` on booleans): `lhs ^ rhs`.
    pub fn mask_ne(&mut self, lhs: Mask, rhs: Mask) -> Result<Mask, KernelError> {
        self.mask_xor(lhs, rhs)
    }

    // Conversions.

    /// Converts `tile` to `dtype` (`x.astype(dtype)`), with the operation
    /// Pallas picks: `extf` / `truncf` between floats of different widths,
    /// `extsi` / `extui` / `trunci` between integers (a no-op between
    /// signed and unsigned of one width), `sitofp` / `uitofp` /
    /// `fptosi` / `fptoui` between integers and floats. Conversions to
    /// integers round toward zero, to floats to nearest even.
    ///
    /// Unsupported, as in Pallas: 64-bit types, and conversions between the
    /// two 16-bit floats.
    pub fn cast(&mut self, tile: Tile, dtype: DType) -> Result<Tile, KernelError> {
        let from = tile.dtype;
        if from == dtype {
            return Ok(tile);
        }
        if from.bit_width() == 64 || dtype.bit_width() == 64 {
            return Err(KernelError::UnsupportedDType { op: "cast (no 64-bit types)", dtype });
        }
        let unsupported = KernelError::UnsupportedDType { op: "cast", dtype };
        let (from_bits, to_bits) = (from.bit_width(), dtype.bit_width());
        match (from.is_float(), from.is_integer(), dtype.is_float(), dtype.is_integer()) {
            (true, _, true, _) if from_bits < to_bits => self.convert(tile, dtype, ExtFOp::new),
            (true, _, true, _) if from_bits > to_bits => self.convert(tile, dtype, TruncFOp::new),
            (_, true, _, true) if from_bits < to_bits => {
                if from.is_unsigned_integer() {
                    self.convert(tile, dtype, ExtUIOp::new)
                } else {
                    self.convert(tile, dtype, ExtSIOp::new)
                }
            }
            (_, true, _, true) if from_bits > to_bits => self.convert(tile, dtype, TruncIOp::new),
            // Signed to unsigned of one width, or back: same bits.
            (_, true, _, true) => Ok(Tile { dtype, ..tile }),
            (true, _, _, true) if dtype.is_signed_integer() => {
                self.convert(tile, dtype, FPToSIOp::new)
            }
            (true, _, _, true) => self.convert(tile, dtype, FPToUIOp::new),
            (_, true, true, _) if from.is_signed_integer() => {
                self.convert(tile, dtype, SIToFPOp::new)
            }
            (_, true, true, _) => self.convert(tile, dtype, UIToFPOp::new),
            _ => Err(unsupported),
        }
    }

    fn convert<T: Op>(
        &mut self,
        tile: Tile,
        dtype: DType,
        make: fn(&mut Context, Value, TypeHandle) -> T,
    ) -> Result<Tile, KernelError> {
        let elem = scalar_type(self.ctx, dtype);
        let ty = same_shape(self.ctx, tile.ty, elem);
        let op = make(self.ctx, tile.value, ty).get_operation();
        let value = self.push_operation(op);
        Ok(Tile { value, dtype, ty })
    }

    // Reductions and broadcasts.

    /// Sum along `axis`, keeping it with size 1 (`jnp.sum(x, axis,
    /// keepdims=True)`). Tiles must have rank 2 or more.
    pub fn reduce_sum(&mut self, tile: Tile, axis: usize) -> Result<Tile, KernelError> {
        self.reduce(Reduction::Sum, tile, axis)
    }

    /// Maximum along `axis`, kept with size 1 (NaN-propagating on floats).
    pub fn reduce_max(&mut self, tile: Tile, axis: usize) -> Result<Tile, KernelError> {
        self.reduce(Reduction::Max, tile, axis)
    }

    /// Minimum along `axis`, kept with size 1 (NaN-propagating on floats).
    pub fn reduce_min(&mut self, tile: Tile, axis: usize) -> Result<Tile, KernelError> {
        self.reduce(Reduction::Min, tile, axis)
    }

    fn reduce(
        &mut self,
        reduction: Reduction,
        tile: Tile,
        axis: usize,
    ) -> Result<Tile, KernelError> {
        let dims = self.dims_of(tile.ty);
        if dims.len() < 2 || axis >= dims.len() {
            return Err(KernelError::Shape(format!(
                "cannot reduce a {dims:?} tile along axis {axis}: tiles must have rank 2 or more"
            )));
        }
        let (kind, identity) = match (reduction, tile.dtype) {
            (Reduction::Sum, DType::F32) => (CombiningKind::Add, Identity::Float(0.0)),
            (Reduction::Max, DType::F32) => {
                (CombiningKind::MaximumF, Identity::Float(f64::NEG_INFINITY))
            }
            (Reduction::Min, DType::F32) => {
                (CombiningKind::MinimumF, Identity::Float(f64::INFINITY))
            }
            (Reduction::Sum, DType::S32) => (CombiningKind::Add, Identity::Int(0)),
            (Reduction::Max, DType::S32) => (CombiningKind::MaxSI, Identity::Int(i32::MIN.into())),
            (Reduction::Min, DType::S32) => (CombiningKind::MinSI, Identity::Int(i32::MAX.into())),
            (_, dtype) => return Err(KernelError::UnsupportedDType { op: "reduce", dtype }),
        };
        let mut reduced = dims.clone();
        reduced.remove(axis);
        let reduced_ty = self.vector_ty(reduced, tile.dtype);
        let init = match identity {
            Identity::Float(v) => ConstantOp::float_splat(self.ctx, v, reduced_ty),
            Identity::Int(v) => ConstantOp::int_splat(self.ctx, v, reduced_ty),
        };
        let init = self.push(init).result(self.ctx);
        let op = MultiReductionOp::new(self.ctx, kind, tile.value, init, vec![axis as i64]);
        let value = self.push(op).result(self.ctx);
        let mut kept = dims;
        kept[axis] = 1;
        let ty = self.vector_ty(kept, tile.dtype);
        let op = ShapeCastOp::new(self.ctx, value, ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ty, ..tile })
    }

    /// Repeats `tile` along its size-1 dimensions to reach `dims`, e.g. a
    /// `[16, 1]` row statistic to `[16, 256]`.
    pub fn broadcast_to(&mut self, tile: Tile, dims: &[i64]) -> Result<Tile, KernelError> {
        let from = self.dims_of(tile.ty);
        let compatible =
            from.len() == dims.len() && from.iter().zip(dims).all(|(&f, &t)| f == t || f == 1);
        if !compatible {
            return Err(KernelError::Shape(format!("cannot broadcast {from:?} to {dims:?}")));
        }
        if from == dims {
            return Ok(tile);
        }
        let ty = self.vector_ty(dims.to_vec(), tile.dtype);
        let op = BroadcastOp::new(self.ctx, tile.value, ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ty, ..tile })
    }
}

/// Defines a unary float tile op.
macro_rules! tile_unary_float {
    ($(#[$doc:meta])* $method:ident, $op:ident) => {
        impl KernelBuilder<'_> {
            $(#[$doc])*
            pub fn $method(&mut self, tile: Tile) -> Result<Tile, KernelError> {
                self.float_unary(stringify!($method), tile, $op::new)
            }
        }
    };
}

tile_unary_float!(
    /// Elementwise `e^x`.
    exp, ExpOp
);
tile_unary_float!(
    /// Elementwise natural logarithm.
    log, LogOp
);
tile_unary_float!(
    /// Elementwise square root.
    sqrt, SqrtOp
);
tile_unary_float!(
    /// Elementwise `1 / sqrt(x)`.
    rsqrt, RsqrtOp
);
tile_unary_float!(
    /// Elementwise hyperbolic tangent.
    tanh, TanhOp
);
tile_unary_float!(
    /// Elementwise absolute value.
    abs, AbsFOp
);
tile_unary_float!(
    /// Elementwise sine.
    sin, SinOp
);
tile_unary_float!(
    /// Elementwise cosine.
    cos, CosOp
);
tile_unary_float!(
    /// Elementwise tangent.
    tan, TanOp
);
tile_unary_float!(
    /// Elementwise rounding down to an integer.
    floor, FloorOp
);
tile_unary_float!(
    /// Elementwise rounding up to an integer.
    ceil, CeilOp
);
tile_unary_float!(
    /// Elementwise rounding to the nearest integer, halves to even.
    round_even, RoundEvenOp
);
tile_unary_float!(
    /// Elementwise error function.
    erf, ErfOp
);
tile_unary_float!(
    /// Elementwise `ln(1 + x)`.
    log1p, Log1pOp
);
