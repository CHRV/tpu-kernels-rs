//! Tile operations beyond arithmetic: constants, math functions,
//! comparisons and masks, conversions, reductions and broadcasts.

use mosaic_ir::attributes::CombiningKind;
use mosaic_ir::dialects::arith::{
    AndIOp, CmpFOp, CmpFPredicate, CmpIOp, CmpIPredicate, ConstantOp, ExtFOp, FPToSIOp, OrIOp,
    SIToFPOp, SelectOp, TruncFOp,
};
use mosaic_ir::dialects::math::{AbsFOp, ExpOp, LogOp, RsqrtOp, SqrtOp, TanhOp};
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
use crate::values::{Mask, Tile};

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
    fn float(self) -> CmpFPredicate {
        match self {
            Comparison::Eq => CmpFPredicate::Oeq,
            Comparison::Ne => CmpFPredicate::Une,
            Comparison::Lt => CmpFPredicate::Olt,
            Comparison::Le => CmpFPredicate::Ole,
            Comparison::Gt => CmpFPredicate::Ogt,
            Comparison::Ge => CmpFPredicate::Oge,
        }
    }

    fn integer(self, signed: bool) -> CmpIPredicate {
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
    /// Integer tiles (`s32`, `u32`) need an integral `value` in range.
    pub fn full(&mut self, dims: &[i64], dtype: DType, value: f64) -> Result<Tile, KernelError> {
        let elem = scalar_type(self.ctx, dtype);
        let scalar = if dtype == DType::F32 || dtype == DType::BF16 {
            ConstantOp::float(self.ctx, value, elem)
        } else if dtype == DType::S32 {
            if value.fract() != 0.0 || value < f64::from(i32::MIN) || value > f64::from(i32::MAX) {
                return Err(KernelError::Shape(format!("{value} is not an s32 value")));
            }
            ConstantOp::int(self.ctx, value as i64, elem)
        } else if dtype == DType::U32 {
            if value.fract() != 0.0 || value < 0.0 || value > f64::from(u32::MAX) {
                return Err(KernelError::Shape(format!("{value} is not a u32 value")));
            }
            // Signless in MLIR: the bits of the unsigned value.
            ConstantOp::int(self.ctx, i64::from(value as u32 as i32), elem)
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
        let op = make(self.ctx, tile.value);
        let op = self.push(op);
        let value = op.get_operation().deref(self.ctx).get_result(0);
        Ok(Tile { value, ..tile })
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
        let value = if lhs.dtype.is_float() {
            let op = CmpFOp::new(self.ctx, comparison.float(), lhs.value, rhs.value);
            self.push(op).result(self.ctx)
        } else if lhs.dtype.is_integer() {
            let predicate = comparison.integer(lhs.dtype.is_signed_integer());
            let op = CmpIOp::new(self.ctx, predicate, lhs.value, rhs.value);
            self.push(op).result(self.ctx)
        } else {
            return Err(KernelError::UnsupportedDType { op: "compare_tiles", dtype: lhs.dtype });
        };
        let i1 = scalar_type(self.ctx, DType::Pred);
        Ok(Mask { value, ty: same_shape(self.ctx, lhs.ty, i1) })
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

    // Conversions.

    /// Converts `tile` to `dtype` (`x.astype(dtype)`): `f32` <-> `bf16`
    /// rounds to nearest even, float -> `s32` rounds toward zero.
    pub fn cast(&mut self, tile: Tile, dtype: DType) -> Result<Tile, KernelError> {
        let float = |d: DType| d == DType::F32 || d == DType::BF16;
        let unsupported = KernelError::UnsupportedDType { op: "cast", dtype };
        if tile.dtype == dtype {
            return Ok(tile);
        }
        if !(float(tile.dtype) || tile.dtype == DType::S32)
            || !(float(dtype) || dtype == DType::S32)
        {
            return Err(unsupported);
        }
        // Every supported conversion goes through f32.
        let mut current = tile;
        if current.dtype == DType::BF16 {
            current = self.convert(current, DType::F32, ExtFOp::new)?;
        }
        if current.dtype == DType::S32 {
            current = self.convert(current, DType::F32, SIToFPOp::new)?;
        }
        match dtype {
            DType::F32 => Ok(current),
            DType::BF16 => self.convert(current, DType::BF16, TruncFOp::new),
            DType::S32 => self.convert(current, DType::S32, FPToSIOp::new),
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
        let op = make(self.ctx, tile.value, ty);
        let op = self.push(op);
        let value = op.get_operation().deref(self.ctx).get_result(0);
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
