//! Tile operations that move elements around (transpose, reshape, windows,
//! roll, gather) and integer bit operations.

use mosaic_ir::dialects::arith::{
    AndIOp, ConstantOp, ExtUIOp, MulFOp, OrIOp, RemSIOp, RemUIOp, ShLIOp, ShRSIOp, ShRUIOp, XOrIOp,
};
use mosaic_ir::dialects::math::{Exp2Op, LogOp};
use mosaic_ir::dialects::tpu::{
    BitcastOp, DynamicGatherOp, DynamicRotateOp, ReciprocalOp, TransposeOp,
};
use mosaic_ir::dialects::vector::{ExtractStridedSliceOp, ShapeCastOp};
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{VectorType, same_shape, scalar_type};
use tpu_types::DType;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::{Mask, ScalarArg, Tile};

/// An integer bit operation of [`KernelBuilder`].
#[derive(Clone, Copy)]
enum Bitwise {
    And,
    Or,
    Xor,
}

impl KernelBuilder<'_> {
    fn tile_of(&self, value: Value, dtype: DType, dims: Vec<i64>) -> Tile {
        let elem = scalar_type(self.ctx, dtype);
        Tile { value, dtype, ty: VectorType::get(self.ctx, dims, elem).into() }
    }

    // Shapes.

    /// Swaps the two dimensions of a 2-D tile (`x.T`).
    pub fn transpose(&mut self, tile: Tile) -> Result<Tile, KernelError> {
        self.permute(tile, &[1, 0])
    }

    /// Reorders dimensions: dimension `i` of the result is dimension
    /// `permutation[i]` of `tile` (`jnp.transpose(x, permutation)`).
    pub fn permute(&mut self, tile: Tile, permutation: &[i64]) -> Result<Tile, KernelError> {
        let dims = self.dims_of(tile.ty);
        let mut sorted = permutation.to_vec();
        sorted.sort_unstable();
        if dims.len() < 2 || sorted != (0..dims.len() as i64).collect::<Vec<_>>() {
            return Err(KernelError::Shape(format!(
                "{permutation:?} is not a permutation of the {} dimensions of {dims:?}",
                dims.len()
            )));
        }
        let permuted: Vec<i64> = permutation.iter().map(|&p| dims[p as usize]).collect();
        let result = self.tile_of(tile.value, tile.dtype, permuted);
        let op = TransposeOp::new(self.ctx, tile.value, permutation.to_vec(), result.ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ..result })
    }

    /// Gives `tile` the shape `dims` with the same number of elements
    /// (`x.reshape(dims)`).
    pub fn reshape(&mut self, tile: Tile, dims: &[i64]) -> Result<Tile, KernelError> {
        let from = self.dims_of(tile.ty);
        if from.iter().product::<i64>() != dims.iter().product::<i64>() {
            return Err(KernelError::Shape(format!("cannot reshape {from:?} to {dims:?}")));
        }
        let result = self.tile_of(tile.value, tile.dtype, dims.to_vec());
        let op = ShapeCastOp::new(self.ctx, tile.value, result.ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ..result })
    }

    /// The static window of `tile` starting at `offsets` with shape `sizes`
    /// (`x[a:a + m, b:b + n]`).
    pub fn slice(
        &mut self,
        tile: Tile,
        offsets: &[i64],
        sizes: &[i64],
    ) -> Result<Tile, KernelError> {
        let dims = self.dims_of(tile.ty);
        let inside = offsets.len() == dims.len()
            && sizes.len() == dims.len()
            && (0..dims.len())
                .all(|i| offsets[i] >= 0 && sizes[i] > 0 && offsets[i] + sizes[i] <= dims[i]);
        if !inside {
            return Err(KernelError::Index(format!(
                "window {offsets:?} + {sizes:?} is not inside a {dims:?} tile"
            )));
        }
        let result = self.tile_of(tile.value, tile.dtype, sizes.to_vec());
        let op = ExtractStridedSliceOp::new(
            self.ctx,
            tile.value,
            offsets.to_vec(),
            sizes.to_vec(),
            result.ty,
        );
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ..result })
    }

    /// Rotates `tile` by `shift` positions along `axis`: element `i` moves
    /// to `(i + shift) % size` (`pltpu.roll`). `shift` must not be negative.
    pub fn roll(
        &mut self,
        tile: Tile,
        shift: impl Into<ScalarArg>,
        axis: usize,
    ) -> Result<Tile, KernelError> {
        let rank = self.dims_of(tile.ty).len();
        if axis >= rank {
            return Err(KernelError::Shape(format!(
                "roll axis {axis} out of range for rank {rank}"
            )));
        }
        let shift = self.scalar(shift);
        let op = DynamicRotateOp::new(self.ctx, tile.value, shift.value, axis as i64);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ..tile })
    }

    /// `out[.., i, ..] = tile[.., indices[.., i, ..], ..]` along `axis`
    /// (`jnp.take_along_axis`); negative indices count from the end.
    ///
    /// `tile` must be 2-D and `indices` an `s32` tile of the same shape.
    pub fn take_along_axis(
        &mut self,
        tile: Tile,
        indices: Tile,
        axis: usize,
    ) -> Result<Tile, KernelError> {
        let dims = self.dims_of(tile.ty);
        if dims.len() != 2
            || axis >= 2
            || self.dims_of(indices.ty) != dims
            || indices.dtype != DType::S32
        {
            return Err(KernelError::Shape(format!(
                "take_along_axis needs a 2-D tile and s32 indices of the same shape, \
                 got {dims:?} and {:?}",
                self.dims_of(indices.ty)
            )));
        }
        // `i < 0 ? i + size : i`.
        let zeros = self.full(&dims, DType::S32, 0.0)?;
        let negative = self.compare_tiles(indices, crate::Comparison::Lt, zeros)?;
        let size = self.full(&dims, DType::S32, dims[axis] as f64)?;
        let wrapped = self.add(indices, size)?;
        let indices = self.select_tiles(negative, wrapped, indices)?;
        // Mosaic's gather takes the indices with a trailing unit dimension
        // in Pallas' lowering; the round trip is what JAX emits.
        let mut column = dims.clone();
        column.push(1);
        let indices = self.reshape(indices, &column)?;
        let indices = self.reshape(indices, &dims)?;
        let op =
            DynamicGatherOp::new(self.ctx, tile.value, indices.value, vec![axis as i64], tile.ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ..tile })
    }

    // Bit operations.

    fn bitwise(
        &mut self,
        name: &'static str,
        kind: Bitwise,
        lhs: Tile,
        rhs: Tile,
    ) -> Result<Tile, KernelError> {
        self.check_same(name, lhs, rhs)?;
        if !lhs.dtype.is_integer() {
            return Err(KernelError::UnsupportedDType { op: name, dtype: lhs.dtype });
        }
        let (a, b) = (lhs.value, rhs.value);
        let value = match kind {
            Bitwise::And => {
                let op = AndIOp::new(self.ctx, a, b);
                self.push(op).result(self.ctx)
            }
            Bitwise::Or => {
                let op = OrIOp::new(self.ctx, a, b);
                self.push(op).result(self.ctx)
            }
            Bitwise::Xor => {
                let op = XOrIOp::new(self.ctx, a, b);
                self.push(op).result(self.ctx)
            }
        };
        Ok(Tile { value, ..lhs })
    }

    /// Elementwise bitwise and of integer tiles.
    pub fn bit_and(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.bitwise("bit_and", Bitwise::And, lhs, rhs)
    }

    /// Elementwise bitwise or of integer tiles.
    pub fn bit_or(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.bitwise("bit_or", Bitwise::Or, lhs, rhs)
    }

    /// Elementwise bitwise exclusive or of integer tiles.
    pub fn bit_xor(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.bitwise("bit_xor", Bitwise::Xor, lhs, rhs)
    }

    /// `lhs << rhs`, elementwise; `rhs` must be below 32.
    pub fn shift_left(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.check_same("shift_left", lhs, rhs)?;
        if !lhs.dtype.is_integer() {
            return Err(KernelError::UnsupportedDType { op: "shift_left", dtype: lhs.dtype });
        }
        let op = ShLIOp::new(self.ctx, lhs.value, rhs.value);
        Ok(Tile { value: self.push(op).result(self.ctx), ..lhs })
    }

    /// `lhs >> rhs`, elementwise: arithmetic for signed tiles, logical for
    /// unsigned ones.
    pub fn shift_right(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.check_same("shift_right", lhs, rhs)?;
        let value = if lhs.dtype.is_signed_integer() {
            let op = ShRSIOp::new(self.ctx, lhs.value, rhs.value);
            self.push(op).result(self.ctx)
        } else if lhs.dtype.is_integer() {
            let op = ShRUIOp::new(self.ctx, lhs.value, rhs.value);
            self.push(op).result(self.ctx)
        } else {
            return Err(KernelError::UnsupportedDType { op: "shift_right", dtype: lhs.dtype });
        };
        Ok(Tile { value, ..lhs })
    }

    /// Remainder with the sign of `lhs` (C `%`, `lax.rem`).
    pub fn rem(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.check_same("rem", lhs, rhs)?;
        let value = if lhs.dtype.is_signed_integer() {
            let op = RemSIOp::new(self.ctx, lhs.value, rhs.value);
            self.push(op).result(self.ctx)
        } else if lhs.dtype.is_integer() {
            let op = RemUIOp::new(self.ctx, lhs.value, rhs.value);
            self.push(op).result(self.ctx)
        } else {
            return Err(KernelError::UnsupportedDType { op: "rem", dtype: lhs.dtype });
        };
        Ok(Tile { value, ..lhs })
    }

    /// `x % divisor` with the sign of `divisor` (Python and `jnp` `%`).
    pub fn floor_mod(&mut self, tile: Tile, divisor: i32) -> Result<Tile, KernelError> {
        if divisor <= 0 {
            return Err(KernelError::Shape("floor_mod needs a positive divisor".to_owned()));
        }
        let dims = self.dims_of(tile.ty);
        let d = self.full(&dims, tile.dtype, f64::from(divisor))?;
        let rem = self.rem(tile, d)?;
        if !tile.dtype.is_signed_integer() {
            return Ok(rem);
        }
        // A negative remainder moves up by the divisor.
        let zeros = self.full(&dims, tile.dtype, 0.0)?;
        let negative = self.compare_tiles(rem, crate::Comparison::Lt, zeros)?;
        let shifted = self.add(rem, d)?;
        self.select_tiles(negative, shifted, rem)
    }

    /// Elementwise logical not.
    pub fn mask_not(&mut self, mask: Mask) -> Mask {
        let ones = ConstantOp::int_splat(self.ctx, 1, mask.ty);
        let ones = self.push(ones).result(self.ctx);
        let op = XOrIOp::new(self.ctx, mask.value, ones);
        Mask { value: self.push(op).result(self.ctx), ..mask }
    }

    /// `1` where `mask` holds and `0` elsewhere, as an integer tile
    /// (`mask.astype(jnp.int32)`).
    pub fn mask_to_tile(&mut self, mask: Mask, dtype: DType) -> Result<Tile, KernelError> {
        if dtype != DType::S32 && dtype != DType::U32 {
            return Err(KernelError::UnsupportedDType { op: "mask_to_tile", dtype });
        }
        let elem = scalar_type(self.ctx, dtype);
        let ty = same_shape(self.ctx, mask.ty, elem);
        let op = ExtUIOp::new(self.ctx, mask.value, ty);
        Ok(Tile { value: self.push(op).result(self.ctx), dtype, ty })
    }

    /// Reinterprets the bits of a 32-bit tile as `dtype` (`lax.bitcast_convert_type`).
    pub fn bitcast(&mut self, tile: Tile, dtype: DType) -> Result<Tile, KernelError> {
        let word = |d: DType| matches!(d, DType::F32 | DType::S32 | DType::U32);
        if !word(tile.dtype) || !word(dtype) {
            return Err(KernelError::UnsupportedDType { op: "bitcast", dtype });
        }
        let elem = scalar_type(self.ctx, dtype);
        let ty = same_shape(self.ctx, tile.ty, elem);
        let op = BitcastOp::new(self.ctx, tile.value, ty);
        Ok(Tile { value: self.push(op).result(self.ctx), dtype, ty })
    }

    // Math.

    /// Elementwise `2^x`.
    pub fn exp2(&mut self, tile: Tile) -> Result<Tile, KernelError> {
        if !tile.dtype.is_float() {
            return Err(KernelError::UnsupportedDType { op: "exp2", dtype: tile.dtype });
        }
        let op = Exp2Op::new(self.ctx, tile.value);
        Ok(Tile { value: self.push(op).result(self.ctx), ..tile })
    }

    /// Elementwise base 2 logarithm, as `ln(x) / ln 2` like JAX.
    pub fn log2(&mut self, tile: Tile) -> Result<Tile, KernelError> {
        if !tile.dtype.is_float() {
            return Err(KernelError::UnsupportedDType { op: "log2", dtype: tile.dtype });
        }
        let log2_e = self.splat(std::f64::consts::LOG2_E, tile)?;
        let ln = LogOp::new(self.ctx, tile.value);
        let ln = self.push(ln).result(self.ctx);
        let op = MulFOp::new(self.ctx, ln, log2_e.value);
        Ok(Tile { value: self.push(op).result(self.ctx), ..tile })
    }

    /// Elementwise `1 / x` on the VPU (`pltpu.reciprocal`): exact, or
    /// `approx` for the faster approximation.
    pub fn reciprocal(&mut self, tile: Tile, approx: bool) -> Result<Tile, KernelError> {
        if tile.dtype != DType::F32 {
            return Err(KernelError::UnsupportedDType { op: "reciprocal", dtype: tile.dtype });
        }
        let op = ReciprocalOp::new(self.ctx, tile.value, approx);
        Ok(Tile { value: self.push(op).result(self.ctx), ..tile })
    }
}
