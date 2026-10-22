//! Scalars: SMEM reads and writes, elements of tiles, signalling
//! semaphores.

use mosaic_ir::dialects::arith::{IndexCastOp, SIToFPOp};
use mosaic_ir::dialects::memref::{LoadOp, StoreOp};
use mosaic_ir::dialects::tpu::{SemReadOp, SemSignalOp, SemWaitOp};
use mosaic_ir::dialects::vector::{BroadcastOp, ExtractOp, ExtractStridedSliceOp};
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{IndexType, MemRefType, VectorType, scalar_type};
use tpu_types::DType;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::{FloatScalar, Scalar, ScalarArg, Semaphore, SmemRef, Tile, UScalar};

impl KernelBuilder<'_> {
    /// `indices` of an SMEM array as `index` values, checked against its
    /// rank.
    fn smem_positions(
        &mut self,
        array: &SmemRef,
        indices: &[ScalarArg],
    ) -> Result<Vec<Value>, KernelError> {
        let rank = array
            .memref_ty
            .deref(self.ctx)
            .downcast_ref::<MemRefType>()
            .map_or(0, |memref| memref.shape().len());
        if indices.len() != rank {
            return Err(KernelError::Index(format!(
                "{} indices for a rank {rank} SMEM array",
                indices.len()
            )));
        }
        let index_ty: TypeHandle = IndexType::get(self.ctx).into();
        let mut positions = Vec::with_capacity(rank);
        for &index in indices {
            let index = self.scalar(index);
            let op = IndexCastOp::new(self.ctx, index.value, index_ty);
            positions.push(self.push(op).result(self.ctx));
        }
        Ok(positions)
    }

    fn check_smem_dtype(
        op: &'static str,
        array: &SmemRef,
        dtype: DType,
    ) -> Result<(), KernelError> {
        if array.dtype == dtype {
            return Ok(());
        }
        Err(KernelError::UnsupportedDType { op, dtype: array.dtype })
    }

    /// Element `indices` of the `f32` SMEM array `src`.
    pub fn smem_load_f32(
        &mut self,
        src: &SmemRef,
        indices: &[ScalarArg],
    ) -> Result<FloatScalar, KernelError> {
        Self::check_smem_dtype("smem_load_f32", src, DType::F32)?;
        let positions = self.smem_positions(src, indices)?;
        let ty = scalar_type(self.ctx, DType::F32);
        let op = LoadOp::new(self.ctx, src.value, positions, ty);
        Ok(FloatScalar { value: self.push(op).result(self.ctx) })
    }

    /// Element `indices` of the `u32` SMEM array `src`.
    pub fn smem_load_u32(
        &mut self,
        src: &SmemRef,
        indices: &[ScalarArg],
    ) -> Result<UScalar, KernelError> {
        Self::check_smem_dtype("smem_load_u32", src, DType::U32)?;
        let positions = self.smem_positions(src, indices)?;
        let ty = scalar_type(self.ctx, DType::U32);
        let op = LoadOp::new(self.ctx, src.value, positions, ty);
        Ok(UScalar { value: self.push(op).result(self.ctx) })
    }

    /// Stores the `u32` scalar `value` at `indices` of `dst`.
    pub fn smem_store_u32(
        &mut self,
        dst: &SmemRef,
        indices: &[ScalarArg],
        value: UScalar,
    ) -> Result<(), KernelError> {
        Self::check_smem_dtype("smem_store_u32", dst, DType::U32)?;
        let positions = self.smem_positions(dst, indices)?;
        let op = StoreOp::new(self.ctx, value.value, dst.value, positions);
        self.push(op);
        Ok(())
    }

    /// Stores the `s32` scalar `value` at `indices` of `dst` (`s_ref[i] = v`).
    pub fn smem_store(
        &mut self,
        dst: &SmemRef,
        indices: &[ScalarArg],
        value: impl Into<ScalarArg>,
    ) -> Result<(), KernelError> {
        Self::check_smem_dtype("smem_store", dst, DType::S32)?;
        let positions = self.smem_positions(dst, indices)?;
        let value = self.scalar(value);
        let op = StoreOp::new(self.ctx, value.value, dst.value, positions);
        self.push(op);
        Ok(())
    }

    /// Stores the `f32` scalar `value` at `indices` of `dst`.
    pub fn smem_store_f32(
        &mut self,
        dst: &SmemRef,
        indices: &[ScalarArg],
        value: FloatScalar,
    ) -> Result<(), KernelError> {
        Self::check_smem_dtype("smem_store_f32", dst, DType::F32)?;
        let positions = self.smem_positions(dst, indices)?;
        let op = StoreOp::new(self.ctx, value.value, dst.value, positions);
        self.push(op);
        Ok(())
    }

    /// The element of `tile` at the static `position` (`x[0, 0]`), as an
    /// `f32` scalar.
    pub fn extract_scalar(
        &mut self,
        tile: Tile,
        position: &[i64],
    ) -> Result<FloatScalar, KernelError> {
        if tile.dtype != DType::F32 {
            return Err(KernelError::UnsupportedDType { op: "extract_scalar", dtype: tile.dtype });
        }
        Ok(FloatScalar { value: self.extract_element(tile, position)? })
    }

    /// The element of an `s32` `tile` at the static `position`.
    pub fn extract_int(&mut self, tile: Tile, position: &[i64]) -> Result<Scalar, KernelError> {
        if tile.dtype != DType::S32 {
            return Err(KernelError::UnsupportedDType { op: "extract_int", dtype: tile.dtype });
        }
        Ok(Scalar { value: self.extract_element(tile, position)? })
    }

    fn extract_element(&mut self, tile: Tile, position: &[i64]) -> Result<Value, KernelError> {
        let dims = self.dims_of(tile.ty);
        let inside = position.len() == dims.len()
            && position.iter().zip(&dims).all(|(&p, &d)| (0..d).contains(&p));
        if !inside {
            return Err(KernelError::Index(format!(
                "position {position:?} is outside a {dims:?} tile"
            )));
        }
        // Pallas reads one element as a unit window, then extracts it.
        let elem = scalar_type(self.ctx, tile.dtype);
        let unit = vec![1; dims.len()];
        let window: TypeHandle = VectorType::get(self.ctx, unit.clone(), elem).into();
        let op = ExtractStridedSliceOp::new(self.ctx, tile.value, position.to_vec(), unit, window);
        let window = self.push(op).result(self.ctx);
        let op = ExtractOp::new(self.ctx, window, vec![0; dims.len()], elem);
        Ok(self.push(op).result(self.ctx))
    }

    /// `value` as an `f32` scalar.
    pub fn to_float(&mut self, value: impl Into<ScalarArg>) -> FloatScalar {
        let value = self.scalar(value);
        let elem = scalar_type(self.ctx, DType::F32);
        let op = SIToFPOp::new(self.ctx, value.value, elem);
        FloatScalar { value: self.push(op).result(self.ctx) }
    }

    /// A tile of the shape and type of `like` (an `f32` tile), filled with
    /// `value`.
    pub fn broadcast_float(&mut self, value: FloatScalar, like: Tile) -> Result<Tile, KernelError> {
        if like.dtype != DType::F32 {
            return Err(KernelError::UnsupportedDType { op: "broadcast_float", dtype: like.dtype });
        }
        let op = BroadcastOp::new(self.ctx, value.value, like.ty);
        Ok(Tile { value: self.push(op).result(self.ctx), ..like })
    }

    // Signalling semaphores.

    /// Adds `amount` to `semaphore` (`pl.semaphore_signal`).
    pub fn signal(&mut self, semaphore: Semaphore, amount: impl Into<ScalarArg>) {
        let amount = self.scalar(amount);
        let op = SemSignalOp::new(self.ctx, semaphore.value, amount.value);
        self.push(op);
    }

    /// Blocks until `semaphore` holds at least `amount`, then subtracts it
    /// (`pl.semaphore_wait`).
    pub fn wait_signal(&mut self, semaphore: Semaphore, amount: impl Into<ScalarArg>) {
        let amount = self.scalar(amount);
        let op = SemWaitOp::new(self.ctx, semaphore.value, amount.value);
        self.push(op);
    }

    /// The current value of `semaphore` (`pl.semaphore_read`).
    pub fn read_semaphore(&mut self, semaphore: Semaphore) -> Scalar {
        let op = SemReadOp::new(self.ctx, semaphore.value);
        Scalar { value: self.push(op).result(self.ctx) }
    }
}
