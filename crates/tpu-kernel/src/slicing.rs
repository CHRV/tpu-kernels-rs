//! Parts of refs: partial loads and stores, DMAs of slices, and double
//! buffering.
//!
//! An index ([`Ix`] per dimension) is resolved against the memref shape into
//! a [`Window`]. VMEM accesses lower like Pallas' `x_ref[...]`: one
//! `vector.load` / `tpu.vector_store` at the window offsets, with a
//! `vector.shape_cast` for dimensions indexed by a single position. DMA
//! operands lower like `x_ref.at[...]`: `tpu.memref_slice`, then
//! `tpu.memref_squeeze` for those dimensions.

use mosaic_ir::dialects::arith::{ConstantOp, IndexCastOp};
use mosaic_ir::dialects::tpu::{
    AssumeMultipleOp, EnqueueDmaOp, MemRefSliceOp, MemRefSqueezeOp, VectorStoreOp, WaitDma2Op,
};
use mosaic_ir::dialects::vector::{LoadOp, ShapeCastOp};
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::scalar_type;
use mosaic_ir::types::{
    DmaSemaphoreType, IndexType, MemRefType, MemorySpace, SemaphoreType, VectorType,
};

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::{
    Carry, DmaSemaphores, HbmView, Ix, Mask, Scalar, ScalarArg, Semaphore, Semaphores, Tile, Vmem,
    VmemBuffer, VmemSlice,
};

/// An index resolved against a shape.
struct Window {
    offsets: Vec<ScalarArg>,
    /// Size along every dimension, 1 for single positions.
    sizes: Vec<i64>,
    /// Whether each dimension remains in the result (false for single
    /// positions).
    kept: Vec<bool>,
}

impl Window {
    /// Shape of what the window holds, without single-position dimensions.
    fn visible(&self) -> Vec<i64> {
        self.sizes.iter().zip(&self.kept).filter(|(_, kept)| **kept).map(|(s, _)| *s).collect()
    }

    fn squeezes(&self) -> bool {
        self.kept.iter().any(|kept| !kept)
    }

    fn is_whole(&self, dims: &[i64]) -> bool {
        !self.squeezes()
            && self.sizes == dims
            && self.offsets.iter().all(|o| matches!(o, ScalarArg::Const(0)))
    }
}

/// Resolves `index` against `dims`, checking what is known at build time.
fn resolve(dims: &[i64], index: &[Ix]) -> Result<Window, KernelError> {
    if index.len() > dims.len() {
        return Err(KernelError::Index(format!(
            "{} indices for a rank {} ref",
            index.len(),
            dims.len()
        )));
    }
    let mut window = Window { offsets: Vec::new(), sizes: Vec::new(), kept: Vec::new() };
    for (axis, &dim) in dims.iter().enumerate() {
        let (offset, size, kept) = match index.get(axis).copied().unwrap_or(Ix::All) {
            Ix::All => (ScalarArg::Const(0), dim, true),
            Ix::At(position) => (position, 1, false),
            Ix::Range { start, len } => {
                if len <= 0 || len > dim {
                    return Err(KernelError::Index(format!(
                        "range of {len} along axis {axis} of size {dim}"
                    )));
                }
                (start, len, true)
            }
        };
        if let ScalarArg::Const(start) = offset
            && (start < 0 || i64::from(start) + size > dim)
        {
            return Err(KernelError::Index(format!(
                "[{start}, {}) is out of bounds along axis {axis} of size {dim}",
                i64::from(start) + size
            )));
        }
        window.offsets.push(offset);
        window.sizes.push(size);
        window.kept.push(kept);
    }
    Ok(window)
}

impl KernelBuilder<'_> {
    /// `value`, promised to be a multiple of `multiple` (`pl.multiple_of`).
    ///
    /// Dynamic offsets along the last two dimensions of a VMEM ref must be
    /// provably tile-aligned; this is how a kernel proves it. The promise is
    /// not checked: a wrong one gives wrong results.
    pub fn multiple_of(&mut self, value: Scalar, multiple: i32) -> Scalar {
        let op = AssumeMultipleOp::new(self.ctx, value.value, multiple.into());
        Scalar { value: self.push(op).result(self.ctx) }
    }

    /// The vector type of a VMEM access: its window shape.
    fn window_of(&self, src: &impl Vmem) -> Result<(Window, TypeHandle), KernelError> {
        let access = src.access();
        let window = resolve(&self.dims_of(access.tile_ty), src.index())?;
        let elem = scalar_type(self.ctx, access.dtype);
        let ty = VectorType::get(self.ctx, window.visible(), elem).into();
        Ok((window, ty))
    }

    /// Offsets as `index` values, for `vector.load` and `tpu.vector_store`.
    fn index_offsets(&mut self, window: &Window) -> Vec<Value> {
        let index_ty: TypeHandle = IndexType::get(self.ctx).into();
        window
            .offsets
            .iter()
            .map(|offset| match *offset {
                ScalarArg::Const(0) => self.zero_index(),
                ScalarArg::Const(c) => {
                    let op = ConstantOp::index(self.ctx, c.into());
                    self.push(op).result(self.ctx)
                }
                ScalarArg::Value(s) => {
                    let op = IndexCastOp::new(self.ctx, s.value, index_ty);
                    self.push(op).result(self.ctx)
                }
            })
            .collect()
    }

    /// Loads what `src` covers: the whole memref or a slice of it.
    pub(crate) fn load_window(&mut self, src: &impl Vmem) -> Result<Tile, KernelError> {
        let access = src.access();
        let (window, ty) = self.window_of(src)?;
        let indices = self.index_offsets(&window);
        let elem = scalar_type(self.ctx, access.dtype);
        let full: TypeHandle = VectorType::get(self.ctx, window.sizes.clone(), elem).into();
        let op = LoadOp::new(self.ctx, access.value, indices, full);
        let mut value = self.push(op).result(self.ctx);
        if window.squeezes() {
            let op = ShapeCastOp::new(self.ctx, value, ty);
            value = self.push(op).result(self.ctx);
        }
        Ok(Tile { value, dtype: access.dtype, ty })
    }

    /// Stores `tile` into what `dst` covers, only where `mask` holds if
    /// given.
    pub(crate) fn store_window(
        &mut self,
        dst: &impl Vmem,
        tile: Tile,
        mask: Option<Mask>,
    ) -> Result<(), KernelError> {
        let access = dst.access();
        let (window, ty) = self.window_of(dst)?;
        if let Some(mask) = mask {
            if window.squeezes() {
                return Err(KernelError::Index(
                    "a masked store cannot drop dimensions with `Ix::at`".to_owned(),
                ));
            }
            if self.dims_of(mask.ty) != self.dims_of(ty) {
                return Err(KernelError::Shape(format!(
                    "mask {:?} and stored tile {:?} differ in shape",
                    self.dims_of(mask.ty),
                    self.dims_of(ty)
                )));
            }
        }
        if ty != tile.ty || tile.dtype != access.dtype {
            return Err(KernelError::StoreMismatch {
                tile: self.describe(tile.ty, tile.dtype),
                reference: self.describe(ty, access.dtype),
            });
        }
        let mut value = tile.value;
        if window.squeezes() {
            let elem = scalar_type(self.ctx, access.dtype);
            let full: TypeHandle = VectorType::get(self.ctx, window.sizes.clone(), elem).into();
            let op = ShapeCastOp::new(self.ctx, value, full);
            value = self.push(op).result(self.ctx);
        }
        let indices = self.index_offsets(&window);
        let op = VectorStoreOp::new(self.ctx, value, access.value, indices, mask.map(|m| m.value));
        self.push(op);
        Ok(())
    }

    /// A zero tile with the shape and type of what `like` covers.
    pub(crate) fn zeros_window(&mut self, like: &impl Vmem) -> Result<Tile, KernelError> {
        let access = like.access();
        if !access.dtype.is_float() {
            return Err(KernelError::UnsupportedDType { op: "zeros_like", dtype: access.dtype });
        }
        let (_, ty) = self.window_of(like)?;
        let op = ConstantOp::float_splat(self.ctx, 0.0, ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, dtype: access.dtype, ty })
    }

    /// `source.at[window]` as a memref value for a DMA, with its type.
    pub(crate) fn memref_view(
        &mut self,
        source: Value,
        memref_ty: TypeHandle,
        index: &[Ix],
    ) -> Result<(Value, TypeHandle), KernelError> {
        let (dims, elem, space) = {
            let ty = memref_ty.deref(self.ctx);
            let Some(memref) = ty.downcast_ref::<MemRefType>() else {
                return Err(KernelError::Index("only memrefs can be sliced".to_owned()));
            };
            (memref.shape().to_vec(), memref.elem(), memref.memory_space())
        };
        let window = resolve(&dims, index)?;
        if window.is_whole(&dims) {
            return Ok((source, memref_ty));
        }
        let offsets: Vec<Value> =
            window.offsets.iter().map(|&offset| self.scalar_value(offset)).collect();
        let sliced: TypeHandle =
            MemRefType::get(self.ctx, window.sizes.clone(), elem, space).into();
        let op = MemRefSliceOp::new(self.ctx, source, offsets, sliced);
        let value = self.push(op).result(self.ctx);
        if !window.squeezes() {
            return Ok((value, sliced));
        }
        let squeezed: TypeHandle = MemRefType::get(self.ctx, window.visible(), elem, space).into();
        let op = MemRefSqueezeOp::new(self.ctx, value, squeezed);
        Ok((self.push(op).result(self.ctx), squeezed))
    }

    /// The HBM side of a DMA, checked against the VMEM buffer it pairs with.
    pub(crate) fn hbm_operand(
        &mut self,
        hbm: &HbmView,
        buffer: &VmemBuffer,
    ) -> Result<Value, KernelError> {
        let (value, ty) = self.memref_view(hbm.base.value, hbm.base.memref_ty, &hbm.index)?;
        self.check_dma_shapes(ty, buffer.memref_ty)?;
        Ok(value)
    }

    pub(crate) fn check_dma_shapes(
        &self,
        hbm: TypeHandle,
        vmem: TypeHandle,
    ) -> Result<(), KernelError> {
        let (a, b) = (hbm.deref(self.ctx), vmem.deref(self.ctx));
        let same = match (a.downcast_ref::<MemRefType>(), b.downcast_ref::<MemRefType>()) {
            (Some(a), Some(b)) => a.shape() == b.shape() && a.elem() == b.elem(),
            _ => false,
        };
        if same {
            Ok(())
        } else {
            Err(KernelError::Shape(
                "a DMA copies between memrefs of the same shape and element type".to_owned(),
            ))
        }
    }

    fn scalar_value(&mut self, arg: ScalarArg) -> Value {
        match arg {
            ScalarArg::Value(s) => s.value,
            ScalarArg::Const(c) => self.constant(c).value,
        }
    }

    /// Streams `src` through VMEM in chunks along its first dimension,
    /// double-buffered: the DMA of chunk `i + 1` runs while `body` works on
    /// chunk `i` (Pallas' manual double buffering with
    /// `make_async_copy(...).start()` / `.wait()`).
    ///
    /// `slots` has shape `[2, rows, ...]` and receives chunks of `rows` rows
    /// of `src`, whose other dimensions must match; `semaphores` holds two
    /// semaphores. `body(k, i, chunk, carry)` runs for each chunk `i` with a
    /// view of the slot holding it, and returns the next carry (as in
    /// [`Self::fori_loop`]). `slots` and `semaphores` come back, idle, with
    /// the last carry.
    pub fn stream_in<C: Carry>(
        &mut self,
        src: impl Into<HbmView>,
        slots: VmemBuffer,
        semaphores: DmaSemaphores,
        init: C,
        body: impl FnOnce(&mut Self, Scalar, &VmemSlice<'_>, C) -> Result<C, KernelError>,
    ) -> Result<(C, VmemBuffer, DmaSemaphores), KernelError> {
        let (src, chunks) = self.chunked_hbm(src.into(), &slots, &semaphores, "stream_in")?;

        self.start_chunk(&src, &slots, &semaphores, ScalarArg::Const(0), ScalarArg::Const(0))?;
        let carry = self.fori_loop(0, chunks, init, |k, i, carry| {
            let slot = k.irem(i, 2);
            let next = k.iadd(i, 1);
            let more = k.compare(next, crate::CmpIPredicate::Slt, chunks);
            k.when(more, |k| {
                let other = k.isub(1, slot);
                k.start_chunk(&src, &slots, &semaphores, next.into(), other.into())
            })?;
            k.wait_chunk(&src, &slots, &semaphores, i, slot)?;
            let chunk = slots.at([Ix::at(slot)]);
            body(k, i, &chunk, carry)
        })?;
        Ok((carry, slots, semaphores))
    }

    /// Streams chunks produced by `body` out to `dst` in HBM, double-buffered:
    /// the DMA of chunk `i` runs while `body` computes chunk `i + 1`, and a
    /// slot is only refilled once the copy that used it has finished.
    ///
    /// `slots` has shape `[2, rows, ...]` and `dst` shape `[n * rows, ...]`;
    /// `semaphores` holds two semaphores. `body(k, i, chunk)` writes chunk
    /// `i` into the view of its slot. Every copy has finished when this
    /// returns the idle `slots` and `semaphores`.
    pub fn stream_out(
        &mut self,
        dst: impl Into<HbmView>,
        slots: VmemBuffer,
        semaphores: DmaSemaphores,
        body: impl FnOnce(&mut Self, Scalar, &VmemSlice<'_>) -> Result<(), KernelError>,
    ) -> Result<(VmemBuffer, DmaSemaphores), KernelError> {
        let (dst, chunks) = self.chunked_hbm(dst.into(), &slots, &semaphores, "stream_out")?;
        self.fori_loop(0, chunks, (), |k, i, ()| {
            let slot = k.irem(i, 2);
            // The slot is free again once the copy of chunk `i - 2` is done.
            let reused = k.compare(i, crate::CmpIPredicate::Sge, 2);
            k.when(reused, |k| {
                let previous = k.isub(i, 2);
                k.finish_chunk_out(&dst, &slots, &semaphores, previous.into(), slot.into())
            })?;
            let chunk = slots.at([Ix::at(slot)]);
            body(k, i, &chunk)?;
            k.start_chunk_out(&dst, &slots, &semaphores, i.into(), slot.into())
        })?;
        for last in i32::max(0, chunks - 2)..chunks {
            let (chunk, slot) = (ScalarArg::Const(last), ScalarArg::Const(last % 2));
            self.finish_chunk_out(&dst, &slots, &semaphores, chunk, slot)?;
        }
        Ok((slots, semaphores))
    }

    /// `dst` cut in chunks matching `slots`, and the number of chunks.
    fn chunked_hbm(
        &mut self,
        dst: HbmView,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        what: &str,
    ) -> Result<(HbmChunks, i32), KernelError> {
        let (value, ty) = self.memref_view(dst.base.value, dst.base.memref_ty, &dst.index)?;
        let slot_dims = self.dims_of(slots.access.tile_ty);
        let dst_dims = match ty.deref(self.ctx).downcast_ref::<MemRefType>() {
            Some(memref) => memref.shape().to_vec(),
            None => Vec::new(),
        };
        let (rows, chunks) = match (slot_dims.as_slice(), dst_dims.as_slice()) {
            ([2, rows, rest @ ..], [total, dst_rest @ ..])
                if rest == dst_rest && *rows > 0 && total % rows == 0 =>
            {
                (*rows, total / rows)
            }
            _ => {
                return Err(KernelError::Shape(format!(
                    "{what} needs slots of shape [2, rows, ...] and a destination of shape \
                     [n * rows, ...]; got slots {slot_dims:?} and destination {dst_dims:?}"
                )));
            }
        };
        if semaphores.len != 2 {
            return Err(KernelError::Shape(format!(
                "{what} needs 2 semaphores, got {}",
                semaphores.len
            )));
        }
        let (rows, chunks) = (
            i32::try_from(rows).map_err(|_| KernelError::Shape("chunk too large".to_owned()))?,
            i32::try_from(chunks).map_err(|_| KernelError::Shape("too many chunks".to_owned()))?,
        );
        Ok((HbmChunks { value, ty, rows }, chunks))
    }

    fn start_chunk_out(
        &mut self,
        dst: &HbmChunks,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        chunk: ScalarArg,
        slot: ScalarArg,
    ) -> Result<(), KernelError> {
        let (rows, buffer, semaphore) = self.chunk_operands(dst, slots, semaphores, chunk, slot)?;
        let op = EnqueueDmaOp::new(self.ctx, buffer, rows, semaphore);
        self.push(op);
        Ok(())
    }

    fn finish_chunk_out(
        &mut self,
        dst: &HbmChunks,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        chunk: ScalarArg,
        slot: ScalarArg,
    ) -> Result<(), KernelError> {
        let (rows, buffer, semaphore) = self.chunk_operands(dst, slots, semaphores, chunk, slot)?;
        let op = WaitDma2Op::new(self.ctx, semaphore, buffer, rows);
        self.push(op);
        Ok(())
    }

    /// DMA operands of chunk `chunk` into slot `slot`: (source rows, slot,
    /// semaphore).
    fn chunk_operands(
        &mut self,
        src: &HbmChunks,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        chunk: ScalarArg,
        slot: ScalarArg,
    ) -> Result<(Value, Value, Value), KernelError> {
        let first_row = match chunk {
            ScalarArg::Const(c) => ScalarArg::Const(c * src.rows),
            ScalarArg::Value(c) => self.imul(c, src.rows).into(),
        };
        let (rows, _) =
            self.memref_view(src.value, src.ty, &[Ix::ds(first_row, src.rows.into())])?;
        let (buffer, _) = self.memref_view(slots.access.value, slots.memref_ty, &[Ix::At(slot)])?;
        let semaphore = self.dma_semaphore_at(semaphores, slot)?;
        Ok((rows, buffer, semaphore))
    }

    fn start_chunk(
        &mut self,
        src: &HbmChunks,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        chunk: ScalarArg,
        slot: ScalarArg,
    ) -> Result<(), KernelError> {
        let (rows, buffer, semaphore) = self.chunk_operands(src, slots, semaphores, chunk, slot)?;
        let op = EnqueueDmaOp::new(self.ctx, rows, buffer, semaphore);
        self.push(op);
        Ok(())
    }

    fn wait_chunk(
        &mut self,
        src: &HbmChunks,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        chunk: Scalar,
        slot: Scalar,
    ) -> Result<(), KernelError> {
        let (rows, buffer, semaphore) =
            self.chunk_operands(src, slots, semaphores, chunk.into(), slot.into())?;
        let op = WaitDma2Op::new(self.ctx, semaphore, rows, buffer);
        self.push(op);
        Ok(())
    }

    /// Semaphore `index` of `semaphores`, as a 0-d memref.
    fn dma_semaphore_at(
        &mut self,
        semaphores: &DmaSemaphores,
        index: ScalarArg,
    ) -> Result<Value, KernelError> {
        let elem: TypeHandle = DmaSemaphoreType::get(self.ctx).into();
        let ty: TypeHandle =
            MemRefType::get(self.ctx, vec![semaphores.len], elem, MemorySpace::SemaphoreMem).into();
        let (value, _) = self.memref_view(semaphores.value, ty, &[Ix::At(index)])?;
        Ok(value)
    }

    /// Semaphore `index` of `semaphores` (`sems.at[index]`).
    pub fn semaphore_at(
        &mut self,
        semaphores: Semaphores,
        index: impl Into<ScalarArg>,
    ) -> Result<Semaphore, KernelError> {
        let elem: TypeHandle = SemaphoreType::get(self.ctx).into();
        let ty: TypeHandle =
            MemRefType::get(self.ctx, vec![semaphores.len], elem, MemorySpace::SemaphoreMem).into();
        let (value, _) = self.memref_view(semaphores.value, ty, &[Ix::At(index.into())])?;
        Ok(Semaphore { value })
    }
}

/// The source of [`KernelBuilder::stream_in`], cut in chunks of `rows`.
struct HbmChunks {
    value: Value,
    ty: TypeHandle,
    rows: i32,
}
