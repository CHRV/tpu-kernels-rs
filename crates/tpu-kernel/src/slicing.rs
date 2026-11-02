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
use mosaic_ir::dialects::memref::DimOp;
use mosaic_ir::dialects::tpu::{
    AssumeMultipleOp, EnqueueDmaOp, MemRefSliceOp, MemRefSqueezeOp, VectorStoreOp, WaitDma2Op,
};
use mosaic_ir::dialects::vector::{LoadOp, ShapeCastOp};
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::Ptr;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::scalar_type;
use mosaic_ir::types::{
    DYNAMIC, DmaSemaphoreType, IndexType, MemRefType, MemorySpace, SemaphoreType, VectorType,
};

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::{
    Carry, DmaSemaphore, DmaSemaphoreGrid, DmaSemaphores, HbmView, Ix, Mask, Scalar, ScalarArg,
    Semaphore, SemaphoreGrid, Semaphores, Tile, Vmem, VmemBuffer, VmemSlice,
};

/// The source of a run-time size.
#[derive(Clone, Copy)]
enum DynSize {
    /// A value of the kernel (`Ix::Dynamic`).
    Value(Scalar),
    /// The whole of dimension `axis` of the sliced memref, which is itself
    /// dynamic: read with `memref.dim`.
    Base(usize),
}

/// An index resolved against a shape.
struct Window {
    offsets: Vec<ScalarArg>,
    /// Size along every dimension, 1 for single positions, [`DYNAMIC`] for
    /// run-time sizes.
    sizes: Vec<i64>,
    /// Where the size of every [`DYNAMIC`] dimension comes from, in order.
    dynamic_sizes: Vec<DynSize>,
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
    let mut window = Window {
        offsets: Vec::new(),
        sizes: Vec::new(),
        dynamic_sizes: Vec::new(),
        kept: Vec::new(),
    };
    for (axis, &dim) in dims.iter().enumerate() {
        let (offset, size, kept) = match index.get(axis).copied().unwrap_or(Ix::All) {
            Ix::All => {
                if dim == DYNAMIC {
                    window.dynamic_sizes.push(DynSize::Base(axis));
                }
                (ScalarArg::Const(0), dim, true)
            }
            Ix::At(position) => (position, 1, false),
            Ix::Range { start, len } => {
                if len <= 0 || (dim != DYNAMIC && len > dim) {
                    return Err(KernelError::Index(format!(
                        "range of {len} along axis {axis} of size {dim}"
                    )));
                }
                (start, len, true)
            }
            Ix::Dynamic { start, len } => {
                window.dynamic_sizes.push(DynSize::Value(len));
                (start, DYNAMIC, true)
            }
        };
        if let ScalarArg::Const(start) = offset
            && (start < 0 || (size != DYNAMIC && dim != DYNAMIC && i64::from(start) + size > dim))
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
        if window.sizes.contains(&DYNAMIC) {
            return Err(KernelError::Index(
                "a window of run-time size only exists in DMA views; cut the ref to a static \
                 size to load or store it"
                    .to_owned(),
            ));
        }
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
        let (value, ty, _) = self.memref_view_sized(source, memref_ty, index)?;
        Ok((value, ty))
    }

    /// Like [`Self::memref_view`], also returning the run-time size of
    /// each dynamic dimension of the view, in order.
    fn memref_view_sized(
        &mut self,
        source: Value,
        memref_ty: TypeHandle,
        index: &[Ix],
    ) -> Result<(Value, TypeHandle, Vec<Scalar>), KernelError> {
        let (dims, elem, space) = {
            let ty = memref_ty.deref(self.ctx);
            let Some(memref) = ty.downcast_ref::<MemRefType>() else {
                return Err(KernelError::Index("only memrefs can be sliced".to_owned()));
            };
            (memref.shape().to_vec(), memref.elem(), memref.memory_space())
        };
        let window = resolve(&dims, index)?;
        let sizes = self.dynamic_scalars(source, &window);
        if window.is_whole(&dims) {
            return Ok((source, memref_ty, sizes));
        }
        let offsets: Vec<Value> =
            window.offsets.iter().map(|&offset| self.scalar_value(offset)).collect();
        let sliced: TypeHandle =
            MemRefType::get(self.ctx, window.sizes.clone(), elem, space).into();
        let operands = sizes.iter().map(|size| size.value).collect();
        let op = MemRefSliceOp::with_dynamic_sizes(self.ctx, source, offsets, operands, sliced);
        let value = self.push(op).result(self.ctx);
        if !window.squeezes() {
            return Ok((value, sliced, sizes));
        }
        let squeezed: TypeHandle = MemRefType::get(self.ctx, window.visible(), elem, space).into();
        let op = MemRefSqueezeOp::new(self.ctx, value, squeezed);
        Ok((self.push(op).result(self.ctx), squeezed, sizes))
    }

    /// The run-time sizes of `window`, reading `memref.dim` of `source`
    /// where a dimension is dynamic in `source` itself.
    fn dynamic_scalars(&mut self, source: Value, window: &Window) -> Vec<Scalar> {
        window
            .dynamic_sizes
            .iter()
            .map(|size| match *size {
                DynSize::Value(size) => size,
                DynSize::Base(axis) => self.memref_dim(source, axis),
            })
            .collect()
    }

    /// `memref.dim` of dimension `axis` of `memref`, as an `i32`.
    fn memref_dim(&mut self, memref: Value, axis: usize) -> Scalar {
        let index_ty: TypeHandle = IndexType::get(self.ctx).into();
        let position = ConstantOp::index(self.ctx, axis as i64);
        let position = self.push(position).result(self.ctx);
        let op = DimOp::new(self.ctx, memref, position, index_ty);
        let size = self.push(op).result(self.ctx);
        let i32_ty = scalar_type(self.ctx, tpu_types::DType::S32);
        let op = IndexCastOp::new(self.ctx, size, i32_ty);
        Scalar { value: self.push(op).result(self.ctx) }
    }

    /// The two sides of a DMA between `hbm` and `buffer`, checked against
    /// each other. Where `hbm` has a dimension of run-time size, the buffer
    /// is cut to the same size from its start.
    pub(crate) fn hbm_operand(
        &mut self,
        hbm: &HbmView,
        buffer: &VmemBuffer,
    ) -> Result<(Value, Value), KernelError> {
        let (value, ty, sizes) =
            self.memref_view_sized(hbm.base.value, hbm.base.memref_ty, &hbm.index)?;
        let visible = self.view_sizes(hbm)?;
        let (vmem, vmem_ty) = if visible.contains(&DYNAMIC) {
            // The buffer is cut to the sizes of the view, from its start.
            let mut runtime = sizes.into_iter();
            let cut: Vec<Ix> = visible
                .iter()
                .map(|&size| match (size == DYNAMIC).then(|| runtime.next()).flatten() {
                    Some(len) => Ix::Dynamic { start: ScalarArg::Const(0), len },
                    None => Ix::All,
                })
                .collect();
            self.memref_view(buffer.access.value, buffer.memref_ty, &cut)?
        } else {
            (buffer.access.value, buffer.memref_ty)
        };
        self.check_dma_shapes(ty, vmem_ty)?;
        Ok((value, vmem))
    }

    /// Whether every dimension of `view` has a size known at build time.
    pub fn has_static_shape(&self, view: &HbmView) -> Result<bool, KernelError> {
        Ok(!self.view_sizes(view)?.contains(&DYNAMIC))
    }

    /// Whether dimension `axis` of `view` (after dropping the dimensions
    /// indexed by [`Ix::At`]) has a run-time size.
    pub fn is_dynamic_dim(&self, view: &HbmView, axis: usize) -> Result<bool, KernelError> {
        Ok(self.view_sizes(view)?.get(axis).ok_or_else(|| axis_error(axis))? == &DYNAMIC)
    }

    /// The size of dimension `axis` of `view` as an `i32`: a constant, or
    /// the run-time size (`memref.dim`, or the size the view was cut to).
    pub fn dim(&mut self, view: &HbmView, axis: usize) -> Result<Scalar, KernelError> {
        let dims = self.memref_dims(view.base.memref_ty)?;
        self.dim_of(view.base.value, &dims, &view.index, axis)
    }

    /// Whether every dimension of what `src` covers has a size known at
    /// build time.
    pub fn vmem_has_static_shape(&self, src: &impl Vmem) -> Result<bool, KernelError> {
        Ok(!self.vmem_sizes(src)?.contains(&DYNAMIC))
    }

    /// Whether dimension `axis` of what `src` covers has a run-time size.
    pub fn vmem_is_dynamic_dim(&self, src: &impl Vmem, axis: usize) -> Result<bool, KernelError> {
        Ok(self.vmem_sizes(src)?.get(axis).ok_or_else(|| axis_error(axis))? == &DYNAMIC)
    }

    /// The size of dimension `axis` of what `src` covers, as an `i32`.
    pub fn vmem_dim(&mut self, src: &impl Vmem, axis: usize) -> Result<Scalar, KernelError> {
        let access = src.access();
        let dims = self.dims_of(access.tile_ty);
        self.dim_of(access.value, &dims, src.index(), axis)
    }

    fn vmem_sizes(&self, src: &impl Vmem) -> Result<Vec<i64>, KernelError> {
        let dims = self.dims_of(src.access().tile_ty);
        Ok(resolve(&dims, src.index())?.visible())
    }

    fn memref_dims(&self, memref_ty: TypeHandle) -> Result<Vec<i64>, KernelError> {
        let ty = memref_ty.deref(self.ctx);
        let Some(memref) = ty.downcast_ref::<MemRefType>() else {
            return Err(KernelError::Index("only memrefs can be sliced".to_owned()));
        };
        Ok(memref.shape().to_vec())
    }

    fn dim_of(
        &mut self,
        source: Value,
        dims: &[i64],
        index: &[Ix],
        axis: usize,
    ) -> Result<Scalar, KernelError> {
        let window = resolve(dims, index)?;
        let visible = window.visible();
        let size = *visible.get(axis).ok_or_else(|| axis_error(axis))?;
        if size != DYNAMIC {
            return Ok(self.constant(size as i32));
        }
        // The run-time sizes in order, matching the dynamic dimensions.
        let position = visible[..axis].iter().filter(|&&size| size == DYNAMIC).count();
        match window.dynamic_sizes.get(position).copied() {
            Some(DynSize::Value(size)) => Ok(size),
            Some(DynSize::Base(base_axis)) => Ok(self.memref_dim(source, base_axis)),
            None => Err(axis_error(axis)),
        }
    }

    /// Sizes of the dimensions `view` shows, [`DYNAMIC`] for run-time ones.
    fn view_sizes(&self, view: &HbmView) -> Result<Vec<i64>, KernelError> {
        let dims = self.memref_dims(view.base.memref_ty)?;
        Ok(resolve(&dims, &view.index)?.visible())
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

    /// Starts streaming `sources` one after the other through `pairs` of
    /// VMEM slots (Pallas' manual double buffering, carried across arrays):
    /// source `j` is cut into chunks of `sources[j].rows` rows along its
    /// first dimension, which go through pair `sources[j].pair` (each pair a
    /// `[2, rows, ...]` buffer, at least as many rows as its sources' chunks,
    /// and two semaphores).
    ///
    /// The copy of the first chunk starts now; each [`Self::stream_next`]
    /// then works on the chunks of the next source while copying the chunk
    /// after, which for its last chunk is the first of the following source.
    /// Whatever the kernel does between two `stream_next` calls overlaps that
    /// copy too. [`Self::finish_stream`] gives the pairs back once every
    /// source was streamed.
    pub fn chunk_stream(
        &mut self,
        pairs: Vec<(VmemBuffer, DmaSemaphores)>,
        sources: Vec<StreamSource>,
    ) -> Result<ChunkStream, KernelError> {
        if sources.is_empty() {
            return Err(KernelError::Shape("a chunk stream needs a source".to_owned()));
        }
        let mut infos = Vec::with_capacity(sources.len());
        for (j, source) in sources.into_iter().enumerate() {
            let (slots, semaphores) = pairs.get(source.pair).ok_or_else(|| {
                KernelError::Shape(format!("source {j} uses pair {}, which is absent", source.pair))
            })?;
            let slot_dims = self.dims_of(slots.access.tile_ty);
            let view_dims = self.view_sizes(&source.view)?;
            let fits = match (slot_dims.as_slice(), view_dims.as_slice()) {
                ([2, slot_rows, rest @ ..], [total, view_rest @ ..]) => {
                    rest == view_rest
                        && source.rows > 0
                        && source.rows <= *slot_rows
                        && total % source.rows == 0
                }
                _ => false,
            };
            if !fits || semaphores.len != 2 {
                return Err(KernelError::Shape(format!(
                    "source {j} ({view_dims:?}, chunks of {} rows) does not fit pair {} \
                     (slots {slot_dims:?}, {} semaphores)",
                    source.rows, source.pair, semaphores.len
                )));
            }
            let rows = i32::try_from(source.rows)
                .map_err(|_| KernelError::Shape("chunk too large".to_owned()))?;
            let chunks = i32::try_from(view_dims[0] / source.rows)
                .map_err(|_| KernelError::Shape("too many chunks".to_owned()))?;
            let (value, ty) = self.memref_view(
                source.view.base.value,
                source.view.base.memref_ty,
                &source.view.index,
            )?;
            let partial = source.rows < slot_dims[1];
            infos.push(StreamedSource { value, ty, rows, chunks, pair: source.pair, partial });
        }
        let block = self.insertion_block();
        let stream =
            ChunkStream { used: vec![0; pairs.len()], pairs, sources: infos, next: 0, block };
        let first = &stream.sources[0];
        let (slots, semaphores) = &stream.pairs[first.pair];
        self.start_streamed(first, slots, semaphores, ScalarArg::Const(0), ScalarArg::Const(0))?;
        self.dmas_in_flight += 1;
        Ok(stream)
    }

    /// Works on every chunk of the next source of `stream`: `body(k, i,
    /// chunk)` gets chunk `i` (a view of the slot holding it, `[rows, ...]`)
    /// while the next chunk is copied. It must be called where the stream
    /// was started, not inside a region (`when`, a loop, `run_scoped`) of
    /// that place.
    pub fn stream_next(
        &mut self,
        stream: &mut ChunkStream,
        body: impl FnOnce(&mut Self, Scalar, &VmemSlice<'_>) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        // A copy started in a region and waited for outside it (or the
        // reverse) would hang when the region does not run.
        if self.insertion_block() != stream.block {
            return Err(KernelError::DmaCrossesRegion);
        }
        let j = stream.next;
        let Some(source) = stream.sources.get(j) else {
            return Err(KernelError::Shape("every source of the stream was streamed".to_owned()));
        };
        let base = stream.used[source.pair];
        let following = stream.sources.get(j + 1);
        // The slot the first chunk of the following source goes to.
        let following_slot = following.map(|f| {
            let used = stream.used[f.pair] + if f.pair == source.pair { source.chunks } else { 0 };
            used % 2
        });
        let (slots, semaphores) = &stream.pairs[source.pair];
        let chunks = source.chunks;
        let pairs = &stream.pairs;
        self.fori_loop(0, chunks, (), |k, i, ()| {
            let shifted = k.iadd(i, base % 2);
            let slot = k.irem(shifted, 2);
            let next = k.iadd(i, 1);
            let more = k.compare(next, crate::CmpIPredicate::Slt, chunks);
            let same = |k: &mut Self| -> Result<(), KernelError> {
                let other = k.isub(1, slot);
                k.start_streamed(source, slots, semaphores, next.into(), other.into())
            };
            match (following, following_slot) {
                (Some(f), Some(f_slot)) => k.when_else(more, same, |k| {
                    let (f_slots, f_semaphores) = &pairs[f.pair];
                    let (chunk, slot) = (ScalarArg::Const(0), ScalarArg::Const(f_slot));
                    k.start_streamed(f, f_slots, f_semaphores, chunk, slot)
                })?,
                _ => k.when(more, same)?,
            }
            let (rows, buffer, semaphore) =
                k.streamed_operands(source, slots, semaphores, i.into(), slot.into())?;
            let op = WaitDma2Op::new(k.ctx, semaphore, rows, buffer);
            k.push(op);
            let chunk = if source.partial {
                slots.at([Ix::at(slot), Ix::ds(0, i64::from(source.rows))])
            } else {
                slots.at([Ix::at(slot)])
            };
            body(k, i, &chunk)
        })?;
        stream.used[source.pair] += chunks;
        stream.next += 1;
        if stream.next == stream.sources.len() {
            // The last chunk was waited for; nothing is in flight any more.
            self.dmas_in_flight -= 1;
        }
        Ok(())
    }

    /// Gives back the pairs of a stream whose every source was streamed.
    pub fn finish_stream(
        &mut self,
        stream: ChunkStream,
    ) -> Result<Vec<(VmemBuffer, DmaSemaphores)>, KernelError> {
        if stream.next != stream.sources.len() {
            return Err(KernelError::Shape(format!(
                "{} of the {} sources of the stream were not streamed",
                stream.sources.len() - stream.next,
                stream.sources.len()
            )));
        }
        Ok(stream.pairs)
    }

    /// DMA operands of chunk `chunk` of `src` into slot `slot`: (source
    /// rows, slot or its first rows, semaphore).
    fn streamed_operands(
        &mut self,
        src: &StreamedSource,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        chunk: ScalarArg,
        slot: ScalarArg,
    ) -> Result<(Value, Value, Value), KernelError> {
        let first_row = match chunk {
            ScalarArg::Const(c) => ScalarArg::Const(c * src.rows),
            ScalarArg::Value(c) => self.imul(c, src.rows).into(),
        };
        let rows = i64::from(src.rows);
        let (source, _) = self.memref_view(src.value, src.ty, &[Ix::ds(first_row, rows)])?;
        let mut index = vec![Ix::At(slot)];
        if src.partial {
            index.push(Ix::ds(0, rows));
        }
        let (buffer, _) = self.memref_view(slots.access.value, slots.memref_ty, &index)?;
        let semaphore = self.dma_semaphore_at(semaphores, slot)?;
        Ok((source, buffer, semaphore))
    }

    fn start_streamed(
        &mut self,
        src: &StreamedSource,
        slots: &VmemBuffer,
        semaphores: &DmaSemaphores,
        chunk: ScalarArg,
        slot: ScalarArg,
    ) -> Result<(), KernelError> {
        let (rows, buffer, semaphore) =
            self.streamed_operands(src, slots, semaphores, chunk, slot)?;
        let op = EnqueueDmaOp::new(self.ctx, rows, buffer, semaphore);
        self.push(op);
        Ok(())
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

impl KernelBuilder<'_> {
    /// Semaphore `indices` of the grid, as a 0-d memref value.
    fn grid_element(
        &mut self,
        value: Value,
        dims: &[i64],
        elem: TypeHandle,
        indices: &[ScalarArg],
    ) -> Result<Value, KernelError> {
        if indices.len() != dims.len() {
            return Err(KernelError::Index(format!(
                "{} indices for a rank {} semaphore grid",
                indices.len(),
                dims.len()
            )));
        }
        let ty: TypeHandle =
            MemRefType::get(self.ctx, dims.to_vec(), elem, MemorySpace::SemaphoreMem).into();
        let index: Vec<Ix> = indices.iter().map(|&i| Ix::At(i)).collect();
        Ok(self.memref_view(value, ty, &index)?.0)
    }

    /// DMA semaphore `indices` of `grid`. Using two copies of the same
    /// semaphore at once is the kernel's responsibility.
    pub fn dma_semaphore_grid_at(
        &mut self,
        grid: &DmaSemaphoreGrid,
        indices: &[ScalarArg],
    ) -> Result<DmaSemaphore, KernelError> {
        let elem: TypeHandle = DmaSemaphoreType::get(self.ctx).into();
        let value = self.grid_element(grid.value, &grid.dims, elem, indices)?;
        Ok(DmaSemaphore { value })
    }

    /// Signalling semaphore `indices` of `grid`.
    pub fn semaphore_grid_at(
        &mut self,
        grid: &SemaphoreGrid,
        indices: &[ScalarArg],
    ) -> Result<Semaphore, KernelError> {
        let elem: TypeHandle = SemaphoreType::get(self.ctx).into();
        let value = self.grid_element(grid.value, &grid.dims, elem, indices)?;
        Ok(Semaphore { value })
    }
}

/// One array of a [`ChunkStream`]: `view` cut into chunks of `rows` rows
/// along its first dimension, streamed through pair `pair`.
#[derive(Clone, Debug)]
pub struct StreamSource {
    /// The array, or a part of it.
    pub view: HbmView,
    /// The pair of slots, an index into the pairs given to
    /// [`KernelBuilder::chunk_stream`].
    pub pair: usize,
    /// Rows per chunk.
    pub rows: i64,
}

impl StreamSource {
    /// `view` in chunks of `rows` rows, through pair `pair`.
    pub fn new(view: impl Into<HbmView>, pair: usize, rows: i64) -> Self {
        Self { view: view.into(), pair, rows }
    }
}

/// HBM arrays streamed through VMEM one after the other, see
/// [`KernelBuilder::chunk_stream`]. It owns its slots and semaphores until
/// [`KernelBuilder::finish_stream`] returns them; a copy is in flight from
/// the start until the last source is streamed.
#[derive(Debug)]
pub struct ChunkStream {
    pairs: Vec<(VmemBuffer, DmaSemaphores)>,
    sources: Vec<StreamedSource>,
    /// Chunks streamed through each pair so far: the parity of the next
    /// slot.
    used: Vec<i32>,
    /// The source the next [`KernelBuilder::stream_next`] works on.
    next: usize,
    /// Where the stream was started: every `stream_next` is recorded there.
    block: Option<Ptr<BasicBlock>>,
}

impl ChunkStream {
    /// Sources not streamed yet.
    pub fn remaining(&self) -> usize {
        self.sources.len() - self.next
    }
}

#[derive(Debug)]
struct StreamedSource {
    value: Value,
    ty: TypeHandle,
    rows: i32,
    chunks: i32,
    pair: usize,
    /// Whether a chunk fills only the first rows of a slot.
    partial: bool,
}

/// The source of [`KernelBuilder::stream_in`], cut in chunks of `rows`.
struct HbmChunks {
    value: Value,
    ty: TypeHandle,
    rows: i32,
}

fn axis_error(axis: usize) -> KernelError {
    KernelError::Index(format!("dimension {axis} is out of range"))
}
