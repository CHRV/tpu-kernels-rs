//! Recording operations in a kernel body.

use mosaic_ir::attributes::{ContractPrecision, DotDimensionNumbersAttr};
use mosaic_ir::dialects::arith::{
    AddFOp, AddIOp, ConstantOp, DivFOp, DivSIOp, MaxSIOp, MaximumFOp, MinSIOp, MinimumFOp, MulFOp,
    MulIOp, SIToFPOp, SubFOp, SubIOp,
};
use mosaic_ir::dialects::scf::{ForOp, IfOp, YieldOp};
use mosaic_ir::dialects::tpu::{EnqueueDmaOp, MatmulOp, WaitDma2Op};
use mosaic_ir::dialects::vector::BroadcastOp;
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::operation::Operation;
use mosaic_ir::pliron::r#type::{TypeHandle, Typed};
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{VectorType, scalar_type};
use tpu_types::DType;

use crate::KernelError;
use crate::scalar::scalar_methods;
use crate::spec::Grid;
use crate::values::{
    Carry, Direction, Dma, DmaSemaphore, HbmView, Pred, Scalar, Tile, Vmem, VmemBuffer,
};

/// Options of [`KernelBuilder::dot_with`] (Kiln's `DotOptions`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DotOptions {
    /// Read the left operand as `[k, m]`.
    pub transpose_lhs: bool,
    /// Read the right operand as `[n, k]`.
    pub transpose_rhs: bool,
    /// MXU precision of `f32` products; `None` lets Mosaic choose.
    pub precision: Option<ContractPrecision>,
}

/// Where the next operation goes.
#[derive(Clone, Copy)]
enum At {
    End(Ptr<BasicBlock>),
    Before(Ptr<Operation>),
}

/// Records operations of the kernel body.
pub struct KernelBuilder<'a> {
    pub(crate) ctx: &'a mut Context,
    entry: Ptr<BasicBlock>,
    at: At,
    grid: Grid,
    grid_ids: Vec<Scalar>,
    zero_index: Option<Value>,
    dmas_in_flight: usize,
}

impl<'a> KernelBuilder<'a> {
    pub(crate) fn new(
        ctx: &'a mut Context,
        entry: Ptr<BasicBlock>,
        grid: Grid,
        grid_ids: Vec<Scalar>,
    ) -> Self {
        Self { ctx, entry, at: At::End(entry), grid, grid_ids, zero_index: None, dmas_in_flight: 0 }
    }

    /// Checks the body left no DMA running.
    pub(crate) fn finish(&self) -> Result<(), KernelError> {
        match self.dmas_in_flight {
            0 => Ok(()),
            n => Err(KernelError::UnawaitedDma(n)),
        }
    }

    pub(crate) fn push<T: Op>(&mut self, op: T) -> T {
        match self.at {
            At::End(block) => op.get_operation().insert_at_back(block, self.ctx),
            At::Before(mark) => op.get_operation().insert_before(self.ctx, mark),
        }
        op
    }

    /// The `index` constant 0, created once at the top of the kernel so it
    /// dominates every use, including uses inside `when` regions.
    pub(crate) fn zero_index(&mut self) -> Value {
        if let Some(zero) = self.zero_index {
            return zero;
        }
        let op = ConstantOp::index(self.ctx, 0);
        op.get_operation().insert_at_front(self.entry, self.ctx);
        let zero = op.result(self.ctx);
        self.zero_index = Some(zero);
        zero
    }

    pub(crate) fn describe(&self, ty: TypeHandle, dtype: DType) -> String {
        let dims: Vec<String> = self.dims_of(ty).iter().map(i64::to_string).collect();
        format!("{}x{dtype}", dims.join("x"))
    }

    pub(crate) fn dims_of(&self, ty: TypeHandle) -> Vec<i64> {
        let ty = ty.deref(self.ctx);
        ty.downcast_ref::<VectorType>().map(|v| v.shape().to_vec()).unwrap_or_default()
    }

    fn grid_axis_error(&self, axis: usize) -> KernelError {
        KernelError::Grid(format!(
            "axis {axis} is out of range for a rank {} grid",
            self.grid.rank()
        ))
    }

    /// Dimensions of `tile`.
    pub fn dims(&self, tile: Tile) -> Vec<i64> {
        self.dims_of(tile.ty)
    }

    // Grid.

    /// Index of the current iteration along `axis` (`pl.program_id`).
    pub fn program_id(&self, axis: usize) -> Result<Scalar, KernelError> {
        self.grid_ids.get(axis).copied().ok_or_else(|| self.grid_axis_error(axis))
    }

    /// Number of iterations along `axis` (`pl.num_programs`), known at build
    /// time.
    pub fn num_programs(&self, axis: usize) -> Result<i64, KernelError> {
        self.grid.bounds.get(axis).copied().ok_or_else(|| self.grid_axis_error(axis))
    }

    // Control flow.

    /// Runs `body` only when `condition` holds (`pl.when`).
    ///
    /// A DMA started inside `body` must also be waited for inside it: a
    /// conditional start followed by an unconditional wait would hang.
    pub fn when(
        &mut self,
        condition: Pred,
        body: impl FnOnce(&mut Self) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        let if_op = IfOp::new(self.ctx, condition.value);
        let if_op = self.push(if_op);
        let then_end = IfOp::terminator(if_op.then_block(self.ctx), self.ctx);
        let saved_at = std::mem::replace(&mut self.at, At::Before(then_end));
        let saved_dmas = self.dmas_in_flight;
        let result = body(self);
        self.at = saved_at;
        result?;
        if self.dmas_in_flight != saved_dmas {
            return Err(KernelError::DmaCrossesRegion);
        }
        Ok(())
    }

    /// Runs `body` for `i` in `lower..upper` (`lax.fori_loop`), carrying
    /// `init` from one iteration to the next; returns the last carry.
    ///
    /// As with [`Self::when`], DMAs started in `body` must be waited for in
    /// the same iteration.
    pub fn fori_loop<C: Carry>(
        &mut self,
        lower: i32,
        upper: i32,
        init: C,
        body: impl FnOnce(&mut Self, Scalar, C) -> Result<C, KernelError>,
    ) -> Result<C, KernelError> {
        let (lower, upper, step) = (self.constant(lower), self.constant(upper), self.constant(1));
        let init_values = init.values();
        let init_types: Vec<TypeHandle> =
            init_values.iter().map(|v| v.get_type(self.ctx)).collect();
        let for_op =
            ForOp::new(self.ctx, lower.value, upper.value, step.value, init_values.clone());
        let for_op = self.push(for_op);
        let block = for_op.body(self.ctx);
        let index = Scalar { value: for_op.induction_var(self.ctx) };
        let carried: Vec<Value> =
            (0..init_values.len()).map(|i| for_op.iter_arg(self.ctx, i)).collect();
        let carried = init.rebuild(&mut carried.into_iter());

        let saved_at = std::mem::replace(&mut self.at, At::End(block));
        let saved_dmas = self.dmas_in_flight;
        let result = body(self, index, carried);
        let next = match result {
            Ok(next) => next,
            Err(e) => {
                self.at = saved_at;
                return Err(e);
            }
        };
        let next_values = next.values();
        let next_types: Vec<TypeHandle> =
            next_values.iter().map(|v| v.get_type(self.ctx)).collect();
        let yield_op = YieldOp::with_values(self.ctx, next_values);
        self.push(yield_op);
        self.at = saved_at;
        if next_types != init_types {
            return Err(KernelError::Shape(
                "fori_loop body must return values of the same types as `init`".to_owned(),
            ));
        }
        if self.dmas_in_flight != saved_dmas {
            return Err(KernelError::DmaCrossesRegion);
        }
        let results: Vec<Value> =
            (0..init_types.len()).map(|i| for_op.result(self.ctx, i)).collect();
        Ok(init.rebuild(&mut results.into_iter()))
    }

    // Tiles.

    /// Loads a whole memref (`x_ref[...]`), or the part a [`crate::VmemSlice`]
    /// covers (`x_ref[index]`).
    pub fn load(&mut self, src: &impl Vmem) -> Result<Tile, KernelError> {
        self.load_window(src)
    }

    /// Stores `tile` into a whole memref (`o_ref[...] = tile`), or into the
    /// part a [`crate::VmemSlice`] covers (`o_ref[index] = tile`).
    pub fn store(&mut self, dst: &impl Vmem, tile: Tile) -> Result<(), KernelError> {
        self.store_window(dst, tile)
    }

    /// A tile of the shape and type of `like`, filled with the scalar
    /// `value` (converted to float for float tiles).
    pub fn broadcast(&mut self, value: Scalar, like: Tile) -> Result<Tile, KernelError> {
        let scalar = match like.dtype {
            DType::S32 => value.value,
            dtype if dtype.is_float() => {
                let elem = scalar_type(self.ctx, dtype);
                let op = SIToFPOp::new(self.ctx, value.value, elem);
                self.push(op).result(self.ctx)
            }
            dtype => return Err(KernelError::UnsupportedDType { op: "broadcast", dtype }),
        };
        let op = BroadcastOp::new(self.ctx, scalar, like.ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, ..like })
    }

    /// A zero tile with the shape and type of a load of `like`.
    pub fn zeros_like(&mut self, like: &impl Vmem) -> Result<Tile, KernelError> {
        self.zeros_window(like)
    }

    /// Matrix product `[m, k] x [k, n] -> [m, n]` on the MXU, accumulated in
    /// `f32`.
    pub fn dot(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.dot_with(lhs, rhs, DotOptions::default())
    }

    /// Matrix product with operands read transposed and a chosen precision
    /// (Kiln's `Dot` with `DotOptions`; `lax.dot_general` in Pallas), e.g.
    /// `q @ k.T` with `transpose_rhs`.
    pub fn dot_with(
        &mut self,
        lhs: Tile,
        rhs: Tile,
        options: DotOptions,
    ) -> Result<Tile, KernelError> {
        let (l, r) = (self.dims_of(lhs.ty), self.dims_of(rhs.ty));
        let (&[l0, l1], &[r0, r1]) = (l.as_slice(), r.as_slice()) else {
            return Err(KernelError::Shape(format!("dot needs 2-D tiles, got {l:?} and {r:?}")));
        };
        let (m, k) = if options.transpose_lhs { (l1, l0) } else { (l0, l1) };
        let (k2, n) = if options.transpose_rhs { (r1, r0) } else { (r0, r1) };
        if k != k2 || lhs.dtype != rhs.dtype {
            return Err(KernelError::TileMismatch {
                op: "dot",
                lhs: self.describe(lhs.ty, lhs.dtype),
                rhs: self.describe(rhs.ty, rhs.dtype),
            });
        }
        if !lhs.dtype.is_float() {
            return Err(KernelError::UnsupportedDType { op: "dot", dtype: lhs.dtype });
        }
        let f32_elem = scalar_type(self.ctx, DType::F32);
        let out_ty: TypeHandle = VectorType::get(self.ctx, vec![m, n], f32_elem).into();
        let acc = ConstantOp::float_splat(self.ctx, 0.0, out_ty);
        let acc = self.push(acc).result(self.ctx);
        let dims = DotDimensionNumbersAttr::matmul_2d_transposed(
            options.transpose_lhs,
            options.transpose_rhs,
        );
        let op = MatmulOp::new(self.ctx, lhs.value, rhs.value, acc, dims);
        if let Some(precision) = options.precision {
            op.set_precision(self.ctx, precision);
        }
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, dtype: DType::F32, ty: out_ty })
    }

    pub(crate) fn check_same(
        &self,
        op: &'static str,
        lhs: Tile,
        rhs: Tile,
    ) -> Result<(), KernelError> {
        if lhs.ty != rhs.ty {
            return Err(KernelError::TileMismatch {
                op,
                lhs: self.describe(lhs.ty, lhs.dtype),
                rhs: self.describe(rhs.ty, rhs.dtype),
            });
        }
        Ok(())
    }

    // DMAs.

    /// Starts copying `src` (an [`crate::HbmRef`] or part of one) into `dst`
    /// (VMEM), which must have its shape. `dst` and `semaphore` are unusable
    /// until [`Self::wait`] returns them.
    pub fn copy_in(
        &mut self,
        src: impl Into<HbmView>,
        dst: VmemBuffer,
        semaphore: DmaSemaphore,
    ) -> Result<Dma, KernelError> {
        let src = self.hbm_operand(&src.into(), &dst)?;
        let op = EnqueueDmaOp::new(self.ctx, src, dst.access.value, semaphore.value);
        self.push(op);
        self.dmas_in_flight += 1;
        Ok(Dma { buffer: dst, semaphore, hbm: src, direction: Direction::HbmToVmem })
    }

    /// Starts copying `src` (VMEM) into `dst` (an [`crate::HbmRef`] or part of
    /// one), which must have its shape. `src` and `semaphore` are unusable
    /// until [`Self::wait`] returns them.
    pub fn copy_out(
        &mut self,
        src: VmemBuffer,
        dst: impl Into<HbmView>,
        semaphore: DmaSemaphore,
    ) -> Result<Dma, KernelError> {
        let dst = self.hbm_operand(&dst.into(), &src)?;
        let op = EnqueueDmaOp::new(self.ctx, src.access.value, dst, semaphore.value);
        self.push(op);
        self.dmas_in_flight += 1;
        Ok(Dma { buffer: src, semaphore, hbm: dst, direction: Direction::VmemToHbm })
    }

    /// Waits for `dma` and gives back its buffer and semaphore.
    pub fn wait(&mut self, dma: Dma) -> (VmemBuffer, DmaSemaphore) {
        let (src, dst) = match dma.direction {
            Direction::HbmToVmem => (dma.hbm, dma.buffer.access.value),
            Direction::VmemToHbm => (dma.buffer.access.value, dma.hbm),
        };
        let op = WaitDma2Op::new(self.ctx, dma.semaphore.value, src, dst);
        self.push(op);
        self.dmas_in_flight -= 1;
        (dma.buffer, dma.semaphore)
    }
}

scalar_methods!(KernelBuilder<'_>);

/// Defines an elementwise tile op: `$float` on float tiles, `$int` on
/// integer tiles (signed only when `$signed_only`).
macro_rules! tile_binary_method {
    ($(#[$doc:meta])* $method:ident, $float:ident, $int:ident, $signed_only:literal) => {
        impl KernelBuilder<'_> {
            $(#[$doc])*
            pub fn $method(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
                self.check_same(stringify!($method), lhs, rhs)?;
                let (a, b) = (lhs.value, rhs.value);
                let value = if lhs.dtype.is_float() {
                    let op = $float::new(self.ctx, a, b);
                    self.push(op).result(self.ctx)
                } else if lhs.dtype.is_signed_integer()
                    || (lhs.dtype.is_integer() && !$signed_only)
                {
                    let op = $int::new(self.ctx, a, b);
                    self.push(op).result(self.ctx)
                } else {
                    return Err(KernelError::UnsupportedDType {
                        op: stringify!($method),
                        dtype: lhs.dtype,
                    });
                };
                Ok(Tile { value, ..lhs })
            }
        }
    };
}

tile_binary_method!(
    /// Elementwise `lhs + rhs` (wrapping for integers).
    add, AddFOp, AddIOp, false
);
tile_binary_method!(
    /// Elementwise `lhs - rhs` (wrapping for integers).
    sub, SubFOp, SubIOp, false
);
tile_binary_method!(
    /// Elementwise `lhs * rhs` (wrapping for integers).
    mul, MulFOp, MulIOp, false
);
tile_binary_method!(
    /// Elementwise `lhs / rhs` (rounding toward zero for signed integers).
    div, DivFOp, DivSIOp, true
);
tile_binary_method!(
    /// Elementwise maximum (NaN-propagating for floats).
    max, MaximumFOp, MaxSIOp, true
);
tile_binary_method!(
    /// Elementwise minimum (NaN-propagating for floats).
    min, MinimumFOp, MinSIOp, true
);
