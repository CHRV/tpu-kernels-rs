//! Recording operations in a kernel body.

use mosaic_ir::attributes::{ContractPrecision, DotDimensionNumbersAttr};
use mosaic_ir::dialects::arith::{
    AddFOp, AddIOp, ConstantOp, DivFOp, DivSIOp, DivUIOp, MaxSIOp, MaximumFOp, MinSIOp, MinimumFOp,
    MulFOp, MulIOp, SIToFPOp, SubFOp, SubIOp,
};
use mosaic_ir::dialects::memref::AllocaOp;
use mosaic_ir::dialects::scf::{ConditionOp, ForOp, IfOp, WhileOp, YieldOp};
use mosaic_ir::dialects::tpu::{EnqueueDmaOp, MatmulOp, RegionOp, SemAllocOp, WaitDma2Op};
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
use crate::scratch::{Scratch, scratch_handle, scratch_type};
use crate::spec::{Grid, ScratchSpec};
use crate::tile_ops::Comparison;
use crate::values::{
    Carry, Direction, Dma, DmaOptions, DmaSemaphore, HbmDma, HbmView, Mask, Pred, Scalar,
    ScalarArg, SmemDma, SmemRef, Tile, Vmem, VmemBuffer, VmemDma,
};

fn check_priority(options: DmaOptions) -> Result<(), KernelError> {
    if matches!(options.priority, 0 | 1) {
        return Ok(());
    }
    Err(KernelError::Operand(format!("DMA priority must be 0 or 1, got {}", options.priority)))
}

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
    pub(crate) dmas_in_flight: usize,
    /// Set by a wait recorded in another block than the start of its DMA.
    /// The wait methods return their buffers, not a `Result` (their callers
    /// across the workspace and the DSLs rely on that), so the error is
    /// reported when the region, or the kernel, is finished; it is never
    /// cleared, so a caller that drops the region's error still fails.
    crossed_region: bool,
    pub(crate) collective_id: Option<u32>,
    pub(crate) communicates: bool,
}

impl<'a> KernelBuilder<'a> {
    pub(crate) fn new(
        ctx: &'a mut Context,
        entry: Ptr<BasicBlock>,
        grid: Grid,
        grid_ids: Vec<Scalar>,
    ) -> Self {
        Self {
            ctx,
            entry,
            at: At::End(entry),
            grid,
            grid_ids,
            zero_index: None,
            dmas_in_flight: 0,
            crossed_region: false,
            collective_id: None,
            communicates: false,
        }
    }

    /// Checks the body waited for every DMA where it started it, and left
    /// none running.
    pub(crate) fn finish(&self) -> Result<(), KernelError> {
        if self.crossed_region {
            return Err(KernelError::DmaCrossesRegion);
        }
        match self.dmas_in_flight {
            0 => Ok(()),
            n => Err(KernelError::UnawaitedDma(n)),
        }
    }

    /// Inserts an already built operation; returns its first result.
    pub(crate) fn push_operation(&mut self, op: Ptr<Operation>) -> Value {
        match self.at {
            At::End(block) => op.insert_at_back(block, self.ctx),
            At::Before(mark) => op.insert_before(self.ctx, mark),
        }
        op.deref(self.ctx).get_result(0)
    }

    /// The block operations are recorded into: the kernel's, or the one of
    /// the region being built.
    pub(crate) fn insertion_block(&self) -> Option<Ptr<BasicBlock>> {
        match self.at {
            At::End(block) => Some(block),
            At::Before(mark) => mark.deref(self.ctx).get_parent_block(),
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

    /// Element type of a VMEM ref or buffer (for a slice, of its buffer).
    pub fn vmem_dtype(&self, x: &impl Vmem) -> DType {
        x.access().dtype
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

    /// Records `body` at `at`, then puts the insertion point back. A DMA
    /// started in `body` must be waited for in it, and a DMA started outside
    /// must not be waited for in it (see [`Self::check_wait_region`]); the
    /// count catches DMAs left running, the blocks a DMA swapped for another.
    fn in_region<R>(
        &mut self,
        at: At,
        body: impl FnOnce(&mut Self) -> Result<R, KernelError>,
    ) -> Result<R, KernelError> {
        let saved_at = std::mem::replace(&mut self.at, at);
        let saved_dmas = self.dmas_in_flight;
        let result = body(self);
        self.at = saved_at;
        let value = result?;
        if self.crossed_region || self.dmas_in_flight != saved_dmas {
            return Err(KernelError::DmaCrossesRegion);
        }
        Ok(value)
    }

    /// Ends the block being recorded with an `scf.yield` of `values`;
    /// refuses them, with `mismatch`, unless they have the types `expected`.
    fn yield_values(
        &mut self,
        values: Vec<Value>,
        expected: &[TypeHandle],
        mismatch: &str,
    ) -> Result<(), KernelError> {
        let types: Vec<TypeHandle> = values.iter().map(|v| v.get_type(self.ctx)).collect();
        let yield_op = YieldOp::with_values(self.ctx, values);
        self.push(yield_op);
        if types != expected {
            return Err(KernelError::Shape(mismatch.to_owned()));
        }
        Ok(())
    }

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
        self.in_region(At::Before(then_end), body)
    }

    /// Runs `then` when `condition` holds and `otherwise` when it does not
    /// (`pl.when` twice, or `lax.cond` without results).
    pub fn when_else(
        &mut self,
        condition: Pred,
        then: impl FnOnce(&mut Self) -> Result<(), KernelError>,
        otherwise: impl FnOnce(&mut Self) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        self.cond(condition, (), then, otherwise)
    }

    /// `then` when `condition` holds, `otherwise` when it does not
    /// (`lax.cond`); both return values of the types of `like` (a `Tile`, a
    /// `Scalar`, or tuples of them) and the result is the one that ran.
    pub fn cond<C: Carry>(
        &mut self,
        condition: Pred,
        like: C,
        then: impl FnOnce(&mut Self) -> Result<C, KernelError>,
        otherwise: impl FnOnce(&mut Self) -> Result<C, KernelError>,
    ) -> Result<C, KernelError> {
        let like_values = like.values();
        let result_types: Vec<TypeHandle> =
            like_values.iter().map(|v| v.get_type(self.ctx)).collect();
        let if_op = IfOp::with_results(self.ctx, condition.value, result_types.clone());
        let if_op = self.push(if_op);
        let (then_block, else_block) = (if_op.then_block(self.ctx), if_op.else_block(self.ctx));
        self.run_branch(then_block, &result_types, then)?;
        self.run_branch(else_block, &result_types, otherwise)?;
        let results: Vec<Value> =
            (0..like_values.len()).map(|i| if_op.result(self.ctx, i)).collect();
        Ok(like.rebuild(&mut results.into_iter()))
    }

    /// Like [`Self::cond`], with the result types those of the values `then`
    /// returns, for results that have no value to serve as `like` before the
    /// branches run.
    pub fn cond_inferred<C: Carry>(
        &mut self,
        condition: Pred,
        then: impl FnOnce(&mut Self) -> Result<C, KernelError>,
        otherwise: impl FnOnce(&mut Self) -> Result<C, KernelError>,
    ) -> Result<C, KernelError> {
        // `scf.if` needs its result types when it is created, so both arms
        // are recorded in blocks of their own first, then moved into it.
        let then_block = BasicBlock::new(self.ctx, None, vec![]);
        let else_block = BasicBlock::new(self.ctx, None, vec![]);
        let template = self.record_arm(then_block, then)?;
        let result_types: Vec<TypeHandle> =
            template.values().iter().map(|v| v.get_type(self.ctx)).collect();
        let other = self.record_arm(else_block, otherwise)?;
        let other_types: Vec<TypeHandle> =
            other.values().iter().map(|v| v.get_type(self.ctx)).collect();
        if other_types != result_types {
            return Err(KernelError::Shape(
                "both branches of a conditional must return values of the same types".to_owned(),
            ));
        }
        let count = result_types.len();
        let if_op =
            IfOp::with_blocks(self.ctx, condition.value, result_types, then_block, else_block);
        let if_op = self.push(if_op);
        let results: Vec<Value> = (0..count).map(|i| if_op.result(self.ctx, i)).collect();
        Ok(template.rebuild(&mut results.into_iter()))
    }

    /// Records `body` at the end of `block`, then an `scf.yield` of the
    /// values it returns.
    fn record_arm<C: Carry>(
        &mut self,
        block: Ptr<BasicBlock>,
        body: impl FnOnce(&mut Self) -> Result<C, KernelError>,
    ) -> Result<C, KernelError> {
        self.in_region(At::End(block), |k| {
            let values = body(k)?;
            let yield_op = YieldOp::with_values(k.ctx, values.values());
            k.push(yield_op);
            Ok(values)
        })
    }

    /// Runs `body` with scratch buffers that live only during it
    /// (`pl.run_scoped`), allocated from `specs` in order.
    ///
    /// As with [`Self::when`], DMAs started in `body` must be waited for in it.
    pub fn run_scoped(
        &mut self,
        specs: &[ScratchSpec],
        body: impl FnOnce(&mut Self, &mut Scratch) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        let region = RegionOp::new(self.ctx);
        let region = self.push(region);
        let end = region.terminator(self.ctx);
        self.in_region(At::Before(end), |k| {
            let mut items = Vec::with_capacity(specs.len());
            for spec in specs {
                let ty = scratch_type(k.ctx, spec);
                let value = match spec {
                    ScratchSpec::Vmem(_) | ScratchSpec::Smem(_) => {
                        let op = AllocaOp::new(k.ctx, ty);
                        k.push(op).result(k.ctx)
                    }
                    _ => {
                        let op = SemAllocOp::new(k.ctx, ty);
                        k.push(op).result(k.ctx)
                    }
                };
                items.push(Some(scratch_handle(k.ctx, spec, value)));
            }
            body(k, &mut Scratch { items })
        })
    }

    /// Records one arm of [`Self::cond`] in `block`, ending with a yield of
    /// the values `body` returns, which must have types `expected`.
    fn run_branch<C: Carry>(
        &mut self,
        block: Ptr<BasicBlock>,
        expected: &[TypeHandle],
        body: impl FnOnce(&mut Self) -> Result<C, KernelError>,
    ) -> Result<(), KernelError> {
        self.in_region(At::End(block), |k| {
            let values = body(k)?.values();
            k.yield_values(
                values,
                expected,
                "both branches of `cond` must return values of the types of `like`",
            )
        })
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
        self.fori_loop_step(lower, upper, 1, init, body)
    }

    /// Like [`Self::fori_loop`], with `i` advancing by `step`, which must be
    /// positive.
    pub fn fori_loop_step<C: Carry>(
        &mut self,
        lower: i32,
        upper: i32,
        step: i32,
        init: C,
        body: impl FnOnce(&mut Self, Scalar, C) -> Result<C, KernelError>,
    ) -> Result<C, KernelError> {
        self.fori_loop_dynamic(lower, upper, step, init, body)
    }

    /// Like [`Self::fori_loop_step`], with bounds and step that can be
    /// run-time values, such as [`Self::dim`] of a dynamic array. A constant
    /// step must be positive; a step that is a value is the kernel's
    /// responsibility.
    pub fn fori_loop_dynamic<C: Carry>(
        &mut self,
        lower: impl Into<ScalarArg>,
        upper: impl Into<ScalarArg>,
        step: impl Into<ScalarArg>,
        init: C,
        body: impl FnOnce(&mut Self, Scalar, C) -> Result<C, KernelError>,
    ) -> Result<C, KernelError> {
        let step = step.into();
        if let ScalarArg::Const(step) = step
            && step <= 0
        {
            return Err(KernelError::Grid(format!("a loop step must be positive, got {step}")));
        }
        let (lower, upper, step) = (self.scalar(lower), self.scalar(upper), self.scalar(step));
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
        self.in_region(At::End(block), |k| {
            let next = body(k, index, carried)?;
            k.yield_values(
                next.values(),
                &init_types,
                "fori_loop body must return values of the same types as `init`",
            )
        })?;
        let results: Vec<Value> =
            (0..init_types.len()).map(|i| for_op.result(self.ctx, i)).collect();
        Ok(init.rebuild(&mut results.into_iter()))
    }

    /// Runs `body` as long as `condition` holds (`lax.while_loop`,
    /// `scf.while`), carrying `init` from one iteration to the next; returns
    /// the carry for which `condition` first fails.
    ///
    /// `condition` sees the carry before each iteration and cannot start a
    /// DMA; as with [`Self::fori_loop`], DMAs started in `body` must be waited
    /// for in the same iteration.
    pub fn while_loop<C: Carry>(
        &mut self,
        init: C,
        condition: impl FnOnce(&mut Self, C) -> Result<Pred, KernelError>,
        body: impl FnOnce(&mut Self, C) -> Result<C, KernelError>,
    ) -> Result<C, KernelError> {
        let init_values = init.values();
        let init_types: Vec<TypeHandle> =
            init_values.iter().map(|v| v.get_type(self.ctx)).collect();
        let count = init_values.len();
        let while_op = WhileOp::new(self.ctx, init_values);
        let while_op = self.push(while_op);
        let arguments = |ctx: &Context, block: Ptr<BasicBlock>| -> Vec<Value> {
            (0..count).map(|i| block.deref(ctx).get_argument(i)).collect()
        };
        let (before, after) = (while_op.before(self.ctx), while_op.after(self.ctx));
        self.in_region(At::End(before), |k| {
            let saved_dmas = k.dmas_in_flight;
            let current = init.rebuild(&mut arguments(k.ctx, before).into_iter());
            let test = condition(k, current)?;
            if k.dmas_in_flight != saved_dmas {
                return Err(KernelError::DmaCrossesRegion);
            }
            let values = arguments(k.ctx, before);
            let condition_op = ConditionOp::new(k.ctx, test.value, values);
            k.push(condition_op);
            k.at = At::End(after);
            let current = init.rebuild(&mut arguments(k.ctx, after).into_iter());
            let next = body(k, current)?;
            k.yield_values(
                next.values(),
                &init_types,
                "while_loop body must return values of the same types as `init`",
            )
        })?;
        let results: Vec<Value> = (0..count).map(|i| while_op.result(self.ctx, i)).collect();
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
        self.store_window(dst, tile, None)
    }

    /// Stores `tile` where `mask` holds and leaves the other elements of
    /// `dst` as they were (`pltpu.store(o_ref, tile, mask=mask)`).
    pub fn store_masked(
        &mut self,
        dst: &impl Vmem,
        tile: Tile,
        mask: Mask,
    ) -> Result<(), KernelError> {
        self.store_window(dst, tile, Some(mask))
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
    /// `f32` (`s32` for `s8` operands).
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
        // Floats accumulate in `f32`, `s8` in `s32`.
        let accumulator = if lhs.dtype.is_float() {
            DType::F32
        } else if lhs.dtype == DType::S8 {
            DType::S32
        } else {
            return Err(KernelError::UnsupportedDType { op: "dot", dtype: lhs.dtype });
        };
        let elem = scalar_type(self.ctx, accumulator);
        let out_ty: TypeHandle = VectorType::get(self.ctx, vec![m, n], elem).into();
        let acc = if accumulator == DType::F32 {
            ConstantOp::float_splat(self.ctx, 0.0, out_ty)
        } else {
            ConstantOp::int_splat(self.ctx, 0, out_ty)
        };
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
        Ok(Tile { value, dtype: accumulator, ty: out_ty })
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

    /// Records `op`, the start of a DMA that a later wait must end; returns
    /// the block it was recorded in, which the DMA's handle keeps for
    /// [`Self::check_wait_region`].
    pub(crate) fn start_dma(&mut self, op: EnqueueDmaOp) -> Option<Ptr<BasicBlock>> {
        self.push(op);
        self.dmas_in_flight += 1;
        self.insertion_block()
    }

    /// Notes a wait recorded elsewhere than in `started`, the block of its
    /// DMA's start, as an error for the enclosing region and the kernel.
    ///
    /// Counting DMAs per region is not enough: a body can capture a DMA
    /// started outside, wait for it and start another (as hand-written
    /// double buffering does), and the count stays the same. The blocks must
    /// be the same, not merely nested: a wait in a `when`, a loop or a branch
    /// inside the start's block runs zero times or several times for one
    /// start, and a wait outside the start's region runs whether or not the
    /// start did. `run_scoped` runs its body once, but it is a block of its
    /// own too, as for [`Self::stream_next`]: its scratch ends with it, and a
    /// single rule is easier to keep. Streams and pipelines, which start and
    /// wait inside one loop body, are the supported way to overlap copies
    /// across iterations.
    pub(crate) fn check_wait_region(&mut self, started: Option<Ptr<BasicBlock>>) {
        if self.insertion_block() != started {
            self.crossed_region = true;
        }
    }

    /// Records the wait of the DMA `src -> dst` that signals `semaphore`,
    /// started in block `started`.
    pub(crate) fn wait_dma(
        &mut self,
        started: Option<Ptr<BasicBlock>>,
        semaphore: Value,
        src: Value,
        dst: Value,
    ) {
        self.check_wait_region(started);
        let op = WaitDma2Op::new(self.ctx, semaphore, src, dst);
        self.push(op);
        self.dmas_in_flight -= 1;
    }

    /// Starts copying `src` (an [`crate::HbmRef`] or part of one) into `dst`
    /// (VMEM), which must have its shape. `dst` and `semaphore` are unusable
    /// until [`Self::wait`] returns them.
    pub fn copy_in(
        &mut self,
        src: impl Into<HbmView>,
        dst: VmemBuffer,
        semaphore: DmaSemaphore,
    ) -> Result<Dma, KernelError> {
        self.copy_in_with(src, dst, semaphore, DmaOptions::default())
    }

    /// [`Self::copy_in`] with `options`.
    pub fn copy_in_with(
        &mut self,
        src: impl Into<HbmView>,
        dst: VmemBuffer,
        semaphore: DmaSemaphore,
        options: DmaOptions,
    ) -> Result<Dma, KernelError> {
        check_priority(options)?;
        let (src, vmem) = self.hbm_operand(&src.into(), &dst)?;
        let op =
            EnqueueDmaOp::with_priority(self.ctx, src, vmem, semaphore.value, options.priority);
        let block = self.start_dma(op);
        Ok(Dma { buffer: dst, semaphore, hbm: src, vmem, direction: Direction::HbmToVmem, block })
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
        self.copy_out_with(src, dst, semaphore, DmaOptions::default())
    }

    /// [`Self::copy_out`] with `options`.
    pub fn copy_out_with(
        &mut self,
        src: VmemBuffer,
        dst: impl Into<HbmView>,
        semaphore: DmaSemaphore,
        options: DmaOptions,
    ) -> Result<Dma, KernelError> {
        check_priority(options)?;
        let (dst, vmem) = self.hbm_operand(&dst.into(), &src)?;
        let op =
            EnqueueDmaOp::with_priority(self.ctx, vmem, dst, semaphore.value, options.priority);
        let block = self.start_dma(op);
        Ok(Dma { buffer: src, semaphore, hbm: dst, vmem, direction: Direction::VmemToHbm, block })
    }

    /// Starts copying one HBM view into another of the same shape, without
    /// going through VMEM. `semaphore` is unusable until [`Self::wait_hbm`]
    /// returns it. Where both views have run-time sizes, they must be equal.
    pub fn copy_hbm(
        &mut self,
        src: impl Into<HbmView>,
        dst: impl Into<HbmView>,
        semaphore: DmaSemaphore,
    ) -> Result<HbmDma, KernelError> {
        self.copy_hbm_with(src, dst, semaphore, DmaOptions::default())
    }

    /// [`Self::copy_hbm`] with `options`.
    pub fn copy_hbm_with(
        &mut self,
        src: impl Into<HbmView>,
        dst: impl Into<HbmView>,
        semaphore: DmaSemaphore,
        options: DmaOptions,
    ) -> Result<HbmDma, KernelError> {
        check_priority(options)?;
        let (src, dst) = (src.into(), dst.into());
        let (src, src_ty) = self.memref_view(src.base.value, src.base.memref_ty, &src.index)?;
        let (dst, dst_ty) = self.memref_view(dst.base.value, dst.base.memref_ty, &dst.index)?;
        self.check_dma_shapes(src_ty, dst_ty)?;
        let op = EnqueueDmaOp::with_priority(self.ctx, src, dst, semaphore.value, options.priority);
        let block = self.start_dma(op);
        Ok(HbmDma { semaphore, src, dst, block })
    }

    /// Starts copying the VMEM buffer `src` into `dst`, which must have its
    /// shape. Both are unusable until [`Self::wait_vmem`] returns them.
    pub fn copy_vmem(
        &mut self,
        src: VmemBuffer,
        dst: VmemBuffer,
        semaphore: DmaSemaphore,
    ) -> Result<VmemDma, KernelError> {
        self.check_dma_shapes(src.memref_ty, dst.memref_ty)?;
        let op = EnqueueDmaOp::new(self.ctx, src.access.value, dst.access.value, semaphore.value);
        let block = self.start_dma(op);
        Ok(VmemDma { src, dst, semaphore, block })
    }

    /// Waits for `dma` and gives back its buffers (source, destination) and
    /// semaphore.
    pub fn wait_vmem(&mut self, dma: VmemDma) -> (VmemBuffer, VmemBuffer, DmaSemaphore) {
        self.wait_dma(dma.block, dma.semaphore.value, dma.src.access.value, dma.dst.access.value);
        (dma.src, dma.dst, dma.semaphore)
    }

    /// Starts copying the VMEM buffer `src` into the SMEM array `dst`, which
    /// must have its shape. `src` is unusable until [`Self::wait_smem`]
    /// returns it.
    pub fn copy_to_smem(
        &mut self,
        src: VmemBuffer,
        dst: &SmemRef,
        semaphore: DmaSemaphore,
    ) -> Result<SmemDma, KernelError> {
        self.check_dma_shapes(src.memref_ty, dst.memref_ty)?;
        let op = EnqueueDmaOp::new(self.ctx, src.access.value, dst.value, semaphore.value);
        let block = self.start_dma(op);
        Ok(SmemDma { buffer: src, semaphore, smem: *dst, to_smem: true, block })
    }

    /// Starts copying the SMEM array `src` into the VMEM buffer `dst`, which
    /// must have its shape. `dst` is unusable until [`Self::wait_smem`]
    /// returns it.
    pub fn copy_from_smem(
        &mut self,
        src: &SmemRef,
        dst: VmemBuffer,
        semaphore: DmaSemaphore,
    ) -> Result<SmemDma, KernelError> {
        self.check_dma_shapes(src.memref_ty, dst.memref_ty)?;
        let op = EnqueueDmaOp::new(self.ctx, src.value, dst.access.value, semaphore.value);
        let block = self.start_dma(op);
        Ok(SmemDma { buffer: dst, semaphore, smem: *src, to_smem: false, block })
    }

    /// Waits for `dma` and gives back its buffer and semaphore.
    pub fn wait_smem(&mut self, dma: SmemDma) -> (VmemBuffer, DmaSemaphore) {
        let (src, dst) = if dma.to_smem {
            (dma.buffer.access.value, dma.smem.value)
        } else {
            (dma.smem.value, dma.buffer.access.value)
        };
        self.wait_dma(dma.block, dma.semaphore.value, src, dst);
        (dma.buffer, dma.semaphore)
    }

    /// Waits for `dma` and gives back its semaphore.
    pub fn wait_hbm(&mut self, dma: HbmDma) -> DmaSemaphore {
        self.wait_dma(dma.block, dma.semaphore.value, dma.src, dma.dst);
        dma.semaphore
    }

    /// Waits for `dma` and gives back its buffer and semaphore.
    ///
    /// As every wait, it must be recorded in the region (`when`, a branch, a
    /// loop body, `run_scoped`) that started the DMA, not in one nested in it
    /// nor outside it; otherwise the region and the kernel fail with
    /// [`KernelError::DmaCrossesRegion`].
    pub fn wait(&mut self, dma: Dma) -> (VmemBuffer, DmaSemaphore) {
        let (src, dst) = match dma.direction {
            Direction::HbmToVmem => (dma.hbm, dma.vmem),
            Direction::VmemToHbm => (dma.vmem, dma.hbm),
        };
        self.wait_dma(dma.block, dma.semaphore.value, src, dst);
        (dma.buffer, dma.semaphore)
    }
}

scalar_methods!(KernelBuilder<'_>);

/// Defines an elementwise tile op: `$float` on float tiles, `$int` on
/// signed integer tiles and `$uint` on unsigned ones.
macro_rules! tile_binary_method {
    ($(#[$doc:meta])* $method:ident, $float:ident, $int:ident, $uint:ident) => {
        impl KernelBuilder<'_> {
            $(#[$doc])*
            pub fn $method(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
                self.check_same(stringify!($method), lhs, rhs)?;
                let (a, b) = (lhs.value, rhs.value);
                let value = if lhs.dtype.is_float() {
                    let op = $float::new(self.ctx, a, b);
                    self.push(op).result(self.ctx)
                } else if lhs.dtype.is_signed_integer() {
                    let op = $int::new(self.ctx, a, b);
                    self.push(op).result(self.ctx)
                } else if lhs.dtype.is_integer() {
                    let op = $uint::new(self.ctx, a, b);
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
    add, AddFOp, AddIOp, AddIOp
);
tile_binary_method!(
    /// Elementwise `lhs - rhs` (wrapping for integers).
    sub, SubFOp, SubIOp, SubIOp
);
tile_binary_method!(
    /// Elementwise `lhs * rhs` (wrapping for integers).
    mul, MulFOp, MulIOp, MulIOp
);
tile_binary_method!(
    /// Elementwise `lhs / rhs` (rounding toward zero for signed integers).
    div, DivFOp, DivSIOp, DivUIOp
);

impl KernelBuilder<'_> {
    /// Elementwise maximum (NaN-propagating for floats).
    pub fn max(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.extremum("max", lhs, rhs, Comparison::Gt)
    }

    /// Elementwise minimum (NaN-propagating for floats).
    pub fn min(&mut self, lhs: Tile, rhs: Tile) -> Result<Tile, KernelError> {
        self.extremum("min", lhs, rhs, Comparison::Lt)
    }

    fn extremum(
        &mut self,
        name: &'static str,
        lhs: Tile,
        rhs: Tile,
        wins: Comparison,
    ) -> Result<Tile, KernelError> {
        self.check_same(name, lhs, rhs)?;
        let (a, b) = (lhs.value, rhs.value);
        let value = if lhs.dtype.is_float() {
            let op = match wins {
                Comparison::Gt => MaximumFOp::new(self.ctx, a, b).get_operation(),
                _ => MinimumFOp::new(self.ctx, a, b).get_operation(),
            };
            self.push_operation(op)
        } else if lhs.dtype.is_signed_integer() {
            let op = match wins {
                Comparison::Gt => MaxSIOp::new(self.ctx, a, b).get_operation(),
                _ => MinSIOp::new(self.ctx, a, b).get_operation(),
            };
            self.push_operation(op)
        } else if lhs.dtype.is_integer() {
            // libtpu cannot legalize `arith.maxui` / `arith.minui`, and
            // canonicalizes a compare-and-select back into them. Flipping
            // the sign bit maps unsigned order onto signed order.
            let flip = self.splat(2f64.powi(lhs.dtype.bit_width() as i32 - 1), lhs)?;
            let (a, b) = (self.bit_xor(lhs, flip)?, self.bit_xor(rhs, flip)?);
            let op = match wins {
                Comparison::Gt => MaxSIOp::new(self.ctx, a.value, b.value).get_operation(),
                _ => MinSIOp::new(self.ctx, a.value, b.value).get_operation(),
            };
            let picked = Tile { value: self.push_operation(op), ..lhs };
            return self.bit_xor(picked, flip);
        } else {
            return Err(KernelError::UnsupportedDType { op: name, dtype: lhs.dtype });
        };
        Ok(Tile { value, ..lhs })
    }
}
