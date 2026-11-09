//! Byte-for-byte comparison with Mosaic bodies produced by JAX/Pallas, for
//! shape and bit operations, `else` branches, scratch semaphores, SMEM and
//! scalar prefetch, masked stores and `run_scoped` (see `golden.rs`).

mod common;

use common::*;
use mosaic_ir::attr_names;
use mosaic_ir::attributes::{
    DenseArrayAttr, DimensionSemantics, PipelineMode, PipelineModeAttr, SymbolRefAttr, TypedIntAttr,
};
use mosaic_ir::dialects::arith::{
    AddFOp, AddIOp, AndIOp, CmpIOp, CmpIPredicate, ConstantOp, DivUIOp, ExtUIOp, MaxUIOp, MulFOp,
    MulIOp, OrIOp, RemSIOp, RemUIOp, SIToFPOp, SelectOp, ShLIOp, ShRSIOp, ShRUIOp, SubFOp, SubIOp,
    XOrIOp,
};
use mosaic_ir::dialects::func::{FuncOp, ReturnOp};
use mosaic_ir::dialects::math::{Exp2Op, LogOp};
use mosaic_ir::dialects::memref::{AllocaOp, LoadOp as MemRefLoadOp, StoreOp as MemRefStoreOp};
use mosaic_ir::dialects::scf::{ConditionOp, ForOp, IfOp, WhileOp, YieldOp};
use mosaic_ir::dialects::set_attr;
use mosaic_ir::dialects::tpu::{
    AssumeMultipleOp, BitcastOp, DynamicGatherOp, DynamicRotateOp, EnqueueDmaOp, IotaOp,
    ReciprocalOp, RegionOp, SemAllocOp, SemBarrierOp, SemReadOp, SemSignalOp, SemWaitOp,
    TransposeOp, VectorStoreOp, WaitDma2Op,
};
use mosaic_ir::dialects::vector::{ExtractOp, ExtractStridedSliceOp, LoadOp, ShapeCastOp};
use mosaic_ir::pliron::attribute::AttrObj;
use mosaic_ir::pliron::builtin::attributes::{DictAttr, VecAttr};
use mosaic_ir::pliron::builtin::op_interfaces::SingleBlockRegionInterface;
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::builtin::types::{FP32Type, FunctionType, IntegerType, Signedness};
use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{DmaSemaphoreType, IndexType, MemRefType, MemorySpace, SemaphoreType};

fn f32_ty(ctx: &Context) -> TypeHandle {
    FP32Type::get(ctx).into()
}

fn i1_ty(ctx: &Context) -> TypeHandle {
    IntegerType::get(ctx, 1, Signedness::Signless).into()
}

/// `store` for a rank-3 memref, which needs three index zeros.
fn store_3d(ctx: &mut Context, at: At, memref: Value, value: Value, vector: TypeHandle) {
    let idx: Vec<Value> = (0..3).map(|_| index_const(ctx, at, 0)).collect();
    let dead = LoadOp::new(ctx, memref, idx.clone(), vector);
    put(ctx, at, dead);
    let op = VectorStoreOp::new(ctx, value, memref, idx, None);
    put(ctx, at, op);
}

/// `x.T`, `x[0:8, 0:128].reshape(2, 4, 128)`, a sum of two static windows,
/// `pltpu.roll(x, 3, 1)` and `1.0 / x`, on `f32[128, 256]`.
fn pallas_tile_shapes_module(ctx: &mut Context) -> ModuleOp {
    let f32 = f32_ty(ctx);
    let input = vmem_ty(ctx, &[128, 256], f32);
    let outputs = vec![
        vmem_ty(ctx, &[256, 128], f32),
        vmem_ty(ctx, &[2, 4, 128], f32),
        vmem_ty(ctx, &[8, 128], f32),
        vmem_ty(ctx, &[128, 256], f32),
        vmem_ty(ctx, &[128, 256], f32),
    ];
    let wide = vector_ty(ctx, &[128, 256], f32);
    let transposed = vector_ty(ctx, &[256, 128], f32);
    let window = vector_ty(ctx, &[8, 128], f32);
    let cube = vector_ty(ctx, &[2, 4, 128], f32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let mut args = vec![input];
    args.extend(outputs);
    let (func, at) = kernel_fn(ctx, &module, "tile_shapes_kernel", args, vec![]);
    let arg = |ctx: &Context, i| func.argument(ctx, i);

    let x = load(ctx, at, arg(ctx, 0), wide);
    let t = emit(ctx, at, |c| TransposeOp::new(c, x, vec![1, 0], transposed));
    store(ctx, at, arg(ctx, 1), t, transposed);

    let top = emit(ctx, at, |c| ExtractStridedSliceOp::new(c, x, vec![0, 0], vec![8, 128], window));
    let cube_value = emit(ctx, at, |c| ShapeCastOp::new(c, top, cube));
    store_3d(ctx, at, arg(ctx, 2), cube_value, cube);

    let a = emit(ctx, at, |c| ExtractStridedSliceOp::new(c, x, vec![0, 0], vec![8, 128], window));
    let b = emit(ctx, at, |c| ExtractStridedSliceOp::new(c, x, vec![8, 128], vec![8, 128], window));
    let sum = emit(ctx, at, |c| AddFOp::new(c, a, b));
    store(ctx, at, arg(ctx, 3), sum, window);

    let three = int_const(ctx, at, 3);
    let rolled = emit(ctx, at, |c| DynamicRotateOp::new(c, x, three, 1));
    store(ctx, at, arg(ctx, 4), rolled, wide);

    let one = float_const(ctx, at, 1.0);
    let ones = broadcast(ctx, at, one, wide);
    let inverse = emit(ctx, at, |c| mosaic_ir::dialects::arith::DivFOp::new(c, ones, x));
    store(ctx, at, arg(ctx, 5), inverse, wide);
    finish(ctx, at);
    module
}

/// An `i32` constant splatted to `vector`.
fn splat_int(ctx: &mut Context, at: At, value: i64, vector: TypeHandle) -> Value {
    let c = int_const(ctx, at, value);
    broadcast(ctx, at, c, vector)
}

/// Python's `x % divisor` on an `i32` vector, signed or unsigned, as JAX
/// lowers it (see `floor_mod` for the scalar version).
fn vector_floor_mod(
    ctx: &mut Context,
    at: At,
    x: Value,
    divisor: i64,
    vector: TypeHandle,
    signed: bool,
) -> Value {
    let i1_vector = vector_ty(ctx, &[8, 128], i1_ty(ctx));
    let less = if signed { CmpIPredicate::Slt } else { CmpIPredicate::Ult };
    let d = int_const(ctx, at, divisor);
    let zero = int_const(ctx, at, 0);
    let is_zero = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Eq, d, zero));
    let one = int_const(ctx, at, 1);
    let d = emit(ctx, at, |c| SelectOp::new(c, is_zero, one, d));
    let d_vector = broadcast(ctx, at, d, vector);
    let rem = if signed {
        emit(ctx, at, |c| RemSIOp::new(c, x, d_vector))
    } else {
        emit(ctx, at, |c| RemUIOp::new(c, x, d_vector))
    };
    let zeros = splat_int(ctx, at, 0, vector);
    let nonzero = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Ne, rem, zeros));
    let zeros = splat_int(ctx, at, 0, vector);
    let rem_negative = emit(ctx, at, |c| CmpIOp::new(c, less, rem, zeros));
    let zero = int_const(ctx, at, 0);
    let div_negative = emit(ctx, at, |c| CmpIOp::new(c, less, d, zero));
    let div_negative = broadcast(ctx, at, div_negative, i1_vector);
    let div_negative = broadcast(ctx, at, div_negative, i1_vector);
    let differ = emit(ctx, at, |c| XOrIOp::new(c, rem_negative, div_negative));
    let fix = emit(ctx, at, |c| AndIOp::new(c, differ, nonzero));
    let d_vector = broadcast(ctx, at, d, vector);
    let fixed = emit(ctx, at, |c| AddIOp::new(c, rem, d_vector));
    emit(ctx, at, |c| SelectOp::new(c, fix, fixed, rem))
}

/// Integer remainder, bitwise ops, shifts, logical not, `exp2` / `log2`,
/// a bitcast, both reciprocals and unsigned ops, on `[8, 128]` tiles.
fn pallas_bitwise_module(ctx: &mut Context) -> ModuleOp {
    let (f32, i32) = (f32_ty(ctx), i32_ty(ctx));
    let ints = vector_ty(ctx, &[8, 128], i32);
    let floats = vector_ty(ctx, &[8, 128], f32);
    let i1_vector = vector_ty(ctx, &[8, 128], i1_ty(ctx));
    let int_ref = vmem_ty(ctx, &[8, 128], i32);
    let float_ref = vmem_ty(ctx, &[8, 128], f32);
    // Three inputs (s32, f32, u32), then one output per result.
    let output_is_float =
        [false, false, false, false, false, false, false, true, true, false, true]
            .into_iter()
            .chain([true, false, false, false, false, false]);
    let mut args = vec![int_ref, float_ref, int_ref];
    args.extend(output_is_float.clone().map(|float| if float { float_ref } else { int_ref }));
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "bitwise_kernel", args, vec![]);
    let arg = |ctx: &Context, i| func.argument(ctx, i);

    let i = load(ctx, at, arg(ctx, 0), ints);
    let x = load(ctx, at, arg(ctx, 1), floats);
    let u = load(ctx, at, arg(ctx, 2), ints);
    let mut results: Vec<(Value, TypeHandle)> = Vec::new();

    results.push((vector_floor_mod(ctx, at, i, 7, ints, true), ints));
    let mask = splat_int(ctx, at, 255, ints);
    results.push((emit(ctx, at, |c| AndIOp::new(c, i, mask)), ints));
    let three = splat_int(ctx, at, 3, ints);
    results.push((emit(ctx, at, |c| OrIOp::new(c, i, three)), ints));
    let five = splat_int(ctx, at, 5, ints);
    results.push((emit(ctx, at, |c| XOrIOp::new(c, i, five)), ints));
    let two = splat_int(ctx, at, 2, ints);
    results.push((emit(ctx, at, |c| ShLIOp::new(c, i, two)), ints));
    let one = splat_int(ctx, at, 1, ints);
    results.push((emit(ctx, at, |c| ShRSIOp::new(c, i, one)), ints));

    // jnp.where(~(i > 4), 1, 0): the logical not is an xor with all ones.
    let four = splat_int(ctx, at, 4, ints);
    let greater = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Sgt, i, four));
    let all_ones = emit(ctx, at, |c| ConstantOp::int_splat(c, 1, i1_vector));
    let not_greater = emit(ctx, at, |c| XOrIOp::new(c, greater, all_ones));
    let yes = int_const(ctx, at, 1);
    let no = int_const(ctx, at, 0);
    let yes = broadcast(ctx, at, yes, ints);
    let no = broadcast(ctx, at, no, ints);
    results.push((emit(ctx, at, |c| SelectOp::new(c, not_greater, yes, no)), ints));

    results.push((emit(ctx, at, |c| Exp2Op::new(c, x)), floats));
    // log2 is `log(x) * (1 / ln 2)`.
    let log2e = float_const(ctx, at, std::f64::consts::LOG2_E);
    let log2e = broadcast(ctx, at, log2e, floats);
    let ln = emit(ctx, at, |c| LogOp::new(c, x));
    results.push((emit(ctx, at, |c| MulFOp::new(c, ln, log2e)), floats));
    results.push((emit(ctx, at, |c| BitcastOp::new(c, x, ints)), ints));
    results.push((emit(ctx, at, |c| ReciprocalOp::new(c, x, false)), floats));
    results.push((emit(ctx, at, |c| ReciprocalOp::new(c, x, true)), floats));

    let one = splat_int(ctx, at, 1, ints);
    results.push((emit(ctx, at, |c| ShRUIOp::new(c, u, one)), ints));
    results.push((vector_floor_mod(ctx, at, u, 7, ints, false), ints));
    let three = splat_int(ctx, at, 3, ints);
    results.push((emit(ctx, at, |c| DivUIOp::new(c, u, three)), ints));
    let five = splat_int(ctx, at, 5, ints);
    results.push((emit(ctx, at, |c| MaxUIOp::new(c, u, five)), ints));
    let nine = splat_int(ctx, at, 9, ints);
    let below = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Ult, u, nine));
    results.push((emit(ctx, at, |c| ExtUIOp::new(c, below, ints)), ints));

    for (index, (value, vector)) in results.into_iter().enumerate() {
        store(ctx, at, arg(ctx, 3 + index), value, vector);
    }
    finish(ctx, at);
    module
}

/// Sets `window_params` for whole-array operands (one buffer each).
fn set_synchronous_windows(ctx: &Context, func: &FuncOp, bounds: Vec<i64>, windows: usize) {
    let op = func.get_operation();
    set_attr(op, ctx, &attr_names::ITERATION_BOUNDS, DenseArrayAttr::i64(bounds));
    let windows: Vec<AttrObj> = (0..windows)
        .map(|i| {
            let mut window = DictAttr::new(vec![]);
            window.0.set(
                attr_names::PIPELINE_MODE.clone(),
                PipelineModeAttr(PipelineMode::Synchronous),
            );
            window.0.set(
                attr_names::TRANSFORM_INDICES.clone(),
                SymbolRefAttr(format!("transform_{i}")),
            );
            window.0.set(attr_names::WINDOW_BOUNDS.clone(), DenseArrayAttr::i64(vec![8, 128]));
            Box::new(window) as AttrObj
        })
        .collect();
    set_attr(op, ctx, &attr_names::WINDOW_PARAMS, VecAttr::new(windows));
}

/// Two `pl.when` branches and a `lax.cond` yielding a vector, on a grid of 2.
fn pallas_when_else_module(ctx: &mut Context) -> ModuleOp {
    let (f32, i32) = (f32_ty(ctx), i32_ty(ctx));
    let vmem = vmem_ty(ctx, &[8, 128], f32);
    let vector = vector_ty(ctx, &[8, 128], f32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(
        ctx,
        &module,
        "when_else_kernel",
        vec![i32, vmem, vmem],
        vec![DimensionSemantics::Arbitrary],
    );
    set_synchronous_windows(ctx, &func, vec![2], 2);
    let (k, x, o) = (func.argument(ctx, 0), func.argument(ctx, 1), func.argument(ctx, 2));

    // pl.when(k == 0): o = x
    let first = when_eq(ctx, at, k, 0);
    let then = then_of(ctx, &first);
    let value = load(ctx, then, x, vector);
    store(ctx, then, o, value, vector);

    // pl.when(k != 0): o = -x
    let zero = int_const(ctx, at, 0);
    let nonzero = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Ne, k, zero));
    let second = when_true(ctx, at, nonzero);
    let then = then_of(ctx, &second);
    let value = load(ctx, then, x, vector);
    let zero = float_const(ctx, then, 0.0);
    let zeros = broadcast(ctx, then, zero, vector);
    let negated = emit(ctx, then, |c| SubFOp::new(c, zeros, value));
    store(ctx, then, o, negated, vector);

    // o = lax.cond(k == 1, c + 1, c * 2)(o)
    let one = int_const(ctx, at, 1);
    let is_one = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Eq, k, one));
    let current = load(ctx, at, o, vector);
    let wide = emit(ctx, at, |c| ExtUIOp::new(c, is_one, i32));
    let zero = int_const(ctx, at, 0);
    let condition = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Ne, wide, zero));
    let if_op = IfOp::with_results(ctx, condition, vec![vector]);
    let if_op = put(ctx, at, if_op);
    for (block, constant, mul) in
        [(if_op.then_block(ctx), 1.0, false), (if_op.else_block(ctx), 2.0, true)]
    {
        let inside = At::End(block);
        let c = float_const(ctx, inside, constant);
        let c = broadcast(ctx, inside, c, vector);
        let value = if mul {
            emit(ctx, inside, |ctx| MulFOp::new(ctx, current, c))
        } else {
            emit(ctx, inside, |ctx| AddFOp::new(ctx, current, c))
        };
        let yield_op = YieldOp::with_values(ctx, vec![value]);
        put(ctx, inside, yield_op);
    }
    let result = if_op.result(ctx, 0);
    store(ctx, at, o, result, vector);
    finish(ctx, at);

    row_index_map(ctx, &module, "transform_0", false);
    row_index_map(ctx, &module, "transform_1", false);
    module
}

/// `lax.while_loop` carrying an `i32` and a vector while `i * i < 50`: not a
/// counted loop, so Pallas emits `scf.while`.
fn pallas_while_loop_module(ctx: &mut Context) -> ModuleOp {
    let f32 = f32_ty(ctx);
    let vmem = vmem_ty(ctx, &[8, 128], f32);
    let vector = vector_ty(ctx, &[8, 128], f32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "while_loop_kernel", vec![vmem, vmem], vec![]);
    let (x, o) = (func.argument(ctx, 0), func.argument(ctx, 1));

    let zero = float_const(ctx, at, 0.0);
    let acc = broadcast(ctx, at, zero, vector);
    let i = int_const(ctx, at, 0);
    let while_op = WhileOp::new(ctx, vec![i, acc]);
    let while_op = put(ctx, at, while_op);

    let before = while_op.before(ctx);
    let (i, acc) = (before.deref(ctx).get_argument(0), before.deref(ctx).get_argument(1));
    let inside = At::End(before);
    let square = emit(ctx, inside, |c| MulIOp::new(c, i, i));
    let limit = int_const(ctx, inside, 50);
    let holds = emit(ctx, inside, |c| CmpIOp::new(c, CmpIPredicate::Slt, square, limit));
    let condition = ConditionOp::new(ctx, holds, vec![i, acc]);
    put(ctx, inside, condition);

    let after = while_op.after(ctx);
    let (i, acc) = (after.deref(ctx).get_argument(0), after.deref(ctx).get_argument(1));
    let inside = At::End(after);
    let one = int_const(ctx, inside, 1);
    let next = emit(ctx, inside, |c| AddIOp::new(c, i, one));
    let value = load(ctx, inside, x, vector);
    let sum = emit(ctx, inside, |c| AddFOp::new(c, acc, value));
    let yield_op = YieldOp::with_values(ctx, vec![next, sum]);
    put(ctx, inside, yield_op);

    let result = while_op.result(ctx, 1);
    store(ctx, at, o, result, vector);
    finish(ctx, at);
    module
}

/// `take_along_axis` on lanes, and a scalar read of `x[0, 0]` into SMEM.
fn pallas_gather_extract_module(ctx: &mut Context) -> ModuleOp {
    let (f32, i32) = (f32_ty(ctx), i32_ty(ctx));
    let floats = vector_ty(ctx, &[8, 128], f32);
    let ints = vector_ty(ctx, &[8, 128], i32);
    let i1_vector = vector_ty(ctx, &[8, 128], i1_ty(ctx));
    let smem: TypeHandle = MemRefType::get(ctx, vec![1, 1], f32, MemorySpace::Smem).into();
    let args = vec![
        vmem_ty(ctx, &[8, 128], f32),
        vmem_ty(ctx, &[8, 128], i32),
        vmem_ty(ctx, &[8, 128], f32),
        smem,
    ];
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "gather_kernel", args, vec![]);
    let arg = |ctx: &Context, i| func.argument(ctx, i);
    let _ = i1_vector;

    let x = load(ctx, at, arg(ctx, 0), floats);
    let indices = load(ctx, at, arg(ctx, 1), ints);
    // Negative indices wrap around: `i < 0 ? i + 128 : i`.
    let zeros = splat_int(ctx, at, 0, ints);
    let negative = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Slt, indices, zeros));
    let size = splat_int(ctx, at, 128, ints);
    let wrapped = emit(ctx, at, |c| AddIOp::new(c, indices, size));
    let indices = emit(ctx, at, |c| SelectOp::new(c, negative, wrapped, indices));
    let column = vector_ty(ctx, &[8, 128, 1], i32);
    let indices = emit(ctx, at, |c| ShapeCastOp::new(c, indices, column));
    let indices = emit(ctx, at, |c| ShapeCastOp::new(c, indices, ints));
    let gathered = emit(ctx, at, |c| DynamicGatherOp::new(c, x, indices, vec![1], floats));
    store(ctx, at, arg(ctx, 2), gathered, floats);

    let corner = vector_ty(ctx, &[1, 1], f32);
    let one_by_one =
        emit(ctx, at, |c| ExtractStridedSliceOp::new(c, x, vec![0, 0], vec![1, 1], corner));
    let scalar = emit(ctx, at, |c| ExtractOp::new(c, one_by_one, vec![0, 0], f32));
    let idx = vec![index_const(ctx, at, 0), index_const(ctx, at, 0)];
    let dead = MemRefLoadOp::new(ctx, arg(ctx, 3), idx.clone(), f32);
    put(ctx, at, dead);
    let store_op = MemRefStoreOp::new(ctx, scalar, arg(ctx, 3), idx);
    put(ctx, at, store_op);
    finish(ctx, at);
    module
}

/// `pl.run_scoped` with a VMEM buffer and a DMA semaphore: copy HBM in,
/// double, write the output.
fn pallas_run_scoped_module(ctx: &mut Context) -> ModuleOp {
    let f32 = f32_ty(ctx);
    let hbm: TypeHandle = MemRefType::get(ctx, vec![8, 128], f32, MemorySpace::Any).into();
    let vmem = vmem_ty(ctx, &[8, 128], f32);
    let vector = vector_ty(ctx, &[8, 128], f32);
    let sem_elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    let sem: TypeHandle = MemRefType::get(ctx, vec![], sem_elem, MemorySpace::SemaphoreMem).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "scoped_kernel", vec![hbm, vmem], vec![]);
    let (x, o) = (func.argument(ctx, 0), func.argument(ctx, 1));

    let region = RegionOp::new(ctx);
    let region = put(ctx, at, region);
    let inside = At::Before(region.terminator(ctx));
    let buffer = emit(ctx, inside, |c| AllocaOp::new(c, vmem));
    let semaphore = emit(ctx, inside, |c| SemAllocOp::new(c, sem));
    let start = EnqueueDmaOp::new(ctx, x, buffer, semaphore);
    put(ctx, inside, start);
    let wait = WaitDma2Op::new(ctx, semaphore, x, buffer);
    put(ctx, inside, wait);
    let value = load(ctx, inside, buffer, vector);
    let doubled = double(ctx, inside, value, vector);
    store(ctx, inside, o, doubled, vector);
    finish(ctx, at);
    module
}

/// Scalar prefetch (`s[i]` in SMEM) driving an index map, and an SMEM
/// scratch scalar: `o = x * float(s[i])`, with `x`'s block `3 - i`.
fn pallas_scalar_prefetch_module(ctx: &mut Context) -> ModuleOp {
    let (f32, i32) = (f32_ty(ctx), i32_ty(ctx));
    let index_ty: TypeHandle = IndexType::get(ctx).into();
    let table: TypeHandle = MemRefType::get(ctx, vec![4], i32, MemorySpace::Smem).into();
    let scratch: TypeHandle = MemRefType::get(ctx, vec![1], i32, MemorySpace::Smem).into();
    let block = vmem_ty(ctx, &[8, 128], f32);
    let vector = vector_ty(ctx, &[8, 128], f32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(
        ctx,
        &module,
        "prefetch_kernel",
        vec![i32, table, block, block, scratch],
        vec![DimensionSemantics::Arbitrary],
    );
    let i64 = i64_ty(ctx);
    let op = func.get_operation();
    set_attr(op, ctx, &attr_names::SCALAR_PREFETCH, TypedIntAttr::new(1, i64));
    set_attr(op, ctx, &attr_names::SCRATCH_OPERANDS, TypedIntAttr::new(1, i64));
    set_grid_attrs(ctx, &func, vec![4], vec![vec![8, 128], vec![8, 128]]);
    let (i, s, x, o, smem) = (
        func.argument(ctx, 0),
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
        func.argument(ctx, 4),
    );

    // smem[0] = s[i]
    let position = emit(ctx, at, |c| mosaic_ir::dialects::arith::IndexCastOp::new(c, i, index_ty));
    let value = emit(ctx, at, |c| MemRefLoadOp::new(c, s, vec![position], i32));
    let zero = index_const(ctx, at, 0);
    let dead = MemRefLoadOp::new(ctx, smem, vec![zero], i32);
    put(ctx, at, dead);
    let store_op = MemRefStoreOp::new(ctx, value, smem, vec![zero]);
    put(ctx, at, store_op);

    // o = x * float(smem[0])
    let loaded = load(ctx, at, x, vector);
    let zero = index_const(ctx, at, 0);
    let scalar = emit(ctx, at, |c| MemRefLoadOp::new(c, smem, vec![zero], i32));
    let scalar = emit(ctx, at, |c| SIToFPOp::new(c, scalar, f32));
    let scalar = broadcast(ctx, at, scalar, vector);
    let product = emit(ctx, at, |c| MulFOp::new(c, loaded, scalar));
    store(ctx, at, o, product, vector);
    finish(ctx, at);

    // Index maps also receive the prefetched table.
    for (name, reversed) in [("transform_0", true), ("transform_1", false)] {
        let map_ty = FunctionType::get(ctx, vec![i32, table], vec![i32, i32]);
        let map = FuncOp::new(ctx, name, map_ty);
        module.append_operation(ctx, map.get_operation(), 0);
        let at = At::End(map.entry_block(ctx));
        let row = if reversed {
            let last = int_const(ctx, at, 3);
            let grid = map.argument(ctx, 0);
            emit(ctx, at, |c| SubIOp::new(c, last, grid))
        } else {
            map.argument(ctx, 0)
        };
        let col = int_const(ctx, at, 0);
        int_const(ctx, at, 0);
        let ret = ReturnOp::new(ctx, vec![row, col]);
        put(ctx, at, ret);
    }
    module
}

/// A regular semaphore: signal 2, wait 1, read, add to `x`, wait 1.
fn pallas_semaphores_module(ctx: &mut Context) -> ModuleOp {
    let (f32, i32) = (f32_ty(ctx), i32_ty(ctx));
    let vmem = vmem_ty(ctx, &[8, 128], f32);
    let vector = vector_ty(ctx, &[8, 128], f32);
    let sem_elem: TypeHandle = SemaphoreType::get(ctx).into();
    let sem: TypeHandle = MemRefType::get(ctx, vec![], sem_elem, MemorySpace::SemaphoreMem).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "semaphore_kernel", vec![vmem, vmem, sem], vec![]);
    set_kernel_attrs(ctx, &func, vec![], 1);
    let (x, o, s) = (func.argument(ctx, 0), func.argument(ctx, 1), func.argument(ctx, 2));
    let _ = i32;

    let two = int_const(ctx, at, 2);
    let signal = SemSignalOp::new(ctx, s, two);
    put(ctx, at, signal);
    for _ in 0..1 {
        let one = int_const(ctx, at, 1);
        // Pallas leaves the constant `true` of its `wait` predicate behind.
        let flag = ConstantOp::bool(ctx, true, i1_ty(ctx));
        put(ctx, at, flag);
        let wait = SemWaitOp::new(ctx, s, one);
        put(ctx, at, wait);
    }
    let left = emit(ctx, at, |c| SemReadOp::new(c, s));
    let loaded = load(ctx, at, x, vector);
    let left = emit(ctx, at, |c| SIToFPOp::new(c, left, f32));
    let left = broadcast(ctx, at, left, vector);
    let sum = emit(ctx, at, |c| AddFOp::new(c, loaded, left));
    store(ctx, at, o, sum, vector);
    let one = int_const(ctx, at, 1);
    let flag = ConstantOp::bool(ctx, true, i1_ty(ctx));
    put(ctx, at, flag);
    let wait = SemWaitOp::new(ctx, s, one);
    put(ctx, at, wait);
    finish(ctx, at);
    module
}

/// `pltpu.store(o_ref, x * 2, mask=lane < 100)`.
fn pallas_masked_store_module(ctx: &mut Context) -> ModuleOp {
    let (f32, i32) = (f32_ty(ctx), i32_ty(ctx));
    let vmem = vmem_ty(ctx, &[8, 128], f32);
    let vector = vector_ty(ctx, &[8, 128], f32);
    let ints = vector_ty(ctx, &[8, 128], i32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "masked_kernel", vec![vmem, vmem], vec![]);
    let (x, o) = (func.argument(ctx, 0), func.argument(ctx, 1));

    let loaded = load(ctx, at, x, vector);
    let lane = emit(ctx, at, |c| IotaOp::new(c, ints, vec![1]));
    let doubled = double(ctx, at, loaded, vector);
    let limit = splat_int(ctx, at, 100, ints);
    let mask = emit(ctx, at, |c| CmpIOp::new(c, CmpIPredicate::Slt, lane, limit));
    let idx = zero_indices(ctx, at);
    let dead = LoadOp::new(ctx, o, idx.clone(), vector);
    put(ctx, at, dead);
    let store_op = VectorStoreOp::new(ctx, doubled, o, idx, Some(mask));
    put(ctx, at, store_op);
    finish(ctx, at);
    module
}

/// Source and destination of `copy(i, slot)` to HBM, in the order Pallas
/// materializes them: semaphore, HBM rows, VMEM slot. `first_row` is already
/// an aligned `i32`.
fn out_chunk_copy(
    ctx: &mut Context,
    at: At,
    (o, buf, sems): (Value, Value, Value),
    first_row: Value,
    slot: Value,
) -> (Value, Value, Value) {
    let (sem_ty, slot_ty, rows_ty) = chunk_view_types(ctx);
    let sem = dma_view(ctx, at, sems, vec![slot], sem_ty, true);
    let zero = int_const(ctx, at, 0);
    let dst = dma_view(ctx, at, o, vec![first_row, zero], rows_ty, false);
    let indices = vec![slot, int_const(ctx, at, 0), int_const(ctx, at, 0)];
    let src = dma_view(ctx, at, buf, indices, slot_ty, true);
    (src, dst, sem)
}

/// Writes `x + 1` back to HBM in 4 chunks of 8 rows through two VMEM slots,
/// waiting for the copy that used a slot before refilling it.
fn pallas_stream_out_module(ctx: &mut Context) -> ModuleOp {
    let (f32, i32) = (f32_ty(ctx), i32_ty(ctx));
    let index_ty: TypeHandle = IndexType::get(ctx).into();
    let hbm: TypeHandle = MemRefType::get(ctx, vec![32, 128], f32, MemorySpace::Any).into();
    let input = vmem_ty(ctx, &[32, 128], f32);
    let slots = vmem_ty(ctx, &[2, 8, 128], f32);
    let sem_elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    let sems: TypeHandle =
        MemRefType::get(ctx, vec![2], sem_elem, MemorySpace::SemaphoreMem).into();
    let vector = vector_ty(ctx, &[8, 128], f32);
    let slot_vector = vector_ty(ctx, &[1, 8, 128], f32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) =
        kernel_fn(ctx, &module, "stream_out_kernel", vec![input, hbm, slots, sems], vec![]);
    set_kernel_attrs(ctx, &func, vec![], 2);
    let (x, o, buf, sem) = (
        func.argument(ctx, 0),
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
    );
    let refs = (o, buf, sem);

    let lower = int_const(ctx, at, 0);
    let count = int_const(ctx, at, 4);
    let upper = emit(ctx, at, |c| AddIOp::new(c, lower, count));
    let step = int_const(ctx, at, 1);
    let for_op = ForOp::new(ctx, lower, upper, step, vec![]);
    let for_op = put(ctx, at, for_op);
    let body = At::End(for_op.body(ctx));
    let i = for_op.induction_var(ctx);

    // slot = lax.rem(i, 2)
    let two = int_const(ctx, body, 2);
    let slot = emit(ctx, body, |c| RemSIOp::new(c, i, two));

    // pl.when(i >= 2): copy(i - 2, slot).wait()
    let two = int_const(ctx, body, 2);
    let at_least_two = emit(ctx, body, |c| CmpIOp::new(c, CmpIPredicate::Sge, i, two));
    let guard = when_true(ctx, body, at_least_two);
    let then = then_of(ctx, &guard);
    let two = int_const(ctx, then, 2);
    let previous = emit(ctx, then, |c| SubIOp::new(c, i, two));
    let row = aligned_row(ctx, then, previous);
    let (src, dst, sem_view) = out_chunk_copy(ctx, then, refs, row, slot);
    let wait = WaitDma2Op::new(ctx, sem_view, src, dst);
    put(ctx, then, wait);

    // buf[slot] = x_ref[rows] + 1
    let row = aligned_row(ctx, body, i);
    let row_index =
        emit(ctx, body, |c| mosaic_ir::dialects::arith::IndexCastOp::new(c, row, index_ty));
    let zero = index_const(ctx, body, 0);
    let rows = emit(ctx, body, |c| LoadOp::new(c, x, vec![row_index, zero], vector));
    let one = float_const(ctx, body, 1.0);
    let ones = broadcast(ctx, body, one, vector);
    let sum = emit(ctx, body, |c| AddFOp::new(c, rows, ones));
    let slot_index =
        emit(ctx, body, |c| mosaic_ir::dialects::arith::IndexCastOp::new(c, slot, index_ty));
    let idx = vec![slot_index, index_const(ctx, body, 0), index_const(ctx, body, 0)];
    let dead = emit(ctx, body, |c| LoadOp::new(c, buf, idx.clone(), slot_vector));
    emit(ctx, body, |c| ShapeCastOp::new(c, dead, vector));
    let shaped = emit(ctx, body, |c| ShapeCastOp::new(c, sum, slot_vector));
    let store_op = VectorStoreOp::new(ctx, shaped, buf, idx, None);
    put(ctx, body, store_op);

    // copy(i, slot).start()
    let row = aligned_row(ctx, body, i);
    let (src, dst, sem_view) = out_chunk_copy(ctx, body, refs, row, slot);
    let start = EnqueueDmaOp::new(ctx, src, dst, sem_view);
    put(ctx, body, start);
    let yield_op = YieldOp::new(ctx);
    put(ctx, body, yield_op);

    // copy(2, 0).wait(); copy(3, 1).wait()
    int_const(ctx, at, 4);
    for (chunk, slot) in [(2, 0), (3, 1)] {
        let row = int_const(ctx, at, chunk * 8);
        let row = emit(ctx, at, |c| AssumeMultipleOp::new(c, row, 8));
        let slot_value = int_const(ctx, at, slot);
        let sem_index = int_const(ctx, at, slot);
        let sem_view = dma_view(ctx, at, sem, vec![sem_index], chunk_view_types(ctx).0, true);
        let zero = int_const(ctx, at, 0);
        let (_, slot_ty, rows_ty) = chunk_view_types(ctx);
        let dst = dma_view(ctx, at, o, vec![row, zero], rows_ty, false);
        let indices = vec![slot_value, int_const(ctx, at, 0), int_const(ctx, at, 0)];
        let src = dma_view(ctx, at, buf, indices, slot_ty, true);
        let wait = WaitDma2Op::new(ctx, sem_view, src, dst);
        put(ctx, at, wait);
    }
    let _ = i32;
    finish(ctx, at);
    module
}

/// Barrier with a peer, then a remote DMA of the whole array to it
/// (`device_id=1`), waiting for the send and for the peer's data.
fn pallas_remote_copy_module(ctx: &mut Context) -> ModuleOp {
    let f32 = f32_ty(ctx);
    let hbm: TypeHandle = MemRefType::get(ctx, vec![8, 128], f32, MemorySpace::Any).into();
    let sem_elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    let sem: TypeHandle = MemRefType::get(ctx, vec![], sem_elem, MemorySpace::SemaphoreMem).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "remote_kernel", vec![hbm, hbm, sem, sem], vec![]);
    set_kernel_attrs(ctx, &func, vec![], 2);
    let (x, o, send, recv) = (
        func.argument(ctx, 0),
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
    );

    let barrier = emit(ctx, at, SemBarrierOp::new);
    let amount = int_const(ctx, at, 1);
    let peer = int_const(ctx, at, 1);
    let signal = SemSignalOp::remote(ctx, barrier, amount, Some(peer), None);
    put(ctx, at, signal);
    let amount = int_const(ctx, at, 1);
    let flag = ConstantOp::bool(ctx, true, i1_ty(ctx));
    put(ctx, at, flag);
    let wait = SemWaitOp::new(ctx, barrier, amount);
    put(ctx, at, wait);

    let peer = int_const(ctx, at, 1);
    let start = EnqueueDmaOp::remote(ctx, x, send, o, recv, peer);
    put(ctx, at, start);
    // The send is waited for on the local side (device 0, core 0), the
    // arrival of the peer's data with the peer's id.
    int_const(ctx, at, 1);
    let local = int_const(ctx, at, 0);
    let wait_send = WaitDma2Op::remote(ctx, send, o, x, Some(local), Some(local));
    put(ctx, at, wait_send);
    let peer = int_const(ctx, at, 1);
    let wait_recv = WaitDma2Op::remote(ctx, recv, x, o, Some(peer), None);
    put(ctx, at, wait_recv);
    finish(ctx, at);
    module
}

#[test]
fn pallas_tile_shapes_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_tile_shapes_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "tile_shapes.body.generic.mlir");
}

#[test]
fn pallas_bitwise_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_bitwise_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "bitwise.body.generic.mlir");
}

#[test]
fn pallas_when_else_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_when_else_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "when_else.body.generic.mlir");
}

#[test]
fn pallas_while_loop_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_while_loop_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "while_loop.body.generic.mlir");
}

#[test]
fn pallas_gather_extract_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_gather_extract_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "gather_extract.body.generic.mlir");
}

#[test]
fn pallas_run_scoped_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_run_scoped_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "run_scoped.body.generic.mlir");
}

#[test]
fn pallas_scalar_prefetch_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_scalar_prefetch_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "scalar_prefetch.body.generic.mlir");
}

#[test]
fn pallas_semaphores_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_semaphores_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "semaphores.body.generic.mlir");
}

#[test]
fn pallas_masked_store_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_masked_store_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "masked_store.body.generic.mlir");
}

#[test]
fn pallas_stream_out_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_stream_out_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "stream_out.body.generic.mlir");
}

#[test]
fn pallas_remote_copy_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_remote_copy_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "remote_copy.body.generic.mlir");
}
