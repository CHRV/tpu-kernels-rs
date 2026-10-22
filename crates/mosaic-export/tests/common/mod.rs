//! Helpers shared by the golden tests: building blocks that rebuild, op by
//! op, what JAX lowers Pallas constructs to.
//!
//! Each test binary uses a different subset.
#![allow(dead_code)]

use mosaic_export::{ExportOptions, export};
use mosaic_ir::attr_names;
use mosaic_ir::attributes::{
    CoreType, CoreTypeAttr, DenseArrayAttr, DimensionSemantics, DimensionSemanticsAttr,
    SymbolRefAttr, TypedIntAttr,
};
use mosaic_ir::dialects::arith::{
    CmpIOp, CmpIPredicate, ConstantOp, ExtUIOp, IndexCastOp, MulFOp, MulIOp,
};
use mosaic_ir::dialects::func::{FuncOp, ReturnOp};
use mosaic_ir::dialects::scf::IfOp;
use mosaic_ir::dialects::set_attr;
use mosaic_ir::dialects::tpu::{AssumeMultipleOp, MemRefSliceOp, MemRefSqueezeOp, VectorStoreOp};
use mosaic_ir::dialects::vector::{BroadcastOp, LoadOp};
use mosaic_ir::pliron::attribute::AttrObj;
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::builtin::attributes::{DictAttr, VecAttr};
use mosaic_ir::pliron::builtin::op_interfaces::SingleBlockRegionInterface;
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::builtin::types::{FP32Type, FunctionType, IntegerType, Signedness};
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::operation::Operation;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{DmaSemaphoreType, IndexType, MemRefType, MemorySpace, VectorType};

pub fn reference(name: &str) -> String {
    let path = format!("{}/../../reference/mosaic/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

pub fn assert_matches_reference(ctx: &Context, module: &ModuleOp, name: &str) {
    let text = export(ctx, module, ExportOptions { version: 17 })
        .unwrap_or_else(|e| panic!("export failed: {e}"));
    let expected = reference(name);
    assert_eq!(text, expected, "\n--- got ---\n{text}\n--- expected ---\n{expected}");
}

/// Where new ops go: the end of a block, or before a terminator.
#[derive(Clone, Copy)]
pub enum At {
    End(Ptr<BasicBlock>),
    Before(Ptr<Operation>),
}

pub fn put<T: Op>(ctx: &Context, at: At, op: T) -> T {
    match at {
        At::End(block) => op.get_operation().insert_at_back(block, ctx),
        At::Before(mark) => op.get_operation().insert_before(ctx, mark),
    }
    op
}

pub fn i32_ty(ctx: &Context) -> TypeHandle {
    IntegerType::get(ctx, 32, Signedness::Signless).into()
}

pub fn i64_ty(ctx: &Context) -> TypeHandle {
    IntegerType::get(ctx, 64, Signedness::Signless).into()
}

/// Two `index` zero constants, as Pallas emits before each ref access.
pub fn zero_indices(ctx: &mut Context, at: At) -> Vec<Value> {
    (0..2)
        .map(|_| {
            let c = ConstantOp::index(ctx, 0);
            put(ctx, at, c).result(ctx)
        })
        .collect()
}

/// `ref[...]` as a value.
pub fn load(ctx: &mut Context, at: At, memref: Value, vector: TypeHandle) -> Value {
    let idx = zero_indices(ctx, at);
    let op = LoadOp::new(ctx, memref, idx, vector);
    put(ctx, at, op).result(ctx)
}

/// `ref[...] = value`: Pallas loads the ref, then stores with the same
/// indices.
pub fn store(ctx: &mut Context, at: At, memref: Value, value: Value, vector: TypeHandle) {
    let idx = zero_indices(ctx, at);
    let dead = LoadOp::new(ctx, memref, idx.clone(), vector);
    put(ctx, at, dead);
    let op = VectorStoreOp::new(ctx, value, memref, idx, None);
    put(ctx, at, op);
}

/// `pl.when(scalar == constant)`, lowered as Pallas does it.
pub fn when_eq(ctx: &mut Context, at: At, scalar: Value, constant: i64) -> IfOp {
    let i32 = i32_ty(ctx);
    let c = ConstantOp::int(ctx, constant, i32);
    let c = put(ctx, at, c).result(ctx);
    let eq = CmpIOp::new(ctx, CmpIPredicate::Eq, scalar, c);
    let eq = put(ctx, at, eq).result(ctx);
    let wide = ExtUIOp::new(ctx, eq, i32);
    let wide = put(ctx, at, wide).result(ctx);
    let zero = ConstantOp::int(ctx, 0, i32);
    let zero = put(ctx, at, zero).result(ctx);
    let ne = CmpIOp::new(ctx, CmpIPredicate::Ne, wide, zero);
    let ne = put(ctx, at, ne).result(ctx);
    let if_op = IfOp::new(ctx, ne);
    put(ctx, at, if_op)
}

/// Kernel function attributes Pallas always sets.
pub fn set_kernel_attrs(
    ctx: &Context,
    func: &FuncOp,
    semantics: Vec<DimensionSemantics>,
    scratch_operands: i64,
) {
    let op = func.get_operation();
    let semantics: Vec<AttrObj> =
        semantics.into_iter().map(|s| Box::new(DimensionSemanticsAttr(s)) as AttrObj).collect();
    let i64 = i64_ty(ctx);
    set_attr(op, ctx, &attr_names::DIMENSION_SEMANTICS, VecAttr::new(semantics));
    set_attr(op, ctx, &attr_names::SCALAR_PREFETCH, TypedIntAttr::new(0, i64));
    set_attr(op, ctx, &attr_names::SCRATCH_OPERANDS, TypedIntAttr::new(scratch_operands, i64));
    set_attr(op, ctx, &attr_names::TPU_CORE_TYPE, CoreTypeAttr(CoreType::Tc));
}

/// Creates `name` with `windows` (transform function, block shape) in
/// `window_params`, plus grid attributes.
pub fn set_grid_attrs(ctx: &Context, func: &FuncOp, bounds: Vec<i64>, windows: Vec<Vec<i64>>) {
    let op = func.get_operation();
    set_attr(op, ctx, &attr_names::ITERATION_BOUNDS, DenseArrayAttr::i64(bounds));
    let windows: Vec<AttrObj> = windows
        .into_iter()
        .enumerate()
        .map(|(i, block)| {
            let mut window = DictAttr::new(vec![]);
            window.0.set(
                attr_names::TRANSFORM_INDICES.clone(),
                SymbolRefAttr(format!("transform_{i}")),
            );
            window.0.set(attr_names::WINDOW_BOUNDS.clone(), DenseArrayAttr::i64(block));
            Box::new(window) as AttrObj
        })
        .collect();
    set_attr(op, ctx, &attr_names::WINDOW_PARAMS, VecAttr::new(windows));
}

pub fn int_const(ctx: &mut Context, at: At, value: i64) -> Value {
    let i32 = i32_ty(ctx);
    let c = ConstantOp::int(ctx, value, i32);
    put(ctx, at, c).result(ctx)
}

pub fn vector_ty(ctx: &Context, shape: &[i64], elem: TypeHandle) -> TypeHandle {
    VectorType::get(ctx, shape.to_vec(), elem).into()
}

pub fn vmem_ty(ctx: &Context, shape: &[i64], elem: TypeHandle) -> TypeHandle {
    MemRefType::get(ctx, shape.to_vec(), elem, MemorySpace::Vmem).into()
}

/// Appends a kernel function `name(args)` with the attributes Pallas always
/// sets, and returns it with an insertion point at its end.
pub fn kernel_fn(
    ctx: &mut Context,
    module: &ModuleOp,
    name: &str,
    args: Vec<TypeHandle>,
    semantics: Vec<DimensionSemantics>,
) -> (FuncOp, At) {
    let fn_ty = FunctionType::get(ctx, args, vec![]);
    let func = FuncOp::new(ctx, name, fn_ty);
    set_kernel_attrs(ctx, &func, semantics, 0);
    module.append_operation(ctx, func.get_operation(), 0);
    let at = At::End(func.entry_block(ctx));
    (func, at)
}

pub fn finish(ctx: &mut Context, at: At) {
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);
}

/// Index map of a one-axis grid: `(i, 0)` if `follows_grid`, else `(0, 0)`.
pub fn row_index_map(ctx: &mut Context, module: &ModuleOp, name: &str, follows_grid: bool) {
    let i32 = i32_ty(ctx);
    let map_ty = FunctionType::get(ctx, vec![i32], vec![i32, i32]);
    let map = FuncOp::new(ctx, name, map_ty);
    module.append_operation(ctx, map.get_operation(), 0);
    let at = At::End(map.entry_block(ctx));
    let row = if follows_grid { map.argument(ctx, 0) } else { int_const(ctx, at, 0) };
    let col = int_const(ctx, at, 0);
    int_const(ctx, at, 0);
    let ret = ReturnOp::new(ctx, vec![row, col]);
    put(ctx, at, ret);
}

pub fn broadcast(ctx: &mut Context, at: At, value: Value, to: TypeHandle) -> Value {
    let op = BroadcastOp::new(ctx, value, to);
    put(ctx, at, op).result(ctx)
}

pub fn float_const(ctx: &mut Context, at: At, value: f64) -> Value {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let op = ConstantOp::float(ctx, value, f32_ty);
    put(ctx, at, op).result(ctx)
}

pub fn index_const(ctx: &mut Context, at: At, value: i64) -> Value {
    let op = ConstantOp::index(ctx, value);
    put(ctx, at, op).result(ctx)
}

/// `value * 2.0` on an `f32` vector, as Pallas lowers it.
pub fn double(ctx: &mut Context, at: At, value: Value, vector: TypeHandle) -> Value {
    let two = float_const(ctx, at, 2.0);
    let twos = broadcast(ctx, at, two, vector);
    let op = MulFOp::new(ctx, value, twos);
    put(ctx, at, op).result(ctx)
}

/// `pl.multiple_of(i * 8, 8)` as an `index`.
pub fn aligned_row(ctx: &mut Context, at: At, i: Value) -> Value {
    let eight = int_const(ctx, at, 8);
    let rows = MulIOp::new(ctx, i, eight);
    let rows = put(ctx, at, rows).result(ctx);
    let rows = AssumeMultipleOp::new(ctx, rows, 8);
    put(ctx, at, rows).result(ctx)
}

/// `o_ref[rows] = value`, rows starting at the `i32` `start`: Pallas casts
/// the offset to `index`, loads, then stores at the same indices.
pub fn store_rows(
    ctx: &mut Context,
    at: At,
    memref: Value,
    start: Value,
    value: Value,
    vector: TypeHandle,
) {
    let index_ty: TypeHandle = IndexType::get(ctx).into();
    let row = IndexCastOp::new(ctx, start, index_ty);
    let row = put(ctx, at, row).result(ctx);
    let col = index_const(ctx, at, 0);
    let dead = LoadOp::new(ctx, memref, vec![row, col], vector);
    put(ctx, at, dead);
    let op = VectorStoreOp::new(ctx, value, memref, vec![row, col], None);
    put(ctx, at, op);
}

/// Index map of a two-axis grid: `(grid[axis], 0)`.
pub fn grid_axis_index_map(ctx: &mut Context, module: &ModuleOp, name: &str, axis: usize) {
    let i32 = i32_ty(ctx);
    let map_ty = FunctionType::get(ctx, vec![i32, i32], vec![i32, i32]);
    let map = FuncOp::new(ctx, name, map_ty);
    module.append_operation(ctx, map.get_operation(), 0);
    let at = At::End(map.entry_block(ctx));
    let col = int_const(ctx, at, 0);
    int_const(ctx, at, 0);
    let ret = ReturnOp::new(ctx, vec![map.argument(ctx, axis), col]);
    put(ctx, at, ret);
}

/// `if (scalar != 0)` on an `i1`, as Pallas lowers `pl.when(predicate)`.
pub fn when_true(ctx: &mut Context, at: At, predicate: Value) -> IfOp {
    let i32 = i32_ty(ctx);
    let wide = ExtUIOp::new(ctx, predicate, i32);
    let wide = put(ctx, at, wide).result(ctx);
    let zero = int_const(ctx, at, 0);
    let ne = CmpIOp::new(ctx, CmpIPredicate::Ne, wide, zero);
    let ne = put(ctx, at, ne).result(ctx);
    let if_op = IfOp::new(ctx, ne);
    put(ctx, at, if_op)
}

pub fn then_of(ctx: &Context, if_op: &IfOp) -> At {
    At::Before(IfOp::terminator(if_op.then_block(ctx), ctx))
}

/// Creates an op with `make`, inserts it and returns its result.
pub fn emit<T: Op>(ctx: &mut Context, at: At, make: impl FnOnce(&mut Context) -> T) -> Value {
    let op = make(ctx);
    let op = put(ctx, at, op);
    op.get_operation().deref(ctx).get_result(0)
}

/// `ref.at[index]` for a DMA: a `view`-typed slice of `source`. With
/// `squeeze`, the slice keeps a size-1 leading dimension, then drops it.
pub fn dma_view(
    ctx: &mut Context,
    at: At,
    source: Value,
    indices: Vec<Value>,
    view: TypeHandle,
    squeeze: bool,
) -> Value {
    if !squeeze {
        let op = MemRefSliceOp::new(ctx, source, indices, view);
        return put(ctx, at, op).result(ctx);
    }
    let (shape, elem, space) = {
        let view = view.deref(ctx);
        let memref = view.downcast_ref::<MemRefType>().unwrap_or_else(|| panic!("not a memref"));
        (memref.shape().to_vec(), memref.elem(), memref.memory_space())
    };
    let sliced: TypeHandle =
        MemRefType::get(ctx, [&[1], shape.as_slice()].concat(), elem, space).into();
    let sliced = MemRefSliceOp::new(ctx, source, indices, sliced);
    let sliced = put(ctx, at, sliced).result(ctx);
    let op = MemRefSqueezeOp::new(ctx, sliced, view);
    put(ctx, at, op).result(ctx)
}

/// Memref types of one chunk copy: the semaphore, the VMEM slot and the
/// HBM rows.
pub fn chunk_view_types(ctx: &Context) -> (TypeHandle, TypeHandle, TypeHandle) {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let sem_elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    (
        MemRefType::get(ctx, vec![], sem_elem, MemorySpace::SemaphoreMem).into(),
        vmem_ty(ctx, &[8, 128], f32_ty),
        MemRefType::get(ctx, vec![8, 128], f32_ty, MemorySpace::Any).into(),
    )
}
