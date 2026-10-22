//! Byte-for-byte comparison with Mosaic bodies produced by JAX/Pallas.
//!
//! Each test rebuilds, op by op, what JAX 0.11.2 lowers a Pallas kernel to
//! (see `tools/mosaic/pallas_refs.py`), and checks that the
//! export equals `reference/mosaic/<kernel>.body.generic.mlir`.

use mosaic_export::{ExportOptions, export};
use mosaic_ir::attr_names;
use mosaic_ir::attributes::{
    CombiningKind, ContractPrecision, CoreType, CoreTypeAttr, DenseArrayAttr, DimensionSemantics,
    DimensionSemanticsAttr, DotDimensionNumbersAttr, PipelineMode, PipelineModeAttr, SymbolRefAttr,
    TypedIntAttr,
};
use mosaic_ir::dialects::arith::{
    AddFOp, AddIOp, AndIOp, CmpFOp, CmpFPredicate, CmpIOp, CmpIPredicate, ConstantOp, DivFOp,
    ExtFOp, ExtUIOp, FPToSIOp, IndexCastOp, MaximumFOp, MulFOp, MulIOp, RemSIOp, SIToFPOp,
    SelectOp, SubFOp, SubIOp, TruncFOp, XOrIOp,
};
use mosaic_ir::dialects::func::{FuncOp, ReturnOp};
use mosaic_ir::dialects::math::{AbsFOp, ExpOp, LogOp, RsqrtOp, SqrtOp, TanhOp};
use mosaic_ir::dialects::scf::{ForOp, IfOp, YieldOp};
use mosaic_ir::dialects::set_attr;
use mosaic_ir::dialects::tpu::{
    AssumeMultipleOp, EnqueueDmaOp, IotaOp, MatmulOp, MemRefSliceOp, MemRefSqueezeOp,
    VectorStoreOp, WaitDma2Op,
};
use mosaic_ir::dialects::vector::{BroadcastOp, LoadOp, MultiReductionOp, ShapeCastOp};
use mosaic_ir::pliron::attribute::AttrObj;
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::builtin::attributes::{DictAttr, VecAttr};
use mosaic_ir::pliron::builtin::op_interfaces::SingleBlockRegionInterface;
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::builtin::types::{
    BF16Type, FP32Type, FunctionType, IntegerType, Signedness,
};
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::operation::Operation;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{DmaSemaphoreType, IndexType, MemRefType, MemorySpace, VectorType};

fn reference(name: &str) -> String {
    let path = format!("{}/../../reference/mosaic/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

fn assert_matches_reference(ctx: &Context, module: &ModuleOp, name: &str) {
    let text = export(ctx, module, ExportOptions { version: 17 })
        .unwrap_or_else(|e| panic!("export failed: {e}"));
    let expected = reference(name);
    assert_eq!(text, expected, "\n--- got ---\n{text}\n--- expected ---\n{expected}");
}

/// Where new ops go: the end of a block, or before a terminator.
#[derive(Clone, Copy)]
enum At {
    End(Ptr<BasicBlock>),
    Before(Ptr<Operation>),
}

fn put<T: Op>(ctx: &Context, at: At, op: T) -> T {
    match at {
        At::End(block) => op.get_operation().insert_at_back(block, ctx),
        At::Before(mark) => op.get_operation().insert_before(ctx, mark),
    }
    op
}

fn i32_ty(ctx: &Context) -> TypeHandle {
    IntegerType::get(ctx, 32, Signedness::Signless).into()
}

fn i64_ty(ctx: &Context) -> TypeHandle {
    IntegerType::get(ctx, 64, Signedness::Signless).into()
}

/// Two `index` zero constants, as Pallas emits before each ref access.
fn zero_indices(ctx: &mut Context, at: At) -> Vec<Value> {
    (0..2)
        .map(|_| {
            let c = ConstantOp::index(ctx, 0);
            put(ctx, at, c).result(ctx)
        })
        .collect()
}

/// `ref[...]` as a value.
fn load(ctx: &mut Context, at: At, memref: Value, vector: TypeHandle) -> Value {
    let idx = zero_indices(ctx, at);
    let op = LoadOp::new(ctx, memref, idx, vector);
    put(ctx, at, op).result(ctx)
}

/// `ref[...] = value`: Pallas loads the ref, then stores with the same
/// indices.
fn store(ctx: &mut Context, at: At, memref: Value, value: Value, vector: TypeHandle) {
    let idx = zero_indices(ctx, at);
    let dead = LoadOp::new(ctx, memref, idx.clone(), vector);
    put(ctx, at, dead);
    let op = VectorStoreOp::new(ctx, value, memref, idx, None);
    put(ctx, at, op);
}

/// `pl.when(scalar == constant)`, lowered as Pallas does it.
fn when_eq(ctx: &mut Context, at: At, scalar: Value, constant: i64) -> IfOp {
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
fn set_kernel_attrs(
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

/// `o_ref[...] = x_ref[...] + y_ref[...]` on `f32[8, 128]`.
fn pallas_add_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let vmem: TypeHandle = MemRefType::get(ctx, vec![8, 128], f32_ty, MemorySpace::Vmem).into();
    let vector: TypeHandle = VectorType::get(ctx, vec![8, 128], f32_ty).into();

    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let fn_ty = FunctionType::get(ctx, vec![vmem, vmem, vmem], vec![]);
    let func = FuncOp::new(ctx, "add_kernel", fn_ty);
    set_kernel_attrs(ctx, &func, vec![], 0);
    module.append_operation(ctx, func.get_operation(), 0);

    let at = At::End(func.entry_block(ctx));
    let (x, y, o) = (func.argument(ctx, 0), func.argument(ctx, 1), func.argument(ctx, 2));
    let lx = load(ctx, at, x, vector);
    let ly = load(ctx, at, y, vector);
    let sum = AddFOp::new(ctx, lx, ly);
    let sum = put(ctx, at, sum).result(ctx);
    store(ctx, at, o, sum, vector);
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);
    module
}

/// Blocked matmul `f32[256, 256] x f32[256, 256]` with 128x128 blocks, grid
/// `(2, 2, 2)` and a VMEM accumulator (`reference/phase0`).
fn pallas_matmul_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let block: TypeHandle = MemRefType::get(ctx, vec![128, 128], f32_ty, MemorySpace::Vmem).into();
    let vector: TypeHandle = VectorType::get(ctx, vec![128, 128], f32_ty).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));

    let fn_ty = FunctionType::get(ctx, vec![i32, i32, i32, block, block, block, block], vec![]);
    let func = FuncOp::new(ctx, "mm_kernel", fn_ty);
    use DimensionSemantics::{Arbitrary, Parallel};
    set_kernel_attrs(ctx, &func, vec![Parallel, Parallel, Arbitrary], 1);
    let op = func.get_operation();
    set_attr(op, ctx, &attr_names::ITERATION_BOUNDS, DenseArrayAttr::i64(vec![2, 2, 2]));
    let windows: Vec<AttrObj> = (0..3)
        .map(|i| {
            let mut window = DictAttr::new(vec![]);
            window.0.set(
                attr_names::TRANSFORM_INDICES.clone(),
                SymbolRefAttr(format!("transform_{i}")),
            );
            window.0.set(attr_names::WINDOW_BOUNDS.clone(), DenseArrayAttr::i64(vec![128, 128]));
            Box::new(window) as AttrObj
        })
        .collect();
    set_attr(op, ctx, &attr_names::WINDOW_PARAMS, VecAttr::new(windows));
    module.append_operation(ctx, op, 0);

    let at = At::End(func.entry_block(ctx));
    let k = func.argument(ctx, 2);
    let (a, b, o, acc) = (
        func.argument(ctx, 3),
        func.argument(ctx, 4),
        func.argument(ctx, 5),
        func.argument(ctx, 6),
    );

    let init = when_eq(ctx, at, k, 0);
    let then = At::Before(IfOp::terminator(init.then_block(ctx), ctx));
    let zero = ConstantOp::float(ctx, 0.0, f32_ty);
    let zero = put(ctx, then, zero).result(ctx);
    let zeros = BroadcastOp::new(ctx, zero, vector);
    let zeros = put(ctx, then, zeros).result(ctx);
    store(ctx, then, acc, zeros, vector);

    let acc_value = load(ctx, at, acc, vector);
    let a_value = load(ctx, at, a, vector);
    let b_value = load(ctx, at, b, vector);
    let zero_acc = ConstantOp::float_splat(ctx, 0.0, vector);
    let zero_acc = put(ctx, at, zero_acc).result(ctx);
    let product =
        MatmulOp::new(ctx, a_value, b_value, zero_acc, DotDimensionNumbersAttr::matmul_2d());
    let product = put(ctx, at, product).result(ctx);
    let sum = AddFOp::new(ctx, acc_value, product);
    let sum = put(ctx, at, sum).result(ctx);
    store(ctx, at, acc, sum, vector);

    let last = when_eq(ctx, at, k, 1);
    let then = At::Before(IfOp::terminator(last.then_block(ctx), ctx));
    let result = load(ctx, then, acc, vector);
    store(ctx, then, o, result, vector);
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);

    // Index maps: (i, j, k) -> block indices of a, b and out.
    for (i, (row, col)) in [(0, 2), (2, 1), (0, 1)].into_iter().enumerate() {
        let fn_ty = FunctionType::get(ctx, vec![i32, i32, i32], vec![i32, i32]);
        let map = FuncOp::new(ctx, &format!("transform_{i}"), fn_ty);
        module.append_operation(ctx, map.get_operation(), 0);
        let at = At::End(map.entry_block(ctx));
        // Pallas materializes an unused zero for each index map.
        let c = ConstantOp::int(ctx, 0, i32);
        put(ctx, at, c);
        let ret = ReturnOp::new(ctx, vec![map.argument(ctx, row), map.argument(ctx, col)]);
        put(ctx, at, ret);
    }
    module
}

/// HBM -> VMEM DMA, `* 2` in VMEM, VMEM -> HBM DMA, one semaphore.
fn pallas_dma_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let hbm: TypeHandle = MemRefType::get(ctx, vec![8, 128], f32_ty, MemorySpace::Any).into();
    let vmem: TypeHandle = MemRefType::get(ctx, vec![8, 128], f32_ty, MemorySpace::Vmem).into();
    let sem_elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    let sem: TypeHandle = MemRefType::get(ctx, vec![], sem_elem, MemorySpace::SemaphoreMem).into();
    let vector: TypeHandle = VectorType::get(ctx, vec![8, 128], f32_ty).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));

    let fn_ty = FunctionType::get(ctx, vec![hbm, hbm, vmem, sem], vec![]);
    let func = FuncOp::new(ctx, "dma_kernel", fn_ty);
    set_kernel_attrs(ctx, &func, vec![], 2);
    module.append_operation(ctx, func.get_operation(), 0);

    let at = At::End(func.entry_block(ctx));
    let (x, o, buf, s) = (
        func.argument(ctx, 0),
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
    );
    let start = EnqueueDmaOp::new(ctx, x, buf, s);
    put(ctx, at, start);
    let wait = WaitDma2Op::new(ctx, s, x, buf);
    put(ctx, at, wait);
    let value = load(ctx, at, buf, vector);
    let two = ConstantOp::float(ctx, 2.0, f32_ty);
    let two = put(ctx, at, two).result(ctx);
    let twos = BroadcastOp::new(ctx, two, vector);
    let twos = put(ctx, at, twos).result(ctx);
    let doubled = MulFOp::new(ctx, value, twos);
    let doubled = put(ctx, at, doubled).result(ctx);
    store(ctx, at, buf, doubled, vector);
    let start = EnqueueDmaOp::new(ctx, buf, o, s);
    put(ctx, at, start);
    let wait = WaitDma2Op::new(ctx, s, buf, o);
    put(ctx, at, wait);
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);
    module
}

/// Creates `name` with `windows` (transform function, block shape) in
/// `window_params`, plus grid attributes.
fn set_grid_attrs(ctx: &Context, func: &FuncOp, bounds: Vec<i64>, windows: Vec<Vec<i64>>) {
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

fn int_const(ctx: &mut Context, at: At, value: i64) -> Value {
    let i32 = i32_ty(ctx);
    let c = ConstantOp::int(ctx, value, i32);
    put(ctx, at, c).result(ctx)
}

/// Python's `x % divisor` on `i32`, as JAX lowers it: `remsi` guarded
/// against a zero divisor, then moved to the sign of the divisor.
fn floor_mod(ctx: &mut Context, at: At, x: Value, divisor: i64) -> Value {
    let divisor = int_const(ctx, at, divisor);
    let zero = int_const(ctx, at, 0);
    let is_zero = CmpIOp::new(ctx, CmpIPredicate::Eq, divisor, zero);
    let is_zero = put(ctx, at, is_zero).result(ctx);
    let one = int_const(ctx, at, 1);
    let divisor = SelectOp::new(ctx, is_zero, one, divisor);
    let divisor = put(ctx, at, divisor).result(ctx);
    let rem = RemSIOp::new(ctx, x, divisor);
    let rem = put(ctx, at, rem).result(ctx);
    let zero = int_const(ctx, at, 0);
    let nonzero = CmpIOp::new(ctx, CmpIPredicate::Ne, rem, zero);
    let nonzero = put(ctx, at, nonzero).result(ctx);
    let zero = int_const(ctx, at, 0);
    let rem_negative = CmpIOp::new(ctx, CmpIPredicate::Slt, rem, zero);
    let rem_negative = put(ctx, at, rem_negative).result(ctx);
    let zero = int_const(ctx, at, 0);
    let div_negative = CmpIOp::new(ctx, CmpIPredicate::Slt, divisor, zero);
    let div_negative = put(ctx, at, div_negative).result(ctx);
    let signs_differ = XOrIOp::new(ctx, rem_negative, div_negative);
    let signs_differ = put(ctx, at, signs_differ).result(ctx);
    let fix = AndIOp::new(ctx, signs_differ, nonzero);
    let fix = put(ctx, at, fix).result(ctx);
    let fixed = AddIOp::new(ctx, rem, divisor);
    let fixed = put(ctx, at, fixed).result(ctx);
    let op = SelectOp::new(ctx, fix, fixed, rem);
    put(ctx, at, op).result(ctx)
}

/// `x_ref[...] + 1` over a grid of 4 whose input index map is
/// `((i * 2 + 1) % 8, 0)`, with Python's floor modulo.
fn pallas_index_map_arith_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let block: TypeHandle = MemRefType::get(ctx, vec![8, 128], f32_ty, MemorySpace::Vmem).into();
    let vector: TypeHandle = VectorType::get(ctx, vec![8, 128], f32_ty).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));

    let fn_ty = FunctionType::get(ctx, vec![i32, block, block], vec![]);
    let func = FuncOp::new(ctx, "index_map_arith_kernel", fn_ty);
    set_kernel_attrs(ctx, &func, vec![DimensionSemantics::Arbitrary], 0);
    set_grid_attrs(ctx, &func, vec![4], vec![vec![8, 128], vec![8, 128]]);
    module.append_operation(ctx, func.get_operation(), 0);
    let at = At::End(func.entry_block(ctx));
    let (x, o) = (func.argument(ctx, 1), func.argument(ctx, 2));
    let value = load(ctx, at, x, vector);
    let one = ConstantOp::float(ctx, 1.0, f32_ty);
    let one = put(ctx, at, one).result(ctx);
    let ones = BroadcastOp::new(ctx, one, vector);
    let ones = put(ctx, at, ones).result(ctx);
    let sum = AddFOp::new(ctx, value, ones);
    let sum = put(ctx, at, sum).result(ctx);
    store(ctx, at, o, sum, vector);
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);

    let map_ty = FunctionType::get(ctx, vec![i32], vec![i32, i32]);
    // transform_0: ((i * 2 + 1) % 8, 0).
    let map = FuncOp::new(ctx, "transform_0", map_ty);
    module.append_operation(ctx, map.get_operation(), 0);
    let at = At::End(map.entry_block(ctx));
    let i = map.argument(ctx, 0);
    let two = int_const(ctx, at, 2);
    let doubled = MulIOp::new(ctx, i, two);
    let doubled = put(ctx, at, doubled).result(ctx);
    let one = int_const(ctx, at, 1);
    let shifted = AddIOp::new(ctx, doubled, one);
    let shifted = put(ctx, at, shifted).result(ctx);
    let row = floor_mod(ctx, at, shifted, 8);
    let col = int_const(ctx, at, 0);
    int_const(ctx, at, 0);
    let ret = ReturnOp::new(ctx, vec![row, col]);
    put(ctx, at, ret);

    // transform_1: (i, 0).
    let map = FuncOp::new(ctx, "transform_1", map_ty);
    module.append_operation(ctx, map.get_operation(), 0);
    let at = At::End(map.entry_block(ctx));
    let col = int_const(ctx, at, 0);
    int_const(ctx, at, 0);
    let ret = ReturnOp::new(ctx, vec![map.argument(ctx, 0), col]);
    put(ctx, at, ret);
    module
}

/// `o_ref[...] = fori_loop(0, 4, lambda i, acc: acc + x_ref[...] * i, 0)`.
fn pallas_fori_loop_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let vmem: TypeHandle = MemRefType::get(ctx, vec![8, 128], f32_ty, MemorySpace::Vmem).into();
    let vector: TypeHandle = VectorType::get(ctx, vec![8, 128], f32_ty).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let fn_ty = FunctionType::get(ctx, vec![vmem, vmem], vec![]);
    let func = FuncOp::new(ctx, "fori_loop_kernel", fn_ty);
    set_kernel_attrs(ctx, &func, vec![], 0);
    module.append_operation(ctx, func.get_operation(), 0);
    let at = At::End(func.entry_block(ctx));
    let (x, o) = (func.argument(ctx, 0), func.argument(ctx, 1));

    let zero = ConstantOp::float(ctx, 0.0, f32_ty);
    let zero = put(ctx, at, zero).result(ctx);
    let init = BroadcastOp::new(ctx, zero, vector);
    let init = put(ctx, at, init).result(ctx);
    let lower = int_const(ctx, at, 0);
    let count = int_const(ctx, at, 4);
    let upper = AddIOp::new(ctx, lower, count);
    let upper = put(ctx, at, upper).result(ctx);
    let step = int_const(ctx, at, 1);
    let for_op = ForOp::new(ctx, lower, upper, step, vec![init]);
    let for_op = put(ctx, at, for_op);

    let body = At::End(for_op.body(ctx));
    let value = load(ctx, body, x, vector);
    let f32_i = SIToFPOp::new(ctx, for_op.induction_var(ctx), f32_ty);
    let f32_i = put(ctx, body, f32_i).result(ctx);
    let splat_i = BroadcastOp::new(ctx, f32_i, vector);
    let splat_i = put(ctx, body, splat_i).result(ctx);
    let scaled = MulFOp::new(ctx, value, splat_i);
    let scaled = put(ctx, body, scaled).result(ctx);
    let acc = AddFOp::new(ctx, for_op.iter_arg(ctx, 0), scaled);
    let acc = put(ctx, body, acc).result(ctx);
    let yield_op = YieldOp::with_values(ctx, vec![acc]);
    put(ctx, body, yield_op);

    // Pallas re-materializes the trip count after the loop.
    int_const(ctx, at, 4);
    let result = for_op.result(ctx, 0);
    store(ctx, at, o, result, vector);
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);
    module
}

/// `bf16[128, 128] x bf16[128, 128] -> f32[128, 128]` in one block.
fn pallas_bf16_matmul_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let bf16_ty: TypeHandle = BF16Type::get(ctx).into();
    let in_ty: TypeHandle = MemRefType::get(ctx, vec![128, 128], bf16_ty, MemorySpace::Vmem).into();
    let out_ty: TypeHandle = MemRefType::get(ctx, vec![128, 128], f32_ty, MemorySpace::Vmem).into();
    let in_vector: TypeHandle = VectorType::get(ctx, vec![128, 128], bf16_ty).into();
    let out_vector: TypeHandle = VectorType::get(ctx, vec![128, 128], f32_ty).into();
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let fn_ty = FunctionType::get(ctx, vec![in_ty, in_ty, out_ty], vec![]);
    let func = FuncOp::new(ctx, "bf16_matmul_kernel", fn_ty);
    set_kernel_attrs(ctx, &func, vec![], 0);
    module.append_operation(ctx, func.get_operation(), 0);
    let at = At::End(func.entry_block(ctx));
    let (a, b, o) = (func.argument(ctx, 0), func.argument(ctx, 1), func.argument(ctx, 2));
    let a = load(ctx, at, a, in_vector);
    let b = load(ctx, at, b, in_vector);
    let acc = ConstantOp::float_splat(ctx, 0.0, out_vector);
    let acc = put(ctx, at, acc).result(ctx);
    let product = MatmulOp::new(ctx, a, b, acc, DotDimensionNumbersAttr::matmul_2d());
    let product = put(ctx, at, product).result(ctx);
    store(ctx, at, o, product, out_vector);
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);
    module
}

fn vector_ty(ctx: &Context, shape: &[i64], elem: TypeHandle) -> TypeHandle {
    VectorType::get(ctx, shape.to_vec(), elem).into()
}

fn vmem_ty(ctx: &Context, shape: &[i64], elem: TypeHandle) -> TypeHandle {
    MemRefType::get(ctx, shape.to_vec(), elem, MemorySpace::Vmem).into()
}

/// Appends a kernel function `name(args)` with the attributes Pallas always
/// sets, and returns it with an insertion point at its end.
fn kernel_fn(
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

fn finish(ctx: &mut Context, at: At) {
    let ret = ReturnOp::new(ctx, vec![]);
    put(ctx, at, ret);
}

/// Index map of a one-axis grid: `(i, 0)` if `follows_grid`, else `(0, 0)`.
fn row_index_map(ctx: &mut Context, module: &ModuleOp, name: &str, follows_grid: bool) {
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

/// `keepdims` reduction along `axis` of a 2-D vector, as `jnp.max` /
/// `jnp.sum` lower: reduce into a splat of the identity of `kind`, then
/// reshape back to rank 2.
fn reduce_2d(
    ctx: &mut Context,
    at: At,
    kind: CombiningKind,
    source: Value,
    shape: [i64; 2],
    elem: TypeHandle,
    axis: usize,
) -> Value {
    let kept = shape[1 - axis];
    let reduced = vector_ty(ctx, &[kept], elem);
    let init = match kind {
        CombiningKind::Add if elem.deref(ctx).is::<FP32Type>() => {
            ConstantOp::float_splat(ctx, 0.0, reduced)
        }
        CombiningKind::Add => ConstantOp::int_splat(ctx, 0, reduced),
        CombiningKind::MaximumF => ConstantOp::float_splat(ctx, f64::NEG_INFINITY, reduced),
        CombiningKind::MinimumF => ConstantOp::float_splat(ctx, f64::INFINITY, reduced),
        CombiningKind::MaxSI => ConstantOp::int_splat(ctx, i32::MIN.into(), reduced),
        CombiningKind::MinSI => ConstantOp::int_splat(ctx, i32::MAX.into(), reduced),
    };
    let init = put(ctx, at, init).result(ctx);
    let value = MultiReductionOp::new(ctx, kind, source, init, vec![axis as i64]);
    let value = put(ctx, at, value).result(ctx);
    let mut keep_shape = shape;
    keep_shape[axis] = 1;
    let keep = vector_ty(ctx, &keep_shape, elem);
    let op = ShapeCastOp::new(ctx, value, keep);
    put(ctx, at, op).result(ctx)
}

fn broadcast(ctx: &mut Context, at: At, value: Value, to: TypeHandle) -> Value {
    let op = BroadcastOp::new(ctx, value, to);
    put(ctx, at, op).result(ctx)
}

fn float_const(ctx: &mut Context, at: At, value: f64) -> Value {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let op = ConstantOp::float(ctx, value, f32_ty);
    put(ctx, at, op).result(ctx)
}

/// Row softmax of `f32[64, 256]` in `16x256` blocks over a parallel grid.
fn pallas_softmax_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let block = vmem_ty(ctx, &[16, 256], f32_ty);
    let vector = vector_ty(ctx, &[16, 256], f32_ty);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(
        ctx,
        &module,
        "softmax_kernel",
        vec![i32, block, block],
        vec![DimensionSemantics::Parallel],
    );
    set_grid_attrs(ctx, &func, vec![4], vec![vec![16, 256], vec![16, 256]]);
    let (x, o) = (func.argument(ctx, 1), func.argument(ctx, 2));

    let x = load(ctx, at, x, vector);
    let max = reduce_2d(ctx, at, CombiningKind::MaximumF, x, [16, 256], f32_ty, 1);
    let max = broadcast(ctx, at, max, vector);
    let shifted = SubFOp::new(ctx, x, max);
    let shifted = put(ctx, at, shifted).result(ctx);
    let exp = ExpOp::new(ctx, shifted);
    let exp = put(ctx, at, exp).result(ctx);
    let sum = reduce_2d(ctx, at, CombiningKind::Add, exp, [16, 256], f32_ty, 1);
    let sum = broadcast(ctx, at, sum, vector);
    let result = DivFOp::new(ctx, exp, sum);
    let result = put(ctx, at, result).result(ctx);
    store(ctx, at, o, result, vector);
    finish(ctx, at);

    row_index_map(ctx, &module, "transform_0", true);
    row_index_map(ctx, &module, "transform_1", true);
    module
}

/// Layer norm of `bf16[32, 256]` rows in `16x256` blocks, with `f32[1, 256]`
/// scale and bias that stay in VMEM for the whole grid.
fn pallas_layernorm_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let bf16_ty: TypeHandle = BF16Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let block = vmem_ty(ctx, &[16, 256], bf16_ty);
    let param = vmem_ty(ctx, &[1, 256], f32_ty);
    let vector = vector_ty(ctx, &[16, 256], f32_ty);
    let bf16_vector = vector_ty(ctx, &[16, 256], bf16_ty);
    let param_vector = vector_ty(ctx, &[1, 256], f32_ty);
    let column = vector_ty(ctx, &[16, 1], f32_ty);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(
        ctx,
        &module,
        "layernorm_kernel",
        vec![i32, block, param, param, block],
        vec![DimensionSemantics::Parallel],
    );
    let op = func.get_operation();
    set_attr(op, ctx, &attr_names::ITERATION_BOUNDS, DenseArrayAttr::i64(vec![2]));
    let windows: Vec<AttrObj> = [vec![16, 256], vec![1, 256], vec![1, 256], vec![16, 256]]
        .into_iter()
        .enumerate()
        .map(|(i, bounds)| {
            let mut window = DictAttr::new(vec![]);
            window.0.set(
                attr_names::TRANSFORM_INDICES.clone(),
                SymbolRefAttr(format!("transform_{i}")),
            );
            window.0.set(attr_names::WINDOW_BOUNDS.clone(), DenseArrayAttr::i64(bounds));
            if i == 1 || i == 2 {
                window.0.set(
                    attr_names::PIPELINE_MODE.clone(),
                    PipelineModeAttr(PipelineMode::Synchronous),
                );
            }
            Box::new(window) as AttrObj
        })
        .collect();
    set_attr(op, ctx, &attr_names::WINDOW_PARAMS, VecAttr::new(windows));
    let (x, g, b, o) = (
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
        func.argument(ctx, 4),
    );

    let x = load(ctx, at, x, bf16_vector);
    let x = ExtFOp::new(ctx, x, vector);
    let x = put(ctx, at, x).result(ctx);
    let mean_of = |ctx: &mut Context, value: Value| {
        let sum = reduce_2d(ctx, at, CombiningKind::Add, value, [16, 256], f32_ty, 1);
        let count = float_const(ctx, at, 256.0);
        let count = broadcast(ctx, at, count, column);
        let mean = DivFOp::new(ctx, sum, count);
        put(ctx, at, mean).result(ctx)
    };
    let mean = mean_of(ctx, x);
    let mean = broadcast(ctx, at, mean, vector);
    let centered = SubFOp::new(ctx, x, mean);
    let centered = put(ctx, at, centered).result(ctx);
    let squares = MulFOp::new(ctx, centered, centered);
    let squares = put(ctx, at, squares).result(ctx);
    let variance = mean_of(ctx, squares);
    let eps = float_const(ctx, at, 1e-5);
    let eps = broadcast(ctx, at, eps, column);
    let variance = AddFOp::new(ctx, variance, eps);
    let variance = put(ctx, at, variance).result(ctx);
    let scale = RsqrtOp::new(ctx, variance);
    let scale = put(ctx, at, scale).result(ctx);
    let scale = broadcast(ctx, at, scale, vector);
    let y = MulFOp::new(ctx, centered, scale);
    let y = put(ctx, at, y).result(ctx);
    let g = load(ctx, at, g, param_vector);
    let g = broadcast(ctx, at, g, vector);
    let y = MulFOp::new(ctx, y, g);
    let y = put(ctx, at, y).result(ctx);
    let b = load(ctx, at, b, param_vector);
    let b = broadcast(ctx, at, b, vector);
    let y = AddFOp::new(ctx, y, b);
    let y = put(ctx, at, y).result(ctx);
    let y = TruncFOp::new(ctx, y, bf16_vector);
    let y = put(ctx, at, y).result(ctx);
    store(ctx, at, o, y, bf16_vector);
    finish(ctx, at);

    row_index_map(ctx, &module, "transform_0", true);
    row_index_map(ctx, &module, "transform_1", false);
    row_index_map(ctx, &module, "transform_2", false);
    row_index_map(ctx, &module, "transform_3", true);
    module
}

/// `where(col <= row, x, -inf)` on `f32[128, 128]`.
fn pallas_causal_mask_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let vmem = vmem_ty(ctx, &[128, 128], f32_ty);
    let vector = vector_ty(ctx, &[128, 128], f32_ty);
    let indices = vector_ty(ctx, &[128, 128], i32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "causal_mask_kernel", vec![vmem, vmem], vec![]);
    let (x, o) = (func.argument(ctx, 0), func.argument(ctx, 1));
    let x = load(ctx, at, x, vector);
    let row = IotaOp::new(ctx, indices, vec![0]);
    let row = put(ctx, at, row).result(ctx);
    let col = IotaOp::new(ctx, indices, vec![1]);
    let col = put(ctx, at, col).result(ctx);
    let mask = CmpIOp::new(ctx, CmpIPredicate::Sle, col, row);
    let mask = put(ctx, at, mask).result(ctx);
    let ninf = float_const(ctx, at, f64::NEG_INFINITY);
    let ninf = broadcast(ctx, at, ninf, vector);
    let result = SelectOp::new(ctx, mask, x, ninf);
    let result = put(ctx, at, result).result(ctx);
    store(ctx, at, o, result, vector);
    finish(ctx, at);
    module
}

/// exp, log, sqrt, rsqrt, tanh, abs, negation and `where(x > 1, x, 0)` of
/// `f32[8, 128]`, one output each.
fn pallas_unary_math_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let vmem = vmem_ty(ctx, &[8, 128], f32_ty);
    let vector = vector_ty(ctx, &[8, 128], f32_ty);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "unary_math_kernel", vec![vmem; 9], vec![]);
    let x = func.argument(ctx, 0);
    let x = load(ctx, at, x, vector);
    let mut results = Vec::new();
    let exp = ExpOp::new(ctx, x);
    results.push(put(ctx, at, exp).result(ctx));
    let log = LogOp::new(ctx, x);
    results.push(put(ctx, at, log).result(ctx));
    let sqrt = SqrtOp::new(ctx, x);
    results.push(put(ctx, at, sqrt).result(ctx));
    let rsqrt = RsqrtOp::new(ctx, x);
    results.push(put(ctx, at, rsqrt).result(ctx));
    let tanh = TanhOp::new(ctx, x);
    results.push(put(ctx, at, tanh).result(ctx));
    let abs = AbsFOp::new(ctx, x);
    results.push(put(ctx, at, abs).result(ctx));
    let zero = float_const(ctx, at, 0.0);
    let zero = broadcast(ctx, at, zero, vector);
    let neg = SubFOp::new(ctx, zero, x);
    results.push(put(ctx, at, neg).result(ctx));
    let one = float_const(ctx, at, 1.0);
    let one = broadcast(ctx, at, one, vector);
    let above = CmpFOp::new(ctx, CmpFPredicate::Ogt, x, one);
    let above = put(ctx, at, above).result(ctx);
    let zero = float_const(ctx, at, 0.0);
    let zero = broadcast(ctx, at, zero, vector);
    let relu = SelectOp::new(ctx, above, x, zero);
    results.push(put(ctx, at, relu).result(ctx));
    for (i, result) in results.into_iter().enumerate() {
        let o = func.argument(ctx, i + 1);
        store(ctx, at, o, result, vector);
    }
    finish(ctx, at);
    module
}

/// `f32 -> bf16`, `f32 -> s32` and `s32 -> f32` conversions of `[8, 128]`.
fn pallas_casts_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let bf16_ty: TypeHandle = BF16Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let (f32_mem, i32_mem, bf16_mem) = (
        vmem_ty(ctx, &[8, 128], f32_ty),
        vmem_ty(ctx, &[8, 128], i32),
        vmem_ty(ctx, &[8, 128], bf16_ty),
    );
    let (f32_vec, i32_vec, bf16_vec) = (
        vector_ty(ctx, &[8, 128], f32_ty),
        vector_ty(ctx, &[8, 128], i32),
        vector_ty(ctx, &[8, 128], bf16_ty),
    );
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(
        ctx,
        &module,
        "casts_kernel",
        vec![f32_mem, i32_mem, bf16_mem, i32_mem, f32_mem],
        vec![],
    );
    let arg = |ctx: &Context, i| func.argument(ctx, i);
    let x = load(ctx, at, arg(ctx, 0), f32_vec);
    let narrow = TruncFOp::new(ctx, x, bf16_vec);
    let narrow = put(ctx, at, narrow).result(ctx);
    store(ctx, at, arg(ctx, 2), narrow, bf16_vec);
    let int = FPToSIOp::new(ctx, x, i32_vec);
    let int = put(ctx, at, int).result(ctx);
    store(ctx, at, arg(ctx, 3), int, i32_vec);
    let i = load(ctx, at, arg(ctx, 1), i32_vec);
    let float = SIToFPOp::new(ctx, i, f32_vec);
    let float = put(ctx, at, float).result(ctx);
    store(ctx, at, arg(ctx, 4), float, f32_vec);
    finish(ctx, at);
    module
}

/// Reductions along axis 0: float minimum, integer sum and maximum.
fn pallas_reductions_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let (f32_mem, i32_mem) = (vmem_ty(ctx, &[8, 128], f32_ty), vmem_ty(ctx, &[8, 128], i32));
    let (f32_row_mem, i32_row_mem) =
        (vmem_ty(ctx, &[1, 128], f32_ty), vmem_ty(ctx, &[1, 128], i32));
    let (f32_vec, i32_vec) = (vector_ty(ctx, &[8, 128], f32_ty), vector_ty(ctx, &[8, 128], i32));
    let (f32_row, i32_row) = (vector_ty(ctx, &[1, 128], f32_ty), vector_ty(ctx, &[1, 128], i32));
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(
        ctx,
        &module,
        "reductions_kernel",
        vec![f32_mem, i32_mem, f32_row_mem, i32_row_mem, i32_row_mem],
        vec![],
    );
    let arg = |ctx: &Context, i| func.argument(ctx, i);
    let x = load(ctx, at, arg(ctx, 0), f32_vec);
    let min = reduce_2d(ctx, at, CombiningKind::MinimumF, x, [8, 128], f32_ty, 0);
    store(ctx, at, arg(ctx, 2), min, f32_row);
    let i = load(ctx, at, arg(ctx, 1), i32_vec);
    let sum = reduce_2d(ctx, at, CombiningKind::Add, i, [8, 128], i32, 0);
    store(ctx, at, arg(ctx, 3), sum, i32_row);
    let max = reduce_2d(ctx, at, CombiningKind::MaxSI, i, [8, 128], i32, 0);
    store(ctx, at, arg(ctx, 4), max, i32_row);
    finish(ctx, at);
    module
}

fn index_const(ctx: &mut Context, at: At, value: i64) -> Value {
    let op = ConstantOp::index(ctx, value);
    put(ctx, at, op).result(ctx)
}

/// `value * 2.0` on an `f32` vector, as Pallas lowers it.
fn double(ctx: &mut Context, at: At, value: Value, vector: TypeHandle) -> Value {
    let two = float_const(ctx, at, 2.0);
    let twos = broadcast(ctx, at, two, vector);
    let op = MulFOp::new(ctx, value, twos);
    put(ctx, at, op).result(ctx)
}

/// `pl.multiple_of(i * 8, 8)` as an `index`.
fn aligned_row(ctx: &mut Context, at: At, i: Value) -> Value {
    let eight = int_const(ctx, at, 8);
    let rows = MulIOp::new(ctx, i, eight);
    let rows = put(ctx, at, rows).result(ctx);
    let rows = AssumeMultipleOp::new(ctx, rows, 8);
    put(ctx, at, rows).result(ctx)
}

/// `o_ref[rows] = value`, rows starting at the `i32` `start`: Pallas casts
/// the offset to `index`, loads, then stores at the same indices.
fn store_rows(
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

/// `o_ref[0:8] = x_ref[56:64]`, then `o_ref[8i:8i+8] = 2 * x_ref[8i:8i+8]`
/// for `i` in `1..8`, on `f32[64, 128]`.
fn pallas_ref_slices_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let index_ty: TypeHandle = IndexType::get(ctx).into();
    let vmem = vmem_ty(ctx, &[64, 128], f32_ty);
    let vector = vector_ty(ctx, &[8, 128], f32_ty);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "ref_slices_kernel", vec![vmem, vmem], vec![]);
    let (x, o) = (func.argument(ctx, 0), func.argument(ctx, 1));

    let row = index_const(ctx, at, 56);
    let col = index_const(ctx, at, 0);
    let last = LoadOp::new(ctx, x, vec![row, col], vector);
    let last = put(ctx, at, last).result(ctx);
    store(ctx, at, o, last, vector);

    let lower = int_const(ctx, at, 1);
    let count = int_const(ctx, at, 7);
    let upper = AddIOp::new(ctx, lower, count);
    let upper = put(ctx, at, upper).result(ctx);
    let step = int_const(ctx, at, 1);
    let for_op = ForOp::new(ctx, lower, upper, step, vec![]);
    let for_op = put(ctx, at, for_op);
    let body = At::End(for_op.body(ctx));
    let start = aligned_row(ctx, body, for_op.induction_var(ctx));
    let row = IndexCastOp::new(ctx, start, index_ty);
    let row = put(ctx, body, row).result(ctx);
    let col = index_const(ctx, body, 0);
    let value = LoadOp::new(ctx, x, vec![row, col], vector);
    let value = put(ctx, body, value).result(ctx);
    let doubled = double(ctx, body, value, vector);
    store_rows(ctx, body, o, start, doubled, vector);
    let yield_op = YieldOp::new(ctx);
    put(ctx, body, yield_op);

    int_const(ctx, at, 7);
    finish(ctx, at);
    module
}

/// `ref.at[index]` for a DMA: a `view`-typed slice of `source`. With
/// `squeeze`, the slice keeps a size-1 leading dimension, then drops it.
fn dma_view(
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
fn chunk_view_types(ctx: &Context) -> (TypeHandle, TypeHandle, TypeHandle) {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let sem_elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    (
        MemRefType::get(ctx, vec![], sem_elem, MemorySpace::SemaphoreMem).into(),
        vmem_ty(ctx, &[8, 128], f32_ty),
        MemRefType::get(ctx, vec![8, 128], f32_ty, MemorySpace::Any).into(),
    )
}

/// Buffers of `copy(chunk, slot)`: (source rows, VMEM slot, semaphore), in
/// the order Pallas materializes them (semaphore, slot, source).
fn chunk_copy(
    ctx: &mut Context,
    at: At,
    (x, buf, sems): (Value, Value, Value),
    first_row: Value,
    slot: Value,
) -> (Value, Value, Value) {
    let (sem_ty, slot_ty, rows_ty) = chunk_view_types(ctx);
    let sem = dma_view(ctx, at, sems, vec![slot], sem_ty, true);
    let indices = vec![slot, int_const(ctx, at, 0), int_const(ctx, at, 0)];
    let dst = dma_view(ctx, at, buf, indices, slot_ty, true);
    let zero = int_const(ctx, at, 0);
    let src = dma_view(ctx, at, x, vec![first_row, zero], rows_ty, false);
    (src, dst, sem)
}

/// Streams `f32[64, 128]` from HBM in 8 chunks of 8 rows through two VMEM
/// slots, starting the DMA of chunk `i + 1` before working on chunk `i`.
fn pallas_double_buffer_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let index_ty: TypeHandle = IndexType::get(ctx).into();
    let i32 = i32_ty(ctx);
    let hbm: TypeHandle = MemRefType::get(ctx, vec![64, 128], f32_ty, MemorySpace::Any).into();
    let vmem = vmem_ty(ctx, &[64, 128], f32_ty);
    let slots = vmem_ty(ctx, &[2, 8, 128], f32_ty);
    let sem_elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    let sems: TypeHandle =
        MemRefType::get(ctx, vec![2], sem_elem, MemorySpace::SemaphoreMem).into();
    let vector = vector_ty(ctx, &[8, 128], f32_ty);
    let slot_vector = vector_ty(ctx, &[1, 8, 128], f32_ty);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) =
        kernel_fn(ctx, &module, "double_buffer_kernel", vec![hbm, vmem, slots, sems], vec![]);
    set_kernel_attrs(ctx, &func, vec![], 2);
    let (x, o, buf, sem) = (
        func.argument(ctx, 0),
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
    );
    let refs = (x, buf, sem);

    // copy(0, 0).start(): the slot constant is materialized before the
    // semaphore index, but used only by the buffer slice.
    let (sem_ty, slot_ty, rows_ty) = chunk_view_types(ctx);
    let slot = int_const(ctx, at, 0);
    let sem_index = int_const(ctx, at, 0);
    let sem_view = dma_view(ctx, at, sem, vec![sem_index], sem_ty, true);
    let indices = vec![slot, int_const(ctx, at, 0), int_const(ctx, at, 0)];
    let dst = dma_view(ctx, at, buf, indices, slot_ty, true);
    let indices = vec![int_const(ctx, at, 0), int_const(ctx, at, 0)];
    let src = dma_view(ctx, at, x, indices, rows_ty, false);
    let start = EnqueueDmaOp::new(ctx, src, dst, sem_view);
    put(ctx, at, start);

    let lower = int_const(ctx, at, 0);
    let count = int_const(ctx, at, 8);
    let upper = AddIOp::new(ctx, lower, count);
    let upper = put(ctx, at, upper).result(ctx);
    let step = int_const(ctx, at, 1);
    let for_op = ForOp::new(ctx, lower, upper, step, vec![]);
    let for_op = put(ctx, at, for_op);
    let body = At::End(for_op.body(ctx));
    let i = for_op.induction_var(ctx);
    let slot = floor_mod(ctx, body, i, 2);

    // when(i + 1 < n): copy(i + 1, 1 - slot).start()
    let one = int_const(ctx, body, 1);
    let next = AddIOp::new(ctx, i, one);
    let next = put(ctx, body, next).result(ctx);
    let n = int_const(ctx, body, 8);
    let more = CmpIOp::new(ctx, CmpIPredicate::Slt, next, n);
    let more = put(ctx, body, more).result(ctx);
    let wide = ExtUIOp::new(ctx, more, i32);
    let wide = put(ctx, body, wide).result(ctx);
    let zero = int_const(ctx, body, 0);
    let more = CmpIOp::new(ctx, CmpIPredicate::Ne, wide, zero);
    let more = put(ctx, body, more).result(ctx);
    let if_op = IfOp::new(ctx, more);
    let if_op = put(ctx, body, if_op);
    let then = At::Before(IfOp::terminator(if_op.then_block(ctx), ctx));
    let one = int_const(ctx, then, 1);
    let next = AddIOp::new(ctx, i, one);
    let next = put(ctx, then, next).result(ctx);
    let one = int_const(ctx, then, 1);
    let other = SubIOp::new(ctx, one, slot);
    let other = put(ctx, then, other).result(ctx);
    let eight = int_const(ctx, then, 8);
    let next_row = MulIOp::new(ctx, next, eight);
    let next_row = put(ctx, then, next_row).result(ctx);
    let (src, dst, sem_view) = chunk_copy(ctx, then, refs, next_row, other);
    let start = EnqueueDmaOp::new(ctx, src, dst, sem_view);
    put(ctx, then, start);

    // copy(i, slot).wait()
    let eight = int_const(ctx, body, 8);
    let row = MulIOp::new(ctx, i, eight);
    let row = put(ctx, body, row).result(ctx);
    let (src, dst, sem_view) = chunk_copy(ctx, body, refs, row, slot);
    let wait = WaitDma2Op::new(ctx, sem_view, src, dst);
    put(ctx, body, wait);

    // o_ref[rows] = buf[slot] * 2
    let slot_index = IndexCastOp::new(ctx, slot, index_ty);
    let slot_index = put(ctx, body, slot_index).result(ctx);
    let zeros = vec![index_const(ctx, body, 0), index_const(ctx, body, 0)];
    let mut indices = vec![slot_index];
    indices.extend(zeros);
    let value = LoadOp::new(ctx, buf, indices, slot_vector);
    let value = put(ctx, body, value).result(ctx);
    let value = ShapeCastOp::new(ctx, value, vector);
    let value = put(ctx, body, value).result(ctx);
    let doubled = double(ctx, body, value, vector);
    let start = aligned_row(ctx, body, i);
    store_rows(ctx, body, o, start, doubled, vector);
    let yield_op = YieldOp::new(ctx);
    put(ctx, body, yield_op);

    int_const(ctx, at, 8);
    finish(ctx, at);
    module
}

/// `a @ b.T` at f32 precision and `a.T @ b`, on `f32[128, 128]`.
fn pallas_dot_options_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let vmem = vmem_ty(ctx, &[128, 128], f32_ty);
    let vector = vector_ty(ctx, &[128, 128], f32_ty);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "dot_options_kernel", vec![vmem; 4], vec![]);
    let a = load(ctx, at, func.argument(ctx, 0), vector);
    let b = load(ctx, at, func.argument(ctx, 1), vector);
    for (output, transpose_lhs) in [(2, false), (3, true)] {
        let acc = ConstantOp::float_splat(ctx, 0.0, vector);
        let acc = put(ctx, at, acc).result(ctx);
        let dims = DotDimensionNumbersAttr::matmul_2d_transposed(transpose_lhs, !transpose_lhs);
        let product = MatmulOp::new(ctx, a, b, acc, dims);
        if !transpose_lhs {
            product.set_precision(ctx, ContractPrecision::Fp32);
        }
        let product = put(ctx, at, product).result(ctx);
        store(ctx, at, func.argument(ctx, output), product, vector);
    }
    finish(ctx, at);
    module
}

/// Index map of a two-axis grid: `(grid[axis], 0)`.
fn grid_axis_index_map(ctx: &mut Context, module: &ModuleOp, name: &str, axis: usize) {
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
fn when_true(ctx: &mut Context, at: At, predicate: Value) -> IfOp {
    let i32 = i32_ty(ctx);
    let wide = ExtUIOp::new(ctx, predicate, i32);
    let wide = put(ctx, at, wide).result(ctx);
    let zero = int_const(ctx, at, 0);
    let ne = CmpIOp::new(ctx, CmpIPredicate::Ne, wide, zero);
    let ne = put(ctx, at, ne).result(ctx);
    let if_op = IfOp::new(ctx, ne);
    put(ctx, at, if_op)
}

fn then_of(ctx: &Context, if_op: &IfOp) -> At {
    At::Before(IfOp::terminator(if_op.then_block(ctx), ctx))
}

/// `block * program_id + iota` along `axis`: global row or column numbers.
fn global_iota(ctx: &mut Context, at: At, program_id: Value, axis: i64) -> Value {
    let i32 = i32_ty(ctx);
    let ints = vector_ty(ctx, &[128, 128], i32);
    let block = int_const(ctx, at, 128);
    let offset = MulIOp::new(ctx, program_id, block);
    let offset = put(ctx, at, offset).result(ctx);
    let iota = IotaOp::new(ctx, ints, vec![axis]);
    let iota = put(ctx, at, iota).result(ctx);
    let offset = broadcast(ctx, at, offset, ints);
    let op = AddIOp::new(ctx, offset, iota);
    put(ctx, at, op).result(ctx)
}

/// Creates an op with `make`, inserts it and returns its result.
fn emit<T: Op>(ctx: &mut Context, at: At, make: impl FnOnce(&mut Context) -> T) -> Value {
    let op = make(ctx);
    let op = put(ctx, at, op);
    op.get_operation().deref(ctx).get_result(0)
}

/// Causal flash attention on `f32[512, 128]` with `128x128` blocks: grid
/// (query block, key block), online softmax in three scratch buffers.
fn pallas_flash_attention_module(ctx: &mut Context) -> ModuleOp {
    let f32_ty: TypeHandle = FP32Type::get(ctx).into();
    let i32 = i32_ty(ctx);
    let block = vmem_ty(ctx, &[128, 128], f32_ty);
    let vector = vector_ty(ctx, &[128, 128], f32_ty);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let mut args = vec![i32, i32];
    args.extend([block; 7]);
    let semantics = vec![DimensionSemantics::Parallel, DimensionSemantics::Arbitrary];
    let (func, at) = kernel_fn(ctx, &module, "flash_attention_kernel", args, semantics.clone());
    set_kernel_attrs(ctx, &func, semantics, 3);
    set_grid_attrs(ctx, &func, vec![4, 4], vec![vec![128, 128]; 4]);
    let arg = |ctx: &Context, i: usize| func.argument(ctx, i);
    let (qi, ki) = (arg(ctx, 0), arg(ctx, 1));
    let (q, k, v, o) = (arg(ctx, 2), arg(ctx, 3), arg(ctx, 4), arg(ctx, 5));
    let (m, l, acc) = (arg(ctx, 6), arg(ctx, 7), arg(ctx, 8));

    // ki == 0: reset the running max, sum and output.
    let first = when_eq(ctx, at, ki, 0);
    let then = then_of(ctx, &first);
    for (scratch, init) in [(m, f64::NEG_INFINITY), (l, 0.0), (acc, 0.0)] {
        let value = float_const(ctx, then, init);
        let value = broadcast(ctx, then, value, vector);
        store(ctx, then, scratch, value, vector);
    }

    // ki <= qi: fold key block ki into the running softmax.
    let visible = CmpIOp::new(ctx, CmpIPredicate::Sle, ki, qi);
    let visible = put(ctx, at, visible).result(ctx);
    let visible = when_true(ctx, at, visible);
    let then = then_of(ctx, &visible);
    let (qv, kv) = (load(ctx, then, q, vector), load(ctx, then, k, vector));
    let zeros = ConstantOp::float_splat(ctx, 0.0, vector);
    let zeros = put(ctx, then, zeros).result(ctx);
    let qk = DotDimensionNumbersAttr::matmul_2d_transposed(false, true);
    let s = emit(ctx, then, |c| MatmulOp::new(c, qv, kv, zeros, qk));
    let scale = float_const(ctx, then, 1.0 / 128f64.sqrt());
    let scale = broadcast(ctx, then, scale, vector);
    let s = emit(ctx, then, |c| MulFOp::new(c, s, scale));
    let row = global_iota(ctx, then, qi, 0);
    let col = global_iota(ctx, then, ki, 1);
    let causal = emit(ctx, then, |c| CmpIOp::new(c, CmpIPredicate::Sle, col, row));
    let masked = float_const(ctx, then, f64::NEG_INFINITY);
    let masked = broadcast(ctx, then, masked, vector);
    let s = emit(ctx, then, |c| SelectOp::new(c, causal, s, masked));
    let m_prev = load(ctx, then, m, vector);
    let row_max = reduce_2d(ctx, then, CombiningKind::MaximumF, s, [128, 128], f32_ty, 1);
    let row_max = broadcast(ctx, then, row_max, vector);
    let m_new = emit(ctx, then, |c| MaximumFOp::new(c, m_prev, row_max));
    let shifted = emit(ctx, then, |c| SubFOp::new(c, s, m_new));
    let p = emit(ctx, then, |c| ExpOp::new(c, shifted));
    let drop = emit(ctx, then, |c| SubFOp::new(c, m_prev, m_new));
    let alpha = emit(ctx, then, |c| ExpOp::new(c, drop));
    let l_prev = load(ctx, then, l, vector);
    let l_scaled = emit(ctx, then, |c| MulFOp::new(c, alpha, l_prev));
    let row_sum = reduce_2d(ctx, then, CombiningKind::Add, p, [128, 128], f32_ty, 1);
    let row_sum = broadcast(ctx, then, row_sum, vector);
    let l_new = emit(ctx, then, |c| AddFOp::new(c, l_scaled, row_sum));
    store(ctx, then, l, l_new, vector);
    let acc_prev = load(ctx, then, acc, vector);
    let acc_scaled = emit(ctx, then, |c| MulFOp::new(c, acc_prev, alpha));
    let vv = load(ctx, then, v, vector);
    let zeros = ConstantOp::float_splat(ctx, 0.0, vector);
    let zeros = put(ctx, then, zeros).result(ctx);
    let pv =
        emit(ctx, then, |c| MatmulOp::new(c, p, vv, zeros, DotDimensionNumbersAttr::matmul_2d()));
    let acc_new = emit(ctx, then, |c| AddFOp::new(c, acc_scaled, pv));
    store(ctx, then, acc, acc_new, vector);
    store(ctx, then, m, m_new, vector);

    // ki == last: normalize.
    let last = when_eq(ctx, at, ki, 3);
    let then = then_of(ctx, &last);
    let (sum, norm) = (load(ctx, then, acc, vector), load(ctx, then, l, vector));
    let out = emit(ctx, then, |c| DivFOp::new(c, sum, norm));
    store(ctx, then, o, out, vector);
    finish(ctx, at);

    for (i, axis) in [0, 1, 1, 0].into_iter().enumerate() {
        grid_axis_index_map(ctx, &module, &format!("transform_{i}"), axis);
    }
    module
}

#[test]
fn pallas_add_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_add_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "add.body.generic.mlir");
}

#[test]
fn pallas_matmul_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_matmul_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "matmul.body.generic.mlir");
}

#[test]
fn pallas_dma_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_dma_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "dma.body.generic.mlir");
}

#[test]
fn pallas_index_map_arith_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_index_map_arith_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "index_map_arith.body.generic.mlir");
}

#[test]
fn pallas_fori_loop_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_fori_loop_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "fori_loop.body.generic.mlir");
}

#[test]
fn pallas_bf16_matmul_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_bf16_matmul_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "bf16_matmul.body.generic.mlir");
}

#[test]
fn pallas_softmax_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_softmax_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "softmax.body.generic.mlir");
}

#[test]
fn pallas_layernorm_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_layernorm_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "layernorm.body.generic.mlir");
}

#[test]
fn pallas_causal_mask_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_causal_mask_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "causal_mask.body.generic.mlir");
}

#[test]
fn pallas_unary_math_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_unary_math_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "unary_math.body.generic.mlir");
}

#[test]
fn pallas_casts_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_casts_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "casts.body.generic.mlir");
}

#[test]
fn pallas_reductions_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_reductions_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "reductions.body.generic.mlir");
}

#[test]
fn pallas_ref_slices_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_ref_slices_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "ref_slices.body.generic.mlir");
}

#[test]
fn pallas_double_buffer_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_double_buffer_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "double_buffer.body.generic.mlir");
}

#[test]
fn pallas_dot_options_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_dot_options_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "dot_options.body.generic.mlir");
}

#[test]
fn pallas_flash_attention_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_flash_attention_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "flash_attention.body.generic.mlir");
}
