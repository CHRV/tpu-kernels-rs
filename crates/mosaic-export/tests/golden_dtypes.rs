//! Byte-for-byte comparison with Mosaic bodies produced by JAX/Pallas for
//! 8- and 16-bit element types: the integer and float conversions, and the
//! `int8` matrix product (see `golden.rs`).

mod common;

use common::*;
use mosaic_ir::attributes::DotDimensionNumbersAttr;
use mosaic_ir::dialects::arith::{
    CmpFOp, CmpFPredicate, ConstantOp, ExtFOp, ExtSIOp, ExtUIOp, FPToSIOp, FPToUIOp, MulIOp,
    SIToFPOp, SelectOp, TruncFOp, TruncIOp, UIToFPOp,
};
use mosaic_ir::dialects::tpu::{ConcatenateOp, MatmulOp};
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::builtin::types::{BF16Type, FP16Type, FP32Type, IntegerType, Signedness};
use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;

fn int_ty(ctx: &Context, bits: u32) -> TypeHandle {
    IntegerType::get(ctx, bits, Signedness::Signless).into()
}

/// `s8`, `u8`, `s16`, `u16`, `f16` and `f32` inputs of shape `[32, 128]`
/// converted in fifteen ways.
fn pallas_narrow_casts_module(ctx: &mut Context) -> ModuleOp {
    let (i8, i16, i32) = (int_ty(ctx, 8), int_ty(ctx, 16), int_ty(ctx, 32));
    let f16: TypeHandle = FP16Type::get(ctx).into();
    let bf16: TypeHandle = BF16Type::get(ctx).into();
    let f32: TypeHandle = FP32Type::get(ctx).into();
    let shape = [32, 128];
    let inputs = [i8, i8, i16, i16, f16, f32];
    // Element type of each result, in order.
    let outputs = [f32, f32, i32, i32, i8, i8, i8, f32, i32, f32, f16, i8, bf16, i16, i16];
    let mut args: Vec<TypeHandle> = inputs.iter().map(|&t| vmem_ty(ctx, &shape, t)).collect();
    args.extend(outputs.iter().map(|&t| vmem_ty(ctx, &shape, t)));
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "narrow_casts_kernel", args, vec![]);
    let arg = |ctx: &Context, i| func.argument(ctx, i);

    let vector = |ctx: &Context, t| vector_ty(ctx, &shape, t);
    let loaded: Vec<Value> = inputs
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let ty = vector(ctx, t);
            load(ctx, at, arg(ctx, i), ty)
        })
        .collect();
    let (s8, u8, s16, u16, h, x) =
        (loaded[0], loaded[1], loaded[2], loaded[3], loaded[4], loaded[5]);
    let (v_f32, v_i32, v_i8, v_i16, v_f16, v_bf16) = (
        vector(ctx, f32),
        vector(ctx, i32),
        vector(ctx, i8),
        vector(ctx, i16),
        vector(ctx, f16),
        vector(ctx, bf16),
    );
    let mut results: Vec<(Value, TypeHandle)> = vec![
        (emit(ctx, at, |c| SIToFPOp::new(c, s8, v_f32)), v_f32),
        (emit(ctx, at, |c| UIToFPOp::new(c, u8, v_f32)), v_f32),
        (emit(ctx, at, |c| ExtSIOp::new(c, s8, v_i32)), v_i32),
        (emit(ctx, at, |c| ExtUIOp::new(c, u8, v_i32)), v_i32),
        (emit(ctx, at, |c| FPToSIOp::new(c, x, v_i8)), v_i8),
        (emit(ctx, at, |c| FPToUIOp::new(c, x, v_i8)), v_i8),
    ];
    // (s8.astype(i32) * 3).astype(i8)
    let wide = emit(ctx, at, |c| ExtSIOp::new(c, s8, v_i32));
    let three = ConstantOp::int(ctx, 3, i32);
    let three = put(ctx, at, three).result(ctx);
    let threes = broadcast(ctx, at, three, v_i32);
    let product = emit(ctx, at, |c| MulIOp::new(c, wide, threes));
    results.push((emit(ctx, at, |c| TruncIOp::new(c, product, v_i8)), v_i8));
    results.push((emit(ctx, at, |c| SIToFPOp::new(c, s16, v_f32)), v_f32));
    results.push((emit(ctx, at, |c| ExtUIOp::new(c, u16, v_i32)), v_i32));
    results.push((emit(ctx, at, |c| ExtFOp::new(c, h, v_f32)), v_f32));
    results.push((emit(ctx, at, |c| TruncFOp::new(c, x, v_f16)), v_f16));
    // s8 -> u8 changes nothing in a signless world.
    results.push((s8, v_i8));
    results.push((emit(ctx, at, |c| SIToFPOp::new(c, s8, v_bf16)), v_bf16));
    results.push((emit(ctx, at, |c| FPToSIOp::new(c, x, v_i16)), v_i16));
    results.push((emit(ctx, at, |c| FPToUIOp::new(c, x, v_i16)), v_i16));

    for (index, (value, ty)) in results.into_iter().enumerate() {
        store(ctx, at, arg(ctx, inputs.len() + index), value, ty);
    }
    finish(ctx, at);
    module
}

/// `int8[128, 128] x int8[128, 128] -> int32[128, 128]` in one block.
fn pallas_int8_dot_module(ctx: &mut Context) -> ModuleOp {
    let (i8, i32) = (int_ty(ctx, 8), int_ty(ctx, 32));
    let in_ref = vmem_ty(ctx, &[128, 128], i8);
    let out_ref = vmem_ty(ctx, &[128, 128], i32);
    let in_vector = vector_ty(ctx, &[128, 128], i8);
    let out_vector = vector_ty(ctx, &[128, 128], i32);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) =
        kernel_fn(ctx, &module, "int8_dot_kernel", vec![in_ref, in_ref, out_ref], vec![]);
    let a = load(ctx, at, func.argument(ctx, 0), in_vector);
    let b = load(ctx, at, func.argument(ctx, 1), in_vector);
    let acc = ConstantOp::int_splat(ctx, 0, out_vector);
    let acc = put(ctx, at, acc).result(ctx);
    let product =
        emit(ctx, at, |c| MatmulOp::new(c, a, b, acc, DotDimensionNumbersAttr::matmul_2d()));
    store(ctx, at, func.argument(ctx, 2), product, out_vector);
    finish(ctx, at);
    module
}

#[test]
fn pallas_narrow_casts_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_narrow_casts_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "narrow_casts.body.generic.mlir");
}

#[test]
fn pallas_int8_dot_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_int8_dot_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "int8_dot.body.generic.mlir");
}

/// `concatenate`, `tile`, `where` with a literal on either side, and a `-inf`
/// fill, on `f32[8, 128]` inputs.
fn pallas_tile_extras_module(ctx: &mut Context) -> ModuleOp {
    let f32: TypeHandle = FP32Type::get(ctx).into();
    let (narrow, wide) = (vector_ty(ctx, &[8, 128], f32), vector_ty(ctx, &[8, 256], f32));
    let (narrow_ref, wide_ref) = (vmem_ty(ctx, &[8, 128], f32), vmem_ty(ctx, &[8, 256], f32));
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let args = vec![narrow_ref, narrow_ref, wide_ref, wide_ref, narrow_ref, narrow_ref, narrow_ref];
    let (func, at) = kernel_fn(ctx, &module, "tile_extras_kernel", args, vec![]);
    let arg = |ctx: &Context, i| func.argument(ctx, i);

    let x = load(ctx, at, arg(ctx, 0), narrow);
    let y = load(ctx, at, arg(ctx, 1), narrow);

    let joined = emit(ctx, at, |c| ConcatenateOp::new(c, vec![x, y], 1, wide));
    store(ctx, at, arg(ctx, 2), joined, wide);
    let tiled = emit(ctx, at, |c| ConcatenateOp::new(c, vec![x, x], 1, wide));
    store(ctx, at, arg(ctx, 3), tiled, wide);

    // jnp.where(x > y, x, 0.0)
    let greater = emit(ctx, at, |c| CmpFOp::new(c, CmpFPredicate::Ogt, x, y));
    let zero = float_const(ctx, at, 0.0);
    let zeros = broadcast(ctx, at, zero, narrow);
    let kept = emit(ctx, at, |c| SelectOp::new(c, greater, x, zeros));
    store(ctx, at, arg(ctx, 4), kept, narrow);
    // jnp.where(x > y, 1.0, y)
    let greater = emit(ctx, at, |c| CmpFOp::new(c, CmpFPredicate::Ogt, x, y));
    let one = float_const(ctx, at, 1.0);
    let ones = broadcast(ctx, at, one, narrow);
    let picked = emit(ctx, at, |c| SelectOp::new(c, greater, ones, y));
    store(ctx, at, arg(ctx, 5), picked, narrow);
    // jnp.full((8, 128), -jnp.inf)
    let ninf = float_const(ctx, at, f64::NEG_INFINITY);
    let ninfs = broadcast(ctx, at, ninf, narrow);
    store(ctx, at, arg(ctx, 6), ninfs, narrow);
    finish(ctx, at);
    module
}

#[test]
fn pallas_tile_extras_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_tile_extras_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "tile_extras.body.generic.mlir");
}
