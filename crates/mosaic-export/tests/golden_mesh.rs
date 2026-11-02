//! Byte-for-byte comparison with Mosaic bodies produced by JAX/Pallas for
//! kernels that address their peers by mesh coordinate: `jax.lax.axis_index`
//! of a mesh axis and `device_id` given as a dict or a tuple of coordinates
//! (`DeviceIdType.MESH`), see `golden.rs`. Pallas recomputes the logical id
//! of a peer at every use (start, receive wait), with fresh constants.

mod common;

use common::*;
use mosaic_ir::dialects::arith::{AddIOp, ConstantOp, DivSIOp, MulIOp, RemSIOp, SubIOp};
use mosaic_ir::dialects::tpu::{
    DeviceIdOp, EnqueueDmaOp, SemBarrierOp, SemSignalOp, SemWaitOp, WaitDma2Op,
};
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::builtin::types::{FP32Type, IntegerType, Signedness};
use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{DmaSemaphoreType, MemRefType, MemorySpace};

fn hbm_f32(ctx: &Context) -> TypeHandle {
    let f32: TypeHandle = FP32Type::get(ctx).into();
    MemRefType::get(ctx, vec![8, 128], f32, MemorySpace::Any).into()
}

/// A DMA semaphore (`dims` empty) or an array of them.
fn dma_semaphores(ctx: &Context, dims: Vec<i64>) -> TypeHandle {
    let elem: TypeHandle = DmaSemaphoreType::get(ctx).into();
    MemRefType::get(ctx, dims, elem, MemorySpace::SemaphoreMem).into()
}

/// `jax.lax.axis_index` of a mesh axis of `size`, `minor` being the product
/// of the sizes of the later axes: `(device_id / minor) % size`.
fn axis_index(ctx: &mut Context, at: At, size: i64, minor: i64) -> Value {
    let device = emit(ctx, at, DeviceIdOp::new);
    let size = int_const(ctx, at, size);
    let minor = int_const(ctx, at, minor);
    let major = emit(ctx, at, |ctx| DivSIOp::new(ctx, device, minor));
    emit(ctx, at, |ctx| RemSIOp::new(ctx, major, size))
}

/// Mesh coordinates as a logical id, as `primitives.device_id_to_logical`
/// writes it: `sum(c * stride)`, Python's `sum` starting from `0`.
fn linearize(ctx: &mut Context, at: At, coordinates: &[(Value, i64)]) -> Value {
    let mut total: Option<Value> = None;
    for &(coordinate, stride) in coordinates {
        let stride = int_const(ctx, at, stride);
        let term = emit(ctx, at, |ctx| MulIOp::new(ctx, coordinate, stride));
        let sum = match total {
            None => int_const(ctx, at, 0),
            Some(sum) => sum,
        };
        total = Some(emit(ctx, at, |ctx| AddIOp::new(ctx, sum, term)));
    }
    total.unwrap_or_else(|| panic!("no coordinate"))
}

/// `x + c` then `% m` on `i32` scalars (`jax.lax.rem`).
fn add_rem(ctx: &mut Context, at: At, x: Value, c: i64, m: i64) -> Value {
    let c = int_const(ctx, at, c);
    let sum = emit(ctx, at, |ctx| AddIOp::new(ctx, x, c));
    let m = int_const(ctx, at, m);
    emit(ctx, at, |ctx| RemSIOp::new(ctx, sum, m))
}

/// Semaphore `index` (a constant already emitted) of a semaphore array.
fn semaphore_at(ctx: &mut Context, at: At, array: Value, index: Value) -> Value {
    let view = dma_semaphores(ctx, vec![]);
    dma_view(ctx, at, array, vec![index], view, true)
}

/// A ring over a 1D mesh of 8 devices: `axis_index("x")`, then a remote copy
/// to `{"x": (me + 1) % 8}`, without barrier (torch_tpu's 1D mesh test).
fn pallas_mesh_ring_module(ctx: &mut Context) -> ModuleOp {
    let hbm = hbm_f32(ctx);
    let sem = dma_semaphores(ctx, vec![]);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "mesh_ring_kernel", vec![hbm, hbm, sem, sem], vec![]);
    set_kernel_attrs(ctx, &func, vec![], 2);
    let (x, o, send, recv) = (
        func.argument(ctx, 0),
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
    );

    let me = axis_index(ctx, at, 8, 1);
    let right = add_rem(ctx, at, me, 1, 8);
    let peer = linearize(ctx, at, &[(right, 1)]);
    let start = EnqueueDmaOp::remote(ctx, x, send, o, recv, peer);
    put(ctx, at, start);
    let local = int_const(ctx, at, 0);
    let wait_send = WaitDma2Op::remote(ctx, send, o, x, Some(local), Some(local));
    put(ctx, at, wait_send);
    let peer = linearize(ctx, at, &[(right, 1)]);
    let wait_recv = WaitDma2Op::remote(ctx, recv, x, o, Some(peer), None);
    put(ctx, at, wait_recv);
    finish(ctx, at);
    module
}

/// A (dp, tp) = (2, 4) mesh: barrier signals to `{"tp": tp - 1}` and
/// `{"dp": 1 - dp}` (the other coordinate being the device's own, read
/// again with `axis_index`), then copies to `{"tp": tp + 1}` and to
/// `(1 - dp, tp)`, each with two semaphores of an array.
fn pallas_mesh_2d_module(ctx: &mut Context) -> ModuleOp {
    let hbm = hbm_f32(ctx);
    let sems = dma_semaphores(ctx, vec![4]);
    let module = ModuleOp::new(ctx, mosaic_ir::pliron::ident!("kernel"));
    let (func, at) = kernel_fn(ctx, &module, "mesh_2d_kernel", vec![hbm, hbm, hbm, sems], vec![]);
    set_kernel_attrs(ctx, &func, vec![], 1);
    let (x, along_tp, along_dp, sems) = (
        func.argument(ctx, 0),
        func.argument(ctx, 1),
        func.argument(ctx, 2),
        func.argument(ctx, 3),
    );

    let dp = axis_index(ctx, at, 2, 4);
    let tp = axis_index(ctx, at, 4, 1);
    let tp_right = add_rem(ctx, at, tp, 1, 4);
    let tp_left = add_rem(ctx, at, tp, 3, 4);
    let one = int_const(ctx, at, 1);
    let dp_other = emit(ctx, at, |ctx| SubIOp::new(ctx, one, dp));

    let barrier = emit(ctx, at, SemBarrierOp::new);
    let amount = int_const(ctx, at, 1);
    let own_dp = axis_index(ctx, at, 2, 4);
    let peer = linearize(ctx, at, &[(own_dp, 4), (tp_left, 1)]);
    let signal = SemSignalOp::remote(ctx, barrier, amount, Some(peer), None);
    put(ctx, at, signal);
    let amount = int_const(ctx, at, 1);
    let own_tp = axis_index(ctx, at, 4, 1);
    let peer = linearize(ctx, at, &[(dp_other, 4), (own_tp, 1)]);
    let signal = SemSignalOp::remote(ctx, barrier, amount, Some(peer), None);
    put(ctx, at, signal);
    let amount = int_const(ctx, at, 2);
    let i1: TypeHandle = IntegerType::get(ctx, 1, Signedness::Signless).into();
    let flag = ConstantOp::bool(ctx, true, i1);
    put(ctx, at, flag);
    let wait = SemWaitOp::new(ctx, barrier, amount);
    put(ctx, at, wait);

    // The semaphore indices are literal operands of each DMA primitive,
    // materialized first: the receive semaphore's, then the send one's.
    let recv_index = int_const(ctx, at, 1);
    let send_index = int_const(ctx, at, 0);
    let own_dp = axis_index(ctx, at, 2, 4);
    let peer = linearize(ctx, at, &[(own_dp, 4), (tp_right, 1)]);
    let send = semaphore_at(ctx, at, sems, send_index);
    let recv = semaphore_at(ctx, at, sems, recv_index);
    let start = EnqueueDmaOp::remote(ctx, x, send, along_tp, recv, peer);
    put(ctx, at, start);

    let recv_index = int_const(ctx, at, 3);
    let send_index = int_const(ctx, at, 2);
    let peer = linearize(ctx, at, &[(dp_other, 4), (tp, 1)]);
    let send = semaphore_at(ctx, at, sems, send_index);
    let recv = semaphore_at(ctx, at, sems, recv_index);
    let start = EnqueueDmaOp::remote(ctx, x, send, along_dp, recv, peer);
    put(ctx, at, start);

    // `along_tp.wait()`: the send (local, device and core 0), then what the
    // peer sent, addressed again.
    let send_index = int_const(ctx, at, 0);
    int_const(ctx, at, 1);
    let local = int_const(ctx, at, 0);
    let send = semaphore_at(ctx, at, sems, send_index);
    let wait = WaitDma2Op::remote(ctx, send, along_tp, x, Some(local), Some(local));
    put(ctx, at, wait);
    let recv_index = int_const(ctx, at, 1);
    int_const(ctx, at, 0);
    let own_dp = axis_index(ctx, at, 2, 4);
    let peer = linearize(ctx, at, &[(own_dp, 4), (tp_right, 1)]);
    let recv = semaphore_at(ctx, at, sems, recv_index);
    let wait = WaitDma2Op::remote(ctx, recv, x, along_tp, Some(peer), None);
    put(ctx, at, wait);

    // `along_dp.wait()`.
    let send_index = int_const(ctx, at, 2);
    int_const(ctx, at, 3);
    let local = int_const(ctx, at, 0);
    let send = semaphore_at(ctx, at, sems, send_index);
    let wait = WaitDma2Op::remote(ctx, send, along_dp, x, Some(local), Some(local));
    put(ctx, at, wait);
    let recv_index = int_const(ctx, at, 3);
    int_const(ctx, at, 2);
    let peer = linearize(ctx, at, &[(dp_other, 4), (tp, 1)]);
    let recv = semaphore_at(ctx, at, sems, recv_index);
    let wait = WaitDma2Op::remote(ctx, recv, x, along_dp, Some(peer), None);
    put(ctx, at, wait);
    finish(ctx, at);
    module
}

#[test]
fn pallas_mesh_ring_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_mesh_ring_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "mesh_ring.body.generic.mlir");
}

#[test]
fn pallas_mesh_2d_matches_jax_output() {
    let mut ctx = Context::new();
    let module = pallas_mesh_2d_module(&mut ctx);
    assert_matches_reference(&ctx, &module, "mesh_2d.body.generic.mlir");
}
