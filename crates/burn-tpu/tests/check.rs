//! Burn's operations through the router, the tracer and the lowering, on
//! the check device: each read builds a program, which jaxlib verifies.

#![allow(clippy::expect_used)]

mod common;

use burn_backend::ops::{BoolTensorOps, FloatTensorOps, IntTensorOps, ModuleOps};
use burn_backend::{
    Backend, BoolStore, DType, DTypeUsage, FloatDType, IntDType, Shape, TensorData,
};
use burn_tpu::{Tpu, TpuDevice, take_checked_programs};
use common::{ready, verify};

#[test]
fn elementwise_reductions_and_products_build_valid_programs() {
    let device = TpuDevice::Check(1);
    let x = Tpu::float_from_data(TensorData::from([[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0]]), &device);
    let w = Tpu::float_from_data(TensorData::from([[1.0f32], [0.5], [0.25]]), &device);
    let e = Tpu::float_exp(x.clone());
    let s = Tpu::float_add(e, x.clone());
    let s = Tpu::float_add_scalar(s, 1.5.into());
    let rows = Tpu::float_sum_dim(s.clone(), 1);
    let product = Tpu::float_matmul(x.clone(), w);
    let below = Tpu::float_lower(x.clone(), Tpu::float_max_dim(x, 0), BoolStore::Native);
    let total = Tpu::float_sum(s);

    let data = ready(Tpu::float_into_data(rows)).expect("rows");
    assert_eq!(data.shape().as_slice(), &[2, 1]);
    let data = ready(Tpu::float_into_data(product)).expect("product");
    assert_eq!(data.shape().as_slice(), &[2, 1]);
    let data = ready(Tpu::bool_into_data(below)).expect("comparison");
    assert_eq!(data.shape().as_slice(), &[2, 3]);
    ready(Tpu::float_into_data(total)).expect("total");

    let n = Tpu::int_from_data(TensorData::from([3i32, -4, 5]), &device);
    let m = Tpu::int_add(n.clone(), n);
    ready(Tpu::int_into_data(m)).expect("integers");
    Tpu::sync(&device).expect("sync");
    verify(&take_checked_programs());
}

#[test]
fn unsupported_operations_fail_at_the_read() {
    let device = TpuDevice::Check(2);
    let x = Tpu::float_from_data(TensorData::from([1.0f32, 2.0]), &device);
    let y = Tpu::float_cumsum(x, 0);
    let error = ready(Tpu::float_into_data(y)).expect_err("cumsum is not lowered yet");
    assert!(error.to_string().contains("does not support CumSum"), "{error}");
}

#[test]
fn non_global_average_pool_is_rejected() {
    let device = TpuDevice::Check(4);
    let x = Tpu::float_from_data(TensorData::new(vec![1.0f32; 16], [1, 1, 4, 4]), &device);
    let y = Tpu::avg_pool2d(x, [2, 2], [2, 2], [0, 0], false, false);
    let error = ready(Tpu::float_into_data(y)).expect_err("non-global pooling is not implemented");
    assert!(error.to_string().contains("only a single unpadded global window"), "{error}");
}

#[test]
fn one_operation_on_several_kinds_shares_a_program() {
    let device = TpuDevice::Check(3);
    let signed = Tpu::int_from_data(TensorData::from([3i32, -4, 5]), &device);
    let unsigned = Tpu::int_from_data(TensorData::from([3u32, 4, 5]), &device);
    let real = Tpu::float_from_data(TensorData::from([3.0f32, 4.0, 5.0]), &device);
    let signed = Tpu::int_add(signed.clone(), signed);
    let unsigned = Tpu::int_add(unsigned.clone(), unsigned);
    let real = Tpu::float_add(real.clone(), real);
    Tpu::sync(&device).expect("one program for the three sums");
    ready(Tpu::int_into_data(signed)).expect("s32 sum");
    ready(Tpu::int_into_data(unsigned)).expect("u32 sum");
    ready(Tpu::float_into_data(real)).expect("f32 sum");
    verify(&take_checked_programs());
}

#[test]
fn sixty_four_bit_integers_are_stored_and_moved_not_computed() {
    let device = TpuDevice::Check(200);
    for dtype in [DType::I64, DType::U64] {
        let usage = Tpu::dtype_usage(&device, dtype);
        assert!(usage.contains(DTypeUsage::Storage), "{dtype:?}: {usage:?}");
        assert!(!Tpu::supports_dtype(&device, dtype), "{dtype:?} computes in 32 bits");
    }
    assert!(Tpu::supports_dtype(&device, DType::I32));

    // A value that 32 bits do not hold: moves and casts keep it.
    let x = Tpu::int_from_data(TensorData::from([5_000_000_000i64, 1]), &device);
    let moved = Tpu::int_reshape(x.clone(), Shape::from([2, 1]));
    ready(Tpu::int_into_data(moved)).expect("a reshape of i64");
    let real = Tpu::int_into_float(x.clone(), FloatDType::F32);
    ready(Tpu::float_into_data(real)).expect("i64 to f32");
    // Indices computed in 32 bits widen exactly.
    let image = Tpu::float_from_data(TensorData::new(vec![1.0f32; 16], [1, 1, 4, 4]), &device);
    let pooled =
        Tpu::max_pool2d_with_indices(image, [2, 2], [2, 2], [0, 0], [1, 1], false, IntDType::I64);
    ready(Tpu::int_into_data(pooled.indices)).expect("i64 indices");
    verify(&take_checked_programs());

    // Arithmetic would wrap in the 32-bit kernels: refused.
    let sum = Tpu::int_add(x.clone(), x);
    let error = ready(Tpu::int_into_data(sum)).expect_err("i64 arithmetic is refused");
    assert!(error.to_string().contains("64-bit"), "{error}");
}
