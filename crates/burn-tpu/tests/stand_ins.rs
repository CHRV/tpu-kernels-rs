//! `BURN_TPU_CHECK_STAND_INS=1`: on the check device, an operation the
//! backend does not have gives zeros, and the operations after it still build
//! their programs. A file of its own, since the variable is read for the
//! whole process.

#![allow(clippy::expect_used)]

mod common;

use burn_backend::ops::FloatTensorOps;
use burn_backend::{Backend, TensorData};
use burn_tpu::{Tpu, TpuDevice, take_checked_programs};
use common::{ready, verify};

#[test]
fn an_unsupported_operation_stands_in_as_zeros() {
    // SAFETY: the only test of this process, so no other thread reads the
    // environment meanwhile.
    unsafe { std::env::set_var("BURN_TPU_CHECK_STAND_INS", "1") };
    let device = TpuDevice::Check(1);
    let x = Tpu::float_from_data(TensorData::from([1.0f32, 2.0]), &device);
    let y = Tpu::float_exp(Tpu::float_cumsum(x, 0));
    let data = ready(Tpu::float_into_data(y)).expect("cumsum stands in");
    assert_eq!(data.shape().as_slice(), &[2]);
    Tpu::sync(&device).expect("sync");
    verify(&take_checked_programs());
}
