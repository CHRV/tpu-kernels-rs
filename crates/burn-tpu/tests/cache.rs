//! The program of a run is kept by the structure of its operations: a run
//! of the same structure gives the same program text and results of the same
//! shapes, and a run of another shape gives another program. The check
//! device keeps every program it runs, cached or not.

#![allow(clippy::expect_used)]

mod common;

use burn_backend::ops::FloatTensorOps;
use burn_backend::ops::IntTensorOps;
use burn_backend::{Backend, Distribution, FloatDType, IntDType, TensorData};
use burn_tpu::{Tpu, TpuDevice, take_checked_programs};
use common::{ready, verify};

/// Runs `exp(x) + x` on `device` for `x` of `rows` by 3 values, then reads
/// the result. Returns the program(s) run and the shape of the result. Each
/// test has a check device of its own, so tests side by side do not run each
/// other's operations.
fn run(device: TpuDevice, rows: usize, fill: f32) -> (Vec<String>, Vec<usize>) {
    let values = vec![fill; rows * 3];
    let x = Tpu::float_from_data(TensorData::new(values, [rows, 3]), &device);
    let y = Tpu::float_add(Tpu::float_exp(x.clone()), x);
    // The program runs in `sync`, on this thread; `take_checked_programs`
    // only sees the programs of the thread it is called on.
    Tpu::sync(&device).expect("sync");
    let programs = take_checked_programs();
    let data = ready(Tpu::float_into_data(y)).expect("read");
    (programs, data.shape().iter().copied().collect())
}

#[test]
fn a_repeated_run_gives_the_same_program_and_shape() {
    let device = TpuDevice::Check(1);
    let (first, first_shape) = run(device, 2, 1.0);
    let (second, second_shape) = run(device, 2, 2.5);
    assert_eq!(first.len(), 1, "one program per read");
    assert_eq!(second.len(), 1, "one program per read");
    assert_eq!(first, second, "the same structure gives the same program");
    assert_eq!(first_shape, second_shape);
    assert_eq!(first_shape, [2, 3]);
    verify(&first);
}

#[test]
fn a_run_of_another_shape_gives_another_program() {
    let device = TpuDevice::Check(2);
    let (small, _) = run(device, 2, 1.0);
    let (large, shape) = run(device, 4, 1.0);
    assert_eq!(small.len(), 1, "one program per read");
    assert_eq!(large.len(), 1, "one program per read");
    assert_ne!(small, large, "a new shape is a new program");
    assert_eq!(shape, [4, 3]);
    verify(&large);
}

/// Draws `[rows, 3]` values of `distribution` on `device` and reads them.
/// Returns the program(s) run.
fn draw(device: TpuDevice, rows: usize, distribution: Distribution) -> Vec<String> {
    let x = Tpu::float_random([rows, 3].into(), distribution, &device, FloatDType::F32);
    Tpu::sync(&device).expect("sync");
    let programs = take_checked_programs();
    ready(Tpu::float_into_data(x)).expect("read");
    programs
}

#[test]
fn a_repeated_random_draw_gives_the_same_program() {
    // The key of each run is an operand, so only the structure is in the
    // program: two draws of one shape and distribution share it.
    let device = TpuDevice::Check(5);
    let first = draw(device, 2, Distribution::Normal(0.0, 1.0));
    let second = draw(device, 2, Distribution::Normal(0.0, 1.0));
    assert_eq!(first.len(), 1, "one program per read");
    assert_eq!(first, second, "a new key is not a new program");
    verify(&first);
}

#[test]
fn random_draws_of_each_distribution_build_valid_programs() {
    let device = TpuDevice::Check(6);
    let mut programs = Vec::new();
    for distribution in [
        Distribution::Default,
        Distribution::Uniform(-1.0, 2.0),
        Distribution::Bernoulli(0.25),
        Distribution::Normal(0.5, 2.0),
    ] {
        programs.extend(draw(device, 3, distribution));
    }
    let x =
        Tpu::int_random([3, 4].into(), Distribution::Uniform(-7.0, 9.0), &device, IntDType::I32);
    let y = Tpu::int_random([3, 4].into(), Distribution::Default, &device, IntDType::U8);
    Tpu::sync(&device).expect("sync");
    programs.extend(take_checked_programs());
    ready(Tpu::int_into_data(x)).expect("integers");
    ready(Tpu::int_into_data(y)).expect("unsigned bytes");
    verify(&programs);
}
