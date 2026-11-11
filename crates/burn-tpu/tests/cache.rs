//! The program of a run is kept by the structure of its operations: a run
//! of the same structure gives the same program text and results of the same
//! shapes, and a run of another shape gives another program. The check
//! device keeps every program it runs, cached or not.

#![allow(clippy::expect_used)]

mod common;

use std::sync::{Mutex, MutexGuard, PoisonError};

use burn_backend::ops::FloatTensorOps;
use burn_backend::{Backend, TensorData};
use burn_tpu::{Tpu, TpuDevice, take_checked_programs};
use common::{ready, verify};

/// The check device is one client for the whole process, so tests running
/// side by side would run each other's operations: they take turns.
static TURNS: Mutex<()> = Mutex::new(());

/// Runs `exp(x) + x` on `x` of `rows` by 3 values, then reads the result.
/// Returns the program(s) run and the shape of the result.
fn run(rows: usize, fill: f32) -> (Vec<String>, Vec<usize>) {
    let device = TpuDevice::Check;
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

fn turn() -> MutexGuard<'static, ()> {
    TURNS.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn a_repeated_run_gives_the_same_program_and_shape() {
    let _turn = turn();
    let (first, first_shape) = run(2, 1.0);
    let (second, second_shape) = run(2, 2.5);
    assert_eq!(first.len(), 1, "one program per read");
    assert_eq!(second.len(), 1, "one program per read");
    assert_eq!(first, second, "the same structure gives the same program");
    assert_eq!(first_shape, second_shape);
    assert_eq!(first_shape, [2, 3]);
    verify(&first);
}

#[test]
fn a_run_of_another_shape_gives_another_program() {
    let _turn = turn();
    let (small, _) = run(2, 1.0);
    let (large, shape) = run(4, 1.0);
    assert_eq!(small.len(), 1, "one program per read");
    assert_eq!(large.len(), 1, "one program per read");
    assert_ne!(small, large, "a new shape is a new program");
    assert_eq!(shape, [4, 3]);
    verify(&large);
}
