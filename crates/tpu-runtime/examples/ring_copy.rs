//! A ring over every core of the client: each core waits at the barrier, then
//! sends its array to the next core and receives its predecessor's. All cores
//! run the same program (`Runtime::compile_replicated`); each is told its
//! successor through an SMEM input.
//!
//! On a single chip the ring has one core and loops back to itself.
//! `--emit-mosaic` prints the kernel without running anything.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_runtime::Runtime;
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("ring_copy")
        .collective_id(0)
        .input(OperandSpec::smem(spec::s32([1])))
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let next = k.smem_load(&args.smem_input(0)?, &[0.into()])?;
            let (x, out) = (args.hbm_input(1)?, args.hbm_output(0)?);
            let (send, receive) = (args.take_semaphore(0)?, args.take_semaphore(1)?);
            let barrier = k.barrier_semaphore()?;
            k.signal_remote(barrier, 1, next);
            k.wait_signal(barrier, 1);
            let copy = k.copy_remote(x, out, send, receive, next)?;
            let _ = k.wait_remote(copy);
            Ok(())
        })
}

/// Core `r`'s array: values that differ from core to core.
fn data(r: usize) -> Vec<f32> {
    (0..ROWS * COLS).map(|i| i as f32 * 0.5 + 1000.0 * r as f32).collect()
}

fn run(kernel: &Kernel) -> Result<bool, Box<dyn std::error::Error>> {
    let runtime = Runtime::from_env()?;
    let n = runtime.num_devices();
    let compiled = runtime.compile_replicated(kernel, n)?;
    let inputs: Vec<Vec<HostArray>> = (0..n)
        .map(|r| {
            let next = [((r + 1) % n) as i32];
            Ok(vec![HostArray::s32([1], &next)?, HostArray::f32([ROWS, COLS], &data(r))?])
        })
        .collect::<Result<_, tpu_types::HostArrayError>>()?;
    let outputs = compiled.run_replicated(&inputs)?;
    let mut passed = true;
    for (r, output) in outputs.iter().enumerate() {
        let got = output[0].to_f32()?;
        let want = data((r + n - 1) % n);
        let ok = got == want;
        println!("ring_copy core {r} of {n}: received core {}'s array: {ok}", (r + n - 1) % n);
        passed &= ok;
    }
    Ok(passed)
}

fn main() -> ExitCode {
    let kernel = match build_kernel() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if std::env::args().any(|a| a == "--emit-mosaic" || a == "--emit") {
        let (peer, x) = (HostArray::s32([1], &[0]), HostArray::f32([ROWS, COLS], &data(0)));
        return match (peer, x) {
            (Ok(peer), Ok(x)) => common::drive(&kernel, &[peer, x], &[]),
            _ => ExitCode::FAILURE,
        };
    }
    match run(&kernel) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
