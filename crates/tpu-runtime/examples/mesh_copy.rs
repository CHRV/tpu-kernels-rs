//! Remote DMAs addressed by mesh coordinate (`Mesh`, `axis_index`), as
//! torch_tpu's `pallas_communication_test.py` does with Pallas:
//!
//! * a ring over a 1D mesh `("x", n)` of every core: each core reads its
//!   coordinate (`axis_index`) and its logical id (`device_id`), signals the
//!   barrier of the core before it, and copies its array to `{"x": x + 1}`;
//! * a `(dp, tp) = (2, n / 2)` mesh (an even number of cores): each core
//!   sends its array one step along `tp` (`{"tp": tp + 1}`, its `dp` its
//!   own) and to the other `dp` (`(1 - dp, tp)`).
//!
//! Every core also writes its coordinates, checked against the runtime's
//! core order: core `r` must be logical device `r`, at the row-major
//! coordinates of `r`. On one chip the ring loops back to the core itself
//! and the 2D mesh is skipped.
//!
//! ```text
//! cargo run -p tpu-runtime --example mesh_copy -- --emit-hlo   # for 8 cores
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example mesh_copy
//! ```

use std::process::ExitCode;

use mosaic_export::ExportOptions;
use tpu_kernel::{
    Ix, Kernel, KernelBuilder, KernelError, Mesh, OperandSpec, Ref, Scalar, ScratchSpec,
};
use tpu_runtime::{Graph, Runtime, lower, lower_call};
use tpu_types::{HostArray, spec};

type Failure = Box<dyn std::error::Error>;

const ROWS: i64 = 8;
const COLS: i64 = 128;
/// Cores the emitted programs are written for.
const EMITTED_CORES: i64 = 8;

/// Ring over `("x", cores)`: inputs `x` (HBM); outputs the array of the core
/// before (HBM), and `[x, device_id]` in rows 0 and 1 of an `f32` tile.
fn ring(cores: i64) -> Result<Kernel, KernelError> {
    let mesh = Mesh::new([("x", cores)])?;
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("mesh_ring")
        .collective_id(0)
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::vmem(spec::f32([2, ROWS, COLS])))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |k, args| {
            let (x, received, ids) = (args.hbm_input(0)?, args.hbm_output(0)?, args.output(1)?);
            let (send, receive) = (args.take_semaphore(0)?, args.take_semaphore(1)?);
            let n = cores as i32;
            let me = k.axis_index(&mesh, "x")?;
            let right = k.iadd(me, 1);
            let right = k.irem(right, n);
            let left = k.iadd(me, n - 1);
            let left = k.irem(left, n);
            // The core before sends to this one: it may start once this one
            // runs the kernel.
            let barrier = k.barrier_semaphore()?;
            k.signal_remote(barrier, 1, mesh.along("x", left)?);
            k.wait_signal(barrier, 1);
            let copy = k.copy_remote(x, received, send, receive, mesh.along("x", right)?)?;
            let _ = k.wait_remote(copy);
            let id = k.device_id();
            write_scalars(k, &ids, &[me, id])
        })
}

/// Exchanges over `(dp, tp) = (2, cores / 2)`: input `x` (HBM); outputs the
/// array of `(dp, tp - 1)`, the array of `(1 - dp, tp)` (HBM), and `[dp,
/// tp, device_id]` in rows of an `f32` tile.
fn exchange_2d(cores: i64) -> Result<Kernel, KernelError> {
    let mesh = Mesh::new([("dp", 2), ("tp", cores / 2)])?;
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("mesh_2d")
        .collective_id(0)
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::vmem(spec::f32([3, ROWS, COLS])))
        .scratch(ScratchSpec::DmaSemaphoreGrid(vec![4]))
        .build(move |k, args| {
            let x = args.hbm_input(0)?;
            let (along_tp, along_dp) = (args.hbm_output(0)?, args.hbm_output(1)?);
            let ids = args.output(2)?;
            let sems = args.take_dma_semaphore_grid(0)?;
            let tp_size = (cores / 2) as i32;
            let dp = k.axis_index(&mesh, "dp")?;
            let tp = k.axis_index(&mesh, "tp")?;
            let tp_right = k.iadd(tp, 1);
            let tp_right = k.irem(tp_right, tp_size);
            let tp_left = k.iadd(tp, tp_size - 1);
            let tp_left = k.irem(tp_left, tp_size);
            let dp_other = k.isub(1, dp);
            // Both cores that send to this one wait for it.
            let barrier = k.barrier_semaphore()?;
            k.signal_remote(barrier, 1, mesh.along("tp", tp_left)?);
            k.signal_remote(barrier, 1, mesh.along("dp", dp_other)?);
            k.wait_signal(barrier, 2);
            let (send, receive) = (
                k.dma_semaphore_grid_at(&sems, &[0.into()])?,
                k.dma_semaphore_grid_at(&sems, &[1.into()])?,
            );
            let to_tp = k.copy_remote(x, along_tp, send, receive, mesh.along("tp", tp_right)?)?;
            let (send, receive) = (
                k.dma_semaphore_grid_at(&sems, &[2.into()])?,
                k.dma_semaphore_grid_at(&sems, &[3.into()])?,
            );
            let to_dp = k.copy_remote(x, along_dp, send, receive, mesh.at([dp_other, tp])?)?;
            let _ = k.wait_remote(to_tp);
            let _ = k.wait_remote(to_dp);
            let id = k.device_id();
            write_scalars(k, &ids, &[dp, tp, id])
        })
}

/// Fills `out[i]` (an `f32[len, 8, 128]` ref) with `values[i]`.
fn write_scalars(
    k: &mut KernelBuilder<'_>,
    out: &Ref,
    values: &[Scalar],
) -> Result<(), KernelError> {
    for (i, &value) in values.iter().enumerate() {
        let row = out.at([Ix::at(i as i32)]);
        let zeros = k.zeros_like(&row)?;
        let tile = k.broadcast(value, zeros)?;
        k.store(&row, tile)?;
    }
    Ok(())
}

/// Core `r`'s array: values that differ from core to core.
fn data(r: i64) -> Vec<f32> {
    (0..ROWS * COLS).map(|i| i as f32 * 0.5 + 1000.0 * r as f32).collect()
}

/// `[value; 8 * 128]` for each value, one after the other.
fn filled(values: &[i64]) -> Vec<f32> {
    values.iter().flat_map(|&v| vec![v as f32; (ROWS * COLS) as usize]).collect()
}

fn run_ring(runtime: &Runtime, cores: i64) -> Result<bool, Failure> {
    let kernel = ring(cores)?;
    let compiled = runtime.compile_replicated(&kernel, cores as usize)?;
    let inputs = (0..cores)
        .map(|r| Ok(vec![HostArray::f32([ROWS, COLS], &data(r))?]))
        .collect::<Result<Vec<_>, tpu_types::HostArrayError>>()?;
    let outputs = compiled.run_replicated(&inputs)?;
    let mut passed = true;
    for (r, output) in (0..cores).zip(&outputs) {
        let before = (r + cores - 1) % cores;
        let received = output[0].to_f32()? == data(before);
        let ids = output[1].to_f32()? == filled(&[r, r]);
        println!(
            "mesh_copy ring, core {r} of {cores}: axis_index and device_id are {r}: {ids}, \
             received core {before}'s array: {received}"
        );
        passed &= received && ids;
    }
    Ok(passed)
}

fn run_2d(runtime: &Runtime, cores: i64) -> Result<bool, Failure> {
    let kernel = exchange_2d(cores)?;
    let mesh = Mesh::new([("dp", 2), ("tp", cores / 2)])?;
    let compiled = runtime.compile_replicated(&kernel, cores as usize)?;
    let inputs = (0..cores)
        .map(|r| Ok(vec![HostArray::f32([ROWS, COLS], &data(r))?]))
        .collect::<Result<Vec<_>, tpu_types::HostArrayError>>()?;
    let outputs = compiled.run_replicated(&inputs)?;
    let tp_size = cores / 2;
    let mut passed = true;
    for (r, output) in (0..cores).zip(&outputs) {
        let at = mesh.coordinates(r)?;
        let (dp, tp) = (at[0], at[1]);
        let from_tp = mesh.device(&[dp, (tp + tp_size - 1) % tp_size])?;
        let from_dp = mesh.device(&[1 - dp, tp])?;
        let along_tp = output[0].to_f32()? == data(from_tp);
        let along_dp = output[1].to_f32()? == data(from_dp);
        let ids = output[2].to_f32()? == filled(&[dp, tp, r]);
        println!(
            "mesh_copy 2d (2, {tp_size}), core {r} at ({dp}, {tp}): coordinates: {ids}, from \
             core {from_tp} along tp: {along_tp}, from core {from_dp} along dp: {along_dp}"
        );
        passed &= along_tp && along_dp && ids;
    }
    Ok(passed)
}

fn run() -> Result<bool, Failure> {
    let runtime = Runtime::from_env()?;
    let cores = runtime.num_devices() as i64;
    let mut passed = run_ring(&runtime, cores)?;
    println!("mesh_copy ring on {cores} cores: {passed}");
    if cores >= 2 && cores % 2 == 0 {
        let ok = run_2d(&runtime, cores)?;
        println!("mesh_copy 2d (2, {}) on {cores} cores: {ok}", cores / 2);
        passed &= ok;
    } else {
        println!("mesh_copy 2d: skipped, it needs an even number of cores ({cores} here)");
    }
    println!("mesh_copy on {cores} cores: {passed}");
    Ok(passed)
}

/// Both kernels for 8 cores in one program, for `check_hlo.py`.
fn emitted_program() -> Result<Graph, Failure> {
    let ring = lower_call(&ring(EMITTED_CORES)?, ExportOptions::default())?;
    let exchange = lower_call(&exchange_2d(EMITTED_CORES)?, ExportOptions::default())?;
    let mut g = Graph::replicated(EMITTED_CORES as usize);
    let x = g.argument(spec::f32([ROWS, COLS]));
    for value in g.call(&ring, &[x])? {
        g.output(value)?;
    }
    for value in g.call(&exchange, &[x])? {
        g.output(value)?;
    }
    Ok(g)
}

fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let emitted: Result<(), Failure> = if flags.iter().any(|f| f == "--emit-mosaic") {
        ring(EMITTED_CORES)
            .map_err(Failure::from)
            .and_then(|k| Ok(lower(&k, ExportOptions::default())?))
            .map(|l| print!("{}", l.mosaic))
    } else if flags.iter().any(|f| f == "--emit-hlo" || f == "--emit") {
        emitted_program().map(|g| print!("{}", g.to_stablehlo("mesh_copy")))
    } else {
        return match run() {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::FAILURE,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    };
    match emitted {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
