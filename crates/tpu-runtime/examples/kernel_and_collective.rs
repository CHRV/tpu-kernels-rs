//! One program (`Graph::replicated`) holding XLA collectives and a kernel
//! with remote DMAs, as torch_tpu's `test_combined_collective_and_pallas`:
//! both must name the cores the same way.
//!
//! On every core `r`, with its own `x_r`:
//!
//! 1. `s = all_reduce_sum(x)`, the same on every core;
//! 2. a kernel reads its logical id `d` (`device_id`), sends `x` to device
//!    `d + 1` (into a VMEM buffer of that core) and writes `received + s` in
//!    block `d` of an otherwise zero `f32[8 n, 128]`;
//! 3. `all_reduce_sum` of those blocks: every core gets all of them, block
//!    `j` from the core with id `j`.
//!
//! Block `j` must be `x_{j - 1} + s` on every core, `x_c` being what the
//! host put on core `c`: the kernel's device ids, its remote DMAs and the
//! all-reduce agree with the runtime's core order. The values are integers,
//! so the sums do not depend on XLA's order of addition.
//!
//! ```text
//! cargo run -p tpu-runtime --example kernel_and_collective -- --emit-hlo   # for 8 cores
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example kernel_and_collective
//! ```

use std::process::ExitCode;

use mosaic_export::ExportOptions;
use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_runtime::{Graph, MosaicCall, Runtime, lower, lower_call};
use tpu_types::{HostArray, spec};

type Failure = Box<dyn std::error::Error>;

const ROWS: i64 = 8;
const COLS: i64 = 128;
/// Cores the emitted program is written for.
const EMITTED_CORES: i64 = 8;

/// `(x, s) -> part`: `x` to device `id + 1`, then `part[id] = received + s`.
fn ring_report(cores: i64) -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("ring_report")
        .collective_id(0)
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(spec::f32([cores * ROWS, COLS])))
        .scratch(ScratchSpec::Vmem(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |k, args| {
            let (x, s, part) = (args.input(0)?, args.input(1)?, args.output(0)?);
            let received = args.take_vmem(0)?;
            let (send, receive) = (args.take_semaphore(1)?, args.take_semaphore(2)?);
            let n = cores as i32;
            let me = k.device_id();
            let right = k.iadd(me, 1);
            let right = k.irem(right, n);
            let left = k.iadd(me, n - 1);
            let left = k.irem(left, n);
            let barrier = k.barrier_semaphore()?;
            k.signal_remote(barrier, 1, left);
            k.wait_signal(barrier, 1);
            let copy = k.copy_remote(x, &received, send, receive, right)?;
            let _ = k.wait_remote(copy);

            let got = k.load(&received)?;
            let sum = k.load(&s)?;
            let block = k.add(got, sum)?;
            let zeros = k.zeros_like(&part)?;
            k.store(&part, zeros)?;
            let row = k.imul(me, ROWS as i32);
            let row = k.multiple_of(row, ROWS as i32);
            k.store(&part.at([Ix::ds(row, ROWS), Ix::All]), block)
        })
}

/// `x -> all_reduce_sum(ring_report(x, all_reduce_sum(x)))`.
fn program(kernel: &MosaicCall, cores: i64) -> Result<Graph, Failure> {
    let mut g = Graph::replicated(cores as usize);
    let x = g.argument(spec::f32([ROWS, COLS]));
    let s = g.all_reduce_sum(x)?;
    let part = g.call(kernel, &[x, s])?[0];
    let gathered = g.all_reduce_sum(part)?;
    g.output(gathered)?;
    Ok(g)
}

/// Core `c`'s `x`: integers, different on every core.
fn data(c: i64) -> Vec<f32> {
    (0..ROWS * COLS).map(|i| (i % 97) as f32 + 1000.0 * c as f32).collect()
}

fn run() -> Result<bool, Failure> {
    let runtime = Runtime::from_env()?;
    let cores = runtime.num_devices() as i64;
    let runtime = runtime.with_cores(cores as usize)?;
    let call = runtime.lower_kernel(&ring_report(cores)?)?;
    let compiled = runtime.compile_graph(&program(&call, cores)?, "kernel_and_collective")?;
    let shards = (0..cores)
        .map(|c| HostArray::f32([ROWS, COLS], &data(c)))
        .collect::<Result<Vec<_>, _>>()?;
    let xs = runtime.upload_shards(&shards)?;
    let outputs = compiled.run_device(&[&xs])?;

    let size = (ROWS * COLS) as usize;
    let mut total = vec![0.0f32; size];
    for c in 0..cores {
        for (t, v) in total.iter_mut().zip(data(c)) {
            *t += v;
        }
    }
    let want: Vec<f32> = (0..cores)
        .flat_map(|j| {
            let sender = data((j + cores - 1) % cores);
            sender.into_iter().zip(total.clone()).map(|(x, s)| x + s).collect::<Vec<_>>()
        })
        .collect();
    let mut passed = true;
    for (core, got) in outputs[0].to_host_shards()?.iter().enumerate() {
        let got = got.to_f32()?;
        let blocks: Vec<bool> = (0..cores as usize)
            .map(|j| got[j * size..(j + 1) * size] == want[j * size..(j + 1) * size])
            .collect();
        let ok = blocks.iter().all(|&b| b);
        println!(
            "kernel_and_collective core {core}: block j is core j - 1's x plus the sum, for every \
             j: {ok} ({blocks:?})"
        );
        passed &= ok;
    }
    println!("kernel_and_collective on {cores} cores: {passed}");
    Ok(passed)
}

fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let emitted: Result<(), Failure> = if flags.iter().any(|f| f == "--emit-mosaic") {
        ring_report(EMITTED_CORES)
            .map_err(Failure::from)
            .and_then(|k| Ok(lower(&k, ExportOptions::default())?))
            .map(|l| print!("{}", l.mosaic))
    } else if flags.iter().any(|f| f == "--emit-hlo" || f == "--emit") {
        ring_report(EMITTED_CORES)
            .map_err(Failure::from)
            .and_then(|k| Ok(lower_call(&k, ExportOptions::default())?))
            .and_then(|call| program(&call, EMITTED_CORES))
            .map(|g| print!("{}", g.to_stablehlo("kernel_and_collective")))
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
