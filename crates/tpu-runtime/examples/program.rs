//! Kernels chained into one program (`Graph`): a hundred calls of a small
//! kernel, then an in-place update of a cache the program is donated, run as
//! one PJRT execution. Checked against the host, and timed against running
//! the same kernels one PJRT execution each.
//!
//! ```text
//! cargo run -p tpu-runtime --example program -- --emit-hlo
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example program
//! ```

use std::process::ExitCode;
use std::time::{Duration, Instant};

use mosaic_export::ExportOptions;
use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_runtime::{Arg, DeviceArray, Graph, MosaicCall, Runtime, lower, lower_call};
use tpu_types::{HostArray, spec};

type Failure = Box<dyn std::error::Error>;

const ROWS: i64 = 64;
const COLS: i64 = 128;
/// Calls of `scale_add` in the chain.
const CALLS: usize = 100;
const POSITION: i32 = 5;

/// `out = x / 2 + b` on `f32[8, 128]`.
fn scale_add() -> Result<Kernel, KernelError> {
    let t = spec::f32([8, COLS]);
    Kernel::builder("scale_add")
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x, b) = (k.load(&args.input(0)?)?, k.load(&args.input(1)?)?);
            let half = k.splat(0.5, x)?;
            let scaled = k.mul(x, half)?;
            let sum = k.add(scaled, b)?;
            k.store(&args.output(0)?, sum)
        })
}

/// Writes row 0 of `f32[8, 128]` at row `position` of an aliased cache.
fn cache_update() -> Result<Kernel, KernelError> {
    let cache = spec::f32([ROWS, COLS]);
    Kernel::builder("cache_update")
        .scalar_prefetch(spec::s32([1]))
        .input(OperandSpec::vmem(spec::f32([8, COLS])))
        .input(OperandSpec::hbm(cache.clone()))
        .output(OperandSpec::hbm(cache))
        .alias(1, 0)
        .scratch(ScratchSpec::Vmem(spec::f32([1, COLS])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let position = args.prefetch(0)?;
            let position = k.smem_load(&position, &[0.into()])?;
            let row = k.load(&args.input(0)?)?;
            let row = k.slice(row, &[0, 0], &[1, COLS])?;
            let buffer = args.take_vmem(0)?;
            k.store(&buffer, row)?;
            let semaphore = args.take_semaphore(1)?;
            let out = args.hbm_output(0)?;
            let dma = k.copy_out(buffer, out.at([Ix::ds(position, 1), Ix::All]), semaphore)?;
            let _ = k.wait(dma);
            Ok(())
        })
}

/// The program: `(x, b, position, cache) -> (y, cache)`, `y` after
/// [`CALLS`] calls of `scale_add`, the cache donated to its output.
fn program(scale: &MosaicCall, update: &MosaicCall) -> Result<Graph, Failure> {
    let mut g = Graph::new();
    let x = g.argument(spec::f32([8, COLS]));
    let b = g.argument(spec::f32([8, COLS]));
    let position = g.argument(spec::s32([1]));
    let cache = g.argument(spec::f32([ROWS, COLS]));
    let mut y = x;
    for _ in 0..CALLS {
        y = g.call(scale, &[y, b])?[0];
    }
    let updated = g.call(update, &[position, y, cache])?[0];
    g.output(y)?;
    let out = g.output(updated)?;
    g.donate(cache, out)?;
    Ok(g)
}

fn best(times: &[Duration]) -> f64 {
    times.iter().min().map_or(0.0, |d| 1000.0 * d.as_secs_f64())
}

fn run(scale: &Kernel, update: &Kernel) -> Result<bool, Failure> {
    let runtime = Runtime::from_env()?;
    let (scale_call, update_call) = (runtime.lower_kernel(scale)?, runtime.lower_kernel(update)?);
    let graph = program(&scale_call, &update_call)?;
    let started = Instant::now();
    let compiled = runtime.compile_graph(&graph, "program")?;
    println!(
        "program: {} calls of {} kernels, compiled in {:.0} ms",
        graph.call_count(),
        graph.kernel_count(),
        1000.0 * started.elapsed().as_secs_f64()
    );
    let (one_scale, one_update) = (runtime.compile(scale)?, runtime.compile(update)?);

    let n = (8 * COLS) as usize;
    let x: Vec<f32> = (0..n).map(|i| (i % 97) as f32 - 40.0).collect();
    let b: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.25).collect();
    let cache: Vec<f32> = (0..ROWS * COLS).map(|i| i as f32).collect();
    let mut want_y = x.clone();
    for _ in 0..CALLS {
        want_y = want_y.iter().zip(&b).map(|(y, b)| y * 0.5 + b).collect();
    }
    let mut want_cache = cache.clone();
    let at = (POSITION as i64 * COLS) as usize;
    want_cache[at..at + COLS as usize].copy_from_slice(&want_y[..COLS as usize]);

    let x = runtime.upload(&HostArray::f32([8, COLS], &x)?)?;
    let b = runtime.upload(&HostArray::f32([8, COLS], &b)?)?;
    let position = runtime.upload(&HostArray::s32([1], &[POSITION])?)?;
    let check = |label: &str, y: &DeviceArray, cache: &DeviceArray| -> Result<bool, Failure> {
        let ok = y.to_host()?.to_f32()? == want_y && cache.to_host()?.to_f32()? == want_cache;
        println!("{label}: y and the updated cache match the host: {ok}");
        Ok(ok)
    };

    let mut passed = true;
    let (mut together, mut apart) = (Vec::new(), Vec::new());
    for round in 0..5 {
        let fresh = runtime.upload(&HostArray::f32([ROWS, COLS], &cache)?)?;
        let started = Instant::now();
        let outputs = compiled.call(vec![
            Arg::Keep(&x),
            Arg::Keep(&b),
            Arg::Keep(&position),
            Arg::Donate(fresh),
        ])?;
        outputs[1].to_host()?;
        together.push(started.elapsed());
        if round == 0 {
            passed &= check("one program", &outputs[0], &outputs[1])?;
        }

        let fresh = runtime.upload(&HostArray::f32([ROWS, COLS], &cache)?)?;
        let started = Instant::now();
        let mut y = one_scale.run_device(&[&x, &b])?.remove(0);
        for _ in 1..CALLS {
            y = one_scale.run_device(&[&y, &b])?.remove(0);
        }
        let updated =
            one_update.call(vec![Arg::Keep(&position), Arg::Keep(&y), Arg::Donate(fresh)])?;
        updated[0].to_host()?;
        apart.push(started.elapsed());
        if round == 0 {
            passed &= check("one execution per kernel", &y, &updated[0])?;
        }
    }
    let (together, apart) = (best(&together), best(&apart));
    println!(
        "{} kernels: {together:.2} ms as one program, {apart:.2} ms one by one \
         ({:.1} us per execution saved)",
        CALLS + 1,
        1000.0 * (apart - together) / (CALLS + 1) as f64
    );
    Ok(passed)
}

fn main() -> ExitCode {
    let kernels = scale_add().and_then(|s| Ok((s, cache_update()?)));
    let (scale, update) = match kernels {
        Ok(kernels) => kernels,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let emitted = if flags.iter().any(|f| f == "--emit-mosaic") {
        lower(&scale, ExportOptions::default()).map(|l| print!("{}", l.mosaic)).map_err(Into::into)
    } else if flags.iter().any(|f| f == "--emit-hlo" || f == "--emit") {
        let options = ExportOptions::default();
        lower_call(&scale, options)
            .and_then(|s| Ok((s, lower_call(&update, options)?)))
            .map_err(Failure::from)
            .and_then(|(s, u)| program(&s, &u))
            .map(|g| print!("{}", g.to_stablehlo("program")))
    } else {
        return match run(&scale, &update) {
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
