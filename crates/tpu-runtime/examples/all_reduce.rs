//! A program on every core (`Graph::replicated`): each core doubles its own
//! input with a kernel, then the cores add their results (`all_reduce_sum`,
//! XLA's all-reduce over the chips' interconnect) and add a residual in
//! `f32`, rounded to `bf16` at the end. The arrays have a buffer on every
//! core (`Runtime::with_cores`): each core's own input, the same residual. Checked against the host on as many
//! cores as the client has (one core sums to its own result), and timed: a
//! chain of 64 rounds of a kernel and an all-reduce of `f32[16, 5120]`, what
//! a tensor-parallel decoding step does per layer.
//!
//! ```text
//! cargo run -p tpu-runtime --example all_reduce -- --emit-hlo   # for 8 cores
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example all_reduce
//! ```

use std::process::ExitCode;
use std::time::{Duration, Instant};

use mosaic_export::ExportOptions;
use tpu_kernel::{DType, Kernel, KernelError, OperandSpec};
use tpu_runtime::{Arg, Graph, MosaicCall, Runtime, Value, lower, lower_call};
use tpu_types::{Bf16, HostArray, spec};

type Failure = Box<dyn std::error::Error>;

const ROWS: i64 = 16;
const COLS: i64 = 5120;
/// Rounds of the timed chain.
const ROUNDS: usize = 64;

/// `out = 2 * x` on `f32[16, 5120]`.
fn double() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("double")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let two = k.splat(2.0, x)?;
            let y = k.mul(x, two)?;
            k.store(&args.output(0)?, y)
        })
}

/// `(x, residual) -> bf16(sum over cores of 2x + residual)`.
fn sum_program(kernel: &MosaicCall, cores: usize) -> Result<Graph, Failure> {
    let mut g = Graph::replicated(cores);
    let x = g.argument(spec::f32([ROWS, COLS]));
    let residual = g.argument(spec::bf16([ROWS, COLS]));
    let doubled = g.call(kernel, &[x])?[0];
    let total = g.all_reduce_sum(doubled)?;
    let residual = g.convert(residual, DType::F32)?;
    let sum = g.add(total, residual)?;
    let out = g.convert(sum, DType::BF16)?;
    g.output(out)?;
    Ok(g)
}

/// How the array is laid out for XLA's all-reduce.
#[derive(Clone, Copy, Debug)]
enum Layout {
    /// As it is, `[rows, cols]`.
    Rows,
    /// `[cols / 128, rows, 128]`: blocks of 128 columns of every row, so
    /// that XLA's parts of the array (which it adds up each in its own
    /// order) cut across columns, not rows.
    ColumnBlocks,
    /// `[cols, rows]`.
    Transposed,
}

/// The sum over cores of `x` (`f32[rows, cols]`), the all-reduce done in
/// `layout`.
fn sum_in(g: &mut Graph, x: Value, layout: Layout) -> Result<Value, Failure> {
    Ok(match layout {
        Layout::Rows => g.all_reduce_sum(x)?,
        Layout::ColumnBlocks => {
            let blocks = g.reshape(x, &[ROWS, COLS / 128, 128])?;
            let blocks = g.transpose(blocks, &[1, 0, 2])?;
            let total = g.all_reduce_sum(blocks)?;
            let total = g.transpose(total, &[1, 0, 2])?;
            g.reshape(total, &[ROWS, COLS])?
        }
        Layout::Transposed => {
            let columns = g.transpose(x, &[1, 0])?;
            let total = g.all_reduce_sum(columns)?;
            g.transpose(total, &[1, 0])?
        }
    })
}

/// `x -> sum over cores of x`, nothing else.
fn plain_sum(cores: usize, layout: Layout) -> Result<Graph, Failure> {
    let mut g = Graph::replicated(cores);
    let x = g.argument(spec::f32([ROWS, COLS]));
    let total = sum_in(&mut g, x, layout)?;
    g.output(total)?;
    Ok(g)
}

/// `ROUNDS` times: double, then sum over cores.
fn chain_program(kernel: &MosaicCall, cores: usize, layout: Layout) -> Result<Graph, Failure> {
    let mut g = Graph::replicated(cores);
    let mut x = g.argument(spec::f32([ROWS, COLS]));
    for _ in 0..ROUNDS {
        let doubled = g.call(kernel, &[x])?[0];
        x = sum_in(&mut g, doubled, layout)?;
    }
    g.output(x)?;
    Ok(g)
}

fn best(times: &[Duration]) -> f64 {
    times.iter().min().map_or(0.0, |d| 1000.0 * d.as_secs_f64())
}

fn run(kernel: &Kernel) -> Result<bool, Failure> {
    let runtime = Runtime::from_env()?;
    let cores = runtime.num_devices();
    let runtime = runtime.with_cores(cores)?;
    let call = runtime.lower_kernel(kernel)?;
    let program = runtime.compile_graph(&sum_program(&call, cores)?, "all_reduce")?;
    let n = (ROWS * COLS) as usize;
    let input = |core: usize| -> Vec<f32> {
        (0..n).map(|i| ((i % 13) as f32 - 6.0) * (core + 1) as f32 * 0.25).collect()
    };
    let residual: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.5).collect();
    let mut want = residual.clone();
    for core in 0..cores {
        for (w, x) in want.iter_mut().zip(input(core)) {
            *w += 2.0 * x;
        }
    }
    let want: Vec<f32> = want.iter().map(|&v| Bf16::from_f32(v).to_f32()).collect();

    // Each core's own input, the same residual on every core.
    let mut inputs = Vec::new();
    for core in 0..cores {
        inputs.push(HostArray::f32([ROWS, COLS], &input(core))?);
    }
    let xs = runtime.upload_shards(&inputs)?;
    let residuals = runtime.upload(&HostArray::bf16([ROWS, COLS], &residual)?)?;
    let outputs = program.run_device(&[&xs, &residuals])?;
    let mut passed = true;
    for (core, out) in outputs[0].to_host_shards()?.iter().enumerate() {
        let ok = out.to_f32()? == want;
        println!("all_reduce on {cores} cores: core {core} has the sum: {ok}");
        passed &= ok;
    }

    // The same row on every row of each core: whether the sum of a row
    // depends on where it is (the order in which the cores' values are
    // added up), and whether it is the sum in core order.
    let row = |core: usize| -> Vec<f32> {
        (0..COLS as usize)
            .map(|i| {
                ((i * 7919 + core * 104_729) % 10_007) as f32 / 10_007.0
                    * 10f32.powi((i % 9) as i32 - 4)
            })
            .collect()
    };
    let shards = (0..cores)
        .map(|core| HostArray::f32([ROWS, COLS], &row(core).repeat(ROWS as usize)))
        .collect::<Result<Vec<_>, _>>()?;
    let identical = runtime.upload_shards(&shards)?;
    let width = COLS as usize;
    let in_order: Vec<f32> = (0..width)
        .map(|i| (0..cores).map(|core| row(core)[i]).fold(0.0f32, |acc, v| acc + v))
        .collect();
    for layout in [Layout::Rows, Layout::ColumnBlocks, Layout::Transposed] {
        let sum = runtime.compile_graph(&plain_sum(cores, layout)?, "plain_sum")?;
        let totals = sum.run_device(&[&identical])?[0].to_host()?.to_f32()?;
        let rows_differing = (1..ROWS as usize)
            .filter(|&r| totals[r * width..(r + 1) * width] != totals[..width])
            .count();
        let as_ordered = (0..ROWS as usize)
            .filter(|&r| totals[r * width..(r + 1) * width] == in_order[..])
            .count();
        println!(
            "sum of identical rows over {cores} cores ({layout:?}): {rows_differing} of {} rows \
             differ from row 0; {as_ordered} rows are the sum in core order",
            ROWS - 1
        );

        let chain = runtime.compile_graph(&chain_program(&call, cores, layout)?, "chain")?;
        let mut times = Vec::new();
        for _ in 0..5 {
            let started = Instant::now();
            let outputs = chain.call(vec![Arg::Keep(&xs)])?;
            outputs[0].to_host()?;
            times.push(started.elapsed());
        }
        let total = best(&times);
        println!(
            "{ROUNDS} rounds of a kernel and an all-reduce ({layout:?}) of f32[{ROWS}, {COLS}] on \
             {cores} cores: {total:.2} ms, {:.1} us per round",
            1000.0 * total / ROUNDS as f64
        );
    }
    Ok(passed)
}

fn main() -> ExitCode {
    let kernel = match double() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let emitted = if flags.iter().any(|f| f == "--emit-mosaic") {
        lower(&kernel, ExportOptions::default()).map(|l| print!("{}", l.mosaic)).map_err(Into::into)
    } else if flags.iter().any(|f| f == "--emit-hlo" || f == "--emit") {
        lower_call(&kernel, ExportOptions::default())
            .map_err(Failure::from)
            .and_then(|call| sum_program(&call, 8))
            .map(|g| print!("{}", g.to_stablehlo("all_reduce")))
    } else {
        return match run(&kernel) {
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
