//! An all-reduce written as a Mosaic kernel with remote DMAs
//! (`tpu_kernel::AllReduce`), checked and timed against XLA's
//! (`Graph::all_reduce_sum`).
//!
//! * one shot: each core sends its `f32[rows, 5120]` part into a VMEM slot
//!   of every other core, then adds the parts in core order;
//! * two shots: core `c` gathers and adds column block `c` of the parts in
//!   core order, then sends its block of the result to every other core;
//! * ring: neighbours only, a reduce-scatter then an all-gather of column
//!   blocks around the ring, both ways and in pipelined row chunks by
//!   default; also one way, in one row chunk, and (on 8 cores) in another
//!   ring order, in case the runtime's core order is not a ring of the 2x4
//!   interconnect.
//!
//! Every element of every core must be the host's sum in the kernel's order
//! for its column (`AllReduce::addition_order`), bit for bit, and identical
//! input rows must give identical output rows on every core: a row is added
//! the same way wherever it sits (XLA's all-reduce rounds each part of an
//! array in its own order). The residual variants also add a `bf16`
//! residual and round to `bf16`, what a tensor-parallel layer does after its
//! split projection. All are timed as chains of 64 rounds in one program,
//! for 16 and 128 rows.
//!
//! ```text
//! cargo run -p tpu-runtime --example rdma_all_reduce -- --emit-hlo   # for 8 cores
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example rdma_all_reduce
//! ```

use std::process::ExitCode;
use std::time::{Duration, Instant};

use mosaic_export::ExportOptions;
use tpu_kernel::{AllReduce, AllReduceStrategy, DType};
use tpu_runtime::{
    CompiledProgram, DeviceArray, Graph, MosaicCall, Runtime, Value, lower, lower_call,
};
use tpu_types::{Bf16, HostArray, spec};

type Failure = Box<dyn std::error::Error>;

const WIDTH: i64 = 5120;
/// Row counts: a decoding step (16 rows) and a chunk of a prompt (128).
const ROWS: [i64; 2] = [16, 128];
/// Rounds of the timed chains.
const ROUNDS: usize = 64;
/// Cores the emitted program is written for.
const EMITTED_CORES: i64 = 8;
/// A cycle of the 2x4 interconnect if the runtime's 8 cores snake through
/// it, `(0,0) (1,0) (1,1) (0,1) (0,2) (1,2) (1,3) (0,3)`: then `0, 1, .., 7`
/// is not a ring (core 7 is 3 hops from core 0) and this order is.
const SNAKE_RING: [i64; 8] = [0, 1, 2, 5, 6, 7, 4, 3];

/// A kernel to check and time.
struct Variant {
    name: String,
    reduce: AllReduce,
}

/// The kernels `cores` cores can run on `[rows, 5120]` parts.
fn variants(cores: i64, rows: i64, residual: bool) -> Vec<Variant> {
    let base = |strategy: AllReduceStrategy| {
        let reduce = AllReduce::new(cores, rows, WIDTH).strategy(strategy);
        if residual { reduce.residual(DType::BF16) } else { reduce }
    };
    let variant = |name: &str, reduce: AllReduce| Variant { name: name.to_owned(), reduce };
    let mut variants = vec![variant("one shot", base(AllReduceStrategy::OneShot))];
    if WIDTH % (128 * cores) == 0 {
        variants.push(variant("two shot", base(AllReduceStrategy::TwoShot)));
        variants.push(variant("ring", base(AllReduceStrategy::Ring)));
        variants.push(variant("ring one way", base(AllReduceStrategy::Ring).both_ways(false)));
        if rows >= 64 {
            let whole = base(AllReduceStrategy::Ring).row_chunks(1);
            variants.push(variant("ring in one row chunk", whole));
        }
        if cores == SNAKE_RING.len() as i64 {
            let snake = base(AllReduceStrategy::Ring).ring_order(SNAKE_RING.to_vec());
            variants.push(variant(&format!("ring order {SNAKE_RING:?}"), snake));
        }
    }
    variants
}

/// One all-reduce of `part`: by the kernel `call`, or by XLA (then `+
/// residual` in `f32`, rounded to `bf16`, as the kernel does).
fn reduce(
    g: &mut Graph,
    call: Option<&MosaicCall>,
    part: Value,
    residual: Option<Value>,
) -> Result<Value, Failure> {
    Ok(match (call, residual) {
        (Some(call), None) => g.call(call, &[part])?[0],
        (Some(call), Some(residual)) => g.call(call, &[part, residual])?[0],
        (None, None) => g.all_reduce_sum(part)?,
        (None, Some(residual)) => {
            let total = g.all_reduce_sum(part)?;
            let residual = g.convert(residual, DType::F32)?;
            let sum = g.add(total, residual)?;
            g.convert(sum, DType::BF16)?
        }
    })
}

/// `rounds` all-reduces, each one's result the next one's part.
fn chain(
    cores: i64,
    rows: i64,
    call: Option<&MosaicCall>,
    residual: bool,
    rounds: usize,
) -> Result<Graph, Failure> {
    let mut g = Graph::replicated(cores as usize);
    let mut x = g.argument(spec::f32([rows, WIDTH]));
    let r = if residual { Some(g.argument(spec::bf16([rows, WIDTH]))) } else { None };
    for round in 0..rounds {
        let y = reduce(&mut g, call, x, r)?;
        x = if residual && round + 1 < rounds { g.convert(y, DType::F32)? } else { y };
    }
    g.output(x)?;
    Ok(g)
}

/// Core `core`'s part: values of many magnitudes and both signs, so that
/// the order of the additions shows in the last bits.
fn part(core: usize, rows: i64) -> Vec<f32> {
    (0..(rows * WIDTH) as usize)
        .map(|i| {
            let x = ((i * 7919 + core * 104_729) % 10_007) as f32 / 10_007.0;
            let sign = if (i + core).is_multiple_of(3) { -1.0 } else { 1.0 };
            sign * x * 10f32.powi((i % 9) as i32 - 4)
        })
        .collect()
}

/// The residual, exact in `bf16`.
fn residual(rows: i64) -> Vec<f32> {
    (0..(rows * WIDTH) as usize).map(|i| (i % 7) as f32 * 0.5 - 1.5).collect()
}

/// The sum `reduce` computes: for each range of columns, the parts added in
/// its order (then `+ residual`, rounded to `bf16`), element by element.
fn expected(reduce: &AllReduce, parts: &[Vec<f32>], residual: Option<&[f32]>) -> Vec<f32> {
    let width = WIDTH as usize;
    let mut sum = vec![0.0f32; parts[0].len()];
    for (columns, devices) in reduce.addition_order() {
        for row in 0..sum.len() / width {
            for column in columns.start as usize..columns.end as usize {
                let i = row * width + column;
                let mut total = parts[devices[0] as usize][i];
                for &device in &devices[1..] {
                    total += parts[device as usize][i];
                }
                if let Some(residual) = residual {
                    total = Bf16::from_f32(total + residual[i]).to_f32();
                }
                sum[i] = total;
            }
        }
    }
    sum
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Rows of `values` (`[rows, 5120]`) that differ from row 0, bit for bit.
fn rows_unlike_first(values: &[f32]) -> usize {
    let width = WIDTH as usize;
    values.chunks(width).skip(1).filter(|row| !same_bits(row, &values[..width])).count()
}

fn best_ms(program: &CompiledProgram, inputs: &[&DeviceArray]) -> Result<f64, Failure> {
    let mut times: Vec<Duration> = Vec::new();
    for _ in 0..5 {
        let started = Instant::now();
        let outputs = program.run_device(inputs)?;
        outputs[0].to_host()?;
        times.push(started.elapsed());
    }
    Ok(times.iter().min().map_or(0.0, |d| 1000.0 * d.as_secs_f64()))
}

/// Parts on the cores (one array, each core's own) and the residual.
struct Inputs {
    parts: Vec<Vec<f32>>,
    shards: DeviceArray,
    residual: DeviceArray,
}

impl Inputs {
    fn upload(runtime: &Runtime, parts: Vec<Vec<f32>>, residual: &[f32]) -> Result<Self, Failure> {
        let rows = parts[0].len() as i64 / WIDTH;
        let shards = parts
            .iter()
            .map(|p| HostArray::f32([rows, WIDTH], p))
            .collect::<Result<Vec<_>, _>>()?;
        let shards = runtime.upload_shards(&shards)?;
        let residual = runtime.upload(&HostArray::bf16([rows, WIDTH], residual)?)?;
        Ok(Self { parts, shards, residual })
    }

    fn arrays(&self, with_residual: bool) -> Vec<&DeviceArray> {
        if with_residual { vec![&self.shards, &self.residual] } else { vec![&self.shards] }
    }
}

/// Checks one shape with every variant against the host and XLA, and times
/// the chains.
fn run_case(
    runtime: &Runtime,
    cores: i64,
    rows: i64,
    with_residual: bool,
) -> Result<bool, Failure> {
    let res = residual(rows);
    let res_given = with_residual.then_some(res.as_slice());
    let mixed = (0..cores as usize).map(|c| part(c, rows)).collect();
    let mixed = Inputs::upload(runtime, mixed, &res)?;
    // Every row of a core's part and of the residual the same: every row of
    // the sum must be.
    let same_res = residual(1).repeat(rows as usize);
    let same_res_given = with_residual.then_some(same_res.as_slice());
    let same = (0..cores as usize).map(|c| part(c, 1).repeat(rows as usize)).collect();
    let same = Inputs::upload(runtime, same, &same_res)?;
    let what = if with_residual {
        format!("f32[{rows}, {WIDTH}] + bf16 residual")
    } else {
        format!("f32[{rows}, {WIDTH}]")
    };
    let per_round = |ms: f64| 1000.0 * ms / ROUNDS as f64;

    let xla = runtime.compile_graph(&chain(cores, rows, None, with_residual, 1)?, "xla")?;
    let xla_sum = xla.run_device(&mixed.arrays(with_residual))?[0].to_host()?.to_f32()?;
    let in_core_order = AllReduce::new(cores, rows, WIDTH).strategy(AllReduceStrategy::OneShot);
    let want = expected(&in_core_order, &mixed.parts, res_given);
    let differ = xla_sum.iter().zip(&want).filter(|(x, w)| x.to_bits() != w.to_bits()).count();
    let xla_same = xla.run_device(&same.arrays(with_residual))?[0].to_host()?.to_f32()?;
    let xla = chain(cores, rows, None, with_residual, ROUNDS)?;
    let xla_ms = best_ms(&runtime.compile_graph(&xla, "xla_chain")?, &mixed.arrays(with_residual))?;
    println!(
        "XLA {what} on {cores} cores: {differ} of {} elements differ from the sum in core order, \
         {} of {} identical rows from row 0; {ROUNDS} rounds {xla_ms:.2} ms ({:.1} us per round)",
        want.len(),
        rows_unlike_first(&xla_same),
        rows - 1,
        per_round(xla_ms)
    );

    let mut passed = true;
    for Variant { name, reduce: kernel } in variants(cores, rows, with_residual) {
        let call = runtime.lower_kernel(&kernel.kernel()?)?;
        let once = chain(cores, rows, Some(&call), with_residual, 1)?;
        let once = runtime.compile_graph(&once, "rdma")?;
        let want = expected(&kernel, &mixed.parts, res_given);
        let want_same = expected(&kernel, &same.parts, same_res_given);
        let mut exact = true;
        let mut rows_alike = true;
        let got = once.run_device(&mixed.arrays(with_residual))?[0].to_host_shards()?;
        let got_same = once.run_device(&same.arrays(with_residual))?[0].to_host_shards()?;
        for (core, (got, got_same)) in got.iter().zip(&got_same).enumerate() {
            let (got, got_same) = (got.to_f32()?, got_same.to_f32()?);
            let core_exact = same_bits(&got, &want) && same_bits(&got_same, &want_same);
            let core_alike = rows_unlike_first(&got_same) == 0;
            if !core_exact || !core_alike {
                println!(
                    "rdma_all_reduce {name} {what}: core {core}: the sum in its order: \
                     {core_exact}, identical rows alike: {core_alike}"
                );
            }
            exact &= core_exact;
            rows_alike &= core_alike;
        }
        let timed = chain(cores, rows, Some(&call), with_residual, ROUNDS)?;
        let timed = runtime.compile_graph(&timed, "rdma_chain")?;
        let ms = best_ms(&timed, &mixed.arrays(with_residual))?;
        println!(
            "rdma_all_reduce {name} {what} on {cores} cores: every core has the sum in the \
             kernel's order: {exact}; identical rows give identical rows: {rows_alike}; \
             {ROUNDS} rounds {ms:.2} ms ({:.1} us per round)",
            per_round(ms)
        );
        passed &= exact && rows_alike;
    }
    Ok(passed)
}

fn run() -> Result<bool, Failure> {
    let runtime = Runtime::from_env()?;
    let cores = runtime.num_devices() as i64;
    let runtime = runtime.with_cores(cores as usize)?;
    let mut passed = true;
    for rows in ROWS {
        for with_residual in [false, true] {
            passed &= run_case(&runtime, cores, rows, with_residual)?;
        }
    }
    println!("rdma_all_reduce on {cores} cores: {passed}");
    Ok(passed)
}

/// Every variant of the kernel for 8 cores in one program, for
/// `check_hlo.py`.
fn emitted_program() -> Result<Graph, Failure> {
    let mut g = Graph::replicated(EMITTED_CORES as usize);
    for rows in ROWS {
        let x = g.argument(spec::f32([rows, WIDTH]));
        let r = g.argument(spec::bf16([rows, WIDTH]));
        for with_residual in [false, true] {
            for variant in variants(EMITTED_CORES, rows, with_residual) {
                let call = lower_call(&variant.reduce.kernel()?, ExportOptions::default())?;
                let y = reduce(&mut g, Some(&call), x, with_residual.then_some(r))?;
                g.output(y)?;
            }
        }
    }
    Ok(g)
}

fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let emitted: Result<(), Failure> = if flags.iter().any(|f| f == "--emit-mosaic") {
        AllReduce::new(EMITTED_CORES, ROWS[0], WIDTH)
            .kernel()
            .map_err(Failure::from)
            .and_then(|k| Ok(lower(&k, ExportOptions::default())?))
            .map(|l| print!("{}", l.mosaic))
    } else if flags.iter().any(|f| f == "--emit-hlo" || f == "--emit") {
        emitted_program().map(|g| print!("{}", g.to_stablehlo("rdma_all_reduce")))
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
