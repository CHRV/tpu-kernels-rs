//! Continuous batching on the TPU named by `TPU_LIBRARY_PATH`: runs the
//! same requests one after the other (`Model::generate`), then together
//! with the batched pass (`Server::new`) and, with `--mega`, with the
//! megakernel (`Server::mega`, one kernel per step), and compares the
//! throughput, the time to the first token and the tokens, which must be
//! the same for greedy decoding. `--slots` sets the batched pass's slots
//! (including the megakernel). `--tokenspeed` runs the same servers again with
//! their rounds planned by TokenSpeed's scheduler (`qwen35_tokenspeed::TsServer`,
//! the same passes), `--tokenspeed-only` with that scheduler only; their
//! "decode rounds" line times the rounds that only step, like the batched
//! steps after the first. `--ts-engine` runs them with TokenSpeed's whole Rust
//! engine instead (`qwen35_ts_engine::TsEngine`: its event loop, ingress and
//! output processing over the same passes), `--ts-engine-only` with it only.
//!
//! ```text
//! serve DIR [--requests 32] [--tokens 64] [--max-len 1024] [--every 0] [--f32]
//!           [--slots 32] [--mega] [--mega-only] [--tokenspeed] [--tokenspeed-only]
//!           [--ts-engine] [--ts-engine-only]
//!           [--profile-mega FILE]
//!           [--profile-steps 3] [--profile-compute]
//!           [--cores N [--xla-sum | --ordered-sum]]
//! ```
//!
//! With `--every K`, a new request is submitted every `K` steps instead of
//! all at once, so that requests join and leave the batch while it runs.
//! `--cores N` splits the model over `N` cores (`Model::load`); the tokens
//! of a batch then only match up to near ties (the sums over cores are
//! rounded in an order that depends on the row), which is reported but not
//! counted as a failure.

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::{Duration, Instant};

use qwen35::{Completion, CoreSum, GenerateOptions, Model, Numerics, Request, Server, Tokenizer};
use qwen35_tokenspeed::TsServer;
use qwen35_ts_engine::TsEngine;
use tpu_runtime::{Profiler, Runtime};

type Failure = Box<dyn std::error::Error>;

/// The batching server: qwen35's own, TokenSpeed's scheduler, or its engine.
// Built once per run: the size of the variants does not matter.
#[allow(clippy::large_enum_variant)]
enum Engine<'m> {
    Own(Server<'m>),
    TokenSpeed(TsServer<'m>),
    /// TokenSpeed's Rust engine (`--ts-engine`).
    TsEngine(TsEngine<'m>),
}

impl Engine<'_> {
    fn submit(&mut self, request: Request) -> Result<(), Failure> {
        match self {
            Engine::Own(server) => server.submit(request)?,
            Engine::TokenSpeed(server) => server.submit(request)?,
            Engine::TsEngine(server) => server.submit(request)?,
        }
        Ok(())
    }

    fn step(&mut self) -> Result<Vec<Completion>, Failure> {
        Ok(match self {
            Engine::Own(server) => server.step()?,
            Engine::TokenSpeed(server) => server.step()?,
            Engine::TsEngine(server) => server.step()?,
        })
    }

    fn is_idle(&self) -> bool {
        match self {
            Engine::Own(server) => server.is_idle(),
            Engine::TokenSpeed(server) => server.is_idle(),
            Engine::TsEngine(server) => server.is_idle(),
        }
    }

    fn active(&self) -> usize {
        match self {
            Engine::Own(server) => server.active(),
            Engine::TokenSpeed(server) => server.active(),
            Engine::TsEngine(server) => server.active(),
        }
    }

    fn slots(&self) -> usize {
        match self {
            Engine::Own(server) => server.slots(),
            Engine::TokenSpeed(server) => server.slots(),
            Engine::TsEngine(server) => server.slots(),
        }
    }

    /// Whether the last round only stepped (TokenSpeed's scheduler only).
    fn decoded_only(&self) -> Option<bool> {
        match self {
            Engine::Own(_) => None,
            Engine::TokenSpeed(server) => {
                let round = server.last_round();
                Some(round.stepped && round.chunk_passes == 0)
            }
            Engine::TsEngine(server) => {
                let round = server.last_round();
                Some(round.stepped && round.chunk_passes == 0)
            }
        }
    }
}

fn flag<T: FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

const PROMPTS: [&str; 8] = [
    "The capital of France is",
    "Once upon a time, in a small village by the sea, there lived",
    "def fibonacci(n):",
    "The three laws of thermodynamics are",
    "Here is a recipe for a chocolate cake:",
    "In 1969, the first humans to walk on the Moon",
    "A haiku about the ocean:",
    "The difference between a list and a tuple in Python is",
];

fn milliseconds(d: Duration) -> f64 {
    1000.0 * d.as_secs_f64()
}

/// Serves `requests` with `server`, submitting all at once or one every
/// `every` steps; prints the measures and returns the completions.
fn serve(
    label: &str,
    mut server: Engine<'_>,
    requests: &[Request],
    every: usize,
    sequential: (usize, Duration),
    profile: Option<(&Runtime, &str, usize, bool)>,
) -> Result<Vec<Completion>, Failure> {
    let started = Instant::now();
    let mut pending = requests.iter().cloned();
    let mut completions = Vec::new();
    let (mut steps, mut busy, mut batch_sizes) = (0usize, Duration::ZERO, 0usize);
    let (mut decode_busy, mut decode_steps) = (Duration::ZERO, 0usize);
    let (mut round_busy, mut decode_rounds) = (Duration::ZERO, 0usize);
    let mut profiler = None;
    let mut captured = false;
    if every == 0 {
        for request in pending.by_ref() {
            server.submit(request)?;
        }
    }
    while !server.is_idle() || pending.len() > 0 {
        // One step admits the prompts and warms the decode before capturing.
        if steps == 1
            && let Some((runtime, _, _, compute)) = profile
        {
            let options = if compute {
                Profiler::compute_and_sync_options()
            } else {
                Profiler::default_options().to_vec()
            };
            profiler = Some(runtime.plugin().start_profiler(&options)?);
        }
        if every > 0
            && steps.is_multiple_of(every)
            && let Some(request) = pending.next()
        {
            server.submit(request)?;
        }
        let step = Instant::now();
        let finished = server.step()?;
        let duration = step.elapsed();
        busy += duration;
        if steps > 0 {
            decode_busy += duration;
            decode_steps += 1;
        }
        if server.decoded_only() == Some(true) {
            round_busy += duration;
            decode_rounds += 1;
        }
        batch_sizes += server.active() + finished.len();
        completions.extend(finished);
        steps += 1;
        if let Some((_, path, count, _)) = profile
            && steps == count + 1
        {
            let trace = profiler.take().ok_or("profiler was not started")?.finish_libtpu()?;
            if trace.is_empty() {
                return Err("profiler returned an empty trace".into());
            }
            std::fs::write(path, &trace)?;
            println!("profile: wrote {} bytes to {path} ({count} decode steps)", trace.len());
            captured = true;
        }
    }
    if profile.is_some() && !captured {
        return Err("not enough decode steps for the requested profile".into());
    }
    if profile.is_some() {
        println!(
            "{label}: profiling and trace collection affect timing; benchmark separately without --profile-mega"
        );
    }
    let elapsed = started.elapsed();
    let tokens: usize = completions.iter().map(|c| c.tokens.len()).sum();
    let (sequential_tokens, sequential_time) = sequential;
    let mut first: Vec<f64> = completions.iter().map(|c| milliseconds(c.first_token)).collect();
    first.sort_by(f64::total_cmp);
    println!(
        "{label} ({} slots): {tokens} tokens in {:.0} ms, {:.1} tokens/s ({:.1}x); {steps} steps, \
         {:.1} ms per step, {:.1} requests per step on average",
        server.slots(),
        milliseconds(elapsed),
        tokens as f64 / elapsed.as_secs_f64(),
        sequential_time.as_secs_f64() / elapsed.as_secs_f64() * tokens as f64
            / sequential_tokens as f64,
        milliseconds(busy) / steps as f64,
        batch_sizes as f64 / steps as f64
    );
    if decode_steps > 0 {
        println!(
            "{label}: after first step: {decode_steps} steps, {:.3} ms/step (host elapsed)",
            milliseconds(decode_busy) / decode_steps as f64
        );
    }
    if decode_rounds > 0 {
        println!(
            "{label}: decode rounds: {decode_rounds} rounds, {:.3} ms/round (host elapsed)",
            milliseconds(round_busy) / decode_rounds as f64
        );
    }
    if let (Some(median), Some(max)) = (first.get(first.len() / 2), first.last()) {
        println!("{label}: time to first token: median {median:.0} ms, max {max:.0} ms");
    }
    Ok(completions)
}

/// How many completions have the tokens of the request run alone.
fn matching(label: &str, completions: &[Completion], alone: &[Vec<u32>]) -> usize {
    let mut same = 0;
    for completion in completions {
        let expected = alone.get(completion.id as usize).map_or(&[][..], Vec::as_slice);
        if expected == completion.tokens {
            same += 1;
        } else {
            let at = expected.iter().zip(&completion.tokens).take_while(|(a, b)| a == b).count();
            println!(
                "{label}: request {}: tokens differ from the request alone from token {at} \
                 of {} ({:?} for {:?})",
                completion.id,
                expected.len(),
                completion.tokens.get(at),
                expected.get(at)
            );
        }
    }
    println!("{label}: same tokens as alone: {same} of {}", completions.len());
    same
}

fn run() -> Result<bool, Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().ok_or("usage: serve DIR")?);
    let requests = flag(&args, "--requests", qwen35::SLOTS);
    let max_new = flag(&args, "--tokens", 64usize);
    let max_len = flag(&args, "--max-len", 1024usize);
    let every = flag(&args, "--every", 0usize);
    let slots = flag(&args, "--slots", qwen35::SLOTS);
    let numerics = if args.iter().any(|a| a == "--f32") { Numerics::F32 } else { Numerics::Bf16 };
    let mega_only = args.iter().any(|a| a == "--mega-only");
    let mega = mega_only || args.iter().any(|a| a == "--mega");
    let ts_engine_only = args.iter().any(|a| a == "--ts-engine-only");
    let ts_engine = ts_engine_only || args.iter().any(|a| a == "--ts-engine");
    let tokenspeed_only = args.iter().any(|a| a == "--tokenspeed-only");
    let tokenspeed = tokenspeed_only || args.iter().any(|a| a == "--tokenspeed");
    // Only the TokenSpeed runs asked for, without Server's.
    let others_only = tokenspeed_only || ts_engine_only;

    let tokenizer = Tokenizer::from_dir(&dir)?;
    let started = Instant::now();
    let cores = flag(&args, "--cores", 1);
    let runtime = Runtime::from_env()?.with_cores(cores)?;
    let profile_path = args
        .iter()
        .position(|a| a == "--profile-mega")
        .map(|i| args.get(i + 1).ok_or("--profile-mega requires a file path"))
        .transpose()?;
    if profile_path.is_some() && !mega {
        return Err("--profile-mega requires --mega or --mega-only".into());
    }
    let profile_steps = flag(&args, "--profile-steps", 3usize);
    if profile_steps == 0 || profile_steps >= usize::MAX - 1 {
        return Err("invalid --profile-steps".into());
    }
    let profile_runtime = runtime.clone();
    let sum = if args.iter().any(|a| a == "--xla-sum") {
        CoreSum::AllReduce
    } else if args.iter().any(|a| a == "--ordered-sum") {
        CoreSum::Ordered
    } else {
        CoreSum::Rdma
    };
    let model = Model::load_split(runtime, &dir, max_len, numerics, sum)?;
    println!("loaded in {:.1}s ({numerics:?})", started.elapsed().as_secs_f32());
    let requests: Vec<Request> = (0..requests)
        .map(|i| {
            Ok(Request {
                id: i as u64,
                prompt: tokenizer.encode(PROMPTS[i % PROMPTS.len()])?,
                max_new,
                sampling: qwen35::Sampling::greedy(),
                stop: Vec::new(),
            })
        })
        .collect::<Result<_, Failure>>()?;

    // One after the other.
    let started = Instant::now();
    let mut alone = Vec::new();
    for request in &requests {
        let generation = model.generate(&request.prompt, &GenerateOptions::greedy(max_new))?;
        alone.push(generation.tokens);
    }
    let sequential = started.elapsed();
    let sequential_tokens: usize = alone.iter().map(Vec::len).sum();
    println!(
        "one after the other: {sequential_tokens} tokens in {:.0} ms, {:.1} tokens/s",
        milliseconds(sequential),
        sequential_tokens as f64 / sequential.as_secs_f64()
    );

    let mut passed = true;
    let measured = (sequential_tokens, sequential);
    if !mega_only && !others_only {
        let server = Engine::Own(Server::with_slots(&model, slots)?);
        let completions = serve("batched", server, &requests, every, measured, None)?;
        passed &= matching("batched", &completions, &alone) == completions.len() || cores > 1;
    }
    if mega && !others_only {
        let started = Instant::now();
        let server = Engine::Own(Server::mega_with_slots(&model, slots)?);
        println!("megakernel compiled in {:.1}s", started.elapsed().as_secs_f32());
        let compute = args.iter().any(|a| a == "--profile-compute");
        let profile = profile_path.map(|p| (&profile_runtime, p.as_str(), profile_steps, compute));
        let completions = serve("megakernel", server, &requests, every, measured, profile)?;
        passed &= matching("megakernel", &completions, &alone) == completions.len();
    }
    if tokenspeed && !mega_only && !ts_engine_only {
        let server = Engine::TokenSpeed(TsServer::with_slots(&model, slots)?);
        let label = "tokenspeed batched";
        let completions = serve(label, server, &requests, every, measured, None)?;
        passed &= matching(label, &completions, &alone) == completions.len() || cores > 1;
    }
    if tokenspeed && mega && !ts_engine_only {
        let server = Engine::TokenSpeed(TsServer::mega_with_slots(&model, slots)?);
        let label = "tokenspeed megakernel";
        let completions = serve(label, server, &requests, every, measured, None)?;
        passed &= matching(label, &completions, &alone) == completions.len();
    }
    if ts_engine && !mega_only && !tokenspeed_only {
        let server = Engine::TsEngine(TsEngine::with_slots(&model, slots)?);
        let label = "ts-engine batched";
        let completions = serve(label, server, &requests, every, measured, None)?;
        passed &= matching(label, &completions, &alone) == completions.len() || cores > 1;
    }
    if ts_engine && mega && !tokenspeed_only {
        let server = Engine::TsEngine(TsEngine::mega_with_slots(&model, slots)?);
        let label = "ts-engine megakernel";
        let completions = serve(label, server, &requests, every, measured, None)?;
        passed &= matching(label, &completions, &alone) == completions.len();
    }
    Ok(passed)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
