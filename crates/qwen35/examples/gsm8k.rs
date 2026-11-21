//! GSM8K on the TPU named by `TPU_LIBRARY_PATH`: each question as a chat
//! turn (the checkpoint's template, without thinking), answered greedily
//! with continuous batching, and scored on the number in the last
//! `\boxed{}` (or the last number of the answer) against the one after
//! `####` in the reference.
//!
//! ```text
//! gsm8k DIR TEST.jsonl [--limit 200] [--tokens 768] [--max-len 1024] [--slots 32]
//!       [--mega] [--tokenspeed | --ts-engine] [--show 3] [--in-flight N] [--warmup N] [--json FILE]
//!       [--record-tokens] [--cores N [--xla-sum | --ordered-sum]]
//! ```
//!
//! `TEST.jsonl` is the test set of `openai/grade-school-math`, one
//! `{"question": ..., "answer": ...}` per line (`tools/qwen35/get_gsm8k.py`
//! downloads it). `--mega` answers with the megakernel (up to 32 slots);
//! `--cores N` splits the model over `N` cores (`Model::load`).
//! `--tokenspeed` plans the rounds with TokenSpeed's scheduler
//! (`qwen35_tokenspeed::TsServer`) instead of `Server`, over the same passes;
//! `--ts-engine` serves with TokenSpeed's whole Rust engine
//! (`qwen35_ts_engine::TsEngine`: event loop, ingress, output processing).
//!
//! Latencies use a bounded number of submitted requests (`--in-flight`,
//! default: the server's slots). `--in-flight 0` queues the entire dataset,
//! so its request latencies include backlog waiting. `--warmup N` runs N
//! requests of at most 16 tokens before timing. `--json FILE` records
//! nearest-rank latency percentiles and per-request results; add
//! `--record-tokens` to compare token sequences between engines.
//! Throughput includes admission, prefill and decode; loading, compilation,
//! warmup, tokenization and scoring are outside that timed interval.

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::{Duration, Instant};

use qwen35::{Completion, CoreSum, Model, Numerics, Request, Sampling, Server, Tokenizer};
use qwen35_tokenspeed::TsServer;
use qwen35_ts_engine::TsEngine;
use tpu_runtime::Runtime;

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

    fn run(&mut self) -> Result<Vec<Completion>, Failure> {
        Ok(match self {
            Engine::Own(server) => server.run()?,
            Engine::TokenSpeed(server) => server.run()?,
            Engine::TsEngine(server) => server.run()?,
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

    fn waiting(&self) -> usize {
        match self {
            Engine::Own(server) => server.waiting(),
            Engine::TokenSpeed(server) => server.waiting(),
            Engine::TsEngine(server) => server.waiting(),
        }
    }

    fn slots(&self) -> usize {
        match self {
            Engine::Own(server) => server.slots(),
            Engine::TokenSpeed(server) => server.slots(),
            Engine::TsEngine(server) => server.slots(),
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

/// The question as the chat template writes a user turn and an empty
/// thinking block (`enable_thinking` off).
fn prompt(question: &str) -> String {
    format!(
        "<|im_start|>user\n{question}\nPlease reason step by step, and put your final answer \
         within \\boxed{{}}.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
}

/// `text` as a number, ignoring commas, dollars and a final period.
fn number(text: &str) -> Option<f64> {
    let cleaned: String = text.chars().filter(|c| !matches!(c, ',' | '$' | ' ' | '%')).collect();
    cleaned.trim_end_matches('.').parse().ok()
}

/// The numbers written in `text`, in order.
fn numbers(text: &str) -> Vec<f64> {
    let mut found = Vec::new();
    let mut current = String::new();
    for c in text.chars().chain([' ']) {
        let digit = c.is_ascii_digit() || (c == '.' || c == ',') && !current.is_empty();
        let sign = c == '-' && current.is_empty();
        if digit || sign {
            current.push(c);
        } else {
            if let Some(n) = number(&current) {
                found.push(n);
            }
            current.clear();
            if c == '-' {
                current.push(c);
            }
        }
    }
    found
}

/// The answer of a generation: the last number of the last `\boxed{...}`,
/// or the last number of the text.
fn extract(text: &str) -> Option<f64> {
    if let Some(start) = text.rfind("\\boxed{") {
        let rest = &text[start + "\\boxed{".len()..];
        let mut depth = 1;
        let end = rest
            .char_indices()
            .find(|&(_, c)| {
                depth += match c {
                    '{' => 1,
                    '}' => -1,
                    _ => 0,
                };
                depth == 0
            })
            .map_or(rest.len(), |(i, _)| i);
        if let Some(&n) = numbers(&rest[..end]).last() {
            return Some(n);
        }
    }
    numbers(text).last().copied()
}

/// Nearest-rank percentiles; no observation is invented between samples.
#[derive(Debug, serde::Serialize, PartialEq)]
struct Distribution {
    count: usize,
    mean: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    min: f64,
    max: f64,
}

impl Distribution {
    fn new(mut values: Vec<f64>) -> Option<Self> {
        if values.is_empty() {
            return None;
        }
        values.sort_by(f64::total_cmp);
        let percentile = |p: f64| values[(values.len() as f64 * p).ceil() as usize - 1];
        Some(Self {
            count: values.len(),
            mean: values.iter().sum::<f64>() / values.len() as f64,
            p50: percentile(0.50),
            p95: percentile(0.95),
            p99: percentile(0.99),
            min: values[0],
            max: values[values.len() - 1],
        })
    }
}

fn ms(duration: Duration) -> f64 {
    1000.0 * duration.as_secs_f64()
}

/// Average time between generated tokens of one request. A one-token
/// answer has no interval after the first token and contributes no sample.
fn tpot(completion: &Completion) -> Option<f64> {
    (completion.tokens.len() > 1).then(|| {
        ms(completion.total.saturating_sub(completion.first_token))
            / (completion.tokens.len() - 1) as f64
    })
}

fn run() -> Result<bool, Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(dir), Some(data)) = (args.first(), args.get(1)) else {
        return Err("usage: gsm8k DIR TEST.jsonl [...]".into());
    };
    let dir = PathBuf::from(dir);
    let limit = flag(&args, "--limit", 200usize);
    let tokens = flag(&args, "--tokens", 768usize);
    let max_len = flag(&args, "--max-len", 1024usize);
    let slots = flag(&args, "--slots", qwen35::SLOTS);
    let show = flag(&args, "--show", 3usize);
    let mega = args.iter().any(|a| a == "--mega");
    let tokenspeed = args.iter().any(|a| a == "--tokenspeed");
    let ts_engine = args.iter().any(|a| a == "--ts-engine");
    if tokenspeed && ts_engine {
        return Err("--tokenspeed and --ts-engine are two engines: choose one".into());
    }
    let warmup = flag(&args, "--warmup", 0usize);
    let record_tokens = args.iter().any(|a| a == "--record-tokens");
    let json_path = args.iter().position(|a| a == "--json").and_then(|i| args.get(i + 1));
    if limit == 0 || tokens == 0 {
        return Err("--limit and --tokens must be positive".into());
    }

    let mut problems = Vec::new();
    for line in std::fs::read_to_string(data)?.lines().filter(|l| !l.trim().is_empty()) {
        let record: serde_json::Value = serde_json::from_str(line)?;
        let question = record["question"].as_str().ok_or("a record has no question")?;
        let answer = record["answer"].as_str().ok_or("a record has no answer")?;
        let gold = answer.rsplit("####").next().and_then(number).ok_or("no #### answer")?;
        problems.push((question.to_owned(), gold));
        if problems.len() == limit {
            break;
        }
    }

    if problems.is_empty() {
        return Err("the dataset is empty".into());
    }
    let tokenizer = Tokenizer::from_dir(&dir)?;
    let end_of_turn = tokenizer.token_id("<|im_end|>").ok_or("no <|im_end|> token")?;
    let started = Instant::now();
    let runtime = Runtime::from_env()?.with_cores(flag(&args, "--cores", 1))?;
    let sum = if args.iter().any(|a| a == "--xla-sum") {
        CoreSum::AllReduce
    } else if args.iter().any(|a| a == "--ordered-sum") {
        CoreSum::Ordered
    } else {
        CoreSum::Rdma
    };
    let model = Model::load_split(runtime, &dir, max_len, Numerics::Bf16, sum)?;
    let model_load_seconds = started.elapsed().as_secs_f64();
    println!("loaded in {model_load_seconds:.1}s");
    let started = Instant::now();
    let mut server = match (tokenspeed, mega) {
        _ if ts_engine && mega => Engine::TsEngine(TsEngine::mega_with_slots(&model, slots)?),
        _ if ts_engine => Engine::TsEngine(TsEngine::with_slots(&model, slots)?),
        (false, true) => Engine::Own(Server::mega_with_slots(&model, slots)?),
        (false, false) => Engine::Own(Server::with_slots(&model, slots)?),
        (true, true) => Engine::TokenSpeed(TsServer::mega_with_slots(&model, slots)?),
        (true, false) => Engine::TokenSpeed(TsServer::with_slots(&model, slots)?),
    };
    let server_init_seconds = started.elapsed().as_secs_f64();
    println!("server initialized in {server_init_seconds:.1}s");
    // Keep only this many requests submitted at once. Zero is the legacy
    // all-at-once backlog; its latency includes time waiting in that queue.
    let requested_in_flight = flag(&args, "--in-flight", server.slots());
    let in_flight = if requested_in_flight == 0 { problems.len() } else { requested_in_flight };
    let mut prompt_tokens = 0;
    let mut requests = Vec::new();
    for (id, (question, _)) in problems.iter().enumerate() {
        let ids = tokenizer.encode(&prompt(question))?;
        prompt_tokens += ids.len();
        let max_new = tokens.min(max_len.saturating_sub(ids.len()));
        if max_new == 0 {
            return Err(
                format!("question {id} has no room to generate within max_len {max_len}").into()
            );
        }
        requests.push(Request {
            id: id as u64,
            prompt: ids,
            max_new,
            sampling: Sampling::greedy(),
            stop: vec![end_of_turn],
        });
    }
    let prompt_lengths: Vec<usize> = requests.iter().map(|r| r.prompt.len()).collect();
    let token_budgets: Vec<usize> = requests.iter().map(|r| r.max_new).collect();
    // Warm up the same initialized engine, with independent request states.
    let started = Instant::now();
    for request in requests.iter().take(warmup) {
        let mut request = request.clone();
        request.max_new = request.max_new.min(16);
        server.submit(request)?;
    }
    let _ = server.run()?;
    let warmup_seconds = started.elapsed().as_secs_f64();
    let warmup_requests = warmup.min(requests.len());
    let mut pending = requests.into_iter();
    let mut completions = Vec::new();
    let mut steps = Vec::new();
    let started = Instant::now();
    let mut last_progress = Instant::now();
    while pending.len() > 0 || !server.is_idle() {
        while server.active() + server.waiting() < in_flight {
            let Some(request) = pending.next() else { break };
            server.submit(request)?;
        }
        let step_started = Instant::now();
        completions.extend(server.step()?);
        steps.push(ms(step_started.elapsed()));
        if last_progress.elapsed().as_secs() >= 10 {
            println!(
                "progress: {} of {} completed in {:.1}s",
                completions.len(),
                problems.len(),
                started.elapsed().as_secs_f64()
            );
            last_progress = Instant::now();
        }
    }
    let elapsed = started.elapsed().as_secs_f64();
    completions.sort_by_key(|c| c.id);

    let (mut correct, mut generated, mut unfinished) = (0, 0, 0);
    let mut records = Vec::new();
    for completion in &completions {
        let (question, gold) = &problems[completion.id as usize];
        generated += completion.tokens.len();
        let cut = !completion
            .tokens
            .last()
            .is_some_and(|&t| t == end_of_turn || t == model.config().eos_token_id);
        unfinished += usize::from(cut);
        let text = tokenizer.decode(&completion.tokens)?;
        let answer = extract(&text);
        let right = answer.is_some_and(|a| (a - gold).abs() < 1e-6);
        correct += usize::from(right);
        records.push(serde_json::json!({
            "id": completion.id, "correct": right, "gold": gold, "answer": answer, "cut": cut,
            "prompt_tokens": prompt_lengths[completion.id as usize],
            "token_budget": token_budgets[completion.id as usize],
            "generated_tokens": completion.tokens.len(),
            "ttft_ms": ms(completion.first_token), "end_to_end_ms": ms(completion.total),
            "tpot_ms": tpot(completion),
            "tokens": if record_tokens { Some(&completion.tokens) } else { None },
        }));
        if (completion.id as usize) < show {
            println!("=== {} (gold {gold}, answer {answer:?}, {right})", completion.id);
            println!("Q: {question}");
            println!("A: {text}");
        }
    }
    let n = completions.len();
    println!(
        "GSM8K: {correct} of {n} correct ({:.1}%), {unfinished} cut at {tokens} tokens",
        100.0 * correct as f64 / n as f64
    );
    println!(
        "{} slots{}: {prompt_tokens} prompt tokens, {generated} generated ({:.0} per answer) in \
         {elapsed:.1}s, {:.0} tokens/s",
        server.slots(),
        match (mega, tokenspeed) {
            _ if ts_engine && mega => " (megakernel, TokenSpeed engine)",
            _ if ts_engine => " (TokenSpeed engine)",
            (true, true) => " (megakernel, TokenSpeed scheduler)",
            (true, false) => " (megakernel)",
            (false, true) => " (TokenSpeed scheduler)",
            (false, false) => "",
        },
        generated as f64 / n as f64,
        generated as f64 / elapsed
    );
    let ttft = Distribution::new(completions.iter().map(|c| ms(c.first_token)).collect());
    let total = Distribution::new(completions.iter().map(|c| ms(c.total)).collect());
    let tpot = Distribution::new(completions.iter().filter_map(tpot).collect());
    let steps = Distribution::new(steps);
    for (name, distribution) in
        [("TTFT", &ttft), ("request total", &total), ("TPOT per request", &tpot), ("step", &steps)]
    {
        if let Some(d) = distribution {
            println!(
                "{name}: mean {:.2}, p50 {:.2}, p95 {:.2}, p99 {:.2} ms",
                d.mean, d.p50, d.p95, d.p99
            );
        }
    }
    println!(
        "in-flight limit {in_flight}; warmup {warmup_requests} requests in {warmup_seconds:.2}s (excluded)"
    );
    if let Some(path) = json_path {
        let report = serde_json::json!({
            "dataset": "GSM8K test", "selected": "first N questions in file order",
            "engine": if mega { "megakernel" } else { "passes" }, "slots": server.slots(),
            "scheduler": if ts_engine { "ts-engine" } else if tokenspeed { "tokenspeed" } else { "qwen35" },
            "cores": flag(&args, "--cores", 1usize),
            "in_flight": in_flight, "numerics": "bf16", "sampling": "greedy", "thinking": false,
            "max_new_tokens": tokens, "max_len": max_len, "requests": n,
            "correct": correct, "accuracy": correct as f64 / n as f64, "cut": unfinished,
            "model_load_seconds": model_load_seconds, "server_init_seconds": server_init_seconds,
            "warmup_requests": warmup_requests, "warmup_seconds": warmup_seconds,
            "elapsed_seconds": elapsed, "prompt_tokens": prompt_tokens, "generated_tokens": generated,
            "output_tokens_per_second": generated as f64 / elapsed, "requests_per_second": n as f64 / elapsed,
            "ttft_ms": ttft, "request_total_ms": total, "request_average_tpot_ms": tpot, "step_ms": steps,
            "latency_protocol": "submission to first/last internally produced token; pending unsubmitted requests excluded",
            "throughput_protocol": "wall time includes admission, prefill and decode; excludes load, compile, warmup, tokenization and scoring",
            "percentile_method": "nearest rank", "per_request": records,
        });
        std::fs::write(path, serde_json::to_vec_pretty(&report)?)?;
    }
    Ok(true)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_use_nearest_rank_and_handle_empty_samples() {
        assert_eq!(Distribution::new(Vec::new()), None);
        let d = Distribution::new((1..=100).rev().map(f64::from).collect()).unwrap();
        assert_eq!((d.p50, d.p95, d.p99), (50.0, 95.0, 99.0));
        assert_eq!((d.count, d.min, d.max, d.mean), (100, 1.0, 100.0, 50.5));
        let d = Distribution::new(vec![7.0]).unwrap();
        assert_eq!((d.p50, d.p95, d.p99), (7.0, 7.0, 7.0));
    }

    #[test]
    fn tpot_excludes_first_token_and_requires_an_interval() {
        let mut c = qwen35::Completion {
            id: 0,
            tokens: vec![1],
            first_token: Duration::from_millis(100),
            total: Duration::from_millis(160),
        };
        assert_eq!(tpot(&c), None);
        c.tokens = vec![1, 2, 3, 4];
        assert_eq!(tpot(&c), Some(20.0));
    }

    #[test]
    fn extracts_the_boxed_number() {
        assert_eq!(extract("so 3 + 4 = 7, \\boxed{7}."), Some(7.0));
        assert_eq!(extract("total \\boxed{\\$1,250.50}"), Some(1250.5));
        assert_eq!(extract("it costs $18 and then 20."), Some(20.0));
        assert_eq!(extract("\\boxed{-3}"), Some(-3.0));
        assert_eq!(number(" 1,000 "), Some(1000.0));
    }
}
