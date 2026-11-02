//! GSM8K on the TPU named by `TPU_LIBRARY_PATH`: each question as a chat
//! turn (the checkpoint's template, without thinking), answered greedily
//! with continuous batching, and scored on the number in the last
//! `\boxed{}` (or the last number of the answer) against the one after
//! `####` in the reference.
//!
//! ```text
//! gsm8k DIR TEST.jsonl [--limit 200] [--tokens 768] [--max-len 1024] [--slots 16]
//!       [--mega] [--show 3] [--cores N [--xla-sum | --ordered-sum]]
//! ```
//!
//! `TEST.jsonl` is the test set of `openai/grade-school-math`, one
//! `{"question": ..., "answer": ...}` per line (`tools/qwen35/get_gsm8k.py`
//! downloads it). `--mega` answers with the megakernel (4 slots);
//! `--cores N` splits the model over `N` cores (`Model::load`).

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use qwen35::{CoreSum, Model, Numerics, Request, Sampling, Server, Tokenizer};
use tpu_runtime::Runtime;

type Failure = Box<dyn std::error::Error>;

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
    println!("loaded in {:.1}s", started.elapsed().as_secs_f32());
    let mut server = if mega { Server::mega(&model)? } else { Server::with_slots(&model, slots)? };
    let mut prompt_tokens = 0;
    for (id, (question, _)) in problems.iter().enumerate() {
        let ids = tokenizer.encode(&prompt(question))?;
        prompt_tokens += ids.len();
        let max_new = tokens.min(max_len.saturating_sub(ids.len()));
        server.submit(Request {
            id: id as u64,
            prompt: ids,
            max_new,
            sampling: Sampling::greedy(),
            stop: vec![end_of_turn],
        })?;
    }
    let started = Instant::now();
    let mut completions = server.run()?;
    let elapsed = started.elapsed().as_secs_f64();
    completions.sort_by_key(|c| c.id);

    let (mut correct, mut generated, mut unfinished) = (0, 0, 0);
    for completion in &completions {
        let (question, gold) = &problems[completion.id as usize];
        generated += completion.tokens.len();
        if completion.tokens.last() != Some(&end_of_turn) {
            unfinished += 1;
        }
        let text = tokenizer.decode(&completion.tokens)?;
        let answer = extract(&text);
        let right = answer.is_some_and(|a| (a - gold).abs() < 1e-6);
        correct += usize::from(right);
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
        if mega { " (megakernel)" } else { "" },
        generated as f64 / n as f64,
        generated as f64 / elapsed
    );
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
    fn extracts_the_boxed_number() {
        assert_eq!(extract("so 3 + 4 = 7, \\boxed{7}."), Some(7.0));
        assert_eq!(extract("total \\boxed{\\$1,250.50}"), Some(1250.5));
        assert_eq!(extract("it costs $18 and then 20."), Some(20.0));
        assert_eq!(extract("\\boxed{-3}"), Some(-3.0));
        assert_eq!(number(" 1,000 "), Some(1000.0));
    }
}
