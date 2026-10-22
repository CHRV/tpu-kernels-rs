//! Greedy generation from a prompt, on the TPU named by `TPU_LIBRARY_PATH`.
//!
//! ```text
//! generate DIR "The capital of France is" [--tokens 16] [--max-len 256]
//! ```
//!
//! Prints the new token ids, the text, and the five best logits of the
//! first new token, the format `tools/qwen35/reference.py` prints too.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use qwen35::{Model, Tokenizer};
use tpu_runtime::Runtime;

type Failure = Box<dyn std::error::Error>;

fn flag(args: &[String], name: &str, default: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn run() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().ok_or("usage: generate DIR PROMPT")?);
    let prompt = args.get(1).ok_or("usage: generate DIR PROMPT")?;
    let (new_tokens, max_len) = (flag(&args, "--tokens", 16), flag(&args, "--max-len", 256));

    let tokenizer = Tokenizer::from_dir(&dir)?;
    let ids = tokenizer.encode(prompt)?;
    let started = Instant::now();
    let model = Model::load(Runtime::from_env()?, &dir, max_len)?;
    println!("loaded in {:.1}s", started.elapsed().as_secs_f32());

    let started = Instant::now();
    let (tokens, first) = model.generate(&ids, new_tokens)?;
    let seconds = started.elapsed().as_secs_f32();
    println!(
        "{} prompt + {} new tokens in {seconds:.2}s ({:.1} ms per token)",
        ids.len(),
        tokens.len(),
        1000.0 * seconds / (ids.len() + tokens.len()) as f32
    );
    println!("prompt ids: {ids:?}");
    println!("tokens: {tokens:?}");
    println!("text: {:?}", tokenizer.decode(&tokens)?);
    let mut ranked: Vec<(usize, f32)> = first.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top: Vec<String> = ranked.iter().take(5).map(|(i, v)| format!("{i}:{v:.3}")).collect();
    println!("top5: {}", top.join(" "));
    Ok(())
}

fn main() -> ExitCode {
    run().map(|()| ExitCode::SUCCESS).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        ExitCode::FAILURE
    })
}
