//! Native TPU text generation from the mounted W4A16 AutoRound checkpoint.
//! generate DIR PROMPT [--tokens N] [--max-len N] [--weight-cache-mib N]
//! [--hot-pages N] [--chat] [--thinking] [--temperature T] [--seed N]
//! [--cores N] [--kv-cache int4|bf16]
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

use qwen38_flash_next::{GenerateOptions, KvPrecision, Model, ModelOptions, Sampling, Tokenizer};
use tpu_runtime::Runtime;

fn flag<T: FromStr>(
    args: &[String],
    name: &str,
    default: T,
) -> Result<T, Box<dyn std::error::Error>> {
    match args.iter().position(|a| a == name) {
        None => Ok(default),
        Some(i) => args
            .get(i + 1)
            .ok_or_else(|| format!("missing value for {name}").into())
            .and_then(|v| v.parse().map_err(|_| format!("invalid {name}: {v}").into())),
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let dir =
        Path::new(args.first().ok_or("usage: generate DIR PROMPT [--tokens N] [--max-len N]")?);
    let prompt = args.get(1).ok_or("a prompt is required")?;
    let tokenizer = Tokenizer::from_dir(dir)?;
    let text = if args.iter().any(|s| s == "--chat") {
        let prefix = if args.iter().any(|s| s == "--thinking") {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        };
        format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{prefix}")
    } else {
        prompt.clone()
    };
    let ids = tokenizer.encode(&text)?;
    let options = ModelOptions {
        max_len: flag(&args, "--max-len", 4096)?,
        weight_cache_bytes: flag::<usize>(&args, "--weight-cache-mib", 6144)?
            .checked_mul(1 << 20)
            .ok_or("weight budget overflow")?,
        hot_pages: flag(&args, "--hot-pages", 0)?,
        kv_precision: match flag::<String>(&args, "--kv-cache", "int4".into())?.as_str() {
            "int4" => KvPrecision::Int4,
            "bf16" => KvPrecision::Bf16,
            _ => return Err("--kv-cache must be int4 or bf16".into()),
        },
    };
    let runtime = Runtime::from_env()?.with_cores(flag(&args, "--cores", 1)?)?;
    let started = Instant::now();
    let mut model = Model::load(&runtime, dir, options)?;
    println!(
        "Layer partition: {:?}; hot KV bytes per core: {:?}",
        model.partition().ranges(),
        model.hot_kv_bytes_per_core()
    );
    println!(
        "Flash-Next initialized in {:.2}s; original AutoRound W4A16 group-128 weights, bf16 activations",
        started.elapsed().as_secs_f64()
    );
    let temperature = flag(&args, "--temperature", 0f32)?;
    let sampling = if temperature == 0. {
        Sampling::Greedy
    } else {
        Sampling::Temperature { temperature, seed: flag(&args, "--seed", 0)? }
    };
    let stop = tokenizer.token_id("<|im_end|>").into_iter().collect();
    let options = GenerateOptions { max_new_tokens: flag(&args, "--tokens", 128)?, sampling, stop };
    let started = Instant::now();
    let generation = model.generate(&ids, &options)?;
    let elapsed = started.elapsed().as_secs_f64();
    println!("{}", tokenizer.decode(&generation.tokens)?);
    println!(
        "{} prompt tokens, {} output tokens in {:.3}s ({:.2} output tokens/s, prefill included); stopped={}",
        ids.len(),
        generation.tokens.len(),
        elapsed,
        generation.tokens.len() as f64 / elapsed,
        generation.stopped
    );
    let s = model.kv_stats();
    println!(
        "KV pages: {} hits, {} misses, {} evictions, {} uploaded KV bytes; resident weight payload {} MiB",
        s.hits,
        s.misses,
        s.evictions,
        s.kv_upload_bytes,
        model.weight_bytes() / (1 << 20)
    );
    Ok(())
}
