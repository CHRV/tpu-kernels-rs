//! Builds Flash-Next checkpoint metadata on CPU, without libtpu or a forward
//! pass. `flash_check DIR [--json FILE] [--dump-ngram FILE]`.
use std::path::Path;
use std::time::Instant;

use qwen38_flash_next::{FlashCheckpoint, NgramContext};

fn sample(i: usize, seed: u32) -> f32 {
    let mut x = (i as u32).wrapping_mul(1_664_525).wrapping_add(seed);
    x ^= x >> 16;
    x = x.wrapping_mul(2_246_822_519);
    x ^= x >> 13;
    ((x & 1023) as f32 - 512.) / 128.
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let dir =
        Path::new(args.first().ok_or("usage: flash_check DIR [--json FILE] [--dump-ngram FILE]")?);
    let started = Instant::now();
    let model = FlashCheckpoint::open(dir)?;
    let construction_seconds = started.elapsed().as_secs_f64();
    println!(
        "CPU construction: {} layers ({} DeltaNet / {} QSA), {} routed experts checked, {} tensors indexed in {construction_seconds:.3}s",
        model.summary.layers,
        model.summary.delta_layers,
        model.summary.qsa_layers,
        model.summary.experts,
        model.summary.tensor_count
    );
    println!(
        "Mapped files: {:.3} GiB; N-gram tables: {:.3} GiB in {} shards (virtual mappings, not resident allocation)",
        model.summary.mapped_bytes as f64 / (1u64 << 30) as f64,
        model.summary.ngram_bytes as f64 / (1u64 << 30) as f64,
        model.summary.ngram_shards
    );
    let tokens = [42, 43, model.config.eos, 7, 8];
    let mut ngram_reports = Vec::new();
    for (i, table) in model.ngram.iter().enumerate() {
        let started = Instant::now();
        let rows = table.rows(&tokens, &mut NgramContext::default())?;
        let all = table.lookup(&model.tensors, &tokens, &mut NgramContext::default())?;
        let mut context = NgramContext::default();
        let mut step_bytes = Vec::new();
        for token in tokens {
            step_bytes
                .extend_from_slice(table.lookup(&model.tensors, &[token], &mut context)?.bytes());
        }
        if all.bytes() != step_bytes {
            return Err("N-gram batch/streaming mismatch".into());
        }
        let lookup_ms = started.elapsed().as_secs_f64() * 1000.;
        if let Some(index) = args.iter().position(|a| a == "--dump-ngram") {
            if i != 0 {
                return Err("--dump-ngram currently expects one PLE table".into());
            }
            std::fs::write(args.get(index + 1).ok_or("--dump-ngram needs a path")?, all.bytes())?;
        }
        println!(
            "PLE {}: batch and incremental bytes match; {} selected rows, {} returned bytes, {lookup_ms:.3} ms including both paths",
            model.config.ple_layers[i],
            rows.len(),
            all.bytes().len()
        );
        ngram_reports.push(serde_json::json!({"layer_one_indexed":model.config.ple_layers[i],"tokens":tokens,"rows":rows,"returned_bytes":all.bytes().len(),"batch_matches_streaming":true,"lookup_check_ms":lookup_ms}));
    }
    let qsa = model.config.qsa;
    let visible = 4099;
    let queries: Vec<_> = (0..qsa.heads() * qsa.head_dim()).map(|i| sample(i, 7)).collect();
    let keys: Vec<_> =
        (0..visible / qsa.compress_ratio() * qsa.head_dim()).map(|i| sample(i, 17)).collect();
    let started = Instant::now();
    let selected = qsa.select(&queries, &keys, visible)?;
    let select_ms = started.elapsed().as_secs_f64() * 1000.;
    if selected.positions.len() != 2051
        || selected.positions[selected.positions.len() - 3..] != [4096, 4097, 4098]
    {
        return Err("incorrect native QSA budget or tail".into());
    }
    println!(
        "Synthetic projected QSA: {} selected tokens from {visible} visible tokens in {select_ms:.3} ms; tail retained",
        selected.positions.len()
    );
    let report = serde_json::json!({"scope":"CPU checkpoint construction, lazy N-gram reads and projected QSA reference; no full-model inference or accelerator validation","summary":model.summary,"construction_seconds":construction_seconds,"ngram":ngram_reports,"qsa":{"synthetic_projected_inputs":true,"heads":qsa.heads(),"head_dim":qsa.head_dim(),"compress_ratio":qsa.compress_ratio(),"budget":qsa.token_budget(),"visible":visible,"selected":selected.positions,"select_ms":select_ms,"safe_hot_pages_at_16_rows":qsa.hot_page_bound(16,model.config.max_positions)?}});
    if let Some(i) = args.iter().position(|a| a == "--json") {
        std::fs::write(
            args.get(i + 1).ok_or("--json needs a path")?,
            serde_json::to_string_pretty(&report)?,
        )?;
    }
    Ok(())
}
