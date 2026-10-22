//! Tests against the real Qwen3.5-2B files. The config is checked in; the
//! tokenizer and the weights are read from the directory named by
//! `QWEN35_DIR` and the tests are skipped when it is not set.

use std::path::PathBuf;

use qwen35::{Checkpoint, Config, LayerKind, Tokenizer};

fn checkpoint_dir() -> Option<PathBuf> {
    std::env::var_os("QWEN35_DIR").map(PathBuf::from)
}

#[test]
fn reads_the_real_config() {
    let text = include_str!("data/config.json");
    let config = Config::from_json(text).unwrap();
    assert_eq!(config.num_layers, 24);
    assert_eq!(config.rotary_dim, 64);
    assert_eq!(config.linear_conv_dim(), 6144);
    let full: Vec<usize> = (0..config.num_layers)
        .filter(|&i| config.layer_kinds[i] == LayerKind::FullAttention)
        .collect();
    assert_eq!(full, [3, 7, 11, 15, 19, 23]);
}

#[test]
fn tokenizer_round_trips() {
    let Some(dir) = checkpoint_dir() else { return };
    let tokenizer = Tokenizer::from_dir(&dir).unwrap();
    let ids = tokenizer.encode("The capital of France is").unwrap();
    assert!(!ids.is_empty());
    assert_eq!(tokenizer.decode(&ids).unwrap(), "The capital of France is");
}

#[test]
fn checkpoint_has_the_expected_shapes() {
    let Some(dir) = checkpoint_dir() else { return };
    let config = Config::from_dir(&dir).unwrap();
    let checkpoint = Checkpoint::open(&dir).unwrap();
    let embed = checkpoint.spec("model.language_model.embed_tokens.weight").unwrap();
    assert_eq!(embed.dims, [config.vocab_size as i64, config.hidden_size as i64]);
    let qkv = checkpoint.spec("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
    assert_eq!(qkv.unwrap().dims, [config.linear_conv_dim() as i64, config.hidden_size as i64]);
}
