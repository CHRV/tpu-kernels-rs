use std::path::Path;

use serde::Deserialize;

use crate::{Error, QsaConfig, Result};

/// Decoder mixer in Qwen4-Exp. A legacy `full_attention` config entry
/// means QSA, not the dense attention of Qwen3.5.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FlashLayerKind {
    /// Recurrent Gated DeltaNet with its configured output gate.
    DeltaNet,
    /// Indexed softmax attention over selected logical tokens.
    Qsa,
}

/// Validated text architecture of the supplied Flash-Next checkpoint.
/// Vision and MTP are outside the current text execution contract.
#[derive(Clone, Debug)]
pub struct FlashConfig {
    /// Residual branch width.
    pub hidden: usize,
    /// Mixer of each layer.
    pub layers: Vec<FlashLayerKind>,
    /// Number of routed experts per layer.
    pub experts: usize,
    /// Experts selected per token.
    pub experts_per_token: usize,
    /// Routed expert MLP width.
    pub expert_width: usize,
    /// Shared expert MLP width.
    pub shared_width: usize,
    /// Number of gated residual branches.
    pub branches: usize,
    /// Low rank of the residual input mixer.
    pub residual_rank: usize,
    /// Full-attention query heads.
    pub attention_heads: usize,
    /// Full-attention KV heads.
    pub kv_heads: usize,
    /// Full-attention head width.
    pub head_dim: usize,
    /// Rotated dimensions per attention head.
    pub rotary_dim: usize,
    /// Rotary frequency base for text positions.
    pub rope_theta: f64,
    /// DeltaNet key heads.
    pub delta_keys: usize,
    /// DeltaNet value heads.
    pub delta_values: usize,
    /// Width of each DeltaNet key head.
    pub delta_key_dim: usize,
    /// Width of each DeltaNet value head.
    pub delta_value_dim: usize,
    /// DeltaNet causal convolution length.
    pub conv_taps: usize,
    /// DeltaNet output gate (`sigmoid` or `silu`).
    pub output_gate: String,
    /// Native QSA indexer dimensions and selection budget.
    pub qsa: QsaConfig,
    /// One-indexed PLE layer IDs from config.json.
    pub ple_layers: Vec<usize>,
    /// Concatenated N-gram embedding width before projection.
    pub ple_dim: usize,
    /// PLE convolution length.
    pub ple_conv_taps: usize,
    /// Maximum N-gram order.
    pub ngram_size: usize,
    /// Hash heads for each N-gram order.
    pub ngram_heads: usize,
    /// Number of checkpoint shards per N-gram embedding table.
    pub ngram_parts: usize,
    /// Token vocabulary size.
    pub vocab: usize,
    /// End-of-sequence token.
    pub eos: u32,
    /// Model context limit.
    pub max_positions: usize,
    /// RMS epsilon. Ordinary Flash norms use `1 + weight`; the DeltaNet
    /// gated output norm uses its weight directly.
    pub norm_eps: f32,
    /// Symmetric int4 group size of the supported AutoRound format.
    pub quant_group: usize,
}

#[derive(Deserialize)]
struct File {
    model_type: String,
    text_config: Text,
    quantization_config: Quant,
}
#[derive(Deserialize)]
struct Quant {
    quant_method: String,
    data_type: String,
    bits: usize,
    group_size: usize,
    sym: bool,
    packing_format: String,
}
#[derive(Deserialize)]
struct Rope {
    rope_theta: f64,
    rope_type: String,
    partial_rotary_factor: f64,
}
#[derive(Deserialize)]
struct Text {
    dtype: String,
    mamba_ssm_dtype: String,
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    hc_count: usize,
    hc_lowrank: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    output_gate_type: String,
    indexer_n_heads: usize,
    indexer_kv_heads: usize,
    indexer_head_dim: usize,
    indexer_compress_ratio: usize,
    indexer_budget: usize,
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: usize,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    split_ngram_parts: usize,
    vocab_size: usize,
    eos_token_id: u32,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    rope_parameters: Rope,
}
impl FlashConfig {
    /// Reads the actual checkpoint architecture without opening weight files.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|source| Error::Io { path: path.display().to_string(), source })?;
        Self::from_json(&text)
    }
    /// Parses and validates the supported symmetric AutoRound/GPTQ variant.
    pub fn from_json(text: &str) -> Result<Self> {
        let f: File = serde_json::from_str(text).map_err(|e| Error::Config(e.to_string()))?;
        if f.model_type != "qwen4_exp" {
            return Err(bad("expected qwen4_exp architecture"));
        }
        if f.quantization_config.quant_method != "auto-round"
            || f.quantization_config.data_type != "int"
            || f.quantization_config.bits != 4
            || !f.quantization_config.sym
            || f.quantization_config.packing_format != "auto_round:auto_gptq"
        {
            return Err(bad("Flash construction expects symmetric AutoRound/GPTQ int4"));
        }
        let t = f.text_config;
        if t.dtype != "bfloat16" || t.mamba_ssm_dtype != "float32" {
            return Err(bad(
                "the notebook profile requires bf16 activations and f32 recurrent state",
            ));
        }
        let dims = [
            t.hidden_size,
            t.num_hidden_layers,
            t.num_experts,
            t.num_experts_per_tok,
            t.moe_intermediate_size,
            t.shared_expert_intermediate_size,
            t.hc_count,
            t.hc_lowrank,
            t.num_attention_heads,
            t.num_key_value_heads,
            t.head_dim,
            t.linear_num_key_heads,
            t.linear_num_value_heads,
            t.linear_key_head_dim,
            t.linear_value_head_dim,
            t.linear_conv_kernel_dim,
            t.ple_embed_dim,
            t.ple_conv_kernel_size,
            t.heads_per_ngram,
            t.split_ngram_parts,
            t.vocab_size,
            t.max_position_embeddings,
            f.quantization_config.group_size,
        ];
        if dims.iter().any(|&v| v == 0 || v > i32::MAX as usize)
            || t.num_experts_per_tok > t.num_experts
            || t.hc_count < 2
            || !t.num_attention_heads.is_multiple_of(t.num_key_value_heads)
            || !t.linear_num_value_heads.is_multiple_of(t.linear_num_key_heads)
            || !t.rms_norm_eps.is_finite()
            || t.rms_norm_eps <= 0.
            || !matches!(t.output_gate_type.as_str(), "sigmoid" | "silu")
            || t.ngram_size < 2
            || t.ngram_size > 16
            || t.layer_types.len() != t.num_hidden_layers
            || t.eos_token_id as usize >= t.vocab_size
        {
            return Err(bad("invalid Flash dimensions, layers, normalization or gate"));
        }
        let group = f.quantization_config.group_size;
        if !t.hidden_size.is_multiple_of(group)
            || !t.moe_intermediate_size.is_multiple_of(group)
            || !t.hidden_size.is_multiple_of(8)
            || !t.moe_intermediate_size.is_multiple_of(8)
        {
            return Err(bad("expert dimensions must contain whole int4 groups and words"));
        }
        let total_heads = (t.ngram_size - 1)
            .checked_mul(t.heads_per_ngram)
            .ok_or_else(|| bad("N-gram head overflow"))?;
        if !t.ple_embed_dim.is_multiple_of(total_heads) {
            return Err(bad("PLE width does not divide N-gram heads"));
        }
        if t.rope_parameters.rope_type != "default"
            || !t.rope_parameters.rope_theta.is_finite()
            || t.rope_parameters.rope_theta <= 0.
        {
            return Err(bad("only default text RoPE with a positive base is supported"));
        }
        let rotary = t.head_dim as f64 * t.rope_parameters.partial_rotary_factor;
        if !rotary.is_finite()
            || rotary < 2.
            || rotary > t.head_dim as f64
            || rotary.fract() != 0.
            || !(rotary as usize).is_multiple_of(2)
        {
            return Err(bad("invalid rotary dimensions"));
        }
        let qsa = QsaConfig::new(
            t.indexer_n_heads,
            t.indexer_head_dim,
            t.indexer_compress_ratio,
            t.indexer_budget,
        )?;
        if t.indexer_kv_heads != 1 || rotary as usize > t.indexer_head_dim {
            return Err(bad("QSA needs one key head and enough dimensions for RoPE"));
        }
        let layers = t
            .layer_types
            .iter()
            .map(|kind| match kind.as_str() {
                "linear_attention" => Ok(FlashLayerKind::DeltaNet),
                "full_attention" | "indexed_attention" => Ok(FlashLayerKind::Qsa),
                _ => Err(bad("unknown Flash layer type")),
            })
            .collect::<Result<Vec<_>>>()?;
        let mut ple = t.ple_layer_ids.clone();
        ple.sort_unstable();
        ple.dedup();
        if ple.len() != t.ple_layer_ids.len()
            || ple.iter().any(|&i| i == 0 || i > t.num_hidden_layers)
        {
            return Err(bad("invalid or duplicate one-indexed PLE layer"));
        }
        Ok(Self {
            hidden: t.hidden_size,
            layers,
            experts: t.num_experts,
            experts_per_token: t.num_experts_per_tok,
            expert_width: t.moe_intermediate_size,
            shared_width: t.shared_expert_intermediate_size,
            branches: t.hc_count,
            residual_rank: t.hc_lowrank,
            attention_heads: t.num_attention_heads,
            kv_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            rotary_dim: rotary as usize,
            rope_theta: t.rope_parameters.rope_theta,
            delta_keys: t.linear_num_key_heads,
            delta_values: t.linear_num_value_heads,
            delta_key_dim: t.linear_key_head_dim,
            delta_value_dim: t.linear_value_head_dim,
            conv_taps: t.linear_conv_kernel_dim,
            output_gate: t.output_gate_type,
            qsa,
            ple_layers: ple,
            ple_dim: t.ple_embed_dim,
            ple_conv_taps: t.ple_conv_kernel_size,
            ngram_size: t.ngram_size,
            ngram_heads: t.heads_per_ngram,
            ngram_parts: t.split_ngram_parts,
            vocab: t.vocab_size,
            eos: t.eos_token_id,
            max_positions: t.max_position_embeddings,
            norm_eps: t.rms_norm_eps,
            quant_group: group,
        })
    }
    /// Number of key/value elements per logical token.
    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}
fn bad(s: &str) -> Error {
    Error::Config(s.into())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    const REAL: &str = include_str!("../tests/data/flash-next-config.json");
    #[test]
    fn actual_autoround_architecture_has_qsa_and_four_residual_streams() {
        let c = FlashConfig::from_json(REAL).unwrap();
        assert_eq!((c.hidden, c.branches, c.residual_rank), (2560, 4, 320));
        assert_eq!(c.layers.len(), 48);
        assert_eq!(c.layers.iter().filter(|&&k| k == FlashLayerKind::Qsa).count(), 12);
        assert_eq!((c.experts, c.experts_per_token, c.expert_width), (512, 10, 640));
        assert_eq!((c.qsa.token_budget(), c.qsa.compress_ratio()), (2048, 4));
        assert_eq!(c.qsa.hot_page_bound(16, 262144).unwrap(), 513);
        assert_eq!(c.ple_layers, [2]);
        assert_eq!(c.ngram_parts, 128);
        assert_eq!(c.output_gate, "sigmoid");
    }
    #[test]
    fn rejects_incomplete_qsa_bad_moe_and_incorrect_quantization() {
        for (key, value) in [
            ("indexer_kv_heads", serde_json::json!(2)),
            ("indexer_budget", serde_json::json!(2049)),
            ("num_experts_per_tok", serde_json::json!(513)),
            ("ple_layer_ids", serde_json::json!([0])),
            ("output_gate_type", serde_json::json!("relu")),
        ] {
            let mut raw: serde_json::Value = serde_json::from_str(REAL).unwrap();
            raw["text_config"][key] = value;
            assert!(FlashConfig::from_json(&raw.to_string()).is_err(), "{key}");
        }
        let mut raw: serde_json::Value = serde_json::from_str(REAL).unwrap();
        raw["quantization_config"]["sym"] = serde_json::json!(false);
        assert!(FlashConfig::from_json(&raw.to_string()).is_err());
    }
}
