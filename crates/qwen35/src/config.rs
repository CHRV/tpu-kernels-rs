//! `config.json` of a Qwen3.5 checkpoint (the text part).

use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::kernels::Heads;

/// Shared decoder layer kinds.
pub use tpu_transformer_kernels::LayerKind;

/// Hyperparameters of the text model.
#[derive(Clone, Debug)]
pub struct Config {
    /// Width of the residual stream.
    pub hidden_size: usize,
    /// Width of the MLP.
    pub intermediate_size: usize,
    /// Number of decoder layers.
    pub num_layers: usize,
    /// Number of vocabulary entries (embedding rows).
    pub vocab_size: usize,
    /// Epsilon of every RMSNorm.
    pub rms_norm_eps: f32,
    /// Query heads of the full-attention layers.
    pub num_attention_heads: usize,
    /// Key and value heads of the full-attention layers.
    pub num_key_value_heads: usize,
    /// Dimension of an attention head.
    pub head_dim: usize,
    /// Number of leading head dimensions that RoPE rotates.
    pub rotary_dim: usize,
    /// RoPE base.
    pub rope_theta: f64,
    /// Query and key heads of the linear-attention layers.
    pub linear_num_key_heads: usize,
    /// Value heads of the linear-attention layers.
    pub linear_num_value_heads: usize,
    /// Dimension of a linear-attention key head.
    pub linear_key_head_dim: usize,
    /// Dimension of a linear-attention value head.
    pub linear_value_head_dim: usize,
    /// Width of the causal convolution of the linear-attention layers.
    pub linear_conv_kernel_dim: usize,
    /// Token that ends a generation.
    pub eos_token_id: u32,
    /// Mixer of each layer.
    pub layer_kinds: Vec<LayerKind>,
    /// Whether the output projection shares the embedding matrix.
    pub tie_word_embeddings: bool,
    /// M-RoPE: how many of the rotated frequency pairs follow the time, row
    /// and column positions, interleaved (`mrope_section`).
    pub mrope_section: [usize; 3],
    /// The vision tower, when the checkpoint has one.
    pub vision: Option<VisionConfig>,
    /// The placeholder token an image's features replace, one per token.
    pub image_token_id: u32,
    /// The placeholder of a video's tokens.
    pub video_token_id: u32,
    /// The tokens around an image.
    pub vision_start_token_id: u32,
    /// See [`Self::vision_start_token_id`].
    pub vision_end_token_id: u32,
}

/// Hyperparameters of the vision tower.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub struct VisionConfig {
    /// Transformer blocks.
    pub depth: usize,
    /// Width of a patch's representation.
    pub hidden_size: usize,
    /// Width of the blocks' MLP.
    pub intermediate_size: usize,
    /// Attention heads.
    pub num_heads: usize,
    /// Width of the merged tokens: the text model's.
    pub out_hidden_size: usize,
    /// Entries of the learned position table, a square grid.
    pub num_position_embeddings: usize,
    /// Pixels per side of a patch.
    pub patch_size: usize,
    /// Patches per side of the blocks merged into one token.
    pub spatial_merge_size: usize,
    /// Frames per patch.
    pub temporal_patch_size: usize,
}

#[derive(Deserialize)]
struct RawFile {
    text_config: RawText,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    vision_config: Option<VisionConfig>,
    #[serde(default = "default_image_token")]
    image_token_id: u32,
    #[serde(default = "default_video_token")]
    video_token_id: u32,
    #[serde(default = "default_vision_start")]
    vision_start_token_id: u32,
    #[serde(default = "default_vision_end")]
    vision_end_token_id: u32,
}

fn default_image_token() -> u32 {
    248_056
}

fn default_video_token() -> u32 {
    248_057
}

fn default_vision_start() -> u32 {
    248_053
}

fn default_vision_end() -> u32 {
    248_054
}

#[derive(Deserialize)]
struct RawText {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    layer_types: Vec<String>,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    eos_token_id: u32,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    rope_parameters: RawRope,
}

#[derive(Deserialize)]
struct RawRope {
    rope_theta: f64,
    partial_rotary_factor: f64,
    #[serde(default)]
    mrope_section: Option<[usize; 3]>,
}

impl Config {
    /// The head counts the kernels are built for.
    pub fn heads(&self) -> Heads {
        Heads {
            delta_keys: self.linear_num_key_heads as i64,
            delta_values: self.linear_num_value_heads as i64,
            attention: self.num_attention_heads as i64,
            attention_kv: self.num_key_value_heads as i64,
        }
    }

    /// Reads `config.json` from a checkpoint directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|source| Error::Io { path: path.display().to_string(), source })?;
        Self::from_json(&text)
    }

    /// Parses the text of a `config.json`.
    pub fn from_json(text: &str) -> Result<Self> {
        let architecture: serde_json::Value =
            serde_json::from_str(text).map_err(|e| Error::Config(e.to_string()))?;
        if architecture.get("model_type").and_then(serde_json::Value::as_str) == Some("qwen4_exp") {
            return Err(Error::Config("Qwen3.8-Flash-Next requires its QSA/gated-residual path; use the separate qwen38_flash_next::Model".into()));
        }
        let raw: RawFile = serde_json::from_str(text).map_err(|e| Error::Config(e.to_string()))?;
        let t = raw.text_config;
        let layer_kinds = t
            .layer_types
            .iter()
            .map(|kind| match kind.as_str() {
                "linear_attention" => Ok(LayerKind::LinearAttention),
                "full_attention" => Ok(LayerKind::FullAttention),
                other => Err(Error::Config(format!("unknown layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>>>()?;
        if layer_kinds.len() != t.num_hidden_layers {
            return Err(Error::Config(format!(
                "{} layer types for {} layers",
                layer_kinds.len(),
                t.num_hidden_layers
            )));
        }
        Ok(Self {
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            num_layers: t.num_hidden_layers,
            vocab_size: t.vocab_size,
            rms_norm_eps: t.rms_norm_eps,
            num_attention_heads: t.num_attention_heads,
            num_key_value_heads: t.num_key_value_heads,
            head_dim: t.head_dim,
            rotary_dim: (t.head_dim as f64 * t.rope_parameters.partial_rotary_factor) as usize,
            rope_theta: t.rope_parameters.rope_theta,
            linear_num_key_heads: t.linear_num_key_heads,
            linear_num_value_heads: t.linear_num_value_heads,
            linear_key_head_dim: t.linear_key_head_dim,
            linear_value_head_dim: t.linear_value_head_dim,
            linear_conv_kernel_dim: t.linear_conv_kernel_dim,
            eos_token_id: t.eos_token_id,
            layer_kinds,
            tie_word_embeddings: t.tie_word_embeddings.or(raw.tie_word_embeddings).unwrap_or(true),
            mrope_section: t.rope_parameters.mrope_section.unwrap_or([11, 11, 10]),
            vision: raw.vision_config,
            image_token_id: raw.image_token_id,
            video_token_id: raw.video_token_id,
            vision_start_token_id: raw.vision_start_token_id,
            vision_end_token_id: raw.vision_end_token_id,
        })
    }

    /// Width of the queries, keys and values of a linear-attention layer,
    /// concatenated (`2 * key_dim + value_dim`), which is also the width of
    /// its causal convolution.
    pub fn linear_conv_dim(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const QWEN35_2B: &str = r#"{
      "tie_word_embeddings": true,
      "text_config": {
        "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 4,
        "vocab_size": 248320, "rms_norm_eps": 1e-6, "num_attention_heads": 8,
        "num_key_value_heads": 2, "head_dim": 256,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "linear_num_key_heads": 16, "linear_num_value_heads": 16,
        "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4, "eos_token_id": 248044,
        "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25,
                            "mrope_section": [11, 11, 10]}
      },
      "vision_config": {
        "depth": 24, "hidden_size": 1024, "intermediate_size": 4096, "num_heads": 16,
        "out_hidden_size": 2048, "num_position_embeddings": 2304, "patch_size": 16,
        "spatial_merge_size": 2, "temporal_patch_size": 2, "hidden_act": "gelu_pytorch_tanh"
      },
      "image_token_id": 248056
    }"#;

    #[test]
    fn parses_the_text_config() {
        let config = Config::from_json(QWEN35_2B).unwrap();
        assert_eq!(config.rotary_dim, 64);
        assert_eq!(config.linear_conv_dim(), 6144);
        assert_eq!(config.layer_kinds[3], LayerKind::FullAttention);
        assert!(config.tie_word_embeddings);
        assert_eq!(config.mrope_section, [11, 11, 10]);
        assert_eq!(config.vision.as_ref().map(|v| v.depth), Some(24));
        assert_eq!(config.image_token_id, 248_056);
    }

    #[test]
    fn directs_flash_checkpoints_to_the_separate_crate() {
        let error = Config::from_json(r#"{"model_type":"qwen4_exp"}"#).unwrap_err();
        assert!(error.to_string().contains("qwen38_flash_next"));
    }

    #[test]
    fn rejects_a_mismatched_layer_list() {
        let bad = QWEN35_2B.replace("\"num_hidden_layers\": 4", "\"num_hidden_layers\": 5");
        assert!(matches!(Config::from_json(&bad), Err(Error::Config(_))));
    }
}
