use std::path::Path;

use serde::Serialize;
use tpu_types::DType;

use crate::{Checkpoint, Error, FlashConfig, FlashLayerKind, NgramTable, Result};

/// Construction statistics. Mapped bytes describe virtual file mappings,
/// not resident RAM or a promise that this checkpoint fits a TPU topology.
#[derive(Clone, Debug, Serialize)]
pub struct FlashSummary {
    /// All mapped safetensors, including vision and MTP.
    pub mapped_bytes: u64,
    /// Number of unique tensors indexed once at open.
    pub tensor_count: usize,
    /// Text decoder layers.
    pub layers: usize,
    /// Recurrent DeltaNet layers.
    pub delta_layers: usize,
    /// Native QSA attention layers.
    pub qsa_layers: usize,
    /// Routed experts whose quantized matrix shapes were validated.
    pub experts: usize,
    /// N-gram payload that remains memory-mapped on the host.
    pub ngram_bytes: u64,
    /// N-gram shards across all PLE layers.
    pub ngram_shards: usize,
}
/// CPU checkpoint constructor, not a TPU forward pass. Validates every main
/// text-layer tensor and all expert int4 shapes without expanding weights.
pub struct FlashCheckpoint {
    /// Validated architecture.
    pub config: FlashConfig,
    /// Indexed, read-only memory maps.
    pub tensors: Checkpoint,
    /// One lazy table for each configured PLE layer.
    pub ngram: Vec<NgramTable>,
    /// Construction statistics.
    pub summary: FlashSummary,
}
fn bad(s: impl Into<String>) -> Error {
    Error::Checkpoint(s.into())
}
fn expect(p: &Checkpoint, name: &str, shape: &[usize], dtype: DType) -> Result<()> {
    let s = p.spec(name)?;
    if s.dtype != dtype || s.dims != shape.iter().map(|&d| d as i64).collect::<Vec<_>>() {
        return Err(bad(format!("{name}: expected {dtype} {shape:?}, got {s:?}")));
    }
    Ok(())
}
fn dense(p: &Checkpoint, name: &str, out: usize, input: usize) -> Result<()> {
    expect(p, &format!("{name}.weight"), &[out, input], DType::BF16)
}
fn residual(p: &Checkpoint, c: &FlashConfig, prefix: &str, inject: bool) -> Result<()> {
    let width = c.hidden * c.branches;
    expect(p, &format!("{prefix}.hc_norm.weight"), &[width], DType::BF16)?;
    dense(p, &format!("{prefix}.input_mix_weight_down"), c.residual_rank, width)?;
    dense(p, &format!("{prefix}.input_mix_weight_up"), width, c.residual_rank)?;
    if inject {
        dense(p, &format!("{prefix}.block_inject_weight"), c.branches, width)?;
    }
    Ok(())
}
fn quantized(
    p: &Checkpoint,
    c: &FlashConfig,
    prefix: &str,
    out: usize,
    input: usize,
) -> Result<()> {
    expect(p, &format!("{prefix}.qweight"), &[input / 8, out], DType::S32)?;
    expect(p, &format!("{prefix}.qzeros"), &[input / c.quant_group, out / 8], DType::S32)?;
    expect(p, &format!("{prefix}.scales"), &[input / c.quant_group, out], DType::F16)
}
impl FlashCheckpoint {
    /// Constructs text metadata and lazy N-gram tables on CPU. No TPU plugin,
    /// expert expansion, full-table allocation or inference is performed.
    pub fn open(dir: &Path) -> Result<Self> {
        let config = FlashConfig::from_dir(dir)?;
        let tensors = Checkpoint::open(dir)?;
        let c = &config;
        let p = &tensors;
        let h = c.hidden;
        dense(p, "model.language_model.embed_tokens", c.vocab, h)?;
        dense(p, "lm_head", c.vocab, h)?;
        // There is no final ordinary RMSNorm: the gated residual mixer
        // reduces the four streams before the untied output projection.
        residual(p, c, "model.language_model.hyper_connection_mixer", false)?;
        for (i, kind) in c.layers.iter().enumerate() {
            let layer = format!("model.language_model.layers.{i}");
            residual(p, c, &format!("{layer}.attn_hyper_connection"), true)?;
            residual(p, c, &format!("{layer}.mlp_hyper_connection"), true)?;
            match kind {
                FlashLayerKind::DeltaNet => {
                    let m = format!("{layer}.linear_attn");
                    let value = c.delta_values * c.delta_value_dim;
                    let conv = 2 * c.delta_keys * c.delta_key_dim + value;
                    dense(p, &format!("{m}.in_proj_qkv"), conv, h)?;
                    dense(p, &format!("{m}.in_proj_z"), value, h)?;
                    dense(p, &format!("{m}.in_proj_a"), c.delta_values, h)?;
                    dense(p, &format!("{m}.in_proj_b"), c.delta_values, h)?;
                    dense(p, &format!("{m}.out_proj"), h, value)?;
                    expect(p, &format!("{m}.conv1d.weight"), &[conv, 1, c.conv_taps], DType::BF16)?;
                    expect(p, &format!("{m}.A_log"), &[c.delta_values], DType::BF16)?;
                    expect(p, &format!("{m}.dt_bias"), &[c.delta_values], DType::BF16)?;
                    expect(p, &format!("{m}.norm.weight"), &[c.delta_value_dim], DType::BF16)?;
                }
                FlashLayerKind::Qsa => {
                    let m = format!("{layer}.self_attn");
                    dense(p, &format!("{m}.q_proj"), 2 * c.attention_heads * c.head_dim, h)?;
                    dense(p, &format!("{m}.k_proj"), c.kv_width(), h)?;
                    dense(p, &format!("{m}.v_proj"), c.kv_width(), h)?;
                    dense(p, &format!("{m}.o_proj"), h, c.attention_heads * c.head_dim)?;
                    for norm in ["q_norm", "k_norm"] {
                        expect(p, &format!("{m}.{norm}.weight"), &[c.head_dim], DType::BF16)?;
                    }
                    dense(
                        p,
                        &format!("{m}.indexer.index_qk_proj"),
                        (c.qsa.heads() + 1) * c.qsa.head_dim(),
                        h,
                    )?;
                    for norm in ["q_layernorm", "k_layernorm"] {
                        expect(
                            p,
                            &format!("{m}.indexer.{norm}.weight"),
                            &[c.qsa.head_dim()],
                            DType::BF16,
                        )?;
                    }
                }
            }
            let m = format!("{layer}.mlp");
            dense(p, &format!("{m}.gate"), c.experts, h)?;
            dense(p, &format!("{m}.shared_expert_gate"), 1, h)?;
            dense(p, &format!("{m}.shared_expert.gate_proj"), c.shared_width, h)?;
            dense(p, &format!("{m}.shared_expert.up_proj"), c.shared_width, h)?;
            dense(p, &format!("{m}.shared_expert.down_proj"), h, c.shared_width)?;
            for expert in 0..c.experts {
                for name in ["gate_proj", "up_proj"] {
                    quantized(p, c, &format!("{m}.experts.{expert}.{name}"), c.expert_width, h)?;
                }
                quantized(p, c, &format!("{m}.experts.{expert}.down_proj"), h, c.expert_width)?;
            }
        }
        let mut ngram = Vec::new();
        for &one_indexed in &c.ple_layers {
            let i = one_indexed - 1;
            let prefix = format!("model.language_model.layers.{i}.ple");
            let width = h * c.branches;
            dense(p, &format!("{prefix}.key_proj"), width, c.ple_dim)?;
            dense(p, &format!("{prefix}.value_proj"), h, c.ple_dim)?;
            for norm in ["norm_conv", "norm_key", "norm_query"] {
                expect(p, &format!("{prefix}.{norm}.weight"), &[width], DType::BF16)?;
            }
            expect(
                p,
                &format!("{prefix}.conv1d.weight"),
                &[width, 1, c.ple_conv_taps],
                DType::BF16,
            )?;
            ngram.push(NgramTable::open(p, c, i)?);
        }
        let qsa_layers = c.layers.iter().filter(|&&l| l == FlashLayerKind::Qsa).count();
        let summary = FlashSummary {
            mapped_bytes: p.mapped_bytes(),
            tensor_count: p.tensor_count(),
            layers: c.layers.len(),
            delta_layers: c.layers.len() - qsa_layers,
            qsa_layers,
            experts: c.layers.len() * c.experts,
            ngram_bytes: ngram.iter().map(NgramTable::mapped_payload_bytes).sum(),
            ngram_shards: ngram.iter().map(NgramTable::shard_count).sum(),
        };
        Ok(Self { config, tensors, ngram, summary })
    }
}
