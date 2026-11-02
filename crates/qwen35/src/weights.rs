//! The text model's weights, as device arrays or as the values that stand
//! for them in a program.
//!
//! The structs are generic so that one traversal, [`Weights::map`], gives
//! both the arguments of a program (`Weights<Value>`) and the arrays to pass
//! it (`Weights<&DeviceArray>`), in the same order.

use tpu_runtime::DeviceArray;
use tpu_types::{DType, TensorSpec, spec};

use crate::config::{Config, LayerKind};
use crate::kernels::{INT4_PER_WORD, ROWS};
use crate::model::LANES;
use crate::split::Split;

/// A projection's weights: `bf16` in the checkpoint's `[out, in]` layout,
/// or int4 (W4A16) as [`crate::kernels::linear_int4`] takes them (or, for a
/// projection split over cores by inputs, as
/// [`crate::kernels::linear_int4_partial`] does).
#[derive(Debug, PartialEq)]
pub(crate) enum Matrix<T = DeviceArray> {
    Dense(T),
    Int4 { packed: T, scales: T },
}

impl<T> Matrix<T> {
    fn map<'a, U>(&'a self, f: &mut impl FnMut(&'a T) -> U) -> Matrix<U> {
        match self {
            Matrix::Dense(w) => Matrix::Dense(f(w)),
            Matrix::Int4 { packed, scales } => {
                Matrix::Int4 { packed: f(packed), scales: f(scales) }
            }
        }
    }
}

/// The mixer of a layer: Gated DeltaNet or gated attention. `b` and `a`
/// (16 rows) are never quantized.
#[derive(Debug, PartialEq)]
pub(crate) enum Mixer<T = DeviceArray> {
    Linear {
        qkv: Matrix<T>,
        z: Matrix<T>,
        b: T,
        a: T,
        conv_weight: T,
        a_log: T,
        dt_bias: T,
        norm: T,
        out: Matrix<T>,
    },
    Full {
        q: Matrix<T>,
        k: Matrix<T>,
        v: Matrix<T>,
        o: Matrix<T>,
        q_norm: T,
        k_norm: T,
    },
}

/// A decoder layer.
#[derive(Debug, PartialEq)]
pub(crate) struct Layer<T = DeviceArray> {
    pub(crate) input_norm: T,
    pub(crate) post_norm: T,
    pub(crate) mixer: Mixer<T>,
    pub(crate) gate: Matrix<T>,
    pub(crate) up: Matrix<T>,
    pub(crate) down: Matrix<T>,
}

/// The multi-token prediction head (`mtp.*`): from the hidden state of a
/// token and the embedding of the next one, a guess at the token after.
#[derive(Debug, PartialEq)]
pub(crate) struct Mtp<T = DeviceArray> {
    /// The halves of `mtp.fc` that read the embedding and the hidden state.
    pub(crate) fc_embedding: T,
    pub(crate) fc_hidden: T,
    pub(crate) norm_embedding: T,
    pub(crate) norm_hidden: T,
    pub(crate) norm: T,
    /// A full-attention layer, with its own key-value cache.
    pub(crate) layer: Layer<T>,
}

/// Every weight of the text model.
#[derive(Debug, PartialEq)]
pub(crate) struct Weights<T = DeviceArray> {
    /// The token embeddings, also the output projection when they are tied.
    pub(crate) embedding: T,
    pub(crate) final_norm: T,
    pub(crate) layers: Vec<Layer<T>>,
    pub(crate) mtp: Option<Mtp<T>>,
    /// The output projection (`bf16[vocab, hidden]`) when it is not the
    /// embedding: each core's rows of it when the model is split over
    /// cores.
    pub(crate) lm_head: Option<T>,
    /// Where each core's rows of the output projection are in the
    /// vocabulary (`s32[3]`, as [`crate::kernels::pick_shard`] takes it),
    /// when the model is split over cores.
    pub(crate) vocab_shard: Option<T>,
}

impl<T> Mixer<T> {
    fn map<'a, U>(&'a self, f: &mut impl FnMut(&'a T) -> U) -> Mixer<U> {
        match self {
            Mixer::Linear { qkv, z, b, a, conv_weight, a_log, dt_bias, norm, out } => {
                Mixer::Linear {
                    qkv: qkv.map(f),
                    z: z.map(f),
                    b: f(b),
                    a: f(a),
                    conv_weight: f(conv_weight),
                    a_log: f(a_log),
                    dt_bias: f(dt_bias),
                    norm: f(norm),
                    out: out.map(f),
                }
            }
            Mixer::Full { q, k, v, o, q_norm, k_norm } => Mixer::Full {
                q: q.map(f),
                k: k.map(f),
                v: v.map(f),
                o: o.map(f),
                q_norm: f(q_norm),
                k_norm: f(k_norm),
            },
        }
    }
}

impl<T> Layer<T> {
    fn map<'a, U>(&'a self, f: &mut impl FnMut(&'a T) -> U) -> Layer<U> {
        Layer {
            input_norm: f(&self.input_norm),
            post_norm: f(&self.post_norm),
            mixer: self.mixer.map(f),
            gate: self.gate.map(f),
            up: self.up.map(f),
            down: self.down.map(f),
        }
    }
}

impl<T> Mtp<T> {
    fn map<'a, U>(&'a self, f: &mut impl FnMut(&'a T) -> U) -> Mtp<U> {
        Mtp {
            fc_embedding: f(&self.fc_embedding),
            fc_hidden: f(&self.fc_hidden),
            norm_embedding: f(&self.norm_embedding),
            norm_hidden: f(&self.norm_hidden),
            norm: f(&self.norm),
            layer: self.layer.map(f),
        }
    }
}

impl<T> Weights<T> {
    /// The same weights with `f` applied to each, visited in a fixed order.
    pub(crate) fn map<'a, U>(&'a self, f: &mut impl FnMut(&'a T) -> U) -> Weights<U> {
        Weights {
            embedding: f(&self.embedding),
            final_norm: f(&self.final_norm),
            layers: self.layers.iter().map(|layer| layer.map(f)).collect(),
            mtp: self.mtp.as_ref().map(|mtp| mtp.map(f)),
            lm_head: self.lm_head.as_ref().map(&mut *f),
            vocab_shard: self.vocab_shard.as_ref().map(&mut *f),
        }
    }

    /// The output projection: [`Self::lm_head`], or the embedding.
    pub(crate) fn output(&self) -> &T {
        self.lm_head.as_ref().unwrap_or(&self.embedding)
    }

    /// Every weight, in the order of [`Weights::map`].
    pub(crate) fn list(&self) -> Vec<&T> {
        let mut all = Vec::new();
        self.map(&mut |w| all.push(w));
        all
    }

    /// The weights of [`Weights::list`] without the multi-token head's (they
    /// come last), as [`crate::kernels::decode_step`] takes them.
    pub(crate) fn text_list(&self) -> Vec<&T> {
        let mut all = vec![&self.embedding, &self.final_norm];
        for layer in &self.layers {
            layer.map(&mut |w| all.push(w));
        }
        all
    }
}

impl Weights<TensorSpec> {
    /// The group size and scale type of the int4 projections, when the
    /// layers' are int4.
    pub(crate) fn int4_format(&self) -> Option<(i64, DType)> {
        match &self.layers.first()?.gate {
            Matrix::Int4 { scales, .. } => {
                let inputs = self.final_norm.dims[1];
                Some((inputs / scales.dims[0], scales.dtype))
            }
            Matrix::Dense(_) => None,
        }
    }
}

/// The types of the weights the loader uploads for `c` (each core's, when
/// `split` shares the model out among cores), with the multi-token head if
/// `mtp`, and the layers' projections int4 if `int4` gives their group size
/// and scale type (the head's stay `bf16`): what the passes are compiled
/// for, known from the configuration alone.
pub(crate) fn weight_specs(
    c: &Config,
    split: &Split,
    mtp: bool,
    int4: Option<(i64, DType)>,
) -> Weights<TensorSpec> {
    let (h, v) = (c.hidden_size as i64, c.vocab_size as i64);
    let (heads, m) = (split.heads, split.intermediate);
    let (value, conv_width) = (heads.delta_value_width(), heads.conv_width());
    let lanes = LANES as i64;
    let norm = || spec::f32([1, h]);
    let matrix = |quantized: bool, out: i64, inputs: i64| match int4.filter(|_| quantized) {
        Some((group, scales)) => Matrix::Int4 {
            packed: spec::s32([inputs / INT4_PER_WORD, out]),
            scales: TensorSpec::new(scales, vec![inputs / group, out]),
        },
        None => Matrix::Dense(spec::bf16([out, inputs])),
    };
    // The projections out of a layer's heads or MLP: split by inputs, int4
    // packed by outputs.
    let reducing = |quantized: bool, out: i64, inputs: i64| match int4.filter(|_| quantized) {
        Some((group, scales)) if split.is_split() => Matrix::Int4 {
            packed: spec::s32([inputs, out / INT4_PER_WORD]),
            scales: TensorSpec::new(scales, vec![inputs / group, out]),
        },
        _ => matrix(quantized, out, inputs),
    };
    let full = |quantized: bool| Mixer::Full {
        q: matrix(quantized, heads.query_width(), h),
        k: matrix(quantized, heads.kv_width(), h),
        v: matrix(quantized, heads.kv_width(), h),
        o: reducing(quantized, h, heads.attention_width()),
        q_norm: spec::f32([1, c.head_dim as i64]),
        k_norm: spec::f32([1, c.head_dim as i64]),
    };
    let layer = |mixer, quantized: bool| Layer {
        input_norm: norm(),
        post_norm: norm(),
        mixer,
        gate: matrix(quantized, m, h),
        up: matrix(quantized, m, h),
        down: reducing(quantized, h, m),
    };
    Weights {
        embedding: spec::bf16([v, h]),
        final_norm: norm(),
        layers: c
            .layer_kinds
            .iter()
            .map(|kind| match kind {
                LayerKind::LinearAttention => layer(
                    Mixer::Linear {
                        qkv: matrix(true, conv_width, h),
                        z: matrix(true, value, h),
                        b: spec::bf16([lanes, h]),
                        a: spec::bf16([lanes, h]),
                        conv_weight: spec::f32([ROWS, conv_width]),
                        a_log: spec::f32([1, lanes]),
                        dt_bias: spec::f32([1, lanes]),
                        norm: spec::f32([1, lanes]),
                        out: reducing(true, h, value),
                    },
                    true,
                ),
                LayerKind::FullAttention => layer(full(true), true),
            })
            .collect(),
        mtp: (mtp && !split.is_split()).then(|| Mtp {
            fc_embedding: spec::bf16([h, h]),
            fc_hidden: spec::bf16([h, h]),
            norm_embedding: norm(),
            norm_hidden: norm(),
            norm: norm(),
            layer: layer(full(false), false),
        }),
        lm_head: (split.is_split() || !c.tie_word_embeddings).then(|| spec::bf16([split.vocab, h])),
        vocab_shard: split.is_split().then(|| spec::s32([3])),
    }
}
