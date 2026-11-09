//! Embedding lookup: one token repeated on 16 rows, or a chunk of tokens.
//!
//! The table is `bf16 [vocab, width]`; a token arrives as scalar prefetch
//! `(token / 16, token % 16)`, the block of 16 rows to read and the row in it.
use tpu_transformer_kernels::{self as kernels, Numerics, ROWS};
use tpu_types::HostArray;

use crate::Result;
use crate::data::{pseudo_random, round_bf16, suffix};
use crate::op::{Case, Op, Phase, Spec};

/// Qwen3.5-2B's vocabulary, cut to a multiple of 16 that keeps the check small.
const VOCAB: usize = 4096;
/// Qwen3.5-2B's hidden size.
const WIDTH: usize = 2048;

/// The embedding of one token, copied on [`ROWS`] rows.
pub struct Embed {
    /// Activation format of the output.
    pub numerics: Numerics,
}

impl Op for Embed {
    fn case(&self) -> Result<Case> {
        let token = 1234usize;
        let table = round_bf16(&pseudo_random(VOCAB * WIDTH, 9, 1.0));
        let row = &table[token * WIDTH..(token + 1) * WIDTH];
        let expected: Vec<f32> = (0..ROWS as usize).flat_map(|_| row.iter().copied()).collect();
        Ok(Case {
            kernel: kernels::embed(VOCAB as i64, WIDTH as i64, self.numerics)?,
            inputs: vec![
                HostArray::s32([2], &[(token / 16) as i32, (token % 16) as i32])?,
                HostArray::bf16([VOCAB as i64, WIDTH as i64], &table)?,
            ],
            expected: vec![expected],
            tolerance: 0.0,
        })
    }
}

/// The embeddings of a chunk of tokens, one per row.
pub struct EmbedChunk {
    /// Tokens in the chunk.
    pub chunk: usize,
    /// Activation format of the output.
    pub numerics: Numerics,
}

impl Op for EmbedChunk {
    fn case(&self) -> Result<Case> {
        let table = round_bf16(&pseudo_random(VOCAB * WIDTH, 9, 1.0));
        let tokens: Vec<usize> = (0..self.chunk).map(|i| (i * 977 + 13) % VOCAB).collect();
        let expected: Vec<f32> = tokens
            .iter()
            .flat_map(|&t| table[t * WIDTH..(t + 1) * WIDTH].iter().copied())
            .collect();
        let prefetch: Vec<i32> =
            tokens.iter().flat_map(|&t| [(t / 16) as i32, (t % 16) as i32]).collect();
        Ok(Case {
            kernel: kernels::embed_chunk(
                self.chunk as i64,
                VOCAB as i64,
                WIDTH as i64,
                self.numerics,
            )?,
            inputs: vec![
                HostArray::s32([2 * self.chunk as i64], &prefetch)?,
                HostArray::bf16([VOCAB as i64, WIDTH as i64], &table)?,
            ],
            expected: vec![expected],
            tolerance: 0.0,
        })
    }
}

/// The embedding specs of Qwen3.5-2B.
pub fn specs() -> Vec<Spec> {
    let mut specs = Vec::new();
    for numerics in [Numerics::F32, Numerics::Bf16] {
        let s = suffix(numerics);
        specs.push(Spec::new(
            format!("embed/decode/{s}"),
            Phase::Decode,
            numerics,
            Embed { numerics },
        ));
        specs.push(Spec::new(
            format!("embed/chunk/{s}"),
            Phase::Chunk,
            numerics,
            EmbedChunk { chunk: 128, numerics },
        ));
    }
    specs
}
