//! Tokenizer access for the Flash-Next checkpoint, independent of qwen35.
use std::path::Path;

use crate::{Error, Result};

/// Byte-level BPE from the checkpoint's own tokenizer.json.
pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}
impl Tokenizer {
    /// Loads the original tokenizer without substituting another model's.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        Ok(Self {
            inner: tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
                .map_err(|e| Error::Tokenizer(e.to_string()))?,
        })
    }
    /// Encodes text without inserting additional special tokens.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .inner
            .encode(text, false)
            .map_err(|e| Error::Tokenizer(e.to_string()))?
            .get_ids()
            .to_vec())
    }
    /// Decodes IDs, preserving special tokens for diagnostic fidelity.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.inner.decode(ids, false).map_err(|e| Error::Tokenizer(e.to_string()))
    }
    /// Looks up a named special token.
    pub fn token_id(&self, text: &str) -> Option<u32> {
        self.inner.token_to_id(text)
    }
}
