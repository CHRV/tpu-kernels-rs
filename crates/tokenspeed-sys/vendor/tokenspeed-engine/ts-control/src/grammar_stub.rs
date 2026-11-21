// Local change (no CMake, no download): this module is not upstream's.
//
//! A stand-in for `ts-grammar` (xgrammar's C++ core) when the `grammar`
//! feature is off: the items of `ts-grammar` this crate names, none of which
//! can be built. A tokenizer, a compiler, a compiled grammar or a matcher
//! cannot exist, so every path that would use one is unreachable; ingress
//! refuses constrained requests before (`ingress::admit`), and
//! [`crate::grammar::Grammars::new`] fails with [`UNAVAILABLE`].

use std::{
    fmt,
    sync::{Arc, Mutex},
};

/// Why every constructor here fails.
pub const UNAVAILABLE: &str = "grammar-constrained decoding (json_schema, regex, ebnf, \
     structural_tag) is not built: tokenspeed-control's `grammar` feature (ts-grammar, \
     xgrammar) is off";

/// No value: the types holding it cannot be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Never {}

/// A grammar failure (`ts_grammar::Error`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

fn unavailable() -> Error {
    Error(UNAVAILABLE.to_owned())
}

/// The vocabulary's grammar facts (`ts_grammar::TokenizerInfo`); never built.
pub struct TokenizerInfo(Never);

impl TokenizerInfo {
    /// Always [`UNAVAILABLE`].
    pub fn from_json(_: &str) -> Result<Self, Error> {
        Err(unavailable())
    }

    /// Unreachable: no value exists.
    pub fn vocab_size(&self) -> i32 {
        match self.0 {}
    }
}

/// What a grammar is written in (`ts_grammar::GrammarKind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GrammarKind {
    /// A JSON schema (`json_schema`).
    JsonSchema,
    /// A regular expression (`regex`).
    Regex,
    /// An EBNF grammar (`ebnf`).
    Ebnf,
    /// A structural tag (`structural_tag`).
    StructuralTag,
}

/// A grammar compiler (`ts_grammar::Compiler`); never built.
pub struct Compiler(Never);

impl Compiler {
    /// Always [`UNAVAILABLE`].
    pub fn new(_: &TokenizerInfo, _: i32) -> Result<Self, Error> {
        Err(unavailable())
    }

    /// Unreachable: no value exists.
    pub fn compile(&self, _: GrammarKind, _: &str, _: bool) -> Result<CompiledGrammar, Error> {
        match self.0 {}
    }

    /// Unreachable: no value exists.
    pub fn compile_framed_answer(
        &self,
        _: &str,
        _: bool,
        _: Arc<JsonStringGuard>,
    ) -> Result<CompiledGrammar, Error> {
        match self.0 {}
    }
}

/// A compiled grammar (`ts_grammar::CompiledGrammar`); never built.
pub struct CompiledGrammar(Never);

impl CompiledGrammar {
    /// Unreachable: no value exists.
    pub fn memory_size_bytes(&self) -> usize {
        match self.0 {}
    }

    /// Unreachable: no value exists.
    pub fn matcher(&self, _: i32) -> Result<Matcher, Error> {
        match self.0 {}
    }
}

/// A request's grammar matcher (`ts_grammar::Matcher`); never built.
pub struct Matcher(Never);

impl Matcher {
    /// Unreachable: no value exists.
    pub fn accept_token(&mut self, _: i32) -> bool {
        match self.0 {}
    }

    /// Unreachable: no value exists.
    pub fn rollback(&mut self, _: i32) -> Result<(), Error> {
        match self.0 {}
    }

    /// Unreachable: no value exists.
    pub fn is_terminated(&self) -> bool {
        match self.0 {}
    }

    /// Unreachable: no value exists.
    pub fn stop_token_ids(&self) -> Vec<i32> {
        match self.0 {}
    }
}

/// The JSON string guard of a framed answer (`ts_grammar::JsonStringGuard`);
/// never built.
#[derive(Debug, PartialEq, Eq)]
pub struct JsonStringGuard(Never);

impl JsonStringGuard {
    /// Always [`UNAVAILABLE`].
    pub fn new(_: i32, _: i32, _: &[i32], _: Vec<u8>) -> Result<Self, Error> {
        Err(unavailable())
    }

    /// Unreachable: no value exists.
    pub fn vocab_size(&self) -> usize {
        match self.0 {}
    }
}

/// A token's JSON string steps (`ts_grammar::string_steps_of`): only fed to
/// [`JsonStringGuard::new`], which refuses.
pub fn string_steps_of(_: &[u8]) -> u8 {
    0
}

/// The matchers shared with the data plane (`ts_grammar::table`).
pub mod table {
    use super::{Arc, Matcher, Mutex};

    /// A matcher shared with the data plane.
    pub type SharedMatcher = Arc<Mutex<Matcher>>;

    /// Unreachable: no matcher exists.
    pub fn register(matcher: Matcher) -> (u64, SharedMatcher) {
        match matcher.0 {}
    }

    /// The data plane's entry points: none.
    pub fn entries() -> Vec<(&'static str, usize)> {
        Vec::new()
    }
}
