//! Syntax lowering for `tpu-kiln`: `#[tpu_kiln::flow]`.
//!
//! This crate depends on nothing of the workspace; `tpu-kiln` re-exports the attribute.

use proc_macro::TokenStream;

mod flow;

/// Writes the control flow of a function with Rust `for`, `while`, `if` and `match` that
/// record device regions when their operands are computed by the kernel; see the module docs of
/// `tpu_kiln::flow`.
#[proc_macro_attribute]
pub fn flow(attr: TokenStream, item: TokenStream) -> TokenStream {
    flow::flow(attr.into(), item.into()).unwrap_or_else(|e| e.to_compile_error()).into()
}
