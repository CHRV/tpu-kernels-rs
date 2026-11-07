//! Raw FFI bindings to the PJRT C API.
//!
//! `bindings.rs` is generated from `include/pjrt_bindings.h` (vendored from
//! `openxla/xla`, `xla/pjrt/c/pjrt_c_api.h`) by
//! `scripts/regen-pjrt-bindings.sh`. Regenerate it instead of editing it.
//!
//! The plugin (`libtpu.so`) is not linked: `tpu-pjrt` loads it at runtime and
//! obtains the [`PJRT_Api`] function table through its `GetPjrtApi` symbol, so
//! this crate only declares types. Every `*_STRUCT_SIZE` constant must be
//! written into the `struct_size` field of the matching argument struct.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, missing_docs)]
#![allow(clippy::all, clippy::undocumented_unsafe_blocks, unused_qualifications)]

include!("bindings.rs");

/// Signature of the `GetPjrtApi` symbol exported by every PJRT plugin.
pub type GetPjrtApiFn = unsafe extern "C" fn() -> *const PJRT_Api;

/// Name of the plugin entry point, NUL-terminated for `dlsym`.
pub const GET_PJRT_API_SYMBOL: &[u8] = b"GetPjrtApi\0";
