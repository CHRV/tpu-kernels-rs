//! Compiles the vendored TokenSpeed scheduler core and the C interface with
//! the system C++20 compiler. Nothing else is needed: no CMake, no Python, no
//! OpenSSL (`cxx/sha256.cpp`), no spdlog or fmt (`cxx/include/spdlog`).

use std::path::Path;

/// The sources of upstream's `tokenspeed_scheduler_core` library
/// (`tokenspeed-scheduler/CMakeLists.txt` at the vendored commit).
const CORE: &[&str] = &[
    "core/token_container.cpp",
    "resource/allocator/req_pool_allocator.cpp",
    "fsm/forward_events.cpp",
    "fsm/pd_events.cpp",
    "fsm/peer_events.cpp",
    "scheduler/operations/admission.cpp",
    "scheduler/operations/forward.cpp",
    "scheduler/operations/group_demands.cpp",
    "scheduler/operations/prefill_chunk.cpp",
    "scheduler/capacity_model.cpp",
    "scheduler/kv_cache_events.cpp",
    "scheduler/lone_request_recovery.cpp",
    "scheduler/request.cpp",
    "scheduler/types.cpp",
    "scheduler/outside_event_handler.cpp",
    "scheduler/scheduler.cpp",
    "cache/core/cache_config.cpp",
    "cache/coordinator/cache_admission.cpp",
    "cache/coordinator/session_registry.cpp",
    "cache/coordinator/cache_store.cpp",
    "cache/coordinator/cache_evictor.cpp",
    "cache/coordinator/admission_history.cpp",
    "cache/coordinator/host_cache.cpp",
    "cache/coordinator/prefix_prober.cpp",
    "cache/coordinator/storage_queries.cpp",
    "cache/coordinator/lone_request_admission.cpp",
    "cache/coordinator/cache_coordinator.cpp",
    "cache/coordinator/host_segments.cpp",
    "cache/core/cache_block_ref.cpp",
    "scheduler/operations/cache.cpp",
    "cache/tier/transfer_manager.cpp",
    "cache/tier/storage_manager.cpp",
    "cache/tier/peer_exports.cpp",
    "scheduler/operations/storage.cpp",
    "scheduler/operations/peer.cpp",
];

fn main() {
    let csrc = Path::new("vendor/tokenspeed-scheduler/csrc");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .pic(true)
        // The vendored code is not ours to fix; its warnings would only be noise.
        .warnings(false)
        .include(csrc)
        .include("cxx/include")
        .include("cxx")
        .file("cxx/shim.cpp")
        .file("cxx/sha256.cpp");
    for source in CORE {
        build.file(csrc.join(source));
    }
    build.compile("tokenspeed_scheduler");
    // For the vendored engine's cxx facade (`ts-scheduler`), which compiles
    // against the same headers and links this library's core
    // (`DEP_TOKENSPEED_SCHEDULER_CSRC`, `_SHIMS`).
    let root = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default();
    let root = Path::new(&root);
    println!("cargo:csrc={}", root.join(csrc).display());
    println!("cargo:shims={}", root.join("cxx/include").display());
    println!("cargo:rerun-if-changed=cxx");
    println!("cargo:rerun-if-changed=vendor/tokenspeed-scheduler/csrc");
}
