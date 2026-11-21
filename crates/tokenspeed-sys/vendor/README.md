# Vendored: TokenSpeed's scheduler core

- Upstream: <https://github.com/lightseekorg/tokenspeed>, MIT
  (`tokenspeed-scheduler/LICENSE`, copied here as `tokenspeed-scheduler/LICENSE`).
- Commit: `703af0bdab68df8dfa9d1383e0b2296453b65eed` (main, 2026-11-21).
- Copied: `tokenspeed-scheduler/csrc/` whole (119 files, every one of them
  reached from the 35 sources of upstream's `tokenspeed_scheduler_core`
  library), byte for byte. Fetched with

  ```sh
  curl -sSfL https://raw.githubusercontent.com/lightseekorg/tokenspeed/703af0bdab68df8dfa9d1383e0b2296453b65eed/tokenspeed-scheduler/csrc/<path>
  ```

- Not copied: the CMake project (it looks up Python, nanobind and the
  `tokenspeed-spdlog` package even without bindings), `bindings/`
  (nanobind), `python/`, `tests/`, and the Rust/Python engine
  (`tokenspeed-engine/`).
- Local changes to the vendored files: **none**. What upstream gets from
  other libraries is provided by this crate instead:
  - `<spdlog/spdlog.h>`: `../cxx/include/spdlog/spdlog.h`, spdlog's calls
    and `fmt::format` without `<format>` (g++ 11 lacks it): placeholders
    `{}`, `{:...}`, `{N}` substituted in order (the spec ignored, values
    printed with `operator<<`, enums as integers), `{{`/`}}` escapes, the
    `SPDLOG_LEVEL` levels (`log_lines_carry_their_arguments` in
    `tests/fake_executor.rs` checks a sample);
  - `<openssl/sha.h>`: `../cxx/include/openssl/sha.h` and `../cxx/sha256.cpp`,
    a SHA-256 checked against the `sha2` crate (`tests/fake_executor.rs`);
  - the build: `../build.rs` (the `cc` crate, `-std=c++20`), in place of CMake.

Checked compilers: g++ 11.5 (the Ubuntu 22.04 generation of the Colab and
Kaggle VMs), g++ 13.3, clang 18.1.

To update: fetch `csrc/` at the new commit into `tokenspeed-scheduler/csrc/`,
compare `tokenspeed_scheduler_core`'s source list in upstream's
`tokenspeed-scheduler/CMakeLists.txt` with `CORE` in `../build.rs`, update
the commit above, and run `cargo test -p tokenspeed-sys -p qwen35-tokenspeed`.

# Vendored: TokenSpeed's Rust engine

- Upstream: the same repository and commit (`703af0bd`), `tokenspeed-engine/`
  (RFC `docs/rfcs/0002-rust-control-plane.md`), MIT (`tokenspeed-engine/LICENSE`,
  the repository's licence, copied there). Its `README.md` is kept as
  `tokenspeed-engine/README.upstream.md`.
- Copied, as fetched: the crates `ts-wire`, `ts-client`, `ts-collective`,
  `ts-metrics`, `ts-mooncake`, `ts-l3`, `ts-pd`, `ts-grammar`, `ts-scheduler`,
  `ts-control`, with their tests, fixtures and benches.
- Not copied:
  - `ts-host`, the rank binary: it embeds CPython for the data plane (its
    `DataPlane` is the Python `HostDataPlane`), and reads its configuration
    from Python objects;
  - `ts-py`, the `tokenspeed_engine._native` Python module;
  - the engine's workspace `Cargo.toml` and `Cargo.lock` (the crates are
    members of this workspace), its `pyproject.toml`, `setup.py` and
    `python/`;
  - the Python scripts: `ts-control/benches/run_*.py` (benchmark drivers) and
    the `tests/fixtures/generate.py` / `pd_planning_capture.py` that wrote
    the fixtures (the fixtures themselves are copied).

## Local changes to the engine crates (removing Python)

Everything else is as fetched.

- Every manifest: upstream's crates inherited their package fields, `bytes`,
  `thiserror` and lints from the engine's workspace, which is not vendored.
  They now state them (`version = "0.1.0"`, `edition = "2021"`,
  `license = "MIT"`, `rust-version = "1.85"`, the repository URL,
  `bytes = "1"`, `thiserror = "2"`, and the engine workspace's lints:
  `unsafe_code = "deny"`, `missing_docs = "warn"`, clippy `all = "warn"`);
  `readme` (the workspace's README) is dropped. `tokenspeed-engine/rustfmt.toml`
  keeps rustfmt's defaults, which upstream formats with, instead of this
  workspace's settings.
- `ts-scheduler`:
  - `Cargo.toml`: no `pyo3`, `pyo3-build-config`, `cmake` or `abi3`
    feature; depends on `tokenspeed-sys` for the scheduler core.
  - `CMakeLists.txt` and `cxx/embed.cc` (nanobind, the Python module, the
    CMake build of the core) are removed; `build.rs` compiles only the cxx
    facade, against the headers `tokenspeed-sys` exports
    (`DEP_TOKENSPEED_SCHEDULER_CSRC`, `_SHIMS`), and the core is linked once,
    from `tokenspeed-sys`'s library. Choosing this facade rather than
    `tokenspeed-sys`'s own C interface keeps `ts-control` unchanged: it uses
    some 60 functions and views of this facade; `tokenspeed-sys` has 8.
  - `src/lib.rs`: `python_module`, `execute_scheduler_module`,
    `Scheduler::from_python`, `ExecutionPlan::into_python` and their
    `extern "C"` functions are removed; `Scheduler` owns its C++ object
    (`UniquePtr`) instead of borrowing a Python one. New: the shared structs
    and enums `SchedulerConfig`, `CacheGroupConfig`, `StorageConfig`,
    `StoragePressure`, `PeerConfig`, `AttnKind`, `CacheTransferPolicy`,
    `Role`, `HostWritePolicy`, `DecodeAllocationPolicy` (the fields and
    defaults of the Python `SchedulerConfig` and its parts), `impl Default
    for SchedulerConfig`, `CacheGroupConfig::new` and `Scheduler::new`.
    `use tokenspeed_sys as _;` links the core, which no Rust item uses.
  - `cxx/facade.{h,cc}`: `new_scheduler`, which builds the
    `tokenspeed::SchedulerConfig` from them as the nanobind module did.
  - `tests/scheduler.rs`: the schedulers it built in Python are built from
    `SchedulerConfig`; the tests of the Python bridge itself are removed
    (listed at the top of the file).
- `ts-l3`: the `python` feature, its `pyo3` dependency and
  `Settings::from_python` are removed.
- `ts-metrics`: `tests/prometheus.rs` keeps its relay-format test only; the
  six tests that read the multiprocess files back with Python's
  `prometheus_client` (`tests/fixtures/generate.py --render`) are removed
  (listed in the file).
- `ts-pd`: `tests/cancellation.rs` sums its transfer counters from the
  multiprocess files in Rust instead of with Python's `prometheus_client`
  (`transfer_counter`).
- `ts-control`:
  - `build.rs` (it pointed the tests at a Python home) and the `pyo3`
    dev-dependency are removed; the `rustix` dev-dependency gains the
    `process` feature.
  - `tests/{serving,peer,bench,finish_burst}.rs`,
    `tests/support/finish_event_loop.rs`: the schedulers they configured in
    Python are configured with `SchedulerConfig`; `serving.rs` lowers the
    open-file limit with `rustix` instead of Python's `resource`, and reads
    the Prometheus gauge files (the layout `ts-metrics` writes) in Rust
    instead of with `prometheus_client`.
- Grammars are optional (no CMake, no download): `ts-grammar`'s build runs
  CMake and fetches xgrammar 0.2.8's C++ sources from PyPI, which this
  workspace's builds must not do (AGENTS.md: nothing in Rust downloads).
  - `ts-control/Cargo.toml`: `ts-grammar` is an optional dependency, enabled
    by a new `grammar` feature, off by default; nothing here enables it.
  - `ts-control/src/grammar_stub.rs` (new): without the feature, the items
    of `ts-grammar` the crate names, none of which can be built
    (`TokenizerInfo::from_json`, `Compiler::new` and `JsonStringGuard::new`
    fail with `grammar_stub::UNAVAILABLE`, the rest are uninhabited); it is
    `use`d as `ts_grammar` by `grammar.rs`, `json_framing.rs`, `request.rs`,
    `event_loop.rs` and `tests/serving.rs` behind
    `#[cfg(not(feature = "grammar"))]`. Upstream's grammar code paths are all
    kept and compile with the feature on.
  - `ts-control/src/ingress.rs`: without the feature, a request with a
    `json_schema`, `regex`, `ebnf` or `structural_tag` is refused with
    `UNAVAILABLE` (whatever `IngressLimits::grammar` says); new test
    `a_constrained_request_is_refused_without_the_grammar_feature`.
  - The tests that compile grammars run only with the feature: the test
    modules of `grammar.rs` and `json_framing.rs`, two tests of `output.rs`,
    two of `ingress.rs` (which admit one)
    and three of `tests/serving.rs`.
  - `ts-grammar` is vendored unchanged and excluded from the workspace
    (root `Cargo.toml`), so `cargo build/test --workspace` never runs
    CMake. To build with grammars: `cargo test -p tokenspeed-control
    --features grammar` (CMake, network or `FETCHCONTENT_SOURCE_DIR_XGRAMMAR`).
- Built but unused on a TPU host: `ts-pd` (prefill/decode disaggregation
  over ZeroMQ), `ts-mooncake` (Mooncake's transfer engine and store, loaded
  with `libloading` only when configured), `ts-l3`. Nothing in these crates
  is GPU-, CUDA- or NCCL-specific at build time: the GPU paths of TokenSpeed
  are in its Python data plane, which is not vendored.
