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
  - `<spdlog/spdlog.h>`: `../cxx/include/spdlog/spdlog.h`, which prints the
    format string of a log line without its arguments and does the plain
    `{}` substitution of the three direct `fmt::format` calls;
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
