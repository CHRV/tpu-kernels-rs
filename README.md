# TPU kernels in Rust

Build Mosaic TPU kernels in Rust and compile and execute them through
libtpu's PJRT C API. The execution path uses no Python. Python and JAX are
used for reference generation and local verification of the emitted MLIR.

The repository includes a kernel authoring API, a StableHLO program builder,
a device runtime, and Qwen inference with dense and int4 weights, vision,
continuous batching and tensor parallelism. This is research software:
validated hardware and compiler versions matter, and CPU checks alone do
not establish numerical correctness on a TPU.

## Architecture

```text
tpu-kernel → mosaic-ir → mosaic-export → tpu-hlo → tpu-pjrt → libtpu.so
                         tpu-runtime joins the IR and execution stacks
```

| Crate | Responsibility |
| --- | --- |
| `tpu-types` | Tensor specifications, dtypes and host arrays |
| `mosaic-ir` | pliron operations, types and attributes for Mosaic |
| `mosaic-export` | Versioned, generic Mosaic MLIR text |
| `tpu-kiln` / `tpu-kiln-macros` | Typed tiles, regions, DMAs and streams over `tpu-kernel`; the frontend of every kernel here |
| `tpu-kernel` | Typed kernel authoring, tiles, slicing, DMAs and collectives |
| `tpu-hlo` | StableHLO custom calls and graphs of kernels and collectives |
| `tpu-pjrt-sys` | Generated PJRT C bindings |
| `tpu-pjrt` | Plugin loading, clients, buffers and execution |
| `tpu-runtime` | Lowering, compilation, device arrays and compilation caching |
| `tpu-checkpoint` | Indexed safetensors maps and selected-row reads on CPU |
| `tpu-kv-cache` | Shared RAM/HBM KV placement, independent of model architecture |
| `tpu-transformer-kernels` | Shared parameterized transformer TPU kernels |
| `qwen35` | Model loading, kernels, passes, generation and batching |
| `tokenspeed-sys` | TokenSpeed's C++ request scheduler (MIT, vendored), built with a C++20 compiler only, no Python |
| `qwen35-tokenspeed` | Continuous batching of `qwen35` with rounds planned by TokenSpeed's scheduler (on a v5e, the tokens and GSM8K score of `Server`) |
| `tokenspeed-sys/vendor/tokenspeed-engine` | TokenSpeed's Rust engine (MIT, vendored), its Python removed |
| `qwen35-ts-engine` | `qwen35` served by TokenSpeed's Rust engine over the same passes (TPU validation pending) |
| `qwen38-flash-next` | Separate Flash-Next native text path, original W4A16 weights, lazy N-gram embeddings and QSA/RAM KV integration (model validation pending) |
| `burn-tpu` | Burn backend using Kiln kernels and PJRT, with optional remote serving |

The execution stack does not depend on pliron. Kernels and programs can be
lowered and inspected without a TPU or an installed `libtpu.so`.

The Burn backend retains up to 32 compiled PJRT executables per TPU core,
evicting the least recently used executable when the cache is full. Set
`BURN_TPU_EXECUTABLE_CACHE_SIZE` to a positive entry count to change this
limit; eviction may require recompilation later. This bounds the number of
cached executables, not their total bytes or allocations held by libtpu.
Set `BURN_TPU_DIAGNOSTICS=1` to log compilation times, cache counts, live
buffer counts and logical sizes, and client state periodically. Logical buffer
sizes are not measured TPU memory usage.
The backend lowers unpadded global 2-D average pooling (including SqueezeNet's
13×13 window) to a spatial reduction. Other average-pooling windows and its
backward pass remain unsupported. Its Mosaic has been verified locally;
numerical validation on TPU is pending.

## Rust kernel frontends

`tpu-kiln` writes kernels as ordinary Rust functions over typed tiles (`Tile<D, K>`: a static
rank and a kind, with the dtype and dimensions checked when the kernel is built, with the line of
the kernel that made the mistake). No source rewriting is needed for straight-line code:

```rust
use tpu_kiln::{Float, FloatDType, Signature, Spec, Tile};

fn affine<'c>(x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let mut y = x;
    y *= 2.0;
    y += 1.0;
    y
}

let mut signature = Signature::new("affine");
let input = signature.input(Spec::new(FloatDType::F32, [16, 128]));
let output = signature.output(Spec::new(FloatDType::F32, [16, 128]));
let kernel = signature.build(|kx, args| {
    let x = kx.open_in(args, input)?.load();
    kx.open_out(args, output)?.store(affine(x));
    Ok(())
})?;
# Ok::<(), tpu_kiln::KilnError>(())
```

`#[tpu_kiln::flow]` writes device loops and branches as Rust `for` / `while` / `if` / `match`
(`#[device]` for the loops that run on the TPU); DMAs move their buffer and semaphore until
`wait`; regions are checked when the kernel is built. Run `cargo run -p tpu-kiln --example kiln`
to emit an example's Mosaic without a TPU. The memory checker of `tpu-kernel` is available as
`Signature::checked_memory` (bounds, DMA leases) and `Signature::checked_initialization`
(reads of unwritten memory, unwritten outputs). The rules are modelled in
[`formal/`](formal/README.md).

`#[tpu_kiln::kernel]` declares a kernel by the signature of a function: its operands
(`#[vmem]`, `#[blocked]`, `#[hbm]`, `#[smem]`, `#[prefetch]`, `#[alias]`) and its scratch
(`#[scratch]`, owned by the body) are parameters, and the other parameters are those of the
function that builds the kernel. The former `tpu-dsl` crate, whose macros it replaces, is gone.

## Start without a TPU

Install Rust **1.91 or newer** with rustfmt and Clippy. From the repository root:

```sh
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all -- --check

# Inspect a kernel's Mosaic and StableHLO.
cargo run -p tpu-runtime --example matmul -- --emit
```

If a local `sccache` wrapper cannot start, prefix Cargo commands with
`RUSTC_WRAPPER=` to run the compiler directly.

For verification against the actual MLIR TPU dialect, install Python 3.12
with venv support, then run:

```sh
scripts/setup-jax.sh
scripts/verify-examples.sh
```

The setup script creates `.venv-jax` with the pinned JAX CPU dependency.
The verifier checks the runtime examples, Qwen kernels, MoE programs and
model passes. It requires no TPU. The Qwen emitter also computes CPU
reference outputs, so this step can take several minutes before printing
the Qwen filenames. The golden tests compare exported
Mosaic with checked-in Pallas outputs; do not edit those reference files
by hand.

GitHub Actions runs Rust tests, formatting and Clippy on the minimum Rust
version and stable, plus the JAX CPU verifier. PJRT tests use an in-process
fake C API to exercise invalid arguments, event completion, errors and
resource cleanup without loading libtpu.

## Run on a TPU

The documented hardware baseline is TPU v5e with libtpu 0.0.50, the
release `libtpu.lock` pins. The lock lists the other releases with their
hashes and what was checked with them; see
[the reference notes](reference/README.md) for compiler behavior and
numerical limitations.

The audit fixes were validated on one Colab v5e chip with Qwen3.5-2B on
2026-11-06: 43 kernel cases, compilation cache reuse, text generation,
batching, the megakernel and image inference passed. The f32 runs matched
Transformers CPU for 112 text tokens and 16 image tokens. See the
[validation report](reference/validation-2026-11-06.md) for exact scope,
bf16 near-tie differences and follow-up CPU-only checks. The 27B model and
multi-chip execution were not tested in this run.

```sh
# Once per host: the pinned libtpu.so, checked against libtpu.lock, into
# ~/.cache/tpu-rs (or $TPU_LIBTPU_HOME, or a directory given after the version).
scripts/libtpu-fetch.sh
cargo run --release -p tpu-runtime --example matmul

# Which libtpu.so would be loaded, and what it is (no TPU needed).
cargo run -p tpu-libtpu --example which

# Optional: persist compiled executables between runs.
export TPU_COMPILATION_CACHE_DIR=/path/to/local/cache
```

`Runtime::from_env` loads `TPU_LIBRARY_PATH` if it is set (as JAX does),
else `TPU_LIBTPU_VERSION` from the cache, else the pinned release from the
cache, else a host Python package's `libtpu/libtpu.so`. It identifies the
file by its sha256 against `libtpu.lock`, from the hash file the fetch
script writes or the package's `RECORD` when it can, and applies
`TPU_LIBTPU_POLICY`: `warn` (default) prints one line for a release that is
not validated, `strict` refuses it, `off` loads it silently. A release the
lock marks broken is always refused. `TPU_LIBTPU_VERBOSE=1` prints what was
loaded, with the platform version and attributes the plugin reports.
`TPU_XLA_OPTIONS="xla_tpu_autofdo=false,..."` (or `Runtime::with_xla_option`)
overrides XLA options in every compilation; none are set by default.

The PJRT header currently describes API 0.117; the documented libtpu
baseline reports 0.116. The plugin is accepted by XLA's rule: the same major
and a minor of at least 29, or exactly the header's version with
`ENABLE_PJRT_COMPATIBILITY=false`. The loader copies only complete fields
covered by the plugin's `struct_size`. Missing trailing functions return
`MissingFunction` when requested. Required event and resource lifecycle
functions are checked at load time. An incomplete version header is
rejected.

Execution rejects unequal argument counts across replicas, invalid donation
indices and buffers belonging to another client before calling the native
execution API. Replica buffers must still reside on the devices assigned
to the executable. `Arg::Donate` consumes device arrays at the runtime
level; the lower-level PJRT donation method requires callers to stop using
donated buffers.

Compilation cache keys include the program, compile options (XLA option
overrides included), the plugin's sha256, PJRT API version and the hardware
kinds of the runtime's devices. Writers use exclusive temporary files and
atomic rename. Unreadable or rejected entries are recompiled; cache write
failures do not prevent execution. Caching is skipped if the hardware
identity cannot be inspected. Keep the plugin file unchanged while a runtime
is alive. The key is not an integrity check for untrusted cache files.

### TPU profiling

`Plugin::start_profiler(Profiler::default_options())` starts an optional PJRT
device trace. Wait for every relevant device output before calling `finish()`;
it returns serialized XSpace protobuf bytes. This captures the plugin's device
trace rather than TorchTPU's complete CPU/Python tracing session. A plugin
without the profiler extension returns `MissingFunction`. Profiling can change
timings; benchmark separately with tracing disabled.

For a minimal kernel, place a capture where XProf can discover it:

```sh
mkdir -p /tmp/tpu-traces/plugins/profile/run1
cargo run --release -p tpu-runtime --example profile -- \
  /tmp/tpu-traces/plugins/profile/run1/worker.xplane.pb
xprof --logdir /tmp/tpu-traces
```

The example warms the kernel and waits for each output before ending the trace.
XProf is only needed to inspect the result, not to run the Rust program. Device
events and detailed counters vary with the libtpu version and TPU generation;
the example does not enable hardware counter sampling. Multi-host capture and
CPU-side TraceMe correlation are not implemented here.
The example was exercised on a Colab v5e on 2026-11-07: the captured XSpace
contained `/device:TPU:0` with 20 events and the `profile_double_module` name.
This checks device capture, not attribution inside a fused kernel or accuracy
of hardware counters.

To capture Qwen3.5's megakernel (bf16 checkpoint, one chip), add
`--mega-only --profile-mega /tmp/mega.xplane.pb` to `qwen35`'s `serve`
example. After prompt admission and one warm-up step, the capture covers three
decode steps (`--profile-steps` changes this). `--profile-compute` requests
compute and synchronization events. Throughput printed
while tracing is not an uninstrumented benchmark. Put the file under an XProf
`plugins/profile/<run>/` directory to view it.

For optional low-level custom-call investigation, set
`LIBTPU_INIT_ARGS=--xla_xprof_register_llo_debug_info=true` before starting the
process, and compile the kernel again. With a compatible libtpu, also adding
`--xla_xprof_enable_custom_call_tracing=true` instruments execution inside the
kernel. Verify flag support in the installed libtpu first: unknown flags can
abort the process. The compilation cache keys include `LIBTPU_INIT_ARGS` as
seen when the runtime loads libtpu; use a separate cache if compiler settings
also come from another source. Capture
only a few steps and check for dropped events; instrumentation may distort
timings. `xprof >= 2.24` provides `get_kernel_stats` and `get_llo_analysis`.
On v5e, LLO information is distinct from the fine-grained periodic hardware
counters supported on TPU7x and later. See
<https://openxla.org/xprof/custom_call_profiling>.
On a Colab v5e on 2026-11-07, four requests of 16 tokens with four slots
produced a trace containing `decode_step_module` and 1,394 TPU events; all four
completions matched the requests run individually. This validates capture of
the megakernel, not timing accuracy under profiler overhead.

For the existing remote runners:

```sh
colab new --tpu v5e1 -s tpu
scripts/colab-run-example.sh tpu tpu-runtime "matmul dma"
colab stop -s tpu
```

Stop Colab sessions when finished. TPU execution needs exclusive access;
avoid initializing JAX on the TPU before running a Rust binary. Kaggle
multi-chip setup and credentials are described in [AGENTS.md](AGENTS.md).

## Qwen inference and checkpoint tests

The `qwen35` crate supports the Qwen3.5-2B and Qwen3.8-27B configurations
documented in this repository. Supported checkpoint layouts and int4
packing are described in [AGENTS.md](AGENTS.md). Model loading is separated
from generation in `crates/qwen35/src/loader.rs`.

```sh
cargo run --release -p qwen35 --example generate -- \
  /path/to/Qwen3.5-2B --prompts tools/qwen35/prompts.txt --max-len 1024
```

Real-checkpoint tests are explicitly ignored in the default test suite.
To run them, provide a local Qwen3.5-2B checkpoint including its tokenizer:

```sh
QWEN35_DIR=/path/to/Qwen3.5-2B \
  cargo test -p qwen35 --test checkpoint -- --ignored
```

An explicit run fails if `QWEN35_DIR` is missing. These tests check checkpoint
shapes and tokenizer behavior, not TPU inference numerics. Hardware kernel
checks and reference comparisons are separate; see the commands in
[AGENTS.md](AGENTS.md). Performance figures there are measurements on the
stated setup, not guarantees for other hardware or compiler versions.

## 32 concurrent requests and a 4,096-token context

The ordinary batched server accepts 1 to **32 active requests**;
`Server::new` now defaults to 32. Set the context when loading the model:

```rust
let model = Model::load(runtime, checkpoint_dir, 4096)?;
let server = Server::with_slots(&model, 32)?;
```

The 4,096-token limit covers **prompt plus generated tokens**, per request.
Set each `Request::max_new` to at most `4096 - prompt.len()`.
Batch activations grow to 32 rows; the per-sequence DeltaNet convolution
state retains its 16-row tiles. The megakernel also supports 1 to 32 slots with `Server::mega_with_slots`;
`Server::mega` defaults to 32 and accepts greedy requests. To exercise the 32-slot path with the existing examples:

```sh
cargo run --release -p qwen35 --example serve -- \
  /path/to/Qwen3.5-2B --requests 40 --slots 32 --tokens 64 --max-len 4096
```

For the megakernel, add `--mega-only` to this command. `--slots` applies to
both engines.

The [megakernel 32-slot validation](reference/megakernel32-2026-11-06.md)
checks slot reuse at 4, 17 and 32 slots. On the same 200 GSM8K questions
with a 4,096-token context, it produced exactly the batched engine's tokens:
1,194 output tokens/s versus 1,190, with 162/200 correct. This single run
shows similar throughput for the two engines at 32 slots.

The [32-slot validation](reference/batch32-4096-2026-11-06.md) includes
slot reuse, partially occupied 32-row batches and generations reaching the
actual 4,096-token boundary. On GSM8K200 with this context budget, 32 slots
measured 1,188 output tokens/s versus 1,044 at 16 slots, with identical
outputs. More slots increased throughput and also increased response latency.

The GSM8K template **disables thinking** by closing an empty thinking block.
It still asks for visible step-by-step reasoning. Thinking is controlled
by the input template, not by batch size or the context limit.

The `tpu-runtime` example `int8_bench` compares a synthetic 2048×2048
projection with resident BF16 and symmetric INT8 weights, for 16 and 128
activation rows. It reports synchronized host elapsed time, host-side
activation quantization time, and projection error against BF16; a few INT8
outputs are also checked against exact integer products. It is a kernel
microbenchmark, not Qwen inference or a model-quality evaluation:

```sh
scripts/colab-run-example.sh tpu tpu-runtime int8_bench
```

## RAM-backed KV cache and Flash-Next QSA

`tpu-kv-cache` (also exported as `qwen35::hisparse`) provides a RAM history and a bounded TPU hot-page cache,
with LRU replacement, miss-only uploads and logical-to-physical token mapping.
The separate Flash-Next text path now connects TPU QSA scores, host
selection, miss-only page uploads and sparse attention. This integration
awaits model validation; Qwen3.5 keeps its existing full-HBM execution paths.
See the [cache contract, usage and limitations](reference/hisparse.md).
The [bf16/f32 TPU validation](reference/hisparse-2026-11-06.md) checks exact
selected KV bytes, eviction and refetch with a bounded four-page hot pool.

A native check needs a TPU but no checkpoint:

```sh
cargo run --release -p qwen35 --example hisparse_check -- --json kv-check.json
```

Flash-Next-specific code is in its own [qwen38-flash-next crate](crates/qwen38-flash-next/README.md),
including native text generation and lazy access to the large N-gram table.
It loads the notebook's original symmetric AutoRound W4A16/GPTQ group-128
weights, preserving int4 values, float16 scales and bf16 exceptions without
requantization. The implementation partitions whole layers over `--cores N`,
with independent bounded HBM weight caches and states on each chip. It reads prompts token
by token. `--kv-cache int4` (the default) packs RAM and hot-HBM KV;
`--kv-cache bf16` retains a reference path. This KV quantization is lossy and
separate from the original checkpoint weights. Int4 KV pages are 3.56×
smaller for this model, including scales/alignment; DeltaNet states remain
float32. Whole-layer partitioning distributes memory but does not overlap
execution of one sequence or add 32-request batching. Numerical
and TPU tests of the new forward path are deferred; there are no Flash
inference performance measurements yet.
QSA score kernels use increasing context-size buckets, and int4 gathering
reuses each hot page for consecutive selected rows. These changes have only
been checked with the local Mosaic verifier; their speed and numerics still
need TPU validation.
The [Kaggle CPU report](reference/qwen38-flash-next-2026-11-06.md) validates
the real checkpoint's shapes, N-gram reads and projected QSA selection.

## GSM8K throughput and latency

On a TPU VM, download the test set with `tools/qwen35/get_gsm8k.py` and run:

```sh
cargo run --release -p qwen35 --example gsm8k -- \
  /path/to/Qwen3.5-2B /content/gsm8k/test.jsonl \
  --limit 200 --tokens 1536 --max-len 2048 --mega --slots 4 \
  --in-flight 4 --warmup 4 --show 0 --json mega4.json
```

For a 32-slot, 4,096-token run, set `--slots 32 --in-flight 32`,
`--max-len 4096 --tokens 4096`. Keep `--mega` for the megakernel or remove
it for the ordinary batched engine.
The megakernel accepts the same `--slots` setting. All engines should use the same questions and
token budget. Add `--record-tokens` to compare generated sequences between runs.

The runner prints and exports output tokens/s, requests/s, accuracy,
truncations and nearest-rank p50/p95/p99 latencies. TTFT is submission to
the first internally produced token; total latency ends at the last token.
TPOT is each request's average time after the first token, divided by its
remaining token count. Its percentiles describe those per-request averages,
not a distribution of individual token intervals. These are engine timings,
not HTTP or network latencies.

Throughput includes admission, prompt prefill and decoding. Loading,
compilation, warmup, tokenization and answer scoring are timed separately
or excluded. Bounded submission avoids an arbitrary dataset-sized queue;
`--in-flight 0` restores all-at-once submission and includes its queue wait
in request latency. A 200-question run uses the first 200 test questions
and must not be presented as the full 1,319-question GSM8K score.

On one Colab v5e with Qwen3.5-2B bf16, the 2026-11-06 2,048-token quick
comparison measured 535 output tokens/s for the four-slot megakernel, 517 for
four-slot batched passes, and 1,241 for sixteen-slot batched passes. All three
produced identical tokens on the 200 questions: 157 correct (78.5%), 17
truncated. This is a separate, shorter-context run; compare 16 and 32 slots
at 4,096 tokens in the [32-slot report](reference/batch32-4096-2026-11-06.md).
See the [GSM8K report](reference/gsm8k-2026-11-06.md) for latency percentiles,
startup costs, methodology and per-request data.

## Contracts and limitations

- Graph values are checked by identity. Independent graphs cannot exchange
  values. Cloning preserves existing values; values appended after a clone
  belong only to the branch that created them.
- DMA buffers and semaphores have ownership checks; pending DMAs and invalid
  control-flow crossings are rejected during kernel construction.
- Passing the MLIR verifier does not guarantee libtpu can compile a kernel.
  Some vector types, gathers and dynamic DMA shapes have hardware restrictions.
- Floating-point reduction order and near ties can change greedy tokens.
  Multi-core sum strategies trade performance against reproducibility.
- Continuous batching reads newly admitted prompts before advancing active
  requests, so prompt admission can increase inter-token latency.
- There is no automatic hardware or full-model numerical test in public CI.

Use `Kernel::builder("name").checked_memory()` to check static bounds and
DMA read/write leases in kernels with an empty grid. This opt-in subset
tracks declared aliases, bounded loops, conditions and double-buffered
streams. It rejects unknown indices, unproved alignment annotations,
unsupported regions and remote operations. Try
`cargo run -p tpu-runtime --example checked_matmul -- --emit`. The
[Lean/TLA+ model and checker scope](formal/README.md) explain the caller
assumptions and remaining obligations; hardware isolation is not established.
The [safe/unsafe audit](formal/safety-audit.md) classifies accelerator operations
and records additional Lean proofs and concrete low-level guard findings.

For implementation conventions, new-operation acceptance checks and remote
hardware workflows, read [AGENTS.md](AGENTS.md). Read
[reference/README.md](reference/README.md) before changing serialization.
