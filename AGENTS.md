# TPU kernels in Rust

Write Mosaic TPU kernels in Rust and run them through libtpu's PJRT C API,
with no Python in the loop. Phase 0 findings (formats, versions, what libtpu
accepts) are in `reference/README.md`; read it before changing an exporter.

## Pipeline and crates

```
tpu-kernel ──► mosaic-ir ──► mosaic-export ──► tpu-hlo ──► tpu-pjrt ──► libtpu.so
 (Kiln API)    (pliron IR)    (generic MLIR     (StableHLO   (PJRT C API,
                               text, versioned)  custom_call) dlopen)
                              tpu-runtime glues them together
```

| Crate | Role | Depends on (workspace) |
|---|---|---|
| `tpu-types` | `DType`, `TensorSpec`: shared vocabulary | none (leaf) |
| `tpu-checkpoint` | indexed safetensors memory maps and selected-row reads, no TPU | tpu-types |
| `tpu-kv-cache` | shared RAM-backed bf16/f32 or int4 KV history, bounded HBM hot pool, LRU and miss-scatter kernel | tpu-types, tpu-kernel, tpu-kiln, tpu-runtime |
| `tpu-pjrt-sys` | raw bindings, generated from `include/pjrt_c_api.h` | none (leaf) |
| `tpu-libtpu` | finds `libtpu.so` (`TPU_LIBRARY_PATH`, a release fetched into the cache, a host Python package) and identifies it by its sha256 against the embedded `libtpu.lock`; `TPU_LIBTPU_POLICY`, XLA's PJRT version rule; no network, `sha2` only | none (leaf) |
| `tpu-hlo` | StableHLO text: a kernel in a `tpu_custom_call`, or a `Graph` chaining kernel calls into one program | tpu-types |
| `tpu-pjrt` | safe PJRT wrapper: plugin, client, buffers, executables | tpu-pjrt-sys, tpu-types |
| `mosaic-ir` | pliron ops/types/attrs mirroring MLIR (`func`, `arith`, `math`, `scf`, `vector`, `tpu`) | tpu-types |
| `mosaic-export` | pliron module → `stable_mosaic.`-prefixed generic MLIR | mosaic-ir |
| `tpu-kiln` | typed tiles over `tpu-kernel` (plan M0 to M5): `Tile<D, K>` with a static rank and a kind (`Float`, `Int`, `UInt`, `Mask`), dtype and dims checked at build time with the line of the kernel; the rules are modelled in `formal/KilnTypes.lean`; typed scalars (known ones folded in Rust), SMEM arrays, regions (`Kx::when` / `cond` / `for_range` / `while_loop`, values scoped to the region that defined them, loop carries typed by `Carry`), DMAs (`Hbm`, `VmemBuf`, `DmaSem`: a DMA in flight borrows its buffer) and streams (`Stream`, `run_scoped`); `#[tpu_kiln::flow]` writes them as Rust `for` / `while` / `if` / `match` (`#[device]` for loops on the TPU); the rules are modelled in `formal/KilnTypes.lean` and `formal/KilnRegions.lean`; every ported kernel keeps its Mosaic byte for byte | tpu-kernel, tpu-types |
| `tpu-kiln-macros` | `#[tpu_kiln::flow]`, the control-flow sugar of `tpu-kiln`, and `#[tpu_kiln::kernel]`, a kernel whose operands are declared on its parameters (`#[vmem]`, `#[blocked]`, `#[hbm]`, `#[smem]`, `#[prefetch]`, `#[alias]`) and its scratch (`#[scratch]`, by value, declared by the `ScratchParam` impl of its type: `VmemBuf`, `DmaSem`, `DmaBuf`, `Slots`, `Smem`) | none (leaf) |
| `tpu-kernel` | Kiln-shaped authoring API (`Kernel`, `Ref`, `Tile`) | mosaic-ir, tpu-types |
| `tpu-runtime` | `lower` / `lower_call` (no TPU), `Runtime::compile` / `run`, `compile_graph` (programs), `with_cores` / `upload_shards` and `compile_replicated` / `run_replicated` for several cores, and `DeviceArray` / `run_device` for arrays that stay in TPU memory; `from_env` loads the plugin `tpu-libtpu` resolves, `with_xla_option` / `TPU_XLA_OPTIONS` override XLA options | mosaic-export, tpu-hlo, tpu-kernel, tpu-libtpu, tpu-pjrt, tpu-types |
| `tpu-transformer-kernels` | shared transformer TPU primitives (qwen35 compatibility exports); Flash options preserve original quantized parameters; every kernel but the raw numerics of `delta_chunk` / `delta_step` is written with `tpu-kiln` (typed tiles, loops, DMAs and streams; `attention`, `delta_rows`, the megakernel `decode_step`), with their Mosaic unchanged | tpu-kernel, tpu-kiln, tpu-types |
| `tpu-ops` | the ops of Qwen3.5-2B as contracts, tokamax-style: host `f64` reference, named shapes (`Spec`), fault control, TPU backend over the kernels (`examples/ops_check`; `tests/specs.rs` needs no TPU) | mosaic-export, tpu-kernel, tpu-runtime, tpu-transformer-kernels, tpu-types |
| `qwen35` | Qwen3.5-2B and Qwen3.8-27B: checkpoint (`bf16`, int4), tokenizer, kernels, passes (one program each), chunked prompt reading, images, generation, batching (`Server` over the `Executor` trait, `ModelExecutor` on a TPU), tensor parallelism over several chips | tpu-kernel, tpu-runtime, tpu-types, tpu-checkpoint, tpu-kv-cache, tpu-transformer-kernels |
| `tokenspeed-sys` | TokenSpeed's C++ request scheduler (`lightseekorg/tokenspeed` `tokenspeed-scheduler/csrc` at `703af0bd`, MIT, `vendor/`, unchanged) behind a C interface that catches every exception; built by `cc` with a C++20 compiler only (no Python, CMake, OpenSSL or spdlog: `cxx/include`; g++ 11.5, 13.3 and clang 18 build it); configured for one KV block of `max_len` per slot, prefix caching, host tiers, retraction and overlap off; `tests/fake_executor.rs` drives a fake executor over random workloads | none (leaf) |
| `qwen35-tokenspeed` | `TsServer`: continuous batching with rounds planned by `tokenspeed-sys` over a `qwen35::Executor` (decode and chunked prompts, 128 tokens per round, no mixed rounds; granted prompt tokens re-cut into aligned chunks of 128, so prompts are read as `Server` reads them); `serve --tokenspeed`, `gsm8k --tokenspeed`; on a v5e, the tokens and GSM8K score of `Server`, 0.1 to 0.2 ms slower per step | qwen35, tokenspeed-sys |
| `tokenspeed-engine/ts-*` (vendored in `tokenspeed-sys`) | TokenSpeed's Rust engine (`tokenspeed-engine` at `703af0bd`, RFC 0002, MIT): `ts-control` (event loop, ingress, output processing, its `DataPlane` trait), `ts-scheduler` (cxx facade of the scheduler, its core built by `tokenspeed-sys`, `Scheduler::new(&SchedulerConfig)`), `ts-wire`, `ts-client`, `ts-collective`, `ts-metrics`, `ts-pd`, `ts-l3`, `ts-mooncake`, `ts-grammar` (xgrammar; vendored unchanged but out of the workspace, built only by `ts-control`'s `grammar` feature, off: its build runs CMake and downloads); Python removed, every local change listed in `tokenspeed-sys/vendor/README.md`; upstream's own tests run (`cargo test -p tokenspeed-control`) | tokenspeed-sys |
| `qwen35-ts-engine` | `TsEngine`: Qwen3.5 served by TokenSpeed's event loop, `ExecutorPlane` its `DataPlane` over a `qwen35::Executor` (one fused rank, 128 tokens per round, no mixed rounds; prompts re-cut into aligned chunks of 128 as `TsServer` does); stop tokens, end of text and budgets decided by the engine's output processor; `serve --ts-engine`, `gsm8k --ts-engine`; checked on a host executor, not yet on a TPU | qwen35, ts-control, ts-scheduler, ts-wire, ts-collective, ts-pd |
| `qwen38-flash-next` | separate Flash-Next native text path, original AutoRound W4A16, layer model parallelism, lazy N-gram lookup and int4/bf16 QSA/RAM KV; model validation pending | tpu-types, tpu-checkpoint, tpu-kv-cache, tpu-kernel, tpu-kiln, tpu-runtime, tpu-transformer-kernels |
| `burn-tpu` | a Burn backend (router over Burn's IR): each traced run of operations becomes one `tpu-hlo` program whose computations are `tpu-kiln` kernels (elementwise maps, reductions, `f32` matrix products) and whose moves of elements are graph operations; PJRT on a thread of its own; `TpuDevice::Check` builds and keeps the programs without a TPU (`tests/check.rs`, `examples/burn_check --check` verify them with `check_hlo.py`); `examples/burn_check` compares with `burn-flex` on a TPU; `examples/burn_server` serves it to Burn's remote backend, so that Burn's own examples run on it unchanged (`--check` with `BURN_TPU_CHECK_STAND_INS=1` lists the operations they lack); `examples/mnist_train` trains Burn's MNIST network on `Autodiff<Tpu>` directly, backend operations and Adam (on a v5e: 600 steps of 256 images, 143 ms per step after 2 minutes of compiling, 98.05% on the 10000 test images; `Autodiff<Flex>` takes 1 s per step) | tpu-hlo, tpu-kernel, tpu-kiln, tpu-runtime, tpu-types |

Two independent stacks meet only in `tpu-runtime`: the **IR stack**
(`mosaic-ir`, `mosaic-export`, `tpu-kernel`) and the **execution stack**
(`tpu-pjrt-sys`, `tpu-pjrt`, `tpu-hlo`, `tpu-libtpu`). The execution stack never depends on
pliron, so it builds in seconds.

## Working in parallel

- One agent, one crate. Each crate builds and tests alone:
  `cargo test -p <crate>`, `cargo clippy -p <crate> --all-targets`.
- Cross-crate contracts are the public items listed in each `lib.rs`. Change
  a contract only in its own commit, and update its callers in the same
  change.
- Where things go:
  - **New MLIR op**: `mosaic-ir/src/dialects/<dialect>.rs`. Set every
    attribute Pallas emits, with the same values.
  - **New type or attribute**: `mosaic-ir/src/{types,attributes}.rs`, with
    its `MlirType` / `MlirAttr` impl next to it. The exporter needs no change.
  - **New authoring feature**: `tpu-kernel/src/builder.rs` (memory, control
    flow, DMAs, matmul), `tpu-kernel/src/tile_ops.rs` (elementwise math,
    comparisons, conversions, reductions, broadcasts) or
    `tpu-kernel/src/slicing.rs` (parts of refs, DMAs of slices, double
    buffering).
  - **New PJRT call**: `tpu-pjrt`. Regenerate the bindings with
    `scripts/regen-pjrt-bindings.sh`; never edit `bindings.rs` by hand.
- Golden files: `reference/mosaic/*.body.generic.mlir` are real JAX outputs.
  An exporter test must match them byte for byte
  (`mosaic-export/tests/golden.rs`, `golden_phase6.rs`). Generate them with
  `tools/mosaic/pallas_refs.py` (add the Pallas kernel to its `KERNELS`);
  never edit them by hand.
- A new op is done when (1) a golden test reproduces the Pallas reference
  that uses it, (2) an example using it passes `scripts/verify-examples.sh`,
  and (3) the example passes on a TPU.

## Commands

```sh
cargo test --workspace && cargo clippy --workspace --all-targets   # must stay clean
cargo fmt --all
cargo run -p tpu-runtime --example matmul -- --emit                # print Mosaic + StableHLO
scripts/setup-jax.sh                                               # once: .venv-jax (JAX CPU)
scripts/libtpu-fetch.sh                                            # once per host: the pinned libtpu.so
cargo run -p tpu-libtpu --example which                            # which libtpu.so from_env would load
scripts/verify-examples.sh                                         # verify every example's Mosaic, no TPU
.venv-jax/bin/python -I tools/mosaic/pallas_refs.py reference/mosaic NAME   # new reference
scripts/colab-run-example.sh tpu tpu-runtime "matmul dma"          # run on a real TPU
scripts/kaggle-run-example.sh tpu-runtime "all_reduce ring_copy"     # on a Kaggle v5e-8
```

Most work needs no TPU. JAX CPU lowers Pallas kernels for TPU (output
identical to the TPU's) and jaxlib carries the real `tpu` dialect verifier, so
`tools/mosaic/check.py` catches malformed kernels locally. Only libtpu's
layout and code generation passes, and numerics, need the hardware.

TPU access goes through the Colab CLI: create a session with
`colab new --tpu v5e1 -s tpu`, and **stop it when done** (`colab stop -s tpu`),
because it consumes compute units. The TPU accepts one process at a time: do
not import `jax` in the session's kernel before running a Rust binary.

Eight chips (a v5e-8) come from a Kaggle notebook: its Jupyter proxy URL
(`https://...jupyter-proxy.kaggle.net?token=...`, a credential, never in the
repository) in `JUPYTER_URL` or a file named by `JUPYTER_URL_FILE`;
`tools/kaggle/jupyter.py` runs code and uploads files through it (it needs
`websocket-client`), and `scripts/kaggle-run-example.sh` builds and runs
examples there like the Colab script, against the pinned libtpu of
`libtpu.lock` (fetched by `scripts/libtpu-fetch.sh` into `/kaggle/tmp/libtpu`,
`TPU_LIBTPU_POLICY=strict`; the notebook's own libtpu is another release).
Both scripts take `LIBTPU_VERSION=X` (another release of the lock, policy
`warn`) and `RUN_ENV` (prepended to each example, e.g. `TPU_XLA_OPTIONS=..`).
Large files go to `/kaggle/tmp` (1 TB), not `/kaggle/working` (20 GB).

## libtpu: the lock, the resolver, adopting a release

`libtpu.lock` (root) pins one libtpu release (`pinned`, 0.0.50, the only
`validated` row) and lists the others with the sha256 and size of their
`libtpu.so` (identical in every Python tag of a release), a wheel and its
sha256, a `status` (`validated`, `unvalidated`, `broken`), the examples that
are the `evidence` and the `notes` they gave. It also holds the `jax` of
`.venv-jax` and the exported `mosaic_version`; a test of `tpu-libtpu` checks
them, and every `libtpu==` pin of `scripts/` and `tools/`, against the rest
of the repository. `tpu-libtpu` embeds it.

- `Runtime::from_env` takes `TPU_LIBRARY_PATH` if set, else
  `TPU_LIBTPU_VERSION` (`X`: `<cache>/libtpu/X/libtpu.so`), else the pin in
  the cache, else a host `site-packages/libtpu/libtpu.so` (Python is never
  run). `<cache>` is `TPU_LIBTPU_HOME`, else `$XDG_CACHE_HOME/tpu-rs`, else
  `~/.cache/tpu-rs`. A variable naming a missing file is an error; a search
  that finds nothing lists every candidate and the fetch command.
- `scripts/libtpu-fetch.sh [VERSION] [CACHE_DIR]` puts a release there: it
  downloads the wheel, checks both hashes and writes `libtpu.so.sha256`
  (sha256, size, modification time), so that the file is identified without
  being read. A Python package is identified by its `RECORD`; any other
  file is hashed (`TPU_LIBTPU_VERIFY=full` always hashes). Nothing in Rust
  downloads.
- `TPU_LIBTPU_POLICY`: `warn` (default; one stderr line for anything but a
  validated release), `strict` (refuse it: for scripts and servers) or `off`.
  A file that is not the hash its directory or `RECORD` promises is refused
  unless `off`; a `broken` release and a PJRT C API XLA would refuse (another
  major, or minor below 29; exactly the header's with
  `ENABLE_PJRT_COMPATIBILITY=false`) always are. `TPU_LIBTPU_VERBOSE=1`
  prints what was loaded, its platform version and plugin attributes.
- Compiled programs are cached under the plugin's sha256.
- Kernels do not depend on the release: there is no version-switched
  lowering, and a workaround stays unconditional as long as it is correct on
  every release (like the sign-bit flip of unsigned `max`/`min`). The
  exported `stable_mosaic.version` is a floor that newer releases upgrade.

Adopting a new release:

1. Add its row with `status = "unvalidated"`: the `.so`'s hash and size
   come from the wheel's `RECORD` (readable through HTTP range requests,
   without downloading the wheel), the wheel URL and sha256 from PyPI's JSON.
2. On a TPU, fetch it (`scripts/libtpu-fetch.sh X`) and run the canaries
   with `TPU_LIBTPU_VERSION=X`: `matmul`, `bitwise`, `narrow_arith`,
   `narrow_casts`, `dynamic_dma`, `program` (tpu-runtime) and `kernel_check
   run` (qwen35), `collectives` and `rdma_all_reduce` on eight chips.
3. Record them in `evidence` and what differs in `notes`; set `status`.
4. Move `pinned` when you choose to, with the prose that names the release.

## Qwen3.5 (qwen35): 2B on one chip, 27B on eight

The model runs end to end on a v5e: the 24 layers (18 Gated DeltaNet, 6 gated
attention), the vision tower, the multi-token prediction head, and
continuous batching. Weights are `bf16`; activations, caches, images and
logits are `bf16` by default (`Numerics::Bf16`, products in one `bf16` MXU
pass, except the DeltaNet recurrence, whose state and products stay `f32`
as in transformers) or `f32` (`Model::load_with(.., Numerics::F32)`,
`--f32`). With `f32`, greedy tokens match Hugging Face transformers
(float32, CPU) on the prompts of `tools/qwen35/prompts.txt` (64 and 48 new
tokens, one prompt of 364 tokens), with logits within 0.02, whether the
prompt is read in chunks or token by token. With `bf16`, the first prompt
gives the same 64 tokens, the second flips a near tie after 19 of its 48
(" is" for " was"), the 960x686 image gives the same 48 tokens, and first
logits are within 0.05 to 0.14 (the `bf16` step near 16 is 0.125). A
prompt is read 128 tokens per pass.

Measured on a v5e, `bf16`, `max_len` 1024 (`generate`, `serve`): weights
4355 MiB, one generation's state 35 MiB (53 MiB in `f32`); loading,
programs compiled, 20 s; a 364-token prompt in 34 ms; 6.4 ms per new token
(the 3.8 GB of weights a step reads take 4.6 ms at 820 GB/s), the same in
`f32`; the 960x686 image (630 tokens) encoded in 166 ms (240 ms in `f32`).
Batched greedy decoding of 64 tokens per request: 148 tokens/s one request
after the other; 4 slots, 4 requests: 463 tokens/s (8.8 ms per step) with
the batched pass, 482 tokens/s (8.4 ms) with the megakernel (compiled in
41 s); 12 requests joining every 4 steps on 4 slots: 429 and 442 tokens/s;
16 slots, 16 requests: 984 tokens/s (16.5 ms per step). Every batched
request gives the tokens of the request alone. The DeltaNet recurrence and
attention go slot by slot (about 0.7 ms per slot and step), which the
weight stream does not hide yet.

Each pass is one program (`passes.rs`, a `Graph` compiled at load): one
token (238 kernel calls: embedding, 24 layers, final norm, output projection,
argmax), a chunk of 128 tokens (234), the logits after one row of a chunk
(4), the multi-token head on a chunk (19) and the batched step (238, compiled
by `Server::new`). Every weight is an argument of every pass (`weights.rs`:
`Weights<T>` gives the arguments and the arrays in the same order, and
`weight_specs` their types from `config.json` alone); the key-value caches are
donated and updated in place. `qwen35::programs` prints the passes without a
TPU (`kernel_check emit-passes crates/qwen35/tests/data DIR`, checked by
`verify-examples.sh`). A PJRT execution costs about 110 us on its own
(`examples/program`: 101 kernels in 0.32 ms as one program, 11.5 ms one
execution each): with one execution per kernel, 364 prompt tokens took 120
ms and each new token 37 ms.

- `kernels/`:
  - one token, copied on 16 rows (`f32[16, width]`, 16 being the `bf16` tile
    height): `embed`, `delta_step`;
  - a chunk of 128 tokens, one per row: `embed_chunk`, `delta_chunk` (the
    chunked Gated DeltaNet of transformers; the in-chunk inverse `(I - A)^-1`
    is built by recursive halving, since the powers of `A` overflow `f32` when
    keys repeat), `take_rows` (the last token of a chunk, for the logits);
  - both: `rmsnorm`, `linear` (with residual), `swiglu` (row count given),
    `attention_chunk` (`count` tokens at `start`; the key-value caches stay in
    HBM, aliased in and out and written one row per DMA, and are read 128
    rows at a time with a running softmax, up to the last token only);
  - `pick`: per-row argmax, or a Gumbel-max sample of `softmax(logits / T)`
    with noise from a hash of `(key, row, index)` that `uniform_host`
    reproduces.
  `reference/` has no golden files for them: `examples/kernel_check.rs` checks
  each against a host computation.
- `Model::load(runtime, dir, max_len)` (`max_len` a multiple of 128),
  `Model::read` (a prompt, in chunks), `Model::step` (one token), `logits`,
  `choose`, `generate` with `GenerateOptions` and `Sampling` (temperature,
  top-k, top-p, seed: greedy and plain temperature run on the device, top-k
  and top-p on the host, from the logits).
- Checks:
  - `scripts/verify-examples.sh` also verifies the Mosaic of every kernel;
  - `scripts/colab-run-example.sh tpu qwen35 kernel_check "run"` runs them;
  - `scripts/colab-qwen35.sh tpu` downloads the checkpoint to
    `/content/Qwen3.5-2B` and uploads `tools/qwen35`; then
    `generate /content/Qwen3.5-2B --prompts /content/qwen35-tools/qwen35/prompts.txt
    --max-len 1024` (add `--stepwise` to read prompts token by token), and
    `colab exec -s tpu -f tools/qwen35/run_reference.py` for transformers on
    the same prompts (after the Rust runs: the TPU takes one process).
- Continuous batching (`Server`, `examples/serve`): requests decoded
  together, one row each, a finished request's slot given to the next
  waiting one between two steps (its prompt read in chunks, its memory
  copied into the slot by `copy_into`). `Server::new` steps with the
  batched pass (1 to 32 slots, default 32, `attention_batch`, `delta_batch`, any sampling;
  16-row activations through 16 slots, 32 rows above, per-slot state tiles still 16);
  `Server::mega` with the megakernel `kernels::decode_step` (1 to 32 slots, default 32,
  greedy): the whole step in one kernel, every weight matrix streamed once
  through VMEM by one `chunk_stream` (2 MiB chunks, the first chunk of the
  next matrix copied during the norms, the DeltaNet recurrence and
  attention), activations kept in VMEM, the arithmetic of the separate
  kernels rounded at the same places (`delta_rows`, `attention_rows`,
  `normalize`, `merge_best` are shared). `serve DIR --requests 4 --slots 4 --mega`
  compares both with the requests run alone. `Request::stop` ends a request
  on other tokens than end-of-text (`<|im_end|>`, `Tokenizer::token_id`).
- TokenSpeed's scheduler (`qwen35-tokenspeed::TsServer`, `serve --tokenspeed`,
  `gsm8k --tokenspeed`): the same passes through the `Executor` trait, the
  rounds planned by `tokenspeed-sys`. A round either reads prompt chunks
  (into each request's own memory, copied into its slot when the prompt
  ends) or steps every slot; the scheduler's slot is the request pool index
  minus one, its KV block (one of `max_len` per request) is ignored, and
  each slot's last token is kept by `TsServer` (the scheduler sends none).
  On a v5e (libtpu 0.0.50), against `Server` in the same run: every
  batched request gives the tokens of the request alone (4 of 4 on 4 slots,
  16 of 16 on 16, 12 of 12 joining every 4 steps on 4); decoding rounds take
  7.0 ms at 4 slots with the megakernel (`Server` 6.9) and 10.0 ms at 16
  slots (9.8), the scheduler's planning costing 0.1 to 0.2 ms a round; the
  first token comes sooner (median 63 ms against 92 at 4 slots, 137 against
  186 at 16). GSM8K as below: 1043 of 1319, the same 64 answers cut, 624k
  tokens in 469 s (1331 tokens/s, against 1350). `Server` stays the default:
  `TsServer` matches it without being faster yet (no mixed rounds, prefix
  caching off), and the scheduler's C++ adds minutes to a clean build.
- TokenSpeed's Rust engine (`qwen35-ts-engine::TsEngine`, `serve --ts-engine`,
  `gsm8k --ts-engine`): the whole control plane of `tokenspeed-engine`
  (`ts-control`'s event loop with its ingress, scheduler and output
  processing), with Python removed, over the same passes:
  `ExecutorPlane` implements its `DataPlane` on a `qwen35::Executor` as
  `TsServer` runs a round (the aligned 128-token re-cut, `copy_into` after
  the step, each slot's last token kept), and `TsEngine` is an in-process
  frontend (requests in as `TokenizedGenerateReqInput`, outputs as
  `StreamedOutput`), on a one-rank mesh over the loopback interface. Not yet
  run on a TPU. Upstream has no Rust HTTP front end (its OpenAI gateway is a
  separate project), so there is none here.
- Int4 weights (W4A16): a checkpoint in the GPTQ format (`qweight`
  `s32[in / 8, out]`, `scales` `f16[in / group, out]`, `qzeros`, symmetric:
  every zero 8, stored as 7), such as `J-Fraudster/Qwen3.5-2B-W4A16-AutoRound`
  (AutoRound, groups of 32, every projection of the 24 layers; embedding,
  `in_proj_a`/`b`, the multi-token head and the vision tower in `bf16`), loads
  with `Model::load` like the `bf16` one (`scripts/colab-qwen35.sh tpu REPO
  DIR` fetches it). The loader repacks each matrix for `linear_int4` /
  `swiglu_int4` (`weights.rs`: `Matrix::{Dense, Int4}`): eight nibbles per
  `s32`, nibble `j` of row `i` the signed weight of input `j * in / 8 + i`,
  scales in `f32`; a kernel unpacks each nibble with two shifts, scales it
  per group, rounds it to `bf16` and multiplies, one product per eighth of
  the inputs, a window of `max(group, 128)` rows at a time. The
  compressed-tensors format (`pack-quantized`: `weight_packed` `s32[out, in
  / 8]`, the value plus 8, `weight_scale` `[out, in / group]`, `bf16` scales
  kept `bf16`) loads too. The megakernel takes `bf16` weights only. On a
  v5e, the AutoRound 2B: weights 2557 MiB (4355 in `bf16`), 4.5 ms per new
  token (6.4), its first prompt's 64 tokens start like the `bf16` ones
  (" Paris."), and GSM8K (below) gives 983 of 1319 (74.5%, against 79.1%),
  81 answers cut, 1664 tokens/s.
- GSM8K (`examples/gsm8k`, data from `tools/qwen35/get_gsm8k.py`): each
  question as a chat turn of the checkpoint's template, thinking off,
  greedy, 16 slots; the answer is the last number of the last `\boxed{}`.
  The 1319 test problems, up to 1536 new tokens: 1043 correct (79.1%), 64
  answers cut, 624k tokens in 463 s (1350 tokens/s). Runs of more than 15
  minutes need `COLAB_TIMEOUT` (seconds) for `colab-run-example.sh`.
- Tensor parallelism (`split.rs`, `Model::load` on `Runtime::with_cores(n)`,
  `--cores N` for `generate`, `serve`, `gsm8k`): every core runs the same
  passes on its share of each layer, Megatron style. The projections into
  the heads and the MLP are split by outputs (`Heads::split`: an equal share
  of the DeltaNet key and value heads and of the query heads; with fewer
  key-value heads than cores, each core computes the one its query heads
  read), the projections out of them (`out_proj`, `o_proj`, `down_proj`) by
  inputs: `linear_partial` / `linear_int4_partial` give each core's part of
  the sum in `f32`, an all-reduce adds them up, and the residual is added
  before rounding to `bf16`, as on one core. Split by inputs, int4 weights
  are packed by outputs (`pack_int4_outputs`: in each block of 1024 outputs,
  nibble `j` of column `c` is output `128 j + c`), so a core's share of the
  inputs need only be whole windows (768 and 2176 for Qwen3.8-27B on eight
  cores). The norms and the embedding are on every core; the output
  projection is split by vocabulary (padded to 128 per core), and the
  argmax is `pick_shard` on each core (its best value and index in its own
  lane, the padding masked), an all-reduce, then `merge_picks`. Sampling
  other than greedy goes through the host, from the gathered logits; the
  multi-token head and the vision tower are left out. Qwen3.5-2B on the 8
  chips of a v5e-8: in `bf16`, the tokens of one chip on both prompts of
  `prompts.txt`, first logits within one `bf16` step; int4 (AutoRound), the
  second prompt's tokens and a near tie flipped after 12 tokens of the
  first; 4.8 ms per token (6.8 on one chip), 1447 MiB of weights per chip
  (the embedding, 970 MiB, on each). Batched (`serve --cores 8`, 16 slots)
  it is slower than one chip, 21 to 23 ms per step against 16.5: the
  slot-by-slot recurrence costs about 50 us per slot and layer whatever the
  heads, and the all-reduces add up. On several cores the tokens of a batch
  match those of the request alone only up to near ties: XLA's all-reduce
  rounds each part of an array in its own order (`examples/all_reduce`: of
  16 identical rows, 8 sum differently from row 0), so a request in row 10
  is not rounded as the same request in row 0 (`serve`: 14 of 16 the same,
  the others from tokens 22 and 50 of 64). Hence `CoreSum::Rdma`, the
  default (`Model::load_split`; in the examples `--ordered-sum` for
  `CoreSum::Ordered`, `--xla-sum` for `CoreSum::AllReduce`): the parts and
  the residual are added by `tpu_kernel::AllReduce` kernels, two shots for
  16 rows and the ring for a chunk's 128, in an order that does not depend
  on the row. `CoreSum::Ordered` gathers every part (`all_gather`) and
  `kernels::sum_parts` adds them in core order, then the residual. Both
  give 16 of 16 batched requests the tokens of the request alone, for the
  2B and the 27B. Per 16-slot step: the 2B 21.5 ms (`Rdma`), 23.4
  (`Ordered`), 21.1 (XLA); the 27B 64.4, 70.9, 60.5. Per token of one
  request: the 2B 5.0, 5.1, 4.5 ms; the 27B 12.3, 13.6, 11.3.
- Data parallelism: independent processes, each on its own chips
  (`TPU_VISIBLE_CHIPS=0`, `TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1`,
  `TPU_PROCESS_BOUNDS=1,1,1`, a `TPU_PROCESS_PORT` and
  `TPU_MESH_CONTROLLER_ADDRESS` / `_PORT` of its own; chips 0-3 and 4-7 are
  2x2 blocks, `TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1`). GSM8K with the 2B, one
  process per chip on an eighth of the problems: 1043 of 1319 (79.1%, as on
  one chip), 624k tokens in 72 s of decoding (8.6k tokens/s), 105 s with
  loading. Starting processes at the same time can fail on libtpu's
  multi-process lockfile; processes of several chips need
  `ALLOW_MULTIPLE_LIBTPU_LOAD=1`. The 27B twice, on chips 0-3 and 4-7
  (`--cores 4`), half of the problems each: 1271 of 1319 (96.4%), 577k
  tokens in 483 s of decoding (1195 tokens/s, against 706 on eight chips),
  1181 s with loading and compiling (386 s).
- Mixture of experts (`kernels/moe.rs`, `examples/moe_check`), for the MoE
  MLP of Qwen3-Next / Qwen3.5-MoE: `router` (top-k with softmax over the
  top-k, dispatch slots, the plan of row tiles and experts, counts),
  `dispatch` / `combine` (rows into expert order and back, weighted, shared
  expert with a sigmoid gate, residual), `ragged_dot` / `ragged_swiglu`
  (grouped products, megablox-style: experts padded to 16-row tiles, the
  plan in scalar prefetch picks each step's tile and expert; `bf16` or int4
  experts), `ragged_plan` (offsets of a ragged all-to-all). On a v5e every
  kernel matches its host computation; the MoE MLP (64 experts, top-8,
  shared expert) matches a host MoE; expert-parallel on 8 chips (experts
  split by core, tokens through a dense `all_to_all` with capacity, or a
  `ragged_all_to_all`) gives exactly the one-core result. The router's
  top-k outputs are 128 lanes wide: written `[tokens, 8]` they came out
  wrong on libtpu 0.0.50 (`reference/README.md`).
- Qwen3.8-27B (`Qwen3_5ForConditionalGeneration`: 64 layers, 48 DeltaNet
  with 16 key and 48 value heads, 16 attention with 24 query and 4
  key-value heads, width 5120, MLP 17408, untied output projection) as
  `avyukth/Qwen3.8-27B-AWQ-INT4` (compressed-tensors, symmetric int4 in
  groups of 128, `bf16` scales, every projection of the layers; embedding
  and output projection `bf16`; 18.6 GB), split over the 8 chips of a v5e-8
  (`generate DIR --cores 8`; the multi-token head and the vision tower,
  whose 72-lane heads the kernels do not take, are left out). Groups of 128
  are one window of the int4 kernels, whose scales then multiply the
  product instead of each weight (`scaled_product`). Measured, `bf16`
  activations, `max_len` 1024: weights 4361 MiB per chip (the embedding,
  2425 MiB, on each); a generation's state 36 MiB per chip; loading 47 s
  of weights, plus 348 s compiling the passes the first time (60 s in all
  with the compilation cache); a 364-token prompt in 126 ms (a chunk pass
  costs about 125 ms whatever its token count); 10.9 to 11.3 ms per new
  token with XLA's all-reduces, 12.3 with the default `CoreSum::Rdma` (per
  chip, an eighth of the layers is 3.4 G int4 weights, unpacked on the
  vector unit, more than all of the 2B, plus 129 all-reduces of about 25
  us); with XLA's all-reduces, `serve` of 16 requests of 64 tokens: 77
  tokens/s one after the other, 245 tokens/s on 16 slots (66 ms per step,
  reading the 16 prompts included: about 125 ms each). Greedy text is coherent
  ("Paris.\nThe capital of Germany is Berlin.\n..."). GSM8K (as for the
  2B: 16 slots, up to 1536 new tokens, `max_len` 2048): 1269 of 1319
  correct (96.2%), 13 answers cut, 576k tokens in 815 s (706 tokens/s,
  prompts included).
- Speculative decoding (`GenerateOptions::speculative`, `generate
  --speculative`, greedy only): the multi-token prediction head (`mtp.*`, one
  full-attention layer with its own cache, fed the final-normed hidden state
  and the next token's embedding) guesses the token after next; one chunked
  pass reads `pending + [guess]` and keeps the guess when the model agrees,
  else puts the DeltaNet states back (the kernels write new arrays, so the
  old ones are still there). 80% of the guesses are accepted on
  `tools/qwen35/prompts.txt`-like text, about 26 ms per token instead of
  41. The tokens are those of plain greedy decoding, up to the rounding of
  the 128-row kernels that check the guesses: one run in six flipped a near
  tie (" the" / " a") after 159 tokens.
- Vision (`Model::encode_image`, `read_segments` / `generate_segments` with
  `Segment::{Text, Image}`, `generate --image FILE`): `image.rs` prepares the
  image like `Qwen2VLImageProcessorFast` (`smart_resize` to multiples of 32,
  antialiased bicubic with `a = -0.5`, `[-1, 1]`, 16-pixel patches of 2
  frames in 2x2-block order); the tower runs on the TPU in `f32`
  (`linear_with` with `precise`, bias and GELU / tanh-GELU, `layernorm`,
  `vision_rope` (axial: 16 frequency pairs per head follow the row, 16 the
  column), `vision_attention` (two 64-lane heads per tile, padding patches
  masked), `merge_rows` (2x2 blocks side by side, by a 0/1 product)), its
  kernels compiled once per padded patch count; `insert_rows` puts the
  features in place of the `<|image_pad|>` tokens, which get M-RoPE
  positions (time, row, column, interleaved `[11, 11, 10]`), and decoding
  continues at the largest position plus one. Greedy tokens match
  transformers (float32) over 48 tokens for a 448x320 image (not resized) and
  a 960x686 one (resized), logits within 0.1 (`tools/qwen35/get_images.py`,
  `reference_image.py`, `image_prompts.txt`). Speculative decoding reads text
  prompts only.
- Video (`Video { frames, indices, fps }`, `sample_frames` (2 per second,
  4 to 768, `np.linspace(...).round()`), `frame_times`, `Model::encode_video`,
  `Segment::Video(embedding, pair)`, `generate --video DIR --fps F`): pairs of
  frames become the patches' two frames, each pair attends only to itself in
  the tower (`vision_attention` takes `[count, segment]`), and the prompt is
  written like the processor of transformers: `<|vision_start|>`, then for
  each pair `<T seconds><|vision_start|>`, its `<|video_pad|>` tokens (M-RoPE
  positions of an image) and `<|vision_end|>`, then `<|vision_end|>`
  (`tools/qwen35/get_video.py`, `reference_video.py`, `video_prompts.txt`).
  On 16 frames at 8 fps (4 sampled, 2 pairs, a 302-token prompt) the 48
  greedy tokens match transformers (float32), first logits within 0.05. The
  reference needs no TPU: a Colab CPU session runs it (`colab new -s cpu`).

## Authoring API (tpu-kernel)

- `Kernel::builder(name).grid(..).input(..).output(..).scratch(..).build(body)`.
- Grid axes default to `Arbitrary` (in order), like Pallas; mark independent
  axes `Parallel` explicitly.
- Operands: `OperandSpec::vmem` (whole array in VMEM), `::blocked(array,
  block, IndexMap)` (Mosaic pipelines one block per grid point), `::hbm`
  (left in HBM, moved with DMAs). Index maps get an `IndexBuilder` with the
  same scalar ops as the body (`iadd`, `imul`, `imod` = Python `%`...).
- Body:
  - tiles: `load`, `store`, `add`..`min` (float and integer), `full`,
    `neg_inf`, `splat`, `iota`, `broadcast` (scalar), `broadcast_to` (size-1 dims),
    `zeros_like`, `dot` (f32 accumulation, bf16 inputs allowed) and
    `dot_with` (`DotOptions`: transposed operands, `ContractPrecision`: `Bf16`, `Bf16x3`, `Fp32`);
  - parts of refs: `x.at([Ix::ds(start, len), Ix::at(i), Ix::All])` gives
    a `VmemSlice` that `load` / `store` / `zeros_like` accept (`Ix::at`
    drops the dimension); dynamic offsets on the last two dimensions go
    through `multiple_of` (`pl.multiple_of`);
  - math: `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `abs`, `neg`, and `sin`, `cos`,
    `tan`, `floor`, `ceil`, `round_even`, `erf`, `log1p`, `powf`, `atan2` (golden
    `more_math`, `examples/more_math`; not run on a TPU yet);
  - masks: `compare_tiles` -> `Mask`, `select_tiles` (also
    `select_or_literal`, `select_literal_or`, `select_scalars`),
    `mask_and`/`mask_or`;
  - `cast` between `f32`, `bf16`, `f16` and the 8-, 16- and 32-bit integers,
    with Pallas's rules (`extf`/`truncf`, `extsi`/`extui`/`trunci`,
    `fptosi`/`uitofp`...); `reduce_sum`/`max`/`min` along an axis, kept with
    size 1 (f32 and s32, rank >= 2);
  - scalars: `program_id`, `constant`, `iadd`.., `compare`, `select`,
    `multiple_of`;
  - DMAs: `copy_in` / `copy_out` between a `VmemBuffer` and an `HbmRef` or
    a part of one (`hbm.at([...])`), then `wait`; a part can have a
    run-time size (`Ix::ds_dynamic(start, len)`, `len` a `Scalar`, Kiln's
    `Slice(offset, Scalar)`): the VMEM buffer is cut to the same size, and
    `dim`, `has_static_shape` and `is_dynamic_dim` read the sizes back; `stream_in` streams an
    HBM array through two VMEM slots (`ScratchSpec::DmaSemaphores(2)`),
    overlapping the copy of chunk `i + 1` with the work on chunk `i`;
    `chunk_stream(pairs, sources)` / `stream_next` / `finish_stream` stream
    several arrays one after the other (`StreamSource { view, pair, rows }`,
    each through one of several slot pairs, chunks possibly shorter than the
    slots): the first chunk of the next array is copied during the last
    chunk of the current one and during whatever the kernel does between two
    `stream_next` calls, which must happen where the stream was started
    (`examples/weight_stream`);
  - control flow: `when`, `fori_loop` carrying any `Carry` (a `Tile`, a
    `Scalar`, or tuples of them), `while_loop(init, condition, body)`
    (`scf.while`, golden `while_loop`; the memory checker runs it iteration
    by iteration and needs a known condition). `Carried` (a tile or any
    scalar) and `Vec<C>` carry a number of values chosen while the kernel is
    built.
- Safety rules enforced by types or at build time: `VmemBuffer` and
  `DmaSemaphore` move into a `Dma` and come back only from `wait`; a
  `VmemSlice` borrows its buffer, which then cannot go into a DMA; a DMA not
  waited for, or waited in another region (`when`, branch, loop body,
  `run_scoped`) than the one that started it, inside or outside, is a
  `KernelError` (each DMA keeps the block it started in); `stream_in` owns the slots and semaphores while it streams;
  static slice bounds and loop carry types are checked.
- Host data: `tpu_types::HostArray` (bytes + spec, `f32`/`bf16`/`s32`
  constructors) is what `CompiledKernel::run` takes and returns.
- Whole-array operands of a grid kernel get `pipeline_mode = synchronous`
  (one buffer), like in Pallas.
- More body operations:
  - tile shapes: `transpose`, `permute`, `reshape`, `squeeze`, `to_shape`
    (reshape or broadcast), `slice` (static window), `lanes` (slice or
    repeat the last dimension), `concatenate`, `roll` (`pltpu.roll`),
    `take_along_axis` and `gather` (`tpu.dynamic_gather`, one dimension on
    libtpu 0.0.50);
  - integers: `bit_and` / `bit_or` / `bit_xor`, `shift_left` /
    `shift_right`, `rem`, `floor_mod`, `mask_not`, `mask_to_tile`, `bitcast`;
    `u32` tiles work with `add`..`min`, comparisons and shifts;
  - math: `exp2`, `log2`, `reciprocal(approx)`;
  - control flow: `when_else`, `cond` (branches return a `Carry`, typed by
    `like`), `cond_inferred` (typed by what `then` returns: the arms are
    recorded in detached blocks, then moved into the `scf.if`),
    `fori_loop_step`, `run_scoped` (scratch that lives in a scope);
  - memory: `store_masked`, SMEM (`OperandSpec::smem`,
    `ScratchSpec::Smem`, `smem_load` / `smem_store` / `_f32`), scalar
    prefetch (`KernelDef::scalar_prefetch`, read by the body through
    `args.prefetch(i)` and by index maps through `IndexBuilder::prefetch`),
    `extract_scalar` / `extract_int`, `to_float`, `broadcast_float`;
  - semaphores: `ScratchSpec::Semaphore(s)` (`signal`, `wait_signal`,
    `read_semaphore`, `semaphore_at`), `stream_out` (double-buffered writes
    to HBM);
  - devices: `KernelDef::collective_id`, `barrier_semaphore`,
    `signal_remote`, `copy_remote` / `wait_remote`. Kiln's `DeviceId` is a
    logical device id (`impl Into<ScalarArg>`).
- Data types: `DType` has `f32`, `bf16`, `f16`, `s8`/`u8`, `s16`/`u16`,
  `s32`/`u32`, `s64`/`u64` and `pred`. `s64`/`u64` exist for host arrays and
  PJRT only (Pallas has no 64-bit tiles either, `cast` rejects them). On a
  v5e with libtpu 0.0.50, `f16` vectors cannot be loaded, 8-bit vectors
  cannot be added or multiplied (cast to `s32` first), and `max`/`min` fail
  on packed 16-bit integers; loads, stores, casts, `add`, `mul`, bit ops,
  comparisons and `select` on 16-bit integers work, and so does the `s8`
  matmul (`dot` of two `s8` tiles gives `s32`).
- Dynamic shapes:
  - Operands in HBM (and whole VMEM operands) can declare `tpu_types::DYNAMIC`
    dimensions. The Mosaic body is the same for every size
    (`memref<?x128xf32, hbm>`); `Runtime::compile_for(kernel, inputs,
    outputs)` / `lower_for` give the StableHLO call concrete shapes, and the
    compiled kernel runs on exactly those shapes (`compile` rejects
    dynamic kernels).
  - `k.dim(&x.at([]), axis)` (`vmem_dim` for VMEM refs) reads a size as an
    `i32` (`memref.dim`), `has_static_shape` / `is_dynamic_dim` tell which
    are dynamic; `fori_loop_dynamic(lower, upper, step, ..)` takes `Scalar`
    bounds. A dynamic VMEM ref cannot be loaded whole, only through windows
    of static size.
  - `Ix::ds_dynamic(start, len)` cuts a DMA view to a run-time size; the VMEM
    buffer is cut to the same size.
  - libtpu 0.0.50 limits: `memref.dim` only compiles on `hbm` refs (so
    dynamic HBM operands use that space; static ones keep Pallas's `any`);
    a run-time-sized view of a dynamic array at a non-zero offset halts with
    "Dynamic shape mismatch" (use static tiles in a loop, as
    `examples/dynamic_scale` and `dynamic_swap` do); an HBM-to-HBM DMA
    between views of run-time size at different offsets halts the same way;
    static HBM-to-HBM copies work (`examples/hbm_copy`). Offsets and sizes of
    the last two dimensions go through `multiple_of`.
  - No Pallas golden exists for these (Pallas never emits them); the
    examples are verified by `tools/mosaic/check.py` and run on a v5e.
- Scalars: `Scalar` (`i32`) with `iadd`.., bit ops `iand`/`ior`/`ixor`/
  `ishl`/`ishr`; `FloatScalar` (`f32`) with `float_constant`, `fadd`..`fmax`,
  `fexp`/`flog`/`fsqrt`/`frsqrt`/`fabs`/`fneg`, `fcompare`, `fselect`,
  `to_int`; `UScalar` (`u32`) with `unsigned_constant`, `uadd`..`umin`,
  `ushr`, `ucompare`, `uselect`. All three load from and store to SMEM
  (`smem_load`, `_f32`, `_u32`), including 0-d SMEM scratch. Scalar
  `umax`/`umin` compile on a v5e (`examples/scalar_types`).
- DMAs: `copy_in_with` / `copy_out_with` / `copy_hbm_with` take `DmaOptions {
  priority }` (0 or 1); `copy_hbm` copies between two HBM views;
  `ScratchSpec::DmaSemaphoreGrid(dims)` / `SemaphoreGrid(dims)` give
  multi-dimensional semaphore arrays (`dma_semaphore_grid_at`,
  `semaphore_grid_at`). `copy_vmem` / `wait_vmem` (VMEM to VMEM) and
  `copy_to_smem` / `copy_from_smem` / `wait_smem` (`examples/local_dma`). Not
  done: Kiln's `Canonicalize` pass, which folds
  `memref_slice`/`memref_squeeze` chains into SMEM loads: our `smem_load` /
  `smem_store` already index the array directly, so there is nothing to fold.
- Scoped VMEM: `KernelDef::vmem_limit(bytes)` (Pallas'
  `CompilerParams(vmem_limit_bytes=...)`, written into the backend config
  as JAX does) lets a kernel use more than libtpu's default (16 MiB on a
  v5e, which has 128 MiB).
- In-place outputs: `KernelDef::alias(input, output)` (Pallas'
  `input_output_aliases`) makes an output share an input's buffer, so it
  starts with the input's contents and the body writes only what changes.
  `CompiledKernel::call` takes `Arg::Keep` (XLA copies the input first) or
  `Arg::Donate` (no copy, the array is consumed); `run` / `run_device` never
  donate. `examples/cache_update` writes one row of an HBM cache at a
  position that is not a multiple of 8.
- Compilation cache: `Runtime::with_compilation_cache(dir)` (or
  `TPU_COMPILATION_CACHE_DIR` for `from_env`) keeps every compiled program
  (`PJRT_Executable_Serialize`) under a hash of its StableHLO, compile
  options, plugin contents, PJRT API version and device kinds, and loads it back
  (`PJRT_Executable_DeserializeAndLoad`) instead of compiling again: the
  passes of Qwen3.8-27B on eight chips take 348 s to compile, about 13 s to load.
- Programs: `Graph` (`tpu-hlo`, re-exported by `tpu-runtime`) chains
  kernel calls into one StableHLO module: `argument`, `call(&MosaicCall,
  &[Value])` (operand types checked), `output`, `donate(argument, output)`
  (`tf.aliasing_output`, like `jax.jit(donate_argnums=...)`). Each distinct
  kernel becomes a private function called with `func.call`, as JAX lowers
  nested `jit`s; kernel aliases still hold inside (XLA copies an operand
  that is read again later). `lower_call` / `Runtime::lower_kernel` give a
  kernel's call, `Runtime::compile_graph` a `CompiledProgram` (`call` with
  `Arg::Donate` for donated arguments, `run_device`), run with one PJRT
  execution (`examples/program`: 101 kernel calls, timed against one
  execution each). `tools/mosaic/check_hlo.py` verifies a program and the
  Mosaic of each of its kernels without a TPU; `verify-examples.sh` runs it
  on examples that take `--emit-hlo`.
- Multi-device (run on a v5e-8):
  - `Runtime::with_cores(n)` runs everything on the first `n` cores, the same
    program on each (SPMD): a `DeviceArray` then has a buffer on each core,
    `upload` puts the same array on each and `upload_shards` each core's own,
    kernels and programs compile for the `n` cores and run on them with one
    execution, `to_host` reads the first core and `to_host_shards` every core.
  - Collectives (`Graph::replicated(n)`, cross-replica, `Groups::All` or
    `Groups::Explicit` replica groups): `all_reduce` (`ReduceOp` sum,
    product, min, max, and, or, xor), `all_reduce_sum`, `all_gather`,
    `reduce_scatter`, `all_to_all`, `collective_permute`,
    `collective_broadcast` (an all-gather and a slice: libtpu has no
    `stablehlo.collective_broadcast`), `ragged_all_to_all` (JAX's custom
    call, `channel_id = 0`), with `convert`, `add`, `multiply`, `constant`,
    `reshape`, `transpose`. `examples/collectives`: 40 cases (every reducer
    on `f32` and `s32`, halves, strided and shuffled groups such as
    `[[4,0,1,3],[5,2,6,7]]`, uneven ragged sizes) exact on 8 chips;
    `examples/all_reduce`: 26 us per round of a kernel and an all-reduce of
    `f32[16, 5120]`. XLA's all-reduce rounds each part of an array in its own
    order, whatever the logical layout (rows, column blocks or transposed:
    8, 14 and 8 of 15 identical rows sum differently from row 0).
  - Mesh addressing (`tpu-kernel` `devices.rs`): `Mesh::new([("dp", 2), ("tp",
    4)])` (row-major ids, as `jax.sharding.Mesh`), `k.device_id()`
    (`tpu.device_id`, which is the replica number), `k.axis_index(&mesh,
    "tp")`, peers by coordinates (`mesh.at`, `mesh.along`, `mesh.with`) for
    `copy_remote` / `signal_remote` (VMEM or HBM sides, `RemoteView`); golden
    `mesh_ring` / `mesh_2d` reproduce Pallas. `examples/mesh_copy` (1D ring,
    2D exchange along both axes) and `kernel_and_collective` (a remote-DMA
    kernel and XLA all-reduces in one program agree on the core order) pass
    on 8 chips.
  - `tpu_kernel::AllReduce`: an all-reduce kernel by remote DMAs, plus a
    residual, rounded once, the same on every core and for every row
    (`examples/rdma_all_reduce`: each element as the host adds it in the
    kernel's order, `addition_order`, and identical rows give identical
    rows). One-shot (every part to every core) and two-shot (reduce-scatter
    and all-gather by column blocks) add in core order; the ring (the
    default; `ring_order`, `both_ways`, `row_chunks`) passes column blocks
    between neighbours only, both ways, in pipelined row chunks, with a
    handshake with the two neighbours instead of a barrier, each block in
    its own order of the cores. `f32[rows, 5120]` plus a `bf16` residual on
    8 chips, per call: 16 rows, XLA's all-reduce and residual ops 24.6 us,
    two shots 28.3, ring 34.0 (14 hops one after the other), one shot 85;
    128 rows, XLA 83.5, ring 74.0, two shots 132, one shot 603. The ring
    one way, in one row chunk, or in another order (`[0, 1, 2, 5, 6, 7, 4,
    3]`) is slower (105, 87, 137 us): the runtime's core order is already
    a ring of the 2x4.
  - `compile_replicated(kernel, n)` / `run_replicated` / `run_devices` take one
    argument list per core (`upload_to(core, ..)`); a kernel learns its peers
    through an SMEM input (`examples/ring_copy`: remote DMAs around 8 chips).
  - Replica `r` runs on core `r` of the runtime, which numbers the cores in the
    order of PJRT's default assignment (`PJRT_Client_DefaultDeviceAssignment`):
    on a v5e-8 it follows the 2x4 interconnect, not the client's device list,
    and every compilation passes it explicitly (`CompileOptions::on_devices`).
- From Kiln (2026-11): `k.emit_pipeline(begin, end, inputs, outputs, body)`
  (`PipelineOperand`, `BlockRegion`: HBM operands streamed through
  double-buffered VMEM blocks, Kiln's `EmitPipeline`), `sync_copy_in` /
  `sync_copy_out` (a `tpu.region` scoping its semaphore), and
  `k.splice_stablehlo(text, tiles)`: a StableHLO/CHLO `@main` legalized like
  Kiln (`f64` demoted, `chlo.broadcast_*` expanded) and inlined through
  `tensor.empty` / `vector.transfer_*`, the kernel then marked
  `needs_hlo_passes` (backend config) so that libtpu lowers it. Pipeline
  outputs may span several steps (`PipelineOperand::block_index`, Kiln 3/N:
  the body gets `PipelineBlock { vmem, index, is_first_step, is_last_step }`;
  `examples/pipelined_matmul_acc` is a K-loop matmul with every operand in
  HBM), inputs may have more than two slots (`num_slots`), and `begin` may be
  negative; tpu-kiln has `Piped::block_index` / `num_slots`; `checked_memory`
  follows `run_scoped` regions. The four
  pipeline examples, `splice` and `sync_copy` are exact on a v5e;
  `reference/kiln-tests.md` lists the coverage.
- Known limits: unsigned `max`/`min`
  go through the sign bit. libtpu 0.0.50 cannot legalize `maxui`/`minui`, and
  0.0.51 compiles them but computes a signed max/min (`reference/README.md`).

## Agent skills

`skills/` holds skills for writing and measuring kernels with this API (`write-tpu-kernels`,
`code-reference`, `roofline-analysis`, `critical-review`), adapted from
`google-pytorch/tpu-agent-suite`; `skills/README.md` says what changed and how to install them. They
use tokamax's `reference.py` files as oracles (`code-reference/MAP.md` lists them) and carry the v5e
facts in `skills/write-tpu-kernels/references/`.

## Code style

Google has no public Rust style guide yet; Chromium and Android use the
community style enforced by rustfmt, with these Google conventions on top:

- Formatting: `rustfmt.toml` = AOSP settings (`use_small_heuristics = "Max"`,
  Unix newlines). Always run `cargo fmt`.
- `unsafe`: every block has a `// SAFETY:` comment explaining why its
  preconditions hold (`clippy::undocumented_unsafe_blocks`). Inside an
  `unsafe fn`, operations still need their own `unsafe` blocks
  (`unsafe_op_in_unsafe_fn = deny`).
- No `unwrap` / `expect` in library code: return errors (`thiserror` enums,
  one per crate). Allowed in tests.
- Documentation: every public item has a `///` doc whose first line is a
  summary sentence (`missing_docs`). Each crate's `//!` says what it does and
  what it must not depend on.
- Imports: `std`, then external crates, then `crate::`, separated by blank
  lines, one `use` per path.
- Naming follows the Rust API guidelines. MLIR names stay verbatim in
  strings and docs (`tpu.vector_store`), Rust names are idiomatic
  (`VectorStoreOp`).
- Comments explain why, not what. Keep them current.
- MSRV is 1.91 (pliron's macros need it).
