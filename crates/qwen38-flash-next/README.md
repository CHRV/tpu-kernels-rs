# Qwen3.8-Flash-Next

Flash-Next-specific sources, examples and fixtures live in this crate,
separately from `qwen35`. It has no dependency on `qwen35`.

The native **text generation implementation** includes PLE/N-gram lookup,
gated residual branches, DeltaNet, QSA and routed experts. It supports
contiguous layer partitioning over multiple TPU cores with bounded weight
residency per core. Throughput has not been measured. Its model forward
pass and new Mosaic kernels have **not yet been numerically or hardware validated**; those tests
were explicitly deferred. Vision, MTP, tensor splitting within a layer,
overlapping pipeline stages and batched execution are not implemented for Flash-Next.

## Exact notebook quantization

Use the supplied checkpoint directly:
`/kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1`.
The loader requires symmetric **AutoRound W4A16, GPTQ packing, group size
128**. Routed expert projections retain their original signed int4 values,
zero point 8 (saved GPTQ zero nibble 7), and original float16 scales. All
bf16 exceptions, including attention, shared experts, gated residuals,
embeddings and N-gram tables, remain bf16. Activations are bf16 and the
DeltaNet recurrent state is float32 as specified by the checkpoint.

There is no calibration, replacement checkpoint, scale recomputation or
requantization. Internal repacking changes storage order only; TPU alignment
adds zero coefficients. Saved float16 scales widen exactly to float32 for
arithmetic, and the int4 kernel reconstructs each weight with its saved
scale then rounds to bf16 before matmul. This preserves the quantized
parameters; identical logits or generated tokens still require numerical
validation against the notebook implementation.

## Model parallelism and int4 KV

`Runtime::with_cores(N)` assigns contiguous layer stages to N devices;
`--cores 8` gives six of the 48 layers to each chip. Model weights are not
replicated on all chips. Each stage owns its weight cache, compiled kernels,
DeltaNet states and its QSA KV/index state. Embedding lookup is on the host
and its activation is uploaded to the first stage; the final mixer, output
projection and sampling execute on the last stage. Native PJRT device copies
carry the residual activation between stages using views of one shared
client, without a host activation round trip.

This is model parallelism for memory capacity. A single sequence still
visits the stages in order. There is no tensor all-reduce or concurrent
pipeline scheduler, and this change does not add 32-request Flash batching.
The weight cache budget is **per core**, not global; selected experts may
still be evicted and reloaded. The full checkpoint need not be resident.
The large N-gram table stays mapped on the host.

KV storage defaults to **int4**, with `--kv-cache bf16` available as a
reference. This is an explicitly lossy quantization of generated KV values,
independent of the unchanged notebook weight quantization. A scale is
computed per token and 128 channels, using symmetric integers -7..7 and
float32 scales. Both RAM history and the HBM hot pool store the packed data;
only selected rows are dequantized on TPU into bf16 attention staging.
Repeated refetches copy saved encoded bytes, without quantizing again.
Compressed QSA index keys stay bf16 and DeltaNet recurrence stays float32.
Score programs grow in power-of-two context buckets, and the int4 gather
reuses a hot page across consecutive selected rows. These kernels have passed
local Mosaic verification but have not yet been benchmarked or checked for
numerical equivalence on TPU.

For this checkpoint's KV width of 512 and 16-token pages, K plus V uses
9,216 bytes per int4 page versus 32,768 bytes in bf16: **3.56× smaller**,
including scales and TPU alignment. At 4,096 tokens across 12 QSA layers,
full RAM KV payload is 27 MiB versus 96 MiB per request. These are calculated
payload sizes, not measured peak memory. The float32 DeltaNet memory alone
is another 108 MiB per request; activations, convolution history, compressed
indices, bf16 attention staging, weight cache and runtime allocations are
additional. KV int4 does not shrink all request state by 3.56×. Numerical
accuracy of the lossy cache must be evaluated against bf16.

## Native execution

`Model::load`, `new_state`, `read`, `step`, `choose`, `generate` and `release`
provide the text path. Heavy arithmetic executes as Rust-authored TPU
kernels through PJRT; the host handles expert routing, selected weight
uploads, QSA top-k and RAM/HBM placement. Prefill currently consumes tokens
one at a time. Weight residency defaults to 6 GiB **per core** and evicts
unused weights;
only selected routed experts are materialized. This design can stream a
checkpoint larger than HBM, but transfers and per-kernel executions may be
expensive. It is not the Qwen3.5 megakernel.

QSA computes projections, block compression and index scores on TPU. The
host selects complete blocks plus the causal tail, resolves their KV pages
through `tpu-kv-cache`, and launches gathering and sparse attention. Full
encoded KV history stays in RAM; the hot pool uploads missing encoded pages.
Compressed index keys and an attention staging buffer remain on TPU. Transfers are currently
synchronous. Each manual request must call `release`; `generate` releases
its request on success or failure.

Command prepared for a later TPU run (not executed as part of this change):

```sh
cargo run --release -p qwen38-flash-next --example generate -- \
  /path/to/the/original/checkpoint "Résous 12 × 13." \
  --cores 8 --kv-cache int4 --chat --tokens 128 --max-len 4096 \
  --weight-cache-mib 6144
```

`--max-len` limits prompt plus output. `--hot-pages` is a per-core budget;
zero automatically covers the conservative selection bound for that core’s
QSA layers. `--cores 1 --kv-cache bf16` provides the single-chip baseline.
`--chat` uses a simple single-user Qwen turn and disables thinking by default; `--thinking` opens its thinking
block. This example does not implement the checkpoint's complete Jinja
template for tools or multimodal messages. Runtime counters report elapsed
generation time including prefill and first-use compilation, output tokens/s,
KV page statistics and resident weight bytes; no Flash inference metrics
have been measured yet.

## Checkpoint and selection APIs

- `FlashConfig`: validates the `qwen4_exp` text architecture, including
  DeltaNet's sigmoid output gate, four residual branches, MoE dimensions,
  PLE layer numbering and QSA's compression ratio and token budget.
- `FlashCheckpoint`: validates every main text layer and every expert's
  quantized tensor shapes without expanding or uploading the weights.
- `NgramTable`: reads saved int64 hash metadata and gathers selected rows
  from the embedding shards. The table stays memory-mapped. Incremental
  histories are isolated in `NgramContext` and reset after EOS.
- `QsaConfig::select`: a CPU reference over projected, normalized, rotary
  encoded queries and compressed keys. It sums rectified per-head scores,
  chooses complete blocks, and always retains the incomplete causal tail.
  `QsaSelection::kv_tokens` feeds these logical positions to `tpu-kv-cache`.

The QSA reference currently handles a contiguous visible prefix. Equal
scores are resolved by ascending block ID; another backend's tie ordering
may differ. Returned positions are chronological to match the dense-mask
reference's order. The native path uses the same host selection policy over
TPU-produced scores; its projections, block compression and sparse attention are
implemented in this crate’s `kernels` module.

## Shared infrastructure

- `tpu-checkpoint`: safetensors files mapped read-only, tensor metadata indexed
  once, int64 host metadata, and `read_rows` without full-table allocation.
- `tpu-transformer-kernels`: shared parameterized TPU primitives, with
  explicit Flash rounding/gating and per-weight dequantization options.
- `tpu-kv-cache`: model-independent RAM history, bounded HBM hot pages,
  selection resolution, LRU and miss-only transfers. It does not depend on
  either model crate. Qwen3.5 keeps compatibility exports for this cache.

The supplied checkpoint has 48 layers (36 DeltaNet and 12 QSA), 512 experts
per layer, top-10 routing, hidden width 2,560, and one N-gram table at the
second layer. Its QSA budget is 2,048 tokens from complete four-token blocks,
plus up to three tail tokens. A hot-cache budget must cover the actual
selected page union, not simply `2048 / page_rows`. For 16-token transfer
pages the conservative single-query bound at long context is 513 pages.

## Historical CPU check on Kaggle

```sh
cargo run --release -p qwen38-flash-next --example flash_check -- \
  /kaggle/input/models/dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/transformers/default/1 \
  --json /kaggle/tmp/flash-check.json
```

This checks metadata and compares batch/incremental N-gram bytes, then
exercises synthetic projected QSA inputs. It does not run a model forward
pass or load libtpu. `--dump-ngram FILE` writes only the small selected
embedding batch for independent byte comparisons.

The full N-gram table is about 95 GiB on disk. Mapping it is not allocating
95 GiB of resident RAM; only selected rows are copied, and the OS handles
the backing-file page cache. The model parallel and int4 KV changes have
only passed static compilation/Clippy checks; their tests have been prepared
but not run, following the request to test later. CPU validation cannot establish TPU numerical
correctness or inference throughput.

See the [CPU validation on the supplied Kaggle checkpoint](../../reference/qwen38-flash-next-2026-11-06.md)
for exact scope, selected-row comparisons and memory measurements. That
notebook had no Rust installer access, so the release binary was built
locally and transferred for the checks.
