# RAM-backed KV cache and Flash-Next QSA

`tpu-kv-cache` (with compatibility exports at `qwen35::hisparse`) implements a native Rust/PJRT placement layer inspired by
[HiSparse](https://arxiv.org/abs/2608.07009). It does not implement QSA token
selection itself. The separate `qwen38-flash-next::Model` now integrates
this cache with native QSA; its new forward path awaits model validation.
Existing Qwen3.5 `Model`, `Server`, and megakernel execution paths keep their
current full-HBM caches.

## Implemented contract

The full key/value history is authoritative in CPU RAM. One fixed-size HBM
pool caches pages of the same width, input dtype and storage encoding. Each logical token has a
`KvScope { request, layer }` and an absolute sequence position. Different
layouts use separate pools. Page size is configurable in multiples of 16
tokens; page transfer granularity is independent of QSA's selection granularity.

An indexer supplies the complete selection for a step. `resolve` returns one
physical HBM row per selected token, preserving order and duplicates. Int4 layouts encode signed -7..7 values with a per-token, per-128-channel
float32 scale; RAM and HBM hold the same encoded pages. Keys
must already have the normalization and position encoding expected by the
attention reader. **Physical hot-pool rows must never replace logical
positions for RoPE or causal masking.**

```text
QSA logical selections ──► validate and deduplicate pages ──► protect selected pages
                                    │
                           resident hit / RAM miss
                                    │
                      LRU of unselected pages + miss upload
                                    │
                         bounded HBM pool + row mapping
                                    │
                           sparse attention reader
```

`resolve` must receive the union of all selected tokens sharing the pool for
that execution, including different query heads and speculative verification
rows. The distinct page union must fit the hot-page budget. Capacity errors,
absent history, and selections into partial-page padding fail before any
upload; the implementation never silently drops selected tokens. Every page
selected in the current resolution is protected, including hits appearing
late in the selection order.

RAM writes invalidate the affected resident page. `write_token` supports
incremental decode updates; `write_page` supports prefill/bulk mirrors. An
attention adapter must supply these writes before the corresponding resolve.
`remove_request` releases every layer of a request; request identities must
not be reused while old history remains. In-flight resolutions borrow the
cache, preventing mutation or eviction until their consumer releases them.

## TPU transfer implementation

`TpuKvStore` uploads packed K/V data **only for misses**, followed by one
`kv_scatter` execution that writes both arrays into donated HBM buffers. A
pure hit performs neither a KV upload nor a scatter execution. The backend
retains a compiled scatter for each encountered miss count, so staging shapes
contain exactly the missing pages rather than a hot-pool-sized upload.

For uncompressed bf16/f32 layouts, persistent HBM payload is:

```text
2 × hot_pages × page_rows × kv_width × bytes_per_element
```

For int4, one key or value page contains
`align_up(page_rows * (width / 8 + width / 128), 128)` s32 words. Each token
has `width / 8` packed words followed by `width / 128` scale bit patterns;
alignment padding occurs only at the end of the page. At width 512 and
16 rows this is 9,216 bytes for K plus V, versus 32,768 bytes in bf16.
`storage_spec` describes encoded buffers; physical token row IDs remain
logical rows within hot pages. Readers must decode them, not index packed
pages as a dense bf16 matrix. `dtype` describes writes' input element type.

Temporary device staging can add another hot pool's worth of KV at maximum
miss count. Compiler/runtime allocations, staging in RAM, page maps and
selection metadata are additional. `host_bytes` counts allocated padded KV
payloads; it excludes hash-map and allocator overhead.

The backend supports bf16/f32 input KV, optional int4 encoding, widths
divisible by 128, and one TPU core per pool. A model can own a pool per
chip using single-device views of one shared Runtime. Transfers and scatter are synchronous. A failed upload
invalidates all residency because it may have partially overwritten the
pool. If donation loses the buffers, `replace_store` installs a new backend
of the same layout while preserving RAM history.

## Usage

```rust,no_run
use tpu_kv_cache::{HierarchicalKvCache, KvLayout, KvScope, KvToken, TpuKvStore};
use tpu_types::DType;

// runtime is a single-core Runtime; keys and values are padded HostArrays.
let layout = KvLayout::new(128, 512, 16, DType::BF16)?;
let mut cache = HierarchicalKvCache::new(TpuKvStore::new(&runtime, layout)?);
let scope = KvScope { request: 42, layer: 3 };
cache.write_page(scope, 0, &keys, &values, 128)?;
let selected = [KvToken { scope, position: 7 }, KvToken { scope, position: 2 }];
let resolved = cache.resolve(&selected)?;
let (hot_keys, hot_values) = resolved.store.buffers()?;
// A sparse attention reader consumes hot_keys/hot_values and
// resolved.physical_rows, while retaining original logical positions.
```

`KvStats` exposes successful page hits, misses, evictions, uploaded KV bytes
and failed batches. Hits and misses count distinct pages per resolution;
the byte counter excludes scalar destination metadata and initial zeroing.
On a failed batch the amount actually transferred is unknown and excluded.

## Flash-Next integration and remaining work

The [separate Flash-Next crate](../crates/qwen38-flash-next/README.md)
implements the QSA indexer, mirrors normalized/rotated KV into RAM, resolves
selected logical positions, gathers/dequantizes selected hot rows into
bf16 staging buffers and launches sparse attention. The Flash model now
partitions whole layers, weight caches and state across chips; each pool
remains local to its owning chip. Index scores are computed on TPU and read
back for host top-k. This new model integration has not yet been tested on
hardware or compared numerically with the checkpoint reference. The current monolithic
megakernel cannot invoke this host-side resolver while running. Eliminating the score readback, asynchronous prefetch and a device-side resolver are further
performance work. The upstream CUDA mapped-host-memory kernel is not used.

Uncompressed storage preserves selected KV bytes exactly. Int4 is lossy
when a row is first stored; subsequent upload, eviction and refetch preserve
its encoded bytes exactly. Quantizing KV does not alter checkpoint weights. Preserving complete model
outputs additionally requires selecting the same tokens and respecting the
attention model's masking, quantization and positional conventions.

## Validation

`cargo test -p qwen35 --lib hisparse` checks hits, late-hit protection,
duplicates, eviction/refetch, request/layer isolation, padding, invalid
selection budgets, updates, integer overflow and injected partial transfers.
`scripts/verify-examples.sh` includes bf16/f32 scatter MLIR verification.

```sh
cargo run --release -p qwen35 --example hisparse_check -- --json bf16.json
cargo run --release -p qwen35 --example hisparse_check -- --f32 --json f32.json
```

The example compares selected accelerator bytes with the authoritative RAM
history through cold, warm, mixed, full-capacity and refetch selections,
then checks overwrite invalidation and request release. It needs a TPU but
no model checkpoint. Its timings include first-use scatter compilation,
uploads and execution, and exclude verification downloads. They are cache
microbenchmarks, not tokens/s measurements for a QSA model.

The [Colab bf16/f32 results](hisparse-2026-11-06.md) include exact-byte
checks, per-case timings and the tested source fingerprints.
