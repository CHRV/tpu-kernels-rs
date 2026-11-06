# Flash-Next CPU construction on the supplied Kaggle checkpoint

The Flash-Next implementation lives separately in
[`crates/qwen38-flash-next`](../crates/qwen38-flash-next/README.md). It does
not depend on `qwen35`. `tpu-checkpoint` owns the shared indexed safetensors
reader and `tpu-kv-cache` owns the shared RAM/HBM cache.

The supplied model directory was inspected on a four-CPU Kaggle notebook,
without a GPU or TPU. It is the `qwen4_exp` AutoRound W4A16 variant with
48 layers (36 DeltaNet, 12 QSA), 512 routed experts per layer, top-10
routing, four gated residual branches and a PLE N-gram table at layer 2.
Only the routed main-model experts are int4; many other weights, including
the large N-gram table, remain bf16.

## Measured checks

| CPU check | Result |
| --- | --- |
| Indexed checkpoint tensors | 224,280 |
| Routed experts with all three quantized projection shapes checked | 24,576 |
| Main-layer shape validation and index construction | 0.847 s |
| Full mapped files | 168.752 GiB of virtual file mappings |
| N-gram embedding payload | 95.368 GiB, 128 tensor shards |
| Peak resident memory of the native Rust check | 101.65 MiB |
| N-gram rows compared with an independent raw-byte reference | 80/80 |
| Selected N-gram embedding bytes compared | 25,600/25,600 exact |
| Batch versus incremental N-gram histories, including EOS | Exact byte match |
| Projected QSA selection versus PyTorch CPU | 2,051/2,051 logical positions match |
| Synthetic projected QSA selection, 4,099 visible tokens | 0.786 ms |

The N-gram timing was 292.801 ms for the combined batch/incremental check
on the five-token sequence, including first accesses to the mounted shards.
It is not a steady-state embedding latency. The native RSS excludes the
separate Python/PyTorch reference process and does not measure the OS's
global backing-file cache. Mapping 169 GiB of files does not allocate that
amount of resident RAM.

The projected QSA test uses synthetic, already-prepared queries and block
keys with the real checkpoint's dimensions: four query heads, head width
128, four-token compression and a 2,048-token budget. It includes the three
tokens of the incomplete final block, which explains the 2,051 selections.
Projection, key pooling/normalization and RoPE are outside this timing.
The selection comparison is independent PyTorch matrix multiplication and
top-k; N-gram rows are checked by direct safetensors byte reads and hash
metadata from the real checkpoint.

The notebook had no Rust compiler and could not resolve the installer
host. The Rust release binary was built locally with Rust 1.97.1, checked
for its glibc requirements, uploaded and run on Kaggle. No full-model
inference, accelerator execution, expert dequantization benchmark or
tokens/s measurement was performed.

## Current boundaries

This validates CPU construction and the lazy N-gram reader. It does not
establish end-to-end support for Flash-Next generation. The remaining
execution work includes gated residual computation, PLE integration,
the sigmoid DeltaNet output gate, native QSA projection/compression and
selection kernels, indirect sparse attention, quantized expert packing,
host-cache scheduling and a complete forward pass.

The current shared cache transfers pages of at least 16 tokens. A future
QSA adapter must budget the selected page union: up to 513 pages for one
long-context query in this configuration, rather than assuming 2,048
tokens always occupy 128 contiguous pages. The final partial block must
remain available, and physical cache rows must not replace logical RoPE
or causal-mask positions.

Workspace tests, strict workspace Clippy and formatting checks passed after
the crate separation. The notebook was left running for its owner; temporary
inspection kernels were closed. No Colab session was created for this work.

[Raw results, tensor inventory, config fingerprint and tested binary/source hashes](qwen38-flash-next-2026-11-06.json).
