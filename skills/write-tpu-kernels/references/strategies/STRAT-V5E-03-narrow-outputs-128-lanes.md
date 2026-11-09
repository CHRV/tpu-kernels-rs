---
id: STRAT-V5E-03
hardware: v5e
libtpu: 0.0.50
stage: [4]
lever: layout
carry: narrow
source: reference/README.md §Several chips (Narrow outputs); moe_check probe_narrow
---
**Claim**: a router's top-k ids and weights written as `s32[32, 8]` / `f32[32, 8]` came out wrong;
written 128 lanes wide they were right.

**Mechanism**: not established. The isolating probe got 248 of 256 values wrong in `[32, 8]` and also
64 of 4096 in its own `[32, 128]` variant.

**Evidence**: `moe_check probe_narrow` [measured: reference/README.md].

**Axis / configuration**: libtpu 0.0.50, v5e, output of a top-k pass. Write outputs 128 lanes wide
and slice on the host, and make the accuracy check cover the narrow variant.

**Open lead**: tokamax's `router_topk` kernel (`select`, `tokamax/_src/ops/router_topk/pallas_mosaic_tpu_kernel.py`)
writes `[rows, topk]` blocks directly, with `out_specs=BlockSpec((block, topk), …)`, and a block of
rows that is a multiple of 8. Either our kernel differs from it in a way that matters, or the problem
is libtpu 0.0.50 and the upstream version targets a newer one. Diff the two before concluding.
