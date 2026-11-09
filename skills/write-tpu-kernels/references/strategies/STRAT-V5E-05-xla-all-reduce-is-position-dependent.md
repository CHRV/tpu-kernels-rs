---
id: STRAT-V5E-05
hardware: v5e-8
libtpu: 0.0.50
stage: [5]
lever: method
carry: unit-wide
source: reference/README.md §Several chips; AGENTS.md "Tensor parallelism"
---
**Claim**: XLA's all-reduce rounds each part of an array in its own order, whatever the logical
layout, so identical rows sum to different last bits and no row is the sum in chip order. A split
model matches the single-chip one only up to near ties.

**Mechanism**: XLA picks the physical layout and the reduction order itself; reshaping or transposing
before the all-reduce does not fix it.

**Evidence**: `examples/all_reduce`: of 16 identical rows, 8 sum differently from row 0; `serve`
with 16 slots on 8 chips: 14 of 16 requests the same as alone [measured: AGENTS.md].

**Axis / configuration**: multi-chip programs. For a bitwise-stable sum use
`tpu_kernel::AllReduce` (`CoreSum::Rdma`) or gather and add in core order (`CoreSum::Ordered`). In
Step 1.3 the accuracy check of a split kernel compares logits within a `bf16` step before tokens.
