---
id: STRAT-V5E-04
hardware: v5e
libtpu: any
stage: [3]
lever: unit
carry: general
source: reference/README.md §Qwen3.5 findings
---
**Claim**: do not move a recurrence's products onto a single `bf16` MXU pass. At `f32` precision
with `bf16` inputs and outputs, every DeltaNet kernel is within the `bf16` rounding of its output
(3.9e-3); one `bf16` pass on the state recall, update and in-chunk inverse doubles the error of a
chunk to 7e-2.

**Mechanism**: the error of each step feeds the next, so the rounding accumulates along the
sequence. transformers also runs this recurrence in `float32` for a `bf16` model.

**Evidence**: `delta_chunk`, `delta_step` [measured: reference/README.md].

**Axis / configuration**: precision decides, per Step 3.2 cost 3. A unit trade onto the MXU of any
recurrent or accumulating term needs `ContractPrecision::Fp32` or `Bf16x3`, and the MXU passes that
costs go in the padded cost column.
