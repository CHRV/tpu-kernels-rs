---
id: STRAT-V5E-02
hardware: v5e
libtpu: 0.0.50
stage: [0, 2]
lever: pipelining
carry: unit-wide
source: reference/README.md §Qwen3.5 findings; AGENTS.md "Programs"
---
**Claim**: one PJRT execution costs about 110 µs on its own, so a model of small kernels is
dominated by the executions, not the kernels. Chain them in one StableHLO program (`Graph`) first.

**Mechanism**: each execution pays dispatch and host sync. 101 small kernels took 0.32 ms as one
program and 11.5 ms one execution each; a decoding step went from 37 ms to 6.4 ms. Once the
executions are gone the boundary between kernels costs little: a 24-layer megakernel ran 8.4 ms
against 8.8 ms for the same step as 238 chained kernels.

**Evidence**: `examples/program`, Qwen3.5-2B decode [measured: reference/README.md].

**Axis / configuration**: small kernels (tens of µs). For a kernel of several ms the execution is
noise; the stage-B fusion prize (cost class 7) is the boundary's HBM round trip, not 110 µs.
