# Wiki index

One row per entry. **Read this table, then open only the bodies whose row is about the block in
front of you.** The protocol is `PROTOCOL.md`.

`hardware` is where the entry was measured. `carry` is how far you may take it without
re-measuring: **narrow** = this unit, this shape class; **unit-wide** = any kernel on that unit,
same generation; **general** = the mechanism is not specific to the silicon it was found on.

## Read whole, at step 1

| file | hardware | covers |
| --- | --- | --- |
| `hardware-facts.md` | v5e, libtpu 0.0.50 | chip constants, compiler hard limits, tiling, precision, dispatch cost, instruments that lie |
| `pallas-to-kiln.md` | any | translation of Pallas / tokamax idioms to `tpu-kernel` and `tpu-kiln` |

## Strategies

| id | hardware | stage | lever | carry | claim |
| --- | --- | --- | --- | --- | --- |
| [STRAT-V5E-01](strategies/STRAT-V5E-01-triangular-inverse-by-halving.md) | v5e | 3, 4 | algorithm | general | The inverse of a unit-lower-triangular `I − A` as a product of powers of `A` overflows `f32` when keys repeat; recursive halving keeps every intermediate a block of the inverse. |
| [STRAT-V5E-02](strategies/STRAT-V5E-02-price-the-pjrt-execution.md) | v5e / libtpu 0.0.50 | 0, 2 | pipelining | unit-wide | A PJRT execution costs ~110 µs; chain kernels in one `Graph` program before tuning any kernel. |
| [STRAT-V5E-03](strategies/STRAT-V5E-03-narrow-outputs-128-lanes.md) | v5e / libtpu 0.0.50 | 4 | layout | narrow | Top-k ids and weights written `[32, 8]` came out wrong; written 128 lanes wide they were right. |
| [STRAT-V5E-04](strategies/STRAT-V5E-04-recurrences-need-f32-products.md) | v5e | 3 | unit | general | One `bf16` MXU pass on the products of a recurrence doubles its error; use `f32` products with `bf16` inputs and outputs. |
| [STRAT-V5E-05](strategies/STRAT-V5E-05-xla-all-reduce-is-position-dependent.md) | v5e-8 / libtpu 0.0.50 | 5 | method | unit-wide | XLA's all-reduce rounds each part of an array in its own order; a deterministic sum needs our own reduction, and tests must expect near ties. |

## By stage

| step | entries |
| --- | --- |
| 0 — system context | V5E-02 |
| 1 — shapes, dtypes, hardware limits | `hardware-facts.md` whole · V5E-02 |
| 2 — dataflow, buffers, reference mining | V5E-02 |
| 3 — algebra and the freeze gate | V5E-01 · V5E-04 |
| 4 — mechanical lowering | V5E-01 · V5E-03 · `pallas-to-kiln.md` |
| 5 — probes and profiling reads | `hardware-facts.md` §9 · V5E-05 |
