---
id: STRAT-V5E-01
hardware: v5e
libtpu: any
stage: [3, 4]
lever: algorithm
carry: general
source: reference/README.md §Qwen3.5 findings
---
**Claim**: `(I − A)⁻¹` for a strictly lower-triangular `A` cannot be built as
`(I + A)(I + A²)(I + A⁴)…` in `f32` when the rows it comes from repeat; recursive halving
(`[[T1, 0], [T2·A21·T1, T2]]`) is exact to 2e-7.

**Mechanism**: with repeated keys the powers of `A` reach `C(127, 63) ≈ 1e37`, so the product is off
by 1e29 (a 364-token prompt gave NaN). Halving keeps every intermediate a block of the inverse itself.

**Evidence**: Gated DeltaNet chunk of 128 tokens, `delta_chunk` [repo: reference/README.md].

**Axis / configuration**: chunk of 128, `f32`. Any algebraic rewrite of a triangular solve or
power series must be checked against the `f64` oracle on **degenerate inputs** (repeated keys), not
only random ones. This is why Step 3.1 asks for the oracle before the rewrite is relied on.
