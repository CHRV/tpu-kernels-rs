# Agent skills for kernel work

Skills for a coding agent (Claude Code and the like) that writes, ports and measures Mosaic kernels
with this repo's Rust API (`tpu-kernel`, `tpu-kiln`). They are adapted from
[`google-pytorch/tpu-agent-suite`](https://github.com/google-pytorch/tpu-agent-suite) at
`2efe0ce` (Apache-2.0), whose skills target Pallas/JAX kernels in a vLLM serving stack, and point at
[`openxla/tokamax`](https://github.com/openxla/tokamax) (Apache-2.0) at `622c0bb` for worked examples
and reference implementations.

| skill | what it does | adapted from |
| --- | --- | --- |
| [`write-tpu-kernels`](write-tpu-kernels/SKILL.md) | design, prove, build, probe and optimize a kernel in two stages, or return an evidenced "no kernel is warranted"; the wiki (`references/`) holds v5e facts, the Pallas → Kiln table and earned strategies | `write-tpu-kernels` |
| [`code-reference`](code-reference/SKILL.md) | routes a kernel question to a worked example (this repo first, then tokamax and jax) and returns citations; `MAP.md` lists the tokamax ops with a TPU kernel and their `reference.py` oracles | `code-reference` |
| [`roofline-analysis`](roofline-analysis/SKILL.md) | floors F1 / F2 of a block on a v5e, with `scripts/op_roofline.py` | `roofline-analysis` (reduced to one chip and one block) |
| [`critical-review`](critical-review/SKILL.md) | recomputes a claim, a benchmark or a decision to stop from the raw artifacts | `critical-review` + `exit-review` |

## What changed

- **Target.** Rust/Kiln instead of Pallas; v5e and libtpu 0.0.50 instead of v7x; Colab `v5e1` and
  Kaggle v5e-8 scripts instead of the `compute` CLI; `--emit`, `scripts/verify-examples.sh` and
  `tools/mosaic/check.py` instead of an interpreter dry run.
- **Gates of this repo.** A new op needs a golden test, a verified example and a TPU run
  (`AGENTS.md`); TPU runs consume compute units, so the skill asks first and stops the session after.
- **Hardware.** MXU padding is 128, not 256; the wiki's facts and strategies come from
  `reference/README.md` and `AGENTS.md`, not from the v7x/SparseCore campaigns. Those v7x entries
  are not carried: they are labelled for other silicon.
- **tokamax.** The original map enumerated 6 TPU ops at `6303c14`; at `622c0bb` most op directories
  have a `reference.py` (a pure-JAX oracle), a `test_base.py` and a Pallas TPU kernel.
  `code-reference/MAP.md` maps each to the Rust kernel here that does the same job. Their kernels
  target newer chips: use the mechanism and the oracle, re-derive the buffer math.
- **No sub-agent suite.** The original delegates to `tpu-diagnostics` and other named agents; here a
  generic subagent reads traces and upstream code and returns a compact handover.

## Not adapted, and why

| skill | reason |
| --- | --- |
| `tpu-agent` (router), `tpu-agent-export-trajectory` | the router and trajectory sharing belong to their harness and framework |
| `workload-microbenchmark`, `decompose-optimization`, `close-gaps`, `change-preflight` | built around a served vLLM/torch_tpu job and its XProf capture on Cloud TPU |
| `accuracy-check` | MMLU-Pro against a recorded baseline; this repo's end-to-end checks are `generate` against transformers and GSM8K (`AGENTS.md`) |
| `sharding-strategy` | prices TP/DP/EP/PP partitions of a served model on Cloud TPU slices; the split here is hand-written per layer (`split.rs`) |
| `exit-review` | folded into `critical-review` § Reviewing a decision to stop |

If one is wanted later, the original is the starting point; its configs and numbers are v7x.

## Install

The skills are plain files. For Claude Code, link them into the project:

```bash
mkdir -p .claude/skills
for s in write-tpu-kernels code-reference roofline-analysis critical-review; do
  ln -s ../../skills/$s .claude/skills/$s
done
```

`code-reference` clones tokamax and jax into `code-reference/` (gitignored) the first time a question
needs them. `roofline-analysis` needs only `python3`. For an oracle from a tokamax `reference.py`,
run it on JAX CPU in `.venv-jax` (`scripts/setup-jax.sh`).
