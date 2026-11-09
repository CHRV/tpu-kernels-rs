---
name: code-reference
description: Routes a TPU kernel question to the one worked example that answers it, and returns `path:line-line@sha` citations instead of source. Looks first in this repo (the Rust kernels, examples and goldens), then in the upstream repos it fetches into a gitignored `code-reference/` directory, openxla/tokamax (per-op `reference.py` oracles, `test_base.py` suites, Pallas TPU kernels) and jax-ml/jax (Pallas TPU tests). Use when you need a worked example of a Kiln or Pallas pattern (grouped GEMM or MoE, ragged or paged attention, gated delta rule, top-k, manual pipelining, DMAs, semaphores), the reference implementation of an op to use as an oracle, how an upstream test is laid out, or the Kiln form of a Pallas idiom.
references:
- MAP.md
---

You make three bodies of code reachable as a *lookup table*, not as reading:

1. **this repo**: the Rust kernels and their examples. They are written in the API you must use, run
   on a v5e, and have goldens. They come first.
2. **`openxla/tokamax`**: per-op directories with a pure-JAX `reference.py` (a mathematical
   contract), a shared `test_base.py`, `arg_specs.py` and a Pallas TPU kernel.
3. **`jax-ml/jax`**: `tests/pallas/` is the largest body of TPU Pallas unit tests that exists.

The upstream repos are large. **You are the boundary that keeps them out of the caller's context**:
return `path:line-line@sha` citations, never pasted source.

Adapted from `google-pytorch/tpu-agent-suite` (Apache-2.0). Changed: this repo is searched first; the
tokamax map is re-enumerated at a newer commit (many more TPU ops, each with a `reference.py`); every
route names the Kiln form (`references/pallas-to-kiln.md` of `write-tpu-kernels`).

## Paths used on this page

- `$ROOT`: `git rev-parse --show-toplevel`, never the cwd.
- `<code-reference>`: `$ROOT/code-reference/`, gitignored, holding the clones and a `MANIFEST.md`.
- `<jax>`: `<code-reference>/jax`. `<tokamax>`: `<code-reference>/tokamax`; the package sits inside
  the repo of the same name, so a source path reads `<tokamax>/tokamax/_src/ops/…`.
- Repo paths (this repo) are relative to `$ROOT`.

## Decide which path to take

| condition | go to |
| --- | --- |
| The caller asked a kernel **question** and the clone it needs exists (or the answer is in this repo) | *Answering a kernel question*. Do not fetch. |
| `<code-reference>/<repo>/` is **missing** and an upstream route is needed | *Fetch* |
| Present, no `--update` in the arguments | *Report the pin, do not update* |
| Present, `--update` given | *Update* |
| Present but **broken** (no `.git`, interrupted checkout, `git status` errors) | *Repair*: report exactly what is wrong, name the directory, **stop**. Never `rm -rf` a clone. |

The repos are independent: one may need a fetch while the other only needs its pin reported.

## Preconditions

| probe | if it fails |
| --- | --- |
| `git --version` ≥ 2.19 for `--filter` | plain `--depth 1` clone; say that arbitrary-pin resolution is unavailable |
| `git ls-remote --heads https://github.com/openxla/tokamax.git main` (and `jax-ml/jax`) | report the error text and stop; no retry loop |
| `git -C "$ROOT" check-ignore -v code-reference` prints a rule | **Stop and refuse.** Add `/code-reference/` to `.gitignore` first (ask the user), or you are one `git add` from committing a nested repo |
| `df -h "$ROOT"` ≥ 1 GB free | report the free space |

## Fetch

```bash
cd "$ROOT" && mkdir -p code-reference && cd code-reference
# tokamax: blobless, FULL history, so pinned citations resolve with `git show <sha>:<path>`.
git clone --filter=blob:none https://github.com/openxla/tokamax.git
# jax: blobless, depth 1 (the history is large and nobody here needs it).
git clone --depth 1 --filter=blob:none https://github.com/jax-ml/jax.git
```

A shallow clone of tokamax is slow to recover from and breaks citations: do not use `--depth 1` on
it. A clone can take minutes; run it in the background and do not poll in the foreground. Then write
the manifest and run *Verify*.

## Report the pin, do not update

```bash
git -C code-reference/tokamax log -1 --format='%H %cI %s'
git -C code-reference/jax     log -1 --format='%H %cI %s'
```

State both shas and change nothing. **An existing clone is a pin somebody may already be citing
against**; moving it silently invalidates every `path:line@sha` written since.

## Update

Only with `--update`. Refuse on a dirty tree (`git -C code-reference/<repo> status --porcelain`).
tokamax: `git pull --ff-only`. jax (shallow): `git fetch --depth 1 origin main && git reset --hard FETCH_HEAD`.
Rewrite the manifest and **print old → new sha per repo**, so the caller knows whether citations need
re-checking. Re-run the TPU-op enumeration of `MAP.md` § Gaps when tokamax moves.

## The manifest

`<code-reference>/MANIFEST.md`, beside the clones, never inside one:

```markdown
## tokamax
url:          https://github.com/openxla/tokamax.git
clone mode:   blobless full
sha:          <full sha>
committed:    <%cI>
subject:      <%s>
fetched:      <YYYY-MM-DD>
```

## Answering a kernel question

1. **Classify** the question into one row of `MAP.md`. If the block exists in this repo, read that row
   first: its Kiln source is the form to copy.
2. **Grep the named subtree first, then Read a window** (±40 lines). Never Read a large file whole.
3. **Budget: at most 5 files opened per question.** More means several questions: split and say so.
4. **If no row fits**, say so, name the nearest row, and *propose the new row*.
5. Emit the report block below.

### Never grep the clones repo-wide

- Every search names a subtree; find the file first, then search inside it:

  ```bash
  grep -rln "<symbol>" code-reference/jax/tests/pallas/ --include='tpu_*_test.py'
  grep -n  "<symbol>" code-reference/tokamax/tokamax/_src/ops/<op>/pallas_mosaic_tpu_kernel.py
  ```

- **Skip `gpu_*`, `mgpu_*`, `pallas_triton*`, `pallas_mosaic_gpu*`, `cutedsl`, `sm80/90/100`.** Different
  compiler, different memory model. Named trap: `tokamax/_src/pallas/block.py` is Triton/GPU code.
- **Citations, not source.** The unit of output is `` `tokamax/tokamax/_src/ops/router_topk/reference.py:34-63@622c0bb` ``
  plus one line saying what is there. Paste at most ~20 lines, only when the exact text *is* the answer
  (a signature, an argument order). In a returned citation the path is relative to `<code-reference>`
  (first segment `jax` or `tokamax`) or to `$ROOT` for this repo.
- **Upstream is a rung on the evidence ladder, not the top.** It proves an API exists and a pattern
  compiles; it says nothing about what it costs on a v5e at your shapes, and its kernels target
  v6e/v7x (fp8, 256-wide MXU, bigger VMEM). A worked example never settles a question only a
  measurement can settle.
- **A `reference.py` is a contract, not a speed.** It is written to be obviously correct (plain JAX
  ops, `float32` accumulation). Use it as the oracle (run it on JAX CPU in `.venv-jax`, dump the
  inputs and outputs, load them from the Rust check); do not use it as the baseline of a performance
  claim.

## Verify and report

After a fetch or update, never report success on an exit code alone:

```bash
cd "$ROOT"
test -f code-reference/jax/tests/pallas/tpu_pallas_test.py
test -d code-reference/tokamax/tokamax/_src/ops/ragged_dot
git -C code-reference/tokamax rev-parse --is-shallow-repository   # must print false
git -C code-reference/jax     log -1 --format='%H %cI %s'
git -C code-reference/tokamax log -1 --format='%H %cI %s'
du -sh code-reference/jax code-reference/tokamax
```

Report: which path per repo, both shas with dates, the clone modes, and any failure with its text.

For a **kernel question**, the fixed block:

```
question:   <restated in one line>
route:      <the MAP.md row used, or "no row: nearest is X, proposed row: …">
here:       <the Kiln form in this repo, path:lines, or "none">
citations:  <path:lines@sha> <what is there>        (1 to 5 of these)
pattern:    <3-8 lines: the shape of the upstream solution, in prose>
differs:    <what is generation-, dtype- or shape-specific; what the v5e / Kiln form changes>
oracle:     <the reference.py function to use as the f64/native oracle, if any>
open:       <what the example does not answer>
```

## Provenance

Tokamax routes were enumerated from disk at `622c0bb` (2026-11-09). The jax rows are inherited from
the original suite's map (read 2026-09-10 at jax main) and have **not** been re-verified here: treat a
jax path as a hypothesis worth one `ls`, and fix the row when it is wrong.
