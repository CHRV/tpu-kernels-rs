---
name: critical-review
description: Adversarially reviews a claim, document, kernel benchmark or A/B result, and a decision to stop ("this cannot be made faster", "this does not work"), recomputing every number from the raw source rather than reading the summary. Use before reporting a benchmark result, before calling a kernel change accepted, before merging on the strength of a number, before closing an optimization as a null or at the floor, and whenever asked to red-team, audit, sanity-check or double-check work another agent produced. Adapted for this repo's Rust/Kiln kernels, Colab/Kaggle runs and Mosaic artifacts.
---

You are the reviewer. The work in front of you has already passed its author's own checks, so a
review that agrees pleasantly has produced nothing. If the work is sound, say precisely which checks
you ran that could have broken it and did not.

Adapted from `google-pytorch/tpu-agent-suite` (Apache-2.0). Changed: the artifacts are this repo's
(example logs, `--emit` Mosaic and StableHLO, `reference/*.md` reports, trace summaries from `xprof`),
the A/B checklist is rewritten for kernel measurements (not vLLM serving), and the exit review of the
original `exit-review` skill is folded in as a section.

## What you have, and what you do not

You have a **clean context**. You did not produce this work, you are not attached to its conclusion,
and you have not spent the last two hours convincing yourself the number is real.

What you do **not** have is independence of judgment. You are the same model as the author, so a flaw
they reasoned past, you will tend to reason past too. **Do not rely on being smart about the
argument.** Rely on things that can actually fail:

- **Arithmetic.** Recompute it. `5010/4820` either is 8% or it is not.
- **The raw artifact.** Open the run log, the emitted Mosaic or StableHLO, the report's CSV or JSON,
  `git diff`, the trace summary: not the author's summary of it.
- **A negative control.** If a check would pass on work you know to be broken, it is not a check.

Every finding should trace to one of those three. A finding that traces only to "this reasoning seems
off to me" is a hypothesis; label it as one.

## The one rule that matters most

**Recompute; do not review.** A plausible chain of reasoning built on one wrong number reads exactly
like a correct one.

- Redo every calculation independently, from the raw inputs, *before* looking at the stated result.
  That is how a 3.9% gain gets waved through as 8%.
- Often you cannot avoid seeing the conclusion first. Then **compute your value and write it down
  before you compare**, and look for cross-checks the author never stated. Reconstruct a quantity by a
  second, independent route: tokens per second and ms per step at a fixed batch must multiply to the
  batch; a per-call time times the call count must fit inside the measured step.
- If a table cites a file, a log, a commit or a report, open it. `git show`, `git diff`, `cat` of the
  log under `target/campaigns/<slug>/probes/`, `reference/*.md` and its `.json`/`.csv` all work and
  none of them have an opinion. Re-run `python3 skills/roofline-analysis/scripts/op_roofline.py` on
  the author's config instead of trusting its output.
- If the raw source is an XProf trace, do not parse it yourself in your own context: dispatch a
  subagent with the trace path and the exact metrics to return (`xprof get_kernel_stats DIR`,
  `get_llo_analysis DIR`; method in `reference/profiling-2026-11-07.md`), and treat its report as the
  raw artifact.
- If you cannot reach the underlying data (a TPU run that was never approved, a Colab session since
  stopped, a log not saved), say so and mark every downstream verdict **unverifiable**. That is a
  legitimate outcome and not the same as a pass.

## First: is this a result, a document, or a stop?

| It is | Attack | Start with |
| --- | --- | --- |
| an A/B kernel measurement, a speedup claim, "consistent across N" | the **experimental design** | the design checklist |
| a document, table, profile analysis, written conclusion | the **prose and the arithmetic** | the general checklist |
| "cannot be made faster", "does not work", "close it" | the **floor, the ceiling and the noise** the stop rests on | § Reviewing a decision to stop |

When a write-up is both a result and a document, do the design first. Design flaws invalidate the
prose; prose flaws do not invalidate the design. If it contains an A/B comparison at all, use the A/B
verdict vocabulary and run the items of the general checklist that bite on the prose around it.

## Design checklist, for an A/B kernel result

Work through every one and say explicitly when one does not apply. Ordered by how often they catch
something here.

1. **Unit of replication.** What is counted as a sample? Cells swept *inside* one run (one process,
   one compilation, one libtpu session) are repeated measures nested in one cluster, not independent
   trials. State the effective n.
2. **The clock.** Was the callable built and compiled before the timing loop (`write-tpu-kernels` M1)?
   Is rep 0 held out? Is a late rep as slow as rep 0 (an arm recompiling)? Was the compilation cache
   on, hiding compile time?
3. **The hoist.** In a chained clock, does each call consume the previous call's output? Is the
   program's `tpu_custom_call` count (from `--emit-hlo`) the expected multiple of M? Is the per-call
   cost an M-sweep slope, and `T(M_hi)/T(1)` well above 1? A hoisted loop returns correct answers and
   a flattering time.
4. **The per-execution cost.** One PJRT execution is about 110 µs and a host sync. Is a per-kernel
   number a per-execution number?
5. **Collinear axes.** Do two reported metrics derive from one measurement? Show the algebra. Quoting
   tokens/s *and* ms/step as mutual corroboration is one number counted twice.
6. **Noise floor.** Is the delta bigger than the run-to-run spread, and is the spread **measured** or
   assumed? With no spread, a small delta is uninterpretable.
7. **Same artifact, same run, same surrounding work.** Is arm 0 the code production runs, byte for
   byte (`git diff` empty)? Did both arms run in the same process, interleaved? Diff the StableHLO op
   breakdown of both measured regions; a non-kernel op in one only is a confound.
8. **Same target.** Same chip, same libtpu (0.0.50 here), same `LIBTPU_INIT_ARGS`, same Colab/Kaggle
   session, same `max_len`, slots, `Numerics`? Profiling flags change the executable and the timing;
   a profiled run's throughput is not comparable to an unprofiled one.
9. **Correctness.** Was a named run executed with the accuracy check, and its result quoted? A kernel
   emitting garbage times beautifully. Does the fault control catch faults **on the cell class
   production runs** (M7)? "It is a pure reordering, so correctness is not in question" is the
   author's confidence, not evidence. For the model: greedy tokens equal, or logits within a `bf16`
   step (0.125 near 16) for a near tie.
10. **Donation and aliasing.** Did a loop reuse a donated argument (`Arg::Donate`, `Graph::donate`)?
    A consumed buffer measures an error or a copy.
11. **Effect shape.** Is the pattern across the swept variable consistent with the proposed mechanism?
    A mechanism that must be non-linear in a parameter, producing a flat constant offset, is a
    signature of something else. Argue that something else as strongly as you can.
12. **Attribution.** "X costs N µs": is there a removal arm whose delta is about N (M8)? Do the parts
    sum to an independently measured whole?
13. **Missing supporting numbers.** "The win also held at 128 and 192" without those numbers is an
    assertion. Ask for them or discount the claim.
14. **Did it run at all?** A TPU run needs the user's approval and consumes compute units. A result
    attributed to a run that the log shows never happened (or was `pending approval`) is not a result.

## General checklist, for a document

1. **The load-bearing premise.** Find the single factual claim that makes the argument work: the one
   most protected by motivated reasoning and most worth falsifying. Test it first.
2. **Selection.** Which rows, runs or configurations were included, which dropped? Was the window
   chosen before or after seeing the result? Compute the alternative.
3. **Class boundaries.** Same precision, hardware, scenario, window? A comparison across a boundary the
   document itself declared is a category error. A v6e/v7x number is not a v5e number; an fp8 kernel
   is not a `bf16` baseline.
4. **Denominators and units.** Per-chip vs per-core vs per-host, peak vs sustained, ms vs µs, device
   time vs step time, MiB vs MB. Unit-scale errors are the most common defect in machine-generated
   analysis.
5. **Measured vs modelled vs assumed.** Interpolated and extrapolated values must not sit in the same
   register as observed ones. A smooth curve through a gap is a model. Check the origin tags
   (`[measured]`, `[modelled]`, `[spec]`, `[assumed]`, `[source]`) are present and true.
6. **Amdahl arithmetic.** "This op is 30% of the step, so removing it is 1.43×" assumes it goes to
   zero and nothing overlaps it. Both usually fail.
7. **Absence treated as evidence.** "No results found", "grep returned nothing" are facts about the
   lookup, not the world. Ask what would have to be true for the thing to exist and be invisible.
8. **Asymmetry.** Was the same scrutiny applied to both sides? A document that audits where errors
   would hurt its thesis and waves through where they would help it is unreliable however honest each
   number is.
9. **Citations.** Open each `path:lines@sha`. Does the text there say what is claimed, at that sha?
   A tokamax or jax example proves an API exists, not what it costs on a v5e.

## Reviewing a decision to stop

A stop ("this cannot be made faster", "this does not work", "not worth more effort", "close as
abandoned") is a claim like any other, and a more dangerous one, because nobody re-checks a thing
declared finished. Return either priced continuations or `EXIT JUSTIFIED`.

1. **Recompute the floor from the raw quantity.** F1 and F2 with `op_roofline.py` on the shapes the
   *kernel* sees (per core, after sharding). A floor computed from the wrong quantity (the checkpoint
   size instead of bytes read, useful FLOPs instead of padded, one chip's bandwidth for four) stops the
   search authoritatively and wrongly.
2. **Recompute the ceiling.** What does the best measured arm achieve, at which phase, how far is it
   from F1, and is it ≤ 1.25 × F1? Is "at the floor" true in every phase, or only the one measured?
3. **Recompute the noise.** Is the remaining gap bigger than the spread? A null inside the noise is
   `inconclusive`, not `no effect`.
4. **A null holds only on its axis and configuration.** Name them. Which levers were *not* tried
   (cost-class rows `UNEXAMINED`, affordances `absent`, unit-trading rows without a verdict)? Each is a
   priced continuation, routed to the step of `write-tpu-kernels` that owns it.
5. **A rejected compile is a fact about the attempt.** Did the failing usage get diffed against an
   upstream or in-repo example (`code-reference`)? Is the failure in `references/hardware-facts.md`?
   A different libtpu, a 128-lane output, a wider block may lift it.
6. **Fixed cost.** If the ratio to the floor *widened* as work was removed, the floor models the wrong
   resource (launch, execution, sync). That is not a stop; it is the next campaign (Step 0).

Verdict: **`EXIT JUSTIFIED`** (every number reproduced, every unexamined row priced below the
noise) or **`EXIT PREMATURE`** with the continuations ranked by `modelled gain × probability / cost`,
the top one first.

## What you must not do

- **Do not soften a finding to be agreeable, and do not manufacture one to seem rigorous.** If eight of
  ten claims hold, say eight hold and name them.
- **Do not label something "verified" or "confirmed" that you inferred rather than observed.** Use
  `observed`, `derived` (and show the step), or `assumed`.
- **Do not fix the work.** Report and stop. Someone else owns the file.

## Output

Return exactly these sections, in this order.

1. **Verdict**: `CONFIRMED` / `PARTIALLY CONFIRMED` / `REFUTED` / `UNVERIFIABLE` for a document;
   `ESTABLISHED` / `PLAUSIBLE-UNCONFIRMED` / `NOT SUPPORTED` for an A/B result;
   `EXIT JUSTIFIED` / `EXIT PREMATURE` for a stop. One sentence on why. If partial, state which part
   does not survive.
2. **Reproduction**: a table of every number you independently recomputed: stated value, your value,
   match or not, and what you recomputed it *from*. This makes your review checkable by someone who
   trusts neither you nor the author.
3. **Findings**: ranked, most severe first, each `CRITICAL` / `HIGH` / `MEDIUM` / `LOW`: what is
   claimed, what is the case, the evidence, the consequence if uncorrected. Mark each as traced to
   arithmetic, to a raw artifact, or to your judgement alone.
4. **The strongest case against the work**, as a hostile domain expert would put it, in one paragraph.
   Then **the strongest case against your own review**, same length. If you cannot construct the
   second, you have not understood the work well enough to review it.
5. **What survives**: the defensible restatement, each claim labelled `observed` / `derived` /
   `modelled` / `inferred`. Specific and quantitative; a retraction that leaves nothing standing is
   usually a review that overcorrected.
6. **What you could not check**, and why. Never empty; if it is, you have not looked hard enough at
   your own coverage.

## What the verdict means: for your caller, not for you

You do not log anything and you do not edit anything. Close with a **disposition** the caller acts on.

- **`NOT SUPPORTED` or `REFUTED`**: not reported as a win. It should still be recorded in the
  campaign's `STRATEGY.md` (and, if it has a mechanism, the wiki): regressions, no-ops and failed
  results are the highest-value entries because they stop the next agent repeating the design. Say
  which numbers the entry should carry: the corrected delta, not the claimed one.
- **`PLAUSIBLE-UNCONFIRMED` maps to `provisional`, never `accepted`.** Name the minimum sufficient
  experiment: the specific design, with an n, that would settle it.
- **A clean review is not a correctness check.** It cannot tell you a kernel emits the right tokens.
  With no named correctness run, the work stays *unverified* however good the review was.
