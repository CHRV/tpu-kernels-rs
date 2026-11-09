# The kernel wiki: read/write protocol

**Read this file before reading or writing anything else in this directory.**

This directory is the only part of `write-tpu-kernels` that survives a campaign. A kernel ships and
its campaign workspace (`target/campaigns/<slug>/`) goes stale; what stays true is what the hardware
and the compiler taught you on the way. Those facts go here, and the next campaign reads them before
it spends a run re-learning them.

## What belongs here

An entry earns its place by being **true of the platform rather than of your block**:

> If someone optimized a completely different kernel next month, would this change what they do?

| belongs | does not belong |
| --- | --- |
| a hardware or libtpu behaviour with a number on it | a result about your kernel |
| an API that does not do what its name says | a bug you fixed in your own code |
| a cost model that a measurement contradicted | a lever that won, without the mechanism that made it win |
| a method rule that stopped a wrong number reaching a report | anything you have not measured or read out of source |

A win with no mechanism is a benchmark result: it goes in the campaign's `final_report.md` and in
`reference/*.md` (dated reports), not here. "H16 was worth −15%" is a result. "A narrow output of
8 lanes came out wrong where 128 lanes was right" is an entry.

## Layout

```
INDEX.md            one row per entry, and a by-stage list
hardware-facts.md   limits and behaviour of the target (v5e, libtpu 0.0.50); read whole at step 1
pallas-to-kiln.md   Pallas / tokamax → tpu-kernel translation table
strategies/         one earned rule per file: STRAT-<AREA>-<nn>-<slug>.md
```

## An entry

```markdown
---
id: STRAT-V5E-01
hardware: v5e            # chip it was measured on; "any" only for a pure method rule
libtpu: 0.0.50           # or "any"
stage: [3, 4]            # steps of the flow where it matters
lever: algorithm | layout | pipelining | method | unit
carry: narrow | unit-wide | general
source: reference/README.md §…, or a campaign log path
---
**Claim**: one sentence.
**Mechanism**: why the silicon or compiler did this.
**Evidence**: the number, with its origin tag.
**Axis / configuration**: required for a null. What it was measured on, and what it does not cover.
```

`carry` is how far you may take it without re-measuring: **narrow** = this unit and shape class;
**unit-wide** = any kernel on that unit and generation; **general** = the mechanism is not specific to
the silicon it was found on.

## Writing

1. Put the raw source (the campaign log, the probe output) under `target/campaigns/<slug>/` first;
   an entry cites a path a reader can open or a section of `reference/README.md`.
2. Add the entry file and one `INDEX.md` row. Update the by-stage list.
3. A refuted entry is edited in place with a dated **Superseded** line, not deleted.
4. Do not commit unless the user asks.
