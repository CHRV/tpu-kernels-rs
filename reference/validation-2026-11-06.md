# Colab validation: Qwen3.5-2B, 2026-11-06

The audit fixes were exercised on **one Colab TPU v5e chip**, using only
Qwen/Qwen3.5-2B. No 27B checkpoint was downloaded or loaded, and no
multi-chip execution was attempted. The session was stopped after collecting
the results; Colab confirmed that no session remained active.

The run completed on 2026-11-06 in Africa/Douala
(2026-11-05 23:44 UTC). Kernel tolerances, token IDs and source fingerprints
are in the [machine-readable results](validation-2026-11-06.json).

## Environment

| Component | Version |
| --- | --- |
| Accelerator | Colab v5e1, one chip |
| libtpu / observed PJRT API | 0.0.50 / 0.116 |
| Rust | 1.99.1 |
| Python | 3.13.18 |
| CPU reference | torch 2.14.1+cpu, transformers 5.22.0 |
| Checkpoint revision | 15852e8c16360a2fea060d615a32b45270f8a8fc |

Rust examples ran as separate, sequential processes through PJRT. The
notebook kernel did not initialize JAX on the TPU. Transformers references
ran in CPU subprocesses.

## Results

| Check | Result |
| --- | --- |
| Real checkpoint shapes and tokenizer round trip | Both explicitly enabled tests passed |
| Graph contracts, including foreign values and diverging clones | All 14 tpu-hlo unit tests passed on the VM |
| Native runtime | matmul, bf16_matmul, dma, cache_update, scalar_types, dynamic_scale passed |
| Graph execution and donation | 101 calls of two kernels; outputs and donated cache matched the host |
| Program compilation cache | Three entries; sizes and modification times unchanged on the second process |
| Selected Qwen kernels | All 43 passed their host references, with no missing requested case |
| bf16 generation and model compilation cache | Same 64 + 48 tokens before/after reload; six entries unchanged |
| f32 chunked vs token-by-token prefill | Identical 64 + 48 generated tokens |
| f32 vs Transformers CPU | Identical 64 + 48 generated tokens; first-token top-five logit errors at most 0.005 and 0.009 |
| Continuous batching, four requests of 32 tokens | All four matched their sequential runs |
| Megakernel, four requests of 32 tokens | All four matched their sequential runs |
| Vision, f32, 448×320 image | All 16 generated tokens matched Transformers CPU |

The 43 kernel cases cover embedding, RMSNorm, dense projections, SwiGLU,
DeltaNet recurrence and chunked prefill, attention, argmax and sampling,
vision operations, batching, and int4 projections on synthetic test data.
Their exact names, errors and tolerances are recorded in the JSON report.
This does not validate loading a full int4 checkpoint.

The first bf16 prompt matches the CPU reference for all 64 tokens. The
second agrees for 19 tokens, then diverges at token 20, reproducing the
previously documented near-tie behavior. Cold and warm bf16 runs agree
exactly with each other. The image's first-token top-five logit error is
at most 0.113; the token sequences still agree. Logit comparisons here
cover the printed top-five values, rounded to three decimals, rather than
the entire vocabulary.

The runtime matmul, bf16 matmul, DMA and dynamic-scale cases had zero
reported error. Float scalar math had maximum relative error
2.2411346e-5, within its example's tolerance.

## Observed timings

These are individual validation-run measurements, not a benchmark study.

| Operation | Observed |
| --- | --- |
| Graph compilation, cold / cache load | 246 ms / 4 ms |
| bf16 model loading, cold / warm | 21.8 s / 5.3 s |
| bf16 decoding after first token | About 6.4–6.5 ms/token |
| 364-token bf16 prefill, warm run | 27.7 ms |
| Four-request sequential decode | 142.6 tokens/s |
| Four-slot batched decode | 375.5 tokens/s |
| Four-slot megakernel decode | 402.6 tokens/s; 41.3 s initial compilation |

## Reproducing the scope

Use the runner commands in [AGENTS.md](../AGENTS.md), with a v5e1
session and the 2B checkpoint only. The key example invocations were:

    program
    kernel_check run NAME...
    generate /content/Qwen3.5-2B --prompts tools/qwen35/prompts.txt --max-len 1024
    generate /content/Qwen3.5-2B --prompts tools/qwen35/prompts.txt --max-len 1024 --f32
    generate /content/Qwen3.5-2B --prompts tools/qwen35/prompts.txt --max-len 1024 --f32 --stepwise
    serve /content/Qwen3.5-2B --requests 4 --slots 4 --tokens 32 --max-len 1024 --mega
    generate /content/Qwen3.5-2B 'Describe this image.' --image /content/images/cat_448x320.png --tokens 16 --max-len 1024 --f32

Set TPU_COMPILATION_CACHE_DIR to an initially empty directory and run
program and bf16 generation twice in separate processes to check cache
reuse. Compare both the outputs and the cache files' sizes/modification
times. Run tools/qwen35/reference.py and reference_image.py with
the same checkpoint, prompts and token counts on the CPU.

## Follow-up and limits

Rust 1.99 deprecated AtomicU64::fetch_update. Graph value identities now
use a checked compare_exchange_weak loop, retaining Rust 1.91 compatibility.
The corrected graph code was rebuilt and tested before the TPU runs.

After the hardware run, Clippy 1.99 also requested replacing the host-array
byte iterator's chunks_exact plus array copy with
`as_chunks::<N>().0.iter().copied()`. This equivalent
iteration cleanup was checked with CPU tests and strict Clippy, and was not
rerun on TPU.

The later [GSM8K benchmark](gsm8k-2026-11-06.md) includes this cleanup in
its hardware-tested snapshot.

libtpu emitted a file-backed transparent-huge-page alignment diagnostic
during several model processes. Those processes exited successfully and
passed the numerical comparisons; this diagnostic was not repaired here.

This run does not validate the 27B model, multiple chips, full int4
checkpoint loading, speculative decoding, video, or long-running serving.
The multi-chip paths still need a v5e-8 validation.
