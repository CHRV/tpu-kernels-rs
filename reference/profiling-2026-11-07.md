# TPU kernel profiling, 2026-11-07

## Method

Colab TPU v5e, single chip, libtpu 0.0.50, XProf 2.24.2, Qwen3.5-2B BF16;
four requests, four slots,
`max_len=1024`. A separate unprofiled run used up to 64 generated tokens per
request. The profile captures start after prompt admission and the first
batched decode step, and include three decode steps (one for the detailed
instrumentation). They use the original checkpoint and the Rust/PJRT runtime.
Only one run per configuration was collected; these are not confidence
intervals. All four profiled completions matched their sequential counterparts.

OpenXLA's [custom call profiling guide](https://openxla.org/xprof/custom_call_profiling)
documents the LLO debug and instrumented flags and warns about trace-buffer
overflow, overhead, interpolated instruction timing, and unavailable cost
models for custom calls. TorchTPU's [profiler plugin](https://github.com/google-pytorch/torch_tpu/blob/main/csrc/internal/profiler/tpu_profiler_plugin.cc)
synchronizes the TPU before collection and uses an XSpace profiler session.
Here each `Server::step` obtains host token results before capture is stopped.

## Results

- Unprofiled, 4 requests x 64 tokens: 256 tokens in 538 ms, including prompt
  admission, 475.7 tokens/s. First-token latency median 68 ms, maximum 93 ms.
  After the first step: 62 steps, 6.855 ms/step host elapsed. The latter is an
  arithmetic mean, includes per-step host work, and excludes prompt admission.
- Default trace, 3 warmed decode steps: XProf `get_kernel_stats` reports 3 calls,
  mean **5.960114 ms** device duration per `decode_step`.
- LLO metadata, 3 steps: 5.960597 ms/call. This trace is 70,774,660 bytes.
  End-to-end serve time is affected by trace collection and file writing and
  must not be compared to the unprofiled throughput.
- Detailed instrumented trace, 1 step: 5.966910 ms/call, with runtime
  synchronization and instruction traces, size 469,745,085 bytes. XProf
  reported the outer call. This one instrumented sample is not a precise
  estimate of normal latency; trace completeness and event loss need further
  investigation.
- The detailed trace was analyzed on Colab, but its 121 MB compressed
  download did not complete. The Colab session was stopped; that particular
  detailed trace must be captured again. The baseline and LLO metadata traces
  were downloaded to `/tmp/mega-baseline.xplane.pb.gz` and
  `/tmp/mega-llo.xplane.pb.gz` respectively.
- Small `profile_double` kernel, 10 instrumented calls: XProf reports a mean
  0.8067 microseconds per device call. Static LLO has 72 instructions, including
  16 vector loads, 16 adds, 16 stores, and DMA setup/wait operations. These are
  compiled instruction counts, not a timing decomposition.

XProf `get_llo_analysis` returned `success: true`. The static LLO analysis of
`decode_step_module` reports 859,414 compiled instructions, including 545,115
classified as VALU, 227,134 load/store, 44,656 MXU, 27,588 XLU, 11,933 SALU,
964 DMA and 497 synchronization. These are not dynamic execution counts,
utilization percentages, cycle totals, or exclusive time shares. The recorded
source map for this kernel is empty, so this analysis does not assign time to
DeltaNet, attention, or MLP. Runtime trace shows sync waits, vector load/store,
SALU, VALU, XLU, EUP and four MXU tracks. Track durations may overlap and
instruction timings can be interpolated; they must not be summed to infer
exclusive execution time or HBM bandwidth. No v7-only periodic hardware
counters were captured.

During capture, XProf output for `get_kernel_stats` reported the expected 3,
3 and 1 outer events in baseline, LLO metadata and detailed modes. This does
not by itself prove that all intra-kernel events were retained.

## Reproduction

Run `serve ... --mega-only --profile-mega TRACE --profile-steps 3` for the
normal profile. Set `LIBTPU_INIT_ARGS` before the process loads libtpu to
`--xla_xprof_register_llo_debug_info=true` for LLO metadata. For the detailed
one-step run also include `--xla_xprof_enable_custom_call_tracing=true` and
pass `--profile-steps 1 --profile-compute`. Verify the installed libtpu supports
these flags before using them: unknown flags may abort the process. Do not
reuse executable caches across compiler flag configurations. Use `xprof >=
2.24.0` and put each trace at `plugins/profile/RUN/HOST.xplane.pb` under its
own log directory; run `xprof get_kernel_stats DIR` and `xprof get_llo_analysis
DIR`. These flags are costly and not suitable for production latency claims.

## Second detailed capture, analyzed on Colab

A second v5e run used four BF16 requests, 16 generated tokens each and the same
one-step detailed capture after warmup. The 472,151,920-byte trace was analyzed
on the VM; it was not downloaded. All four completions matched the sequential
runs. The XLA module event lasted 5.96686 ms in this instrumented sample. The
trace collection itself dominated the serving wall time, so that wall time is
not a throughput benchmark.

The Tensor Core Sync Flag track contained 731 `SyncWait:52` events and 770
`SyncWait:53` events. Their interval unions were respectively 1.39678 ms and
1.45379 ms; these two sets did not overlap each other, for 2.85057 ms combined
on this track. The union of recorded MXU0 instruction intervals was 1.34411 ms,
and intersected the combined sync intervals for 0.00306 ms. Both device lines
had the same implicit zero line timestamp. These are intersections of recorded
trace intervals, not hardware occupancy or a measurement of all TPU units:
interpolated instruction times, missing events, and other simultaneous units
prevent treating this as exclusive idle time. The numeric sync flags were not
mapped to source operations, so these observations do not establish the cause
of the waits or assign them to weight DMA, attention or DeltaNet.

The recorded instruction tracks also contained 1,918,912 `vld` events and
2,298,448 vector arithmetic events; these are trace event counts, not proof of
complete coverage, HBM bytes, or time shares. Candidate investigations are
streaming and synchronization around `chunk_stream` and the slot-wise DeltaNet
and attention paths, followed by controlled variants and uninstrumented timing.
