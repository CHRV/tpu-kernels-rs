#!/usr/bin/env python3
"""Roofline of a block of ops on a TPU: fixed arithmetic, ops supplied as data.

    python3 op_roofline.py ops.json                 # table for the config
    python3 op_roofline.py ops.json --executions 3  # add 3 PJRT executions (~110 us each)
    python3 op_roofline.py ops.json --json          # machine-readable
    python3 op_roofline.py --selftest

Why a script: an agent transcribes shapes reliably and derives cost unreliably (the original suite
measured prefill anchors from 19 ms to 2.4e6 ms for the same inputs). The arithmetic lives here and a
config holds only data.

The model, per op:  time = max(HBM bytes / HBM bandwidth, FLOPs / peak of the unit)
Two floors for the whole block (`write-tpu-kernels` Step 2.1):

  F1  today's decomposition: every op's tensors are read and written, intermediates included,
      and the ops run one after the other:  sum over ops of max(memory, compute).
  F2  full fusion: only `external` tensors move,
      max(total external bytes / BW, total compute time).

Everything printed is [modelled]. Chip numbers are [spec] (Google Cloud datasheet), not measured here,
except the per-execution cost (about 110 us, reference/README.md). The VPU rate and the padding rule
below are [assumed]: check them against one measured kernel before relying on a VPU-bound or thin-matmul
verdict.

Config format (JSON):

  {"chip": "v5e",
   "ops": [
     {"name": "q_proj", "kind": "matmul", "m": 16, "k": 2048, "n": 6144, "dtype": "bf16",
      "count": 1, "precision": "default",
      "tensors": [{"name": "w", "bytes": 25165824, "role": "external"},
                  {"name": "x", "bytes": 65536, "role": "external"},
                  {"name": "q", "bytes": 196608, "role": "intermediate"}]},
     {"name": "norm", "kind": "vpu", "flops": 1000000,
      "tensors": [{"name": "q", "bytes": 196608, "role": "intermediate"},
                  {"name": "out", "bytes": 196608, "role": "external"}]}]}

  kind      matmul (m, k, n, dtype, count, precision) | vpu (flops) | copy (no flops)
  dtype     bf16 | int8 | f32          f32 matmuls run as several bf16 passes (see PASSES)
  precision default | high | highest   (Pallas Precision / Kiln ContractPrecision: 1, 3 or 6 passes
                                         for f32 operands; ignored for bf16 and int8)
  role      external: read from or written to a place outside the block (weights, inputs, outputs,
            caches). intermediate: produced by one op of the block and read by another; list it in
            BOTH ops (written by the producer, read by the consumer).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

# [spec] v5e, Google Cloud datasheet. mxu is the systolic array edge; contractions pad to it.
CHIPS = {
    "v5e": {
        "bf16_flops": 197e12,
        "int8_ops": 394e12,
        "hbm_bw": 819e9,  # about 820 GB/s: "3.8 GB of weights take 4.6 ms" in AGENTS.md
        "mxu": 128,
        "sublane": 8,
        "vmem_bytes": 128 * 1024 * 1024,
        # [assumed] The original suite's VPU is 1/16 of the MXU rate; not measured on a v5e here.
        "vpu_flops": 197e12 / 16,
    },
}
# [measured: reference/README.md] a PJRT execution costs about 110 us on its own.
EXECUTION_S = 110e-6
PASSES = {"default": 1, "high": 3, "highest": 6}
BYTES = {"bf16": 2, "int8": 1, "f32": 4}


def pad(n: int, to: int) -> int:
    return -(-n // to) * to


@dataclass
class OpResult:
    name: str
    kind: str
    flops_useful: float
    flops_padded: float
    bytes_all: float
    bytes_external: float
    t_compute: float
    t_memory: float
    unit: str
    notes: list[str] = field(default_factory=list)

    @property
    def t_op(self) -> float:
        return max(self.t_compute, self.t_memory)

    @property
    def binds(self) -> str:
        return "memory" if self.t_memory >= self.t_compute else f"compute ({self.unit})"


def price(op: dict, chip: dict) -> OpResult:
    kind = op["kind"]
    notes: list[str] = []
    tensors = op.get("tensors", [])
    b_all = float(sum(t["bytes"] for t in tensors))
    b_ext = float(sum(t["bytes"] for t in tensors if t.get("role", "external") == "external"))
    if kind == "matmul":
        m, k, n = op["m"], op["k"], op["n"]
        count = op.get("count", 1)
        dtype = op.get("dtype", "bf16")
        passes = PASSES[op.get("precision", "default")] if dtype == "f32" else 1
        useful = 2.0 * m * k * n * count
        # [assumed] The weight tile held in the MXU is mxu x mxu (contraction x output columns) and
        # rows stream through in sublane groups, so k and n pad to the MXU edge and m to the sublane.
        padded = 2.0 * pad(m, chip["sublane"]) * pad(k, chip["mxu"]) * pad(n, chip["mxu"]) * count
        padded *= passes
        peak = chip["int8_ops"] if dtype == "int8" else chip["bf16_flops"]
        if padded > 2 * useful * passes:
            notes.append(f"padding: {padded / passes / useful:.1f}x the useful FLOPs")
        return OpResult(op["name"], kind, useful * passes, padded, b_all, b_ext,
                        padded / peak, b_all / chip["hbm_bw"], "MXU", notes)
    if kind == "vpu":
        flops = float(op["flops"])
        notes.append("VPU rate is [assumed]")
        return OpResult(op["name"], kind, flops, flops, b_all, b_ext,
                        flops / chip["vpu_flops"], b_all / chip["hbm_bw"], "VPU", notes)
    if kind == "copy":
        return OpResult(op["name"], kind, 0.0, 0.0, b_all, b_ext, 0.0, b_all / chip["hbm_bw"], "DMA", notes)
    raise ValueError(f"op {op.get('name')!r}: unknown kind {kind!r}")


def analyse(config: dict, executions: int = 0) -> dict:
    chip = dict(CHIPS[config.get("chip", "v5e")])
    for key in ("bf16_flops", "int8_ops", "hbm_bw", "vpu_flops"):
        if key in config.get("override", {}):
            chip[key] = float(config["override"][key])
    results = [price(op, chip) for op in config["ops"]]
    f1 = sum(r.t_op for r in results)
    ext_bytes = sum(r.bytes_external for r in results)
    # F2: the unit of compute is whichever the op uses; units run concurrently only if the
    # block says so, so the conservative F2 sums the per-unit compute times.
    f2_compute = sum(r.t_compute for r in results)
    f2 = max(ext_bytes / chip["hbm_bw"], f2_compute)
    extra = executions * EXECUTION_S
    return {
        "chip": config.get("chip", "v5e"),
        "ops": [r.__dict__ | {"t_op": r.t_op, "binds": r.binds} for r in results],
        "F1_s": f1,
        "F2_s": f2,
        "executions_s": extra,
        "F1_total_s": f1 + extra,
        "F2_total_s": f2 + extra,
        "fusion_prize_s": f1 - f2,
        "origin": "[modelled]",
    }


def table(report: dict) -> str:
    us = lambda s: f"{s * 1e6:10.2f}"
    lines = [
        f"chip {report['chip']}   every number is {report['origin']}",
        f"{'op':<24}{'kind':<8}{'binds':<14}{'compute us':>11}{'memory us':>11}{'op us':>11}  notes",
    ]
    for r in report["ops"]:
        lines.append(
            f"{r['name']:<24}{r['kind']:<8}{r['binds']:<14}{us(r['t_compute'])}{us(r['t_memory'])}"
            f"{us(r['t_op'])}  {'; '.join(r['notes'])}"
        )
    lines += [
        "",
        f"F1 (today's decomposition)  {report['F1_s'] * 1e6:12.2f} us",
        f"F2 (full fusion, if legal)  {report['F2_s'] * 1e6:12.2f} us",
        f"fusion prize F1 - F2        {report['fusion_prize_s'] * 1e6:12.2f} us",
    ]
    if report["executions_s"]:
        lines.append(f"+ executions                {report['executions_s'] * 1e6:12.2f} us "
                     f"(F1 {report['F1_total_s'] * 1e6:.2f}, F2 {report['F2_total_s'] * 1e6:.2f})")
    return "\n".join(lines)


def selftest() -> None:
    chip = CHIPS["v5e"]
    # 3.8 GB of weights streamed once: AGENTS.md says 4.6 ms at 820 GB/s.
    r = analyse({"ops": [{"name": "weights", "kind": "copy",
                          "tensors": [{"name": "w", "bytes": 3.8e9, "role": "external"}]}]})
    assert abs(r["F1_s"] - 3.8e9 / chip["hbm_bw"]) < 1e-12 and 4.5e-3 < r["F1_s"] < 4.8e-3, r["F1_s"]
    # A 128^3 bf16 matmul: 2 * 128^3 FLOPs, no padding.
    r = analyse({"ops": [{"name": "mm", "kind": "matmul", "m": 128, "k": 128, "n": 128}]})
    assert abs(r["F1_s"] - 2 * 128**3 / chip["bf16_flops"]) < 1e-15
    # A reduction over 32 heads is a matmul and pads to 128: 4x the useful FLOPs (k=32 -> 128).
    r = analyse({"ops": [{"name": "thin", "kind": "matmul", "m": 128, "k": 32, "n": 128}]})
    assert abs(r["ops"][0]["flops_padded"] / (2 * 128 * 32 * 128) - 4.0) < 1e-9
    assert r["ops"][0]["notes"], "padding of 4x must be reported"
    # F2 drops intermediates: written once, read once = 2 * 1 MB saved.
    mid = 1_000_000
    cfg = {"ops": [
        {"name": "a", "kind": "copy", "tensors": [{"name": "i", "bytes": 1000, "role": "external"},
                                                  {"name": "t", "bytes": mid, "role": "intermediate"}]},
        {"name": "b", "kind": "copy", "tensors": [{"name": "t", "bytes": mid, "role": "intermediate"},
                                                  {"name": "o", "bytes": 1000, "role": "external"}]}]}
    r = analyse(cfg)
    assert abs((r["F1_s"] - r["F2_s"]) - 2 * mid / chip["hbm_bw"]) < 1e-12
    # f32 at highest precision is six bf16 passes.
    a = analyse({"ops": [{"name": "m", "kind": "matmul", "m": 128, "k": 128, "n": 128, "dtype": "f32",
                          "precision": "highest"}]})["F1_s"]
    b = analyse({"ops": [{"name": "m", "kind": "matmul", "m": 128, "k": 128, "n": 128}]})["F1_s"]
    assert abs(a / b - 6.0) < 1e-9
    print("selftest ok")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--executions", type=int, default=0, help="PJRT executions to add (~110 us each)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return 0
    if not args.config:
        ap.error("a config file is required")
    with open(args.config) as f:
        config = json.load(f)
    report = analyse(config, args.executions)
    print(json.dumps(report, indent=2) if args.json else table(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
