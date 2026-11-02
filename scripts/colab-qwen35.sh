#!/usr/bin/env bash
# Prepares a Colab session for Qwen3.5-2B: downloads the checkpoint to
# /content/Qwen3.5-2B (once per VM) and uploads tools/qwen35 to
# /content/qwen35-tools.
#
#   scripts/colab-qwen35.sh [session] [repo] [dir]
#
# `repo` (default Qwen/Qwen3.5-2B) and `dir` (default /content/Qwen3.5-2B)
# fetch another checkpoint, e.g. J-Fraudster/Qwen3.5-2B-W4A16-AutoRound to
# /content/Qwen3.5-2B-int4 for the int4 weights.
#
# Then run the examples with scripts/colab-run-example.sh, e.g.
#   scripts/colab-run-example.sh tpu qwen35 generate "/content/Qwen3.5-2B 'Hello' --tokens 32"
# and the reference (on the VM's CPU, after the Rust runs: the TPU takes one
# process at a time) with
#   colab exec -s tpu -f tools/qwen35/run_reference.py
set -euo pipefail

session="${1:-tpu}"
repo="${2:-Qwen/Qwen3.5-2B}"
dir="${3:-/content/Qwen3.5-2B}"
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cat >"$work/get.py" <<PY
import os
from huggingface_hub import snapshot_download

path = snapshot_download("$repo", local_dir="$dir")
print("checkpoint in", path, sorted(os.listdir(path)))
PY
colab exec -s "$session" -f "$work/get.py" --timeout 1800
tar -C "$root/tools" -czf "$work/tools.tgz" qwen35
colab upload -s "$session" "$work/tools.tgz" /content/qwen35-tools.tgz
cat >"$work/untar.py" <<'PY'
import subprocess
subprocess.run(["bash", "-lc", "mkdir -p /content/qwen35-tools && tar -xzf /content/qwen35-tools.tgz -C /content/qwen35-tools"], check=True)
print("tools in /content/qwen35-tools/qwen35")
PY
colab exec -s "$session" -f "$work/untar.py" --timeout 120
