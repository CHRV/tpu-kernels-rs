#!/usr/bin/env bash
# Emits the Mosaic module of every tpu-runtime example, and of every qwen35
# kernel (`kernel_check emit`), and verifies them with
# jaxlib (tools/mosaic/check.py). Needs .venv-jax (scripts/setup-jax.sh); no
# TPU. Running on a TPU is scripts/colab-run-example.sh.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
python="$root/.venv-jax/bin/python"
[[ -x "$python" ]] || { echo "run scripts/setup-jax.sh first" >&2; exit 2; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

cd "$root"
cargo build -q -p tpu-runtime --examples
status=0
for path in crates/tpu-runtime/examples/*.rs; do
  name="$(basename "$path" .rs)"
  "target/debug/examples/$name" --emit-mosaic >"$work/$name.mlir"
  "$python" -I tools/mosaic/check.py "$work/$name.mlir" | sed "s|$work/||" || status=1
done

cargo build -q -p qwen35 --examples
mkdir -p "$work/qwen35"
target/debug/examples/kernel_check emit "$work/qwen35"
for path in "$work"/qwen35/*.mlir; do
  "$python" -I tools/mosaic/check.py "$path" | sed "s|$work/||" || status=1
done
exit $status
