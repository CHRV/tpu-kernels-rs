#!/usr/bin/env bash
# Emits the Mosaic module of every tpu-runtime example, and of every qwen35
# kernel (`kernel_check emit`), and verifies them with
# jaxlib (tools/mosaic/check.py); programs that chain kernels (`--emit-hlo`)
# go through tools/mosaic/check_hlo.py. Needs .venv-jax (scripts/setup-jax.sh); no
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
  # Examples that chain kernels also print their StableHLO program.
  if grep -q -- '--emit-hlo' "$path"; then
    "target/debug/examples/$name" --emit-hlo >"$work/$name.hlo.mlir"
    "$python" -I tools/mosaic/check_hlo.py "$work/$name.hlo.mlir" | sed "s|$work/||" || status=1
  fi
done

bash scripts/verify-kiln.sh || status=1

cargo build -q -p qwen35 --examples
# RAM-backed KV scatter has no model/checkpoint dependency.
for precision in bf16 f32; do
  flags=()
  [[ "$precision" == f32 ]] && flags=(--f32)
  target/debug/examples/hisparse_check --emit-mosaic "${flags[@]}" >"$work/kv_scatter_$precision.mlir"
  "$python" -I tools/mosaic/check.py "$work/kv_scatter_$precision.mlir" | sed "s|$work/||" || status=1
done
mkdir -p "$work/qwen35"
target/debug/examples/kernel_check emit "$work/qwen35"
for path in "$work"/qwen35/*.mlir; do
  "$python" -I tools/mosaic/check.py "$path" | sed "s|$work/||" || status=1
done
# Flash QSA kernels do not require a checkpoint to build or verify.
cargo run -q -p qwen38-flash-next --example qsa_emit -- "$work/flash-qsa"
for path in "$work"/flash-qsa/*.mlir; do
  "$python" -I tools/mosaic/check.py "$path" | sed "s|$work/||" || status=1
done
# The mixture-of-experts kernels and programs.
mkdir -p "$work/moe"
target/debug/examples/moe_check emit "$work/moe"
for path in "$work"/moe/*.mlir; do
  if [[ "$path" == *.hlo.mlir ]]; then
    "$python" -I tools/mosaic/check_hlo.py "$path" | sed "s|$work/||" || status=1
  else
    "$python" -I tools/mosaic/check.py "$path" | sed "s|$work/||" || status=1
  fi
done
# The specs of tpu-ops (no TPU): the kernel of each named shape.
cargo build -q -p tpu-ops --examples
mkdir -p "$work/tpu-ops"
target/debug/examples/ops_check emit "$work/tpu-ops"
for path in "$work"/tpu-ops/*.mlir; do
  "$python" -I tools/mosaic/check.py "$path" | sed "s|$work/||" || status=1
done
# The model's passes: each one program of every kernel of a pass.
mkdir -p "$work/qwen35-passes"
target/debug/examples/kernel_check emit-passes crates/qwen35/tests/data "$work/qwen35-passes"
for path in "$work"/qwen35-passes/*.hlo.mlir; do
  "$python" -I tools/mosaic/check_hlo.py "$path" | sed "s|$work/||" || status=1
done
exit $status
