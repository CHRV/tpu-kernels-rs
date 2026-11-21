#!/usr/bin/env bash
# Verify the tpu-kiln examples with the real Mosaic dialect, without a TPU.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
python="$root/.venv-jax/bin/python"
[[ -x "$python" ]] || { echo "run scripts/setup-jax.sh first" >&2; exit 2; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$root"
for name in vmem dma integers convert mxu; do
    flags=()
    [[ "$name" == vmem ]] || flags=("--$name")
    cargo run -q -p tpu-kiln --example kiln -- "${flags[@]}" >"$work/kiln_$name.mlir"
done
for name in layers loops branches while match chunks helpers; do
    cargo run -q -p tpu-kiln --example kiln_tour -- "$name" >"$work/kiln_tour_$name.mlir"
done
"$python" -I tools/mosaic/check.py "$work"/*.mlir
