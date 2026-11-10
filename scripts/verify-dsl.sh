#!/usr/bin/env bash
# Verify the tpu-kiln and typed/legacy DSL examples with the real Mosaic dialect, without a TPU.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
python="$root/.venv-jax/bin/python"
[[ -x "$python" ]] || { echo "run scripts/setup-jax.sh first" >&2; exit 2; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$root"
for name in vmem hbm loop mxu literal control; do
    flags=()
    [[ "$name" == vmem ]] || flags=("--$name")
    cargo run -q -p tpu-dsl --example tpu_dsl -- "${flags[@]}" >"$work/typed_$name.mlir"
done
for name in vmem dma integers convert mxu; do
    flags=()
    [[ "$name" == vmem ]] || flags=("--$name")
    cargo run -q -p tpu-kiln --example kiln -- "${flags[@]}" >"$work/kiln_$name.mlir"
done
for name in layers loops branches while match chunks helpers; do
    cargo run -q -p tpu-kiln --example kiln_tour -- "$name" >"$work/kiln_tour_$name.mlir"
done
cargo run -q -p tpu-dsl --example kernels -- --emit-mosaic >"$work/legacy_square.mlir"
cargo run -q -p tpu-dsl --example kernels -- matmul --emit-mosaic >"$work/legacy_matmul.mlir"
cargo run -q -p tpu-dsl --example device >"$work/legacy_helpers.mlir"
"$python" -I tools/mosaic/check.py "$work"/*.mlir
