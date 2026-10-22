#!/usr/bin/env bash
# Creates .venv-jax with the CPU build of JAX used by tools/mosaic. No TPU is
# needed: jaxlib ships the Mosaic `tpu` dialect, its verifier and serde pass,
# and JAX can lower Pallas kernels for TPU on a CPU-only machine.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
python3 -m venv "$root/.venv-jax"
"$root/.venv-jax/bin/pip" install -q -r "$root/tools/mosaic/requirements.txt"
"$root/.venv-jax/bin/python" -I -c "import jax; print('jax', jax.__version__)"
