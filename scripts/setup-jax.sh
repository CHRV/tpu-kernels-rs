#!/usr/bin/env bash
# Creates .venv-jax with the CPU build of JAX used by tools/mosaic. No TPU is
# needed: jaxlib ships the Mosaic `tpu` dialect, its verifier and serde pass,
# and JAX can lower Pallas kernels for TPU on a CPU-only machine.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
python3 -m venv "$root/.venv-jax"
"$root/.venv-jax/bin/pip" install -q -r "$root/tools/mosaic/requirements.txt"
# requirements.txt and libtpu.lock name the same jax (a tpu-libtpu test checks it).
want="$(sed -n 's/^jax *= *"\([^"]*\)".*/\1/p' "$root/libtpu.lock")"
"$root/.venv-jax/bin/python" -I -c "
import sys, jax
print('jax', jax.__version__)
if jax.__version__ != sys.argv[1]:
    sys.exit(f'jax {jax.__version__} installed, libtpu.lock pins {sys.argv[1]}')
" "$want"
