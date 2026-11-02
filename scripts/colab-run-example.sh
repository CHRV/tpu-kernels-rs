#!/usr/bin/env bash
# Builds and runs examples of the workspace on a Colab TPU session.
#
#   scripts/colab-run-example.sh [session] [package] [examples] [args]
#
# Defaults: session `tpu`, package `tpu-runtime`, every example of the
# package. `examples` is a space-separated list, e.g. "matmul dma"; `args`
# is passed to each of them.
# The session must already exist (`colab new --tpu v5e1 -s tpu`). Sources are
# uploaded as a tarball, Rust is installed on the VM if missing, and the
# example runs with TPU_LIBRARY_PATH pointing at the VM's libtpu.so. The build
# directory (/content/tpu-target) survives between runs of a session.
#
# The TPU accepts one process at a time: do not import jax in the session's
# Jupyter kernel before running this (or `colab restart-kernel` first).
# COLAB_TIMEOUT (seconds, default 900) bounds the whole run.
set -euo pipefail

session="${1:-tpu}"
package="${2:-tpu-runtime}"
examples="${3:-}"
args="${4:-}"
root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

tar -C "$root" -czf "$work/src.tgz" \
  --exclude=target --exclude=.git \
  Cargo.toml Cargo.lock rustfmt.toml clippy.toml crates reference

cat >"$work/run.py" <<EOF
import glob, os, subprocess, sys

def sh(cmd):
    print("\$ " + cmd, flush=True)
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-6000:], sep="", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed with exit code {r.returncode}")

libs = glob.glob("/usr/local/lib/python3*/dist-packages/libtpu/libtpu.so")
if not libs:
    raise SystemExit("libtpu.so not found on the VM")
sh("command -v cargo || ~/.cargo/bin/cargo --version || "
   "(curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal)")
sh("rm -rf /content/tpu-src && mkdir -p /content/tpu-src && "
   "tar -xzf /content/tpu-src.tgz -C /content/tpu-src")
names = "$examples".split() or sorted(
    os.path.splitext(f)[0] for f in os.listdir("/content/tpu-src/crates/$package/examples")
    if f.endswith(".rs"))
sh("cd /content/tpu-src && CARGO_TARGET_DIR=/content/tpu-target ~/.cargo/bin/cargo build -q --release -p $package --examples")
failed = []
for name in names:
    try:
        sh(f"cd /content/tpu-src && TPU_LIBRARY_PATH={libs[0]} TPU_STDERR_LOG_LEVEL=3 "
           f"/content/tpu-target/release/examples/{name} $args")
    except SystemExit:
        failed.append(name)
print("FAILED: " + " ".join(failed) if failed else "all examples passed")
EOF

colab upload -s "$session" "$work/src.tgz" /content/tpu-src.tgz
colab exec -s "$session" -f "$work/run.py" --timeout "${COLAB_TIMEOUT:-900}"
