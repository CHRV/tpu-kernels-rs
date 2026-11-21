#!/usr/bin/env bash
# Builds and runs examples of the workspace on a Kaggle TPU notebook (v5e-8).
#
#   scripts/kaggle-run-example.sh [package] [examples] [args]
#
# Like scripts/colab-run-example.sh, through the notebook's Jupyter proxy
# (tools/kaggle/jupyter.py): JUPYTER_URL or JUPYTER_URL_FILE gives the
# notebook's connect URL, `https://...jupyter-proxy.kaggle.net?token=...`.
# PYTHON names a Python with `websocket-client` (default python3).
#
# Defaults: package `tpu-runtime`, every example of the package. `args` is
# passed to each example as the words of a shell command on the notebook.
# Sources go to /kaggle/tmp/tpu-src, the build to /kaggle/tmp/tpu-target
# (kept between runs), and the examples run against the libtpu.so of
# libtpu.lock, fetched and checked by scripts/libtpu-fetch.sh into
# /kaggle/tmp/libtpu once (the notebook's own libtpu is another release),
# with TPU_LIBTPU_POLICY=strict and compiled programs kept in
# /kaggle/tmp/tpu-cache (TPU_COMPILATION_CACHE_DIR). LIBTPU_VERSION and
# RUN_ENV work as in scripts/colab-run-example.sh.
#
# Exits non-zero unless the build and every example succeed: run.py raises
# on a failure, which makes jupyter.py exit 1, and the line run.py prints
# last, once everything passed, must be in the output.
#
# The TPU accepts one process at a time: do not import jax in the notebook.
# KAGGLE_TIMEOUT (seconds, default 900) bounds the whole run.
set -euo pipefail

package="${1:-tpu-runtime}"
examples="${2:-}"
args="${3:-}"
root="$(cd "$(dirname "$0")/.." && pwd)"
python="${PYTHON:-python3}"
client="$root/tools/kaggle/jupyter.py"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
passed="run-example: all examples passed"

tar -C "$root" -czf "$work/src.tgz" \
  --exclude=target --exclude=.git \
  Cargo.toml Cargo.lock rustfmt.toml clippy.toml libtpu.lock scripts/libtpu-fetch.sh crates reference

# The arguments reach run.py as data (base64), never as Python source.
b64() { printf %s "$1" | base64 | tr -d '\n'; }
printf 'import base64\npackage, examples, args, PASSED, version, run_env = (base64.b64decode(v).decode() for v in "%s %s %s %s %s %s".split(" "))\n' \
  "$(b64 "$package")" "$(b64 "$examples")" "$(b64 "$args")" "$(b64 "$passed")" \
  "$(b64 "${LIBTPU_VERSION:-}")" "$(b64 "${RUN_ENV:-}")" >"$work/run.py"
cat >>"$work/run.py" <<'EOF'
import os, shlex, subprocess

def sh(cmd):
    print("$ " + cmd, flush=True)
    r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-6000:], sep="", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed with exit code {r.returncode}")

sh("command -v cargo || ~/.cargo/bin/cargo --version || "
   "(curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal)")
sh("rm -rf /kaggle/tmp/tpu-src && mkdir -p /kaggle/tmp/tpu-src && "
   "tar -xzf /kaggle/working/tpu-src.tgz -C /kaggle/tmp/tpu-src && rm /kaggle/working/tpu-src.tgz")
# The release of libtpu.lock (its pin unless LIBTPU_VERSION), checked by hash.
sh("cd /kaggle/tmp/tpu-src && bash scripts/libtpu-fetch.sh "
   f"{shlex.quote(version)} /kaggle/tmp/libtpu")
policy = "warn" if version else "strict"
libtpu = (f"env -u TPU_LIBRARY_PATH TPU_LIBTPU_HOME=/kaggle/tmp/libtpu TPU_LIBTPU_POLICY={policy} "
          + (f"TPU_LIBTPU_VERSION={shlex.quote(version)} " if version else ""))
names = examples.split() or sorted(
    os.path.splitext(f)[0] for f in os.listdir(f"/kaggle/tmp/tpu-src/crates/{package}/examples")
    if f.endswith(".rs"))
sh("cd /kaggle/tmp/tpu-src && CARGO_TARGET_DIR=/kaggle/tmp/tpu-target ~/.cargo/bin/cargo build -q "
   f"--release -p {shlex.quote(package)} --examples")
failed = []
for name in names:
    try:
        sh(f"cd /kaggle/tmp/tpu-src && {libtpu}TPU_STDERR_LOG_LEVEL=3 {run_env} "
           f"TPU_COMPILATION_CACHE_DIR=/kaggle/tmp/tpu-cache "
           f"/kaggle/tmp/tpu-target/release/examples/{shlex.quote(name)} {args}")
    except SystemExit:
        failed.append(name)
if failed:
    raise SystemExit("FAILED: " + " ".join(failed))
print(PASSED, flush=True)
EOF

"$python" -I "$client" upload "$work/src.tgz" tpu-src.tgz
"$python" -I "$client" exec -f "$work/run.py" --timeout "${KAGGLE_TIMEOUT:-900}" 2>&1 | tee "$work/log"
if ! grep -qxF "$passed" "$work/log"; then
  echo "kaggle-run-example.sh: failed (the run did not print '$passed')" >&2
  exit 1
fi
