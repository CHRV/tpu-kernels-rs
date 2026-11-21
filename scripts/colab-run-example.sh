#!/usr/bin/env bash
# Builds and runs examples of the workspace on a Colab TPU session.
#
#   scripts/colab-run-example.sh [session] [package] [examples] [args]
#
# Defaults: session `tpu`, package `tpu-runtime`, every example of the
# package. `examples` is a space-separated list, e.g. "matmul dma"; `args`
# is passed to each of them as the words of a shell command on the VM (quote
# inside it as in a shell: "DIR 'Hello there' --tokens 32").
# The session must already exist (`colab new --tpu v5e1 -s tpu`). Sources are
# uploaded as a tarball, Rust is installed on the VM if missing, the libtpu.so
# of libtpu.lock is fetched and checked by scripts/libtpu-fetch.sh into
# /content/libtpu (once per session), and every example runs against it with
# TPU_LIBTPU_POLICY=strict. LIBTPU_VERSION=X runs another release of the lock
# instead (policy warn, for a canary). RUN_ENV is prepended to each example's
# command, e.g. RUN_ENV="TPU_LIBTPU_VERBOSE=1 TPU_XLA_OPTIONS=xla_tpu_autofdo=false".
# The build directory (/content/tpu-target) survives between runs of a session.
#
# Exits non-zero unless the build and every example succeed. `colab exec`
# exits 0 even when the code it runs raises, so the line run.py prints last,
# once everything passed, is what decides.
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
sh("rm -rf /content/tpu-src && mkdir -p /content/tpu-src && "
   "tar -xzf /content/tpu-src.tgz -C /content/tpu-src")
# The release of libtpu.lock (its pin unless LIBTPU_VERSION), checked by hash.
sh("cd /content/tpu-src && bash scripts/libtpu-fetch.sh "
   f"{shlex.quote(version)} /content/libtpu")
policy = "warn" if version else "strict"
libtpu = (f"env -u TPU_LIBRARY_PATH TPU_LIBTPU_HOME=/content/libtpu TPU_LIBTPU_POLICY={policy} "
          + (f"TPU_LIBTPU_VERSION={shlex.quote(version)} " if version else ""))
names = examples.split() or sorted(
    os.path.splitext(f)[0] for f in os.listdir(f"/content/tpu-src/crates/{package}/examples")
    if f.endswith(".rs"))
sh("cd /content/tpu-src && CARGO_TARGET_DIR=/content/tpu-target ~/.cargo/bin/cargo build -q "
   f"--release -p {shlex.quote(package)} --examples")
failed = []
for name in names:
    try:
        sh(f"cd /content/tpu-src && {libtpu}TPU_STDERR_LOG_LEVEL=3 {run_env} "
           f"/content/tpu-target/release/examples/{shlex.quote(name)} {args}")
    except SystemExit:
        failed.append(name)
if failed:
    raise SystemExit("FAILED: " + " ".join(failed))
print(PASSED, flush=True)
EOF

colab upload -s "$session" "$work/src.tgz" /content/tpu-src.tgz
colab exec -s "$session" -f "$work/run.py" --timeout "${COLAB_TIMEOUT:-900}" 2>&1 | tee "$work/log"
if ! grep -qxF "$passed" "$work/log"; then
  echo "colab-run-example.sh: failed (the run did not print '$passed')" >&2
  exit 1
fi
