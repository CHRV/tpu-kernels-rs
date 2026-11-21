#!/usr/bin/env bash
# Fetches the libtpu.so of a release of libtpu.lock into the cache that
# tpu-libtpu (Runtime::from_env) looks in, and prints its path:
#
#   scripts/libtpu-fetch.sh [VERSION] [CACHE_DIR]
#
# VERSION defaults to the lock's pin. CACHE_DIR defaults to $TPU_LIBTPU_HOME,
# else $XDG_CACHE_HOME/tpu-rs, else ~/.cache/tpu-rs; the file goes to
# CACHE_DIR/libtpu/VERSION/libtpu.so. The wheel named by the lock is
# downloaded (curl) and checked against its sha256, its libtpu/libtpu.so is
# extracted (unzip -p) and checked against the lock's, and the hash file
# libtpu.so.sha256 (`<sha256> <size> <mtime seconds>`) is written next to it
# so that the runtime need not hash the file on every start. A copy already
# there with its hash file is kept. Needs curl, sha256sum, GNU stat and unzip
# (else python3's zipfile, only to extract);
# the wheel (130 to 210 MB) and the .so (450 to 630 MB) are on disk together
# for a moment.
#
# Nothing in Rust calls this: libraries and build scripts never download.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
lock="$root/libtpu.lock"

pinned="$(sed -n 's/^pinned *= *"\([^"]*\)".*/\1/p' "$lock")"
version="${1:-$pinned}"
if [[ -n "${2:-}" ]]; then
  cache="$2"
elif [[ -n "${TPU_LIBTPU_HOME:-}" ]]; then
  cache="$TPU_LIBTPU_HOME"
elif [[ -n "${XDG_CACHE_HOME:-}" ]]; then
  cache="$XDG_CACHE_HOME/tpu-rs"
else
  cache="$HOME/.cache/tpu-rs"
fi

# The value of `key` in the [[release]] of $version (every row starts with
# its version).
field() {
  awk -v want="$version" -v key="$1" '
    /^\[\[release\]\]/ { current = ""; next }
    {
      split($0, kv, "=")
      k = kv[1]; gsub(/[ \t]/, "", k)
      v = substr($0, index($0, "=") + 1)
      sub(/^[ \t]*/, "", v); sub(/[ \t]*$/, "", v); gsub(/"/, "", v)
    }
    k == "version" { current = v }
    current == want && k == key { print v; exit }
  ' "$lock"
}

sha256() { sha256sum "$1" | cut -d' ' -f1; }

# Writes member $2 of zip $1 to stdout.
extract() {
  if command -v unzip >/dev/null; then
    unzip -p "$1" "$2"
  else
    python3 -I -c 'import shutil, sys, zipfile
shutil.copyfileobj(zipfile.ZipFile(sys.argv[1]).open(sys.argv[2]), sys.stdout.buffer)' "$1" "$2"
  fi
}

wheel="$(field wheel)"
wheel_sha256="$(field wheel_sha256)"
so_sha256="$(field so_sha256)"
if [[ -z "$so_sha256" ]]; then
  known="$(sed -n 's/^version *= *"\([^"]*\)".*/\1/p' "$lock" | tr '\n' ' ')"
  echo "libtpu $version is not in libtpu.lock (known: $known)" >&2
  exit 1
fi
if [[ -z "$wheel" || -z "$wheel_sha256" ]]; then
  echo "libtpu.lock gives no wheel for libtpu $version" >&2
  exit 1
fi

dir="$cache/libtpu/$version"
target="$dir/libtpu.so"
if [[ -f "$target" && -f "$dir/libtpu.so.sha256" ]] &&
  [[ "$(cut -d' ' -f1 "$dir/libtpu.so.sha256")" == "$so_sha256" ]]; then
  echo "$target"
  exit 0
fi

mkdir -p "$dir"
# On the same file system as the target, so that the final moves are atomic.
work="$(mktemp -d "$dir/.fetch.XXXXXX")"
trap 'rm -rf "$work"' EXIT

echo "fetching libtpu $version: $wheel" >&2
curl -fL --retry 3 --silent --show-error -o "$work/wheel.whl" "$wheel"
got="$(sha256 "$work/wheel.whl")"
if [[ "$got" != "$wheel_sha256" ]]; then
  echo "wheel sha256 $got, libtpu.lock says $wheel_sha256" >&2
  exit 1
fi
extract "$work/wheel.whl" libtpu/libtpu.so >"$work/libtpu.so"
rm "$work/wheel.whl"
got="$(sha256 "$work/libtpu.so")"
if [[ "$got" != "$so_sha256" ]]; then
  echo "libtpu.so sha256 $got, libtpu.lock says $so_sha256" >&2
  exit 1
fi
chmod 0755 "$work/libtpu.so"
mv -f "$work/libtpu.so" "$target"
echo "$so_sha256 $(stat -c %s "$target") $(stat -c %Y "$target")" >"$work/hash"
mv -f "$work/hash" "$dir/libtpu.so.sha256"
echo "$target"
