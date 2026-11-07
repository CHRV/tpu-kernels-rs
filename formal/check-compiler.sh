#!/usr/bin/env bash
# Actual compiler output -> independent source extraction -> checked Lean theorem.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
LEAN_BIN=${LEAN_BIN:-lean}
certificate_dir=$(mktemp -d "${TMPDIR:-/tmp}/tpu-compiler-proof.XXXXXXXX")
echo "Certificates, emitted Mosaic and logs: $certificate_dir"
"$LEAN_BIN" --version
"$LEAN_BIN" -DwarningAsError=true -o "$certificate_dir/CompilerProof.olean" CompilerProof.lean >"$certificate_dir/core.log" 2>&1 || {
    cat "$certificate_dir/core.log"; exit 1;
}
(cd .. && cargo run -q -p tpu-dsl --example certify -- "$certificate_dir")
for name in certified_square certified_arithmetic certified_helpers; do
    LEAN_PATH="$certificate_dir${LEAN_PATH:+:$LEAN_PATH}" "$LEAN_BIN" -DwarningAsError=true "$certificate_dir/$name.lean" >"$certificate_dir/$name.log" 2>&1 || {
        cat "$certificate_dir/$name.log"; exit 1;
    }
    if rg -q 'sorryAx|ofReduceBool' "$certificate_dir/$name.log"; then
        cat "$certificate_dir/$name.log"; exit 1
    fi
    echo "$name: proof accepted"
done
for name in wrong_operator wrong_attributes wrong_helper_return wrong_helper_arguments; do
    status=0
    LEAN_PATH="$certificate_dir${LEAN_PATH:+:$LEAN_PATH}" "$LEAN_BIN" -DwarningAsError=true "$certificate_dir/$name.lean" >"$certificate_dir/$name.log" 2>&1 || status=$?
    if [[ $status -eq 0 ]] || ! rg -q 'Tactic `decide` proved that the proposition' "$certificate_dir/$name.log" || ! rg -q '^is false' "$certificate_dir/$name.log"; then
        cat "$certificate_dir/$name.log"
        echo "$name: expected a false validation proposition, not a parse/resource failure" >&2
        exit 1
    fi
    echo "$name: wrong compilation rejected by Lean"
done
if rg -q 'sorryAx|ofReduceBool' "$certificate_dir/core.log"; then
    cat "$certificate_dir/core.log"; exit 1
fi
echo 'Compiler validation core, three actual artifacts and four mutation rejections checked.'
(cd .. && LEAN_BIN="$LEAN_BIN" cargo test -q -p tpu-dsl --test lean -- --ignored)
(cd .. && LEAN_BIN="$LEAN_BIN" cargo run -q -p tpu-dsl --example validated -- --check-only)
echo 'Runtime gate: real Lean acceptance/rejection and immutable prepared artifact checked (no TPU).'
