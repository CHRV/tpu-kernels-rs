#!/usr/bin/env bash
# Local proof/model checks only; no TPU, Python, downloads or production changes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

LEAN_BIN=${LEAN_BIN:-lean}
TLA_JAR=${TLA_JAR:-"$HOME/.cache/tla/tla2tools-1.7.4.jar"}
if [[ -z ${JAVA_BIN:-} ]]; then
    if command -v java >/dev/null 2>&1; then
        JAVA_BIN=$(command -v java)
    elif [[ -n ${JAVA_HOME:-} && -x "$JAVA_HOME/bin/java" ]]; then
        JAVA_BIN="$JAVA_HOME/bin/java"
    elif [[ -x "$HOME/development/android-studio/jbr/bin/java" ]]; then
        JAVA_BIN="$HOME/development/android-studio/jbr/bin/java"
    else
        echo 'Set JAVA_BIN to a Java executable (Java 21 used for this experiment).' >&2
        exit 1
    fi
fi
[[ -f "$TLA_JAR" ]] || { echo "TLA_JAR not found: $TLA_JAR" >&2; exit 1; }
command -v rg >/dev/null
check_dir=$(mktemp -d "${TMPDIR:-/tmp}/tpu-formal.XXXXXXXX")
echo "Logs and model states: $check_dir"

"$LEAN_BIN" --version
"$LEAN_BIN" -DwarningAsError=true -o "$check_dir/TPUMemory.olean" TPUMemory.lean >"$check_dir/lean.log" 2>&1 || {
    cat "$check_dir/lean.log"; exit 1;
}
LEAN_PATH="$check_dir${LEAN_PATH:+:$LEAN_PATH}" "$LEAN_BIN" -DwarningAsError=true TPUSafety.lean >>"$check_dir/lean.log" 2>&1 || {
    cat "$check_dir/lean.log"; exit 1;
}
if rg -q 'sorryAx' "$check_dir/lean.log"; then
    cat "$check_dir/lean.log"
    echo 'Unproved Lean declaration detected.' >&2
    exit 1
fi
"$LEAN_BIN" -DwarningAsError=true DmaLoop.lean >>"$check_dir/lean.log" 2>&1 || {
    cat "$check_dir/lean.log"; exit 1;
}
"$LEAN_BIN" -DwarningAsError=true -o "$check_dir/KilnTypes.olean" KilnTypes.lean >>"$check_dir/lean.log" 2>&1 || {
    cat "$check_dir/lean.log"; exit 1;
}
LEAN_PATH="$check_dir${LEAN_PATH:+:$LEAN_PATH}" "$LEAN_BIN" -DwarningAsError=true KilnRegions.lean >>"$check_dir/lean.log" 2>&1 || {
    cat "$check_dir/lean.log"; exit 1;
}
if rg -q 'sorryAx' "$check_dir/lean.log"; then
    cat "$check_dir/lean.log"
    echo 'Unproved Lean declaration detected.' >&2
    exit 1
fi
echo 'Lean: proofs checked; axiom audit in lean.log.'

check_model() {
    local config=$1 expected=${2:-} status=0
    "$JAVA_BIN" -Djava.rmi.server.hostname=127.0.0.1 -XX:+UseParallelGC -Xmx1g \
        -cp "$TLA_JAR" tlc2.TLC -workers 2 -fp 0 -seed 1 \
        -metadir "$check_dir/$config-states" -config "$config.cfg" DmaLifecycle.tla \
        >"$check_dir/$config.log" 2>&1 || status=$?
    if [[ -z "$expected" ]]; then
        if [[ $status -ne 0 ]] || ! rg -qF 'Model checking completed. No error has been found.' "$check_dir/$config.log"; then
            cat "$check_dir/$config.log"; return 1
        fi
    elif [[ $status -ne 12 ]] || ! rg -qF "Invariant $expected is violated." "$check_dir/$config.log"; then
        cat "$check_dir/$config.log"
        echo "Expected invariant violation: $expected (exit 12); got exit $status" >&2
        return 1
    fi
    echo "$config:"
    rg 'Version|Model checking completed|Invariant .* is violated|states generated,|depth of|Finished in' "$check_dir/$config.log"
}

# DmaLoop.tla: expected is "ok", an invariant name, or "deadlock".
check_loop() {
    local variant=$1 expected=$2 status=0
    "$JAVA_BIN" -Djava.rmi.server.hostname=127.0.0.1 -XX:+UseParallelGC -Xmx1g \
        -cp "$TLA_JAR" tlc2.TLC -workers 2 -fp 0 -seed 1 \
        -metadir "$check_dir/loop-$variant-states" -config "DmaLoop-$variant.cfg" DmaLoop.tla \
        >"$check_dir/loop-$variant.log" 2>&1 || status=$?
    case $expected in
        ok) [[ $status -eq 0 ]] && rg -qF 'Model checking completed. No error has been found.' \
                "$check_dir/loop-$variant.log" || { cat "$check_dir/loop-$variant.log"; return 1; } ;;
        deadlock) [[ $status -eq 11 ]] && rg -qF 'Deadlock reached.' "$check_dir/loop-$variant.log" \
                || { cat "$check_dir/loop-$variant.log"; return 1; } ;;
        *) [[ $status -eq 12 ]] && rg -qF "Invariant $expected is violated." "$check_dir/loop-$variant.log" \
                || { cat "$check_dir/loop-$variant.log"; echo "Expected $expected violation" >&2; return 1; } ;;
    esac
    echo "DmaLoop $variant: $expected as expected"
    rg 'states generated,' "$check_dir/loop-$variant.log" || true
}

check_model DmaLifecycle
check_model NoLocks NoConflictingDma
check_model EarlyWait LeaseHoldsUntilCompletion
check_model BusyReassign OwnersStable
check_loop peeled ok
check_loop guarded ok
check_loop always NoDmaLeft
check_loop unguarded NoDmaLeft
check_loop late NoBad
check_loop doublewait deadlock
echo 'All proofs, invariants and expected counterexamples checked.'
