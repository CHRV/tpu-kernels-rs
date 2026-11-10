#!/usr/bin/env bash
# The checks of the typed DMA sugar (`DmaSugar.lean`, `DmaSugar.tla`), like `check.sh`:
# local only, no TPU, no downloads. Same tools and overrides (LEAN_BIN, TLA_JAR, JAVA_BIN).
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
        echo 'Set JAVA_BIN to a Java executable.' >&2
        exit 1
    fi
fi
[[ -f "$TLA_JAR" ]] || { echo "TLA_JAR not found: $TLA_JAR" >&2; exit 1; }
command -v rg >/dev/null
check_dir=$(mktemp -d "${TMPDIR:-/tmp}/tpu-formal-sugar.XXXXXXXX")
echo "Logs and model states: $check_dir"

"$LEAN_BIN" --version
"$LEAN_BIN" -DwarningAsError=true DmaSugar.lean >"$check_dir/lean.log" 2>&1 || {
    cat "$check_dir/lean.log"; exit 1;
}
if rg -q 'sorryAx' "$check_dir/lean.log"; then
    cat "$check_dir/lean.log"
    echo 'Unproved Lean declaration detected.' >&2
    exit 1
fi
echo 'Lean: DmaSugar proofs and traces checked; axiom audit:'
cat "$check_dir/lean.log"

# expected is "ok" or the name of the invariant TLC must report violated (exit 12).
check_sugar() {
    local config=$1 expected=$2 status=0
    "$JAVA_BIN" -Djava.rmi.server.hostname=127.0.0.1 -XX:+UseParallelGC -Xmx1g \
        -cp "$TLA_JAR" tlc2.TLC -workers 2 -fp 0 -seed 1 \
        -metadir "$check_dir/sugar-$config-states" -config "DmaSugar-$config.cfg" DmaSugar.tla \
        >"$check_dir/sugar-$config.log" 2>&1 || status=$?
    case $expected in
        ok) [[ $status -eq 0 ]] && rg -qF 'Model checking completed. No error has been found.' \
                "$check_dir/sugar-$config.log" || { cat "$check_dir/sugar-$config.log"; return 1; } ;;
        *) [[ $status -eq 12 ]] && rg -qF "Invariant $expected is violated." "$check_dir/sugar-$config.log" \
                || { cat "$check_dir/sugar-$config.log"; echo "Expected $expected violation, exit $status" >&2; return 1; } ;;
    esac
    echo "DmaSugar $config: $expected as expected"
    rg 'states generated,' "$check_dir/sugar-$config.log" || true
}

check_sugar fetch ok
check_sugar pair ok
check_sugar pipelined ok
check_sugar staggered ok
check_sugar inside ok
check_sugar reversed-safe ok
check_sugar alias-pair-data ok
check_sugar reversed WaitsInStartOrder
check_sugar dropped NoDmaLeft
check_sugar stale NoStaleRead
check_sugar outside ReadsOwnBlock
check_sugar afterloop ReadsOwnBlock
check_sugar alias-pair SemExclusive
check_sugar alias-staggered NoReadInFlight
check_sugar alias-pipelined NoReadInFlight
echo 'DmaSugar: all proofs, invariants and expected counterexamples checked.'
