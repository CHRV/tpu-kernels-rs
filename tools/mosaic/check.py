"""Verifies serialized Mosaic modules with jaxlib, without a TPU.

Usage: check.py [--print] FILE...   (use - for stdin)

Each module is parsed, deserialized with Mosaic's serde pass (which checks the
`stable_mosaic` version and upgrades old ops), then verified against the real
`tpu`, `vector`, `arith`, `scf`, `memref` and `func` dialects. Exit status is
non-zero if any module fails. This catches malformed ops, bad attributes and
type errors; it does not run libtpu's layout and codegen passes, which only a
TPU (see scripts/colab-run-example.sh) exercises.
"""

import sys

from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib import tpu
from jaxlib.mlir import ir
from jaxlib.mlir.passmanager import PassManager


def check(text: str) -> str:
    """Returns the deserialized module in readable form, or raises."""
    ctx = jax_mlir.make_ir_context()
    tpu.register_dialect(ctx)
    # Serialized ops are `stable_mosaic.*`, unknown to the context.
    ctx.allow_unregistered_dialects = True
    with ctx:
        module = ir.Module.parse(text)
        PassManager.parse("builtin.module(mosaic-serde{serialize=false})").run(module.operation)
        # After serde every op must belong to a registered dialect.
        ctx.allow_unregistered_dialects = False
        if not module.operation.verify():
            raise ValueError("verification failed")
        return module.operation.get_asm(enable_debug_info=False)


def main(argv: list[str]) -> int:
    show = "--print" in argv
    paths = [a for a in argv if a != "--print"]
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    failures = 0
    for path in paths:
        text = sys.stdin.read() if path == "-" else open(path).read()
        try:
            readable = check(text)
        except Exception as e:  # MLIR errors carry the diagnostics.
            failures += 1
            print(f"FAIL {path}: {e}", file=sys.stderr)
            continue
        print(f"ok   {path}")
        if show:
            print(readable)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
