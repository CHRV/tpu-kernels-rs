"""Verifies StableHLO programs that call Mosaic kernels, without a TPU.

Usage: check_hlo.py FILE...   (use - for stdin)

Each module is parsed and verified with jaxlib's StableHLO and func
dialects, then the Mosaic body of each `tpu_custom_call` is checked like
check.py does. A file may hold several modules one after the other (the
programs of an example), each starting a line with `module`; together they
must call at least one kernel. Exit status is non-zero if any module fails.
libtpu's own compilation (XLA and Mosaic) only runs on a TPU.
"""

import base64
import json
import os
import re
import sys

from jax._src.interpreters import mlir as jax_mlir
from jaxlib.mlir import ir

sys.path.insert(0, os.path.dirname(__file__))
import check  # noqa: E402


def bodies(module: ir.Module) -> list[tuple[str, bytes]]:
    """The kernel name and Mosaic body of every `tpu_custom_call`."""
    found = []

    def visit(op):
        if op.name == "stablehlo.custom_call":
            target = ir.StringAttr(op.attributes["call_target_name"]).value
            if target == "tpu_custom_call":
                config = json.loads(ir.StringAttr(op.attributes["backend_config"]).value)
                name = ir.StringAttr(op.attributes["kernel_name"]).value
                found.append((name, base64.b64decode(config["custom_call_config"]["body"])))
        return ir.WalkResult.ADVANCE

    module.operation.walk(visit)
    return found


def check_program(text: str) -> list[str]:
    """Returns the names of the kernels called, or raises."""
    ctx = jax_mlir.make_ir_context()
    with ctx:
        module = ir.Module.parse(text)
        if not module.operation.verify():
            raise ValueError("verification failed")
        kernels = bodies(module)
    for name, body in kernels:
        try:
            check.check(body.decode())
        except Exception as e:
            raise ValueError(f"kernel {name}: {e}") from e
    return [name for name, _ in kernels]


def modules(text: str) -> list[str]:
    """The modules of `text`, printed one after the other."""
    starts = [m.start() for m in re.finditer(r"^module\b", text, re.MULTILINE)]
    if len(starts) < 2:
        return [text]
    return [text[a:b] for a, b in zip(starts, starts[1:] + [len(text)])]


def check_file(text: str) -> tuple[int, list[str]]:
    """Returns the number of modules and the names of the kernels called."""
    parts = modules(text)
    names = []
    for index, part in enumerate(parts):
        try:
            names += check_program(part)
        except Exception as e:
            raise ValueError(f"module {index}: {e}" if len(parts) > 1 else str(e)) from e
    if not names:
        raise ValueError("no tpu_custom_call in the module")
    return len(parts), names


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    failures = 0
    for path in argv:
        text = sys.stdin.read() if path == "-" else open(path).read()
        try:
            count, names = check_file(text)
        except Exception as e:  # MLIR errors carry the diagnostics.
            failures += 1
            print(f"FAIL {path}: {e}", file=sys.stderr)
            continue
        programs = f"{count} programs, " if count > 1 else ""
        print(f"ok   {path} ({programs}{len(names)} kernels: {', '.join(sorted(set(names)))})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
