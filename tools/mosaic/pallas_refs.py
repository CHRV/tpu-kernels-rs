"""Lowers reference Pallas kernels to serialized Mosaic, without a TPU.

Usage: pallas_refs.py OUT_DIR [NAME...]

For each kernel, writes `<name>.body.generic.mlir` (the exact text a Rust
exporter must reproduce) and `<name>.body.pretty.mlir` (readable form). JAX
lowers for TPU on CPU but then falls back to the forward-compatible Mosaic
version; the version is pinned to the one used on the Colab TPU so that the
output matches what JAX emits there byte for byte (checked for add, matmul
and dma against reference/mosaic, which were produced on a TPU v5e).

Kernel functions are named like in reference/phase0 (Pallas names the Mosaic
function after them). Add a kernel by writing a function returning `(jax_fn, example_args)` and
registering it in KERNELS.
"""

import base64
import json
import os
import re
import sys

import jax
import jax.numpy as jnp
from jax._src import tpu_custom_call
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

sys.path.insert(0, os.path.dirname(__file__))
import check  # noqa: E402

# Version emitted on the Colab TPU (jax 0.11.2, libtpu 0.0.50).
MOSAIC_VERSION = 17
tpu_custom_call.get_ir_version = lambda ctx: MOSAIC_VERSION

ANY = getattr(pl, "ANY", None) or pltpu.MemorySpace.ANY


def f32(*shape):
    return jax.ShapeDtypeStruct(shape, jnp.float32)


def add():
    def add_kernel(x_ref, y_ref, o_ref):
        o_ref[...] = x_ref[...] + y_ref[...]

    def fn(x, y):
        return pl.pallas_call(add_kernel, out_shape=f32(8, 128))(x, y)

    return fn, (f32(8, 128), f32(8, 128))


def matmul():
    def mm_kernel(a_ref, b_ref, o_ref, acc_ref):
        k = pl.program_id(2)

        @pl.when(k == 0)
        def _():
            acc_ref[...] = jnp.zeros_like(acc_ref)

        acc_ref[...] += jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

        @pl.when(k == pl.num_programs(2) - 1)
        def _():
            o_ref[...] = acc_ref[...]

    def fn(a, b):
        return pl.pallas_call(
            mm_kernel,
            out_shape=f32(256, 256),
            grid=(2, 2, 2),
            in_specs=[
                pl.BlockSpec((128, 128), lambda i, j, k: (i, k)),
                pl.BlockSpec((128, 128), lambda i, j, k: (k, j)),
            ],
            out_specs=pl.BlockSpec((128, 128), lambda i, j, k: (i, j)),
            scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32)],
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary")
            ),
        )(a, b)

    return fn, (f32(256, 256), f32(256, 256))


def dma():
    def dma_kernel(x_hbm, o_hbm, buf, sem):
        c = pltpu.make_async_copy(x_hbm, buf, sem)
        c.start()
        c.wait()
        buf[...] = buf[...] * 2.0
        c2 = pltpu.make_async_copy(buf, o_hbm, sem)
        c2.start()
        c2.wait()

    def fn(x):
        return pl.pallas_call(
            dma_kernel,
            out_shape=f32(8, 128),
            in_specs=[pl.BlockSpec(memory_space=ANY)],
            out_specs=pl.BlockSpec(memory_space=ANY),
            scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA],
        )(x)

    return fn, (f32(8, 128),)


def index_map_arith():
    """Index maps doing integer arithmetic (arith.addi / muli / remsi)."""

    def index_map_arith_kernel(x_ref, o_ref):
        o_ref[...] = x_ref[...] + 1.0

    def fn(x):
        return pl.pallas_call(
            index_map_arith_kernel,
            out_shape=f32(64, 128),
            grid=(4,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: ((i * 2 + 1) % 8, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        )(x)

    return fn, (f32(64, 128),)


def fori_loop():
    """A `lax.fori_loop` carrying a vector (scf.for with iter_args)."""

    def fori_loop_kernel(x_ref, o_ref):
        def body(i, acc):
            return acc + x_ref[...] * i.astype(jnp.float32)

        o_ref[...] = jax.lax.fori_loop(0, 4, body, jnp.zeros((8, 128), jnp.float32))

    def fn(x):
        return pl.pallas_call(fori_loop_kernel, out_shape=f32(8, 128))(x)

    return fn, (f32(8, 128),)


def bf16_matmul():
    """bf16 operands, f32 accumulation."""

    def bf16_matmul_kernel(a_ref, b_ref, o_ref):
        o_ref[...] = jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

    def fn(a, b):
        return pl.pallas_call(bf16_matmul_kernel, out_shape=f32(128, 128))(a, b)

    bf16 = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    return fn, (bf16, bf16)


def softmax():
    """Row softmax: reductions (max, sum), exp, broadcasts of row vectors."""

    def softmax_kernel(x_ref, o_ref):
        x = x_ref[...]
        m = jnp.max(x, axis=-1, keepdims=True)
        e = jnp.exp(x - m)
        s = jnp.sum(e, axis=-1, keepdims=True)
        o_ref[...] = e / s

    def fn(x):
        return pl.pallas_call(
            softmax_kernel,
            out_shape=f32(64, 256),
            grid=(4,),
            in_specs=[pl.BlockSpec((16, 256), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((16, 256), lambda i: (i, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x)

    return fn, (f32(64, 256),)


def layernorm():
    """bf16 in and out, f32 math: extf / truncf, mean, rsqrt, row and column broadcasts."""

    def layernorm_kernel(x_ref, g_ref, b_ref, o_ref):
        x = x_ref[...].astype(jnp.float32)
        mean = jnp.mean(x, axis=-1, keepdims=True)
        xc = x - mean
        var = jnp.mean(xc * xc, axis=-1, keepdims=True)
        y = xc * jax.lax.rsqrt(var + 1e-5)
        o_ref[...] = (y * g_ref[...] + b_ref[...]).astype(jnp.bfloat16)

    def fn(x, g, b):
        return pl.pallas_call(
            layernorm_kernel,
            out_shape=jax.ShapeDtypeStruct((32, 256), jnp.bfloat16),
            grid=(2,),
            in_specs=[
                pl.BlockSpec((16, 256), lambda i: (i, 0)),
                pl.BlockSpec((1, 256), lambda i: (0, 0)),
                pl.BlockSpec((1, 256), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((16, 256), lambda i: (i, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x, g, b)

    return fn, (jax.ShapeDtypeStruct((32, 256), jnp.bfloat16), f32(1, 256), f32(1, 256))


def causal_mask():
    """iota, vector integer comparison, vector select with a splat constant."""

    def causal_mask_kernel(x_ref, o_ref):
        x = x_ref[...]
        row = jax.lax.broadcasted_iota(jnp.int32, x.shape, 0)
        col = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
        o_ref[...] = jnp.where(col <= row, x, -jnp.inf)

    def fn(x):
        return pl.pallas_call(causal_mask_kernel, out_shape=f32(128, 128))(x)

    return fn, (f32(128, 128),)


def unary_math():
    """Elementwise math ops and a float comparison: one output per op."""

    def unary_math_kernel(x_ref, *o_refs):
        x = x_ref[...]
        results = [
            jnp.exp(x),
            jnp.log(x),
            jnp.sqrt(x),
            jax.lax.rsqrt(x),
            jnp.tanh(x),
            jnp.abs(x),
            -x,
            jnp.where(x > 1.0, x, 0.0),
        ]
        for o_ref, result in zip(o_refs, results):
            o_ref[...] = result

    def fn(x):
        return pl.pallas_call(unary_math_kernel, out_shape=[f32(8, 128)] * 8)(x)

    return fn, (f32(8, 128),)


def casts():
    """Tile type conversions: f32 -> bf16 (truncf), f32 -> s32 (fptosi), s32 -> f32 (sitofp)."""

    def casts_kernel(x_ref, i_ref, bf16_ref, s32_ref, f32_ref):
        x = x_ref[...]
        bf16_ref[...] = x.astype(jnp.bfloat16)
        s32_ref[...] = x.astype(jnp.int32)
        f32_ref[...] = i_ref[...].astype(jnp.float32)

    def fn(x, i):
        return pl.pallas_call(
            casts_kernel,
            out_shape=[
                jax.ShapeDtypeStruct((8, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 128), jnp.int32),
                f32(8, 128),
            ],
        )(x, i)

    return fn, (f32(8, 128), jax.ShapeDtypeStruct((8, 128), jnp.int32))


def reductions():
    """Reductions along axis 0, on floats (min) and integers (sum, max)."""

    def reductions_kernel(x_ref, i_ref, min_ref, sum_ref, max_ref):
        min_ref[...] = jnp.min(x_ref[...], axis=0, keepdims=True)
        i = i_ref[...]
        sum_ref[...] = jnp.sum(i, axis=0, keepdims=True)
        max_ref[...] = jnp.max(i, axis=0, keepdims=True)

    def fn(x, i):
        s32 = jax.ShapeDtypeStruct((1, 128), jnp.int32)
        return pl.pallas_call(reductions_kernel, out_shape=[f32(1, 128), s32, s32])(x, i)

    return fn, (f32(8, 128), jax.ShapeDtypeStruct((8, 128), jnp.int32))


def ref_slices():
    """Loads and stores of part of a ref: static rows, then rows at a dynamic offset."""

    def ref_slices_kernel(x_ref, o_ref):
        o_ref[0:8, :] = x_ref[56:64, :]

        def body(i, carry):
            rows = pl.ds(pl.multiple_of(i * 8, 8), 8)
            o_ref[rows, :] = x_ref[rows, :] * 2.0
            return carry

        jax.lax.fori_loop(1, 8, body, None)

    def fn(x):
        return pl.pallas_call(ref_slices_kernel, out_shape=f32(64, 128))(x)

    return fn, (f32(64, 128),)


def double_buffer():
    """Manual double buffering: the DMA of chunk i + 1 overlaps the work on chunk i."""

    def double_buffer_kernel(x_hbm, o_ref, buf, sem):
        n = 8

        def copy(i, slot):
            return pltpu.make_async_copy(x_hbm.at[pl.ds(i * 8, 8)], buf.at[slot], sem.at[slot])

        copy(0, 0).start()

        def body(i, carry):
            slot = i % 2

            @pl.when(i + 1 < n)
            def _():
                copy(i + 1, 1 - slot).start()

            copy(i, slot).wait()
            o_ref[pl.ds(pl.multiple_of(i * 8, 8), 8), :] = buf[slot] * 2.0
            return carry

        jax.lax.fori_loop(0, n, body, None)

    def fn(x):
        return pl.pallas_call(
            double_buffer_kernel,
            out_shape=f32(64, 128),
            in_specs=[pl.BlockSpec(memory_space=ANY)],
            scratch_shapes=[pltpu.VMEM((2, 8, 128), jnp.float32), pltpu.SemaphoreType.DMA((2,))],
        )(x)

    return fn, (f32(64, 128),)


def dot_options():
    """Matrix products with a transposed operand, and with f32 precision."""

    def dot_options_kernel(a_ref, b_ref, abt_ref, atb_ref):
        a, b = a_ref[...], b_ref[...]
        abt_ref[...] = jax.lax.dot_general(
            a, b, (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGHEST,
        )
        atb_ref[...] = jax.lax.dot_general(
            a, b, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

    def fn(a, b):
        return pl.pallas_call(dot_options_kernel, out_shape=(f32(128, 128),) * 2)(a, b)

    return fn, (f32(128, 128), f32(128, 128))


def flash_attention():
    """Causal flash attention, one head: online softmax over key blocks."""
    seq, dim, block = 512, 128, 128
    scale = 1.0 / (dim**0.5)

    def flash_attention_kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref):
        qi, ki = pl.program_id(0), pl.program_id(1)

        @pl.when(ki == 0)
        def _():
            m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
            l_ref[...] = jnp.zeros_like(l_ref)
            acc_ref[...] = jnp.zeros_like(acc_ref)

        # Key blocks entirely after the query block are masked out: skip them.
        @pl.when(ki <= qi)
        def _():
            s = jax.lax.dot_general(
                q_ref[...], k_ref[...], (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            ) * scale
            row = qi * block + jax.lax.broadcasted_iota(jnp.int32, (block, block), 0)
            col = ki * block + jax.lax.broadcasted_iota(jnp.int32, (block, block), 1)
            s = jnp.where(col <= row, s, -jnp.inf)
            # m and l are kept replicated across the 128 lanes.
            m_prev = m_ref[...]
            m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
            p = jnp.exp(s - m_new)
            alpha = jnp.exp(m_prev - m_new)
            l_ref[...] = alpha * l_ref[...] + jnp.sum(p, axis=1, keepdims=True)
            acc_ref[...] = acc_ref[...] * alpha + jnp.dot(
                p, v_ref[...], preferred_element_type=jnp.float32
            )
            m_ref[...] = m_new

        @pl.when(ki == pl.num_programs(1) - 1)
        def _():
            o_ref[...] = acc_ref[...] / l_ref[...]

    def fn(q, k, v):
        n = seq // block
        return pl.pallas_call(
            flash_attention_kernel,
            out_shape=f32(seq, dim),
            grid=(n, n),
            in_specs=[
                pl.BlockSpec((block, dim), lambda i, j: (i, 0)),
                pl.BlockSpec((block, dim), lambda i, j: (j, 0)),
                pl.BlockSpec((block, dim), lambda i, j: (j, 0)),
            ],
            out_specs=pl.BlockSpec((block, dim), lambda i, j: (i, 0)),
            scratch_shapes=[pltpu.VMEM((block, block), jnp.float32)] * 3,
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        )(q, k, v)

    return fn, (f32(seq, dim), f32(seq, dim), f32(seq, dim))


KERNELS = {
    "add": add,
    "matmul": matmul,
    "dma": dma,
    "index_map_arith": index_map_arith,
    "fori_loop": fori_loop,
    "bf16_matmul": bf16_matmul,
    "softmax": softmax,
    "layernorm": layernorm,
    "causal_mask": causal_mask,
    "unary_math": unary_math,
    "casts": casts,
    "reductions": reductions,
    "ref_slices": ref_slices,
    "double_buffer": double_buffer,
    "dot_options": dot_options,
    "flash_attention": flash_attention,
}


def mosaic_body(fn, args) -> bytes:
    exported = jax.export.export(jax.jit(fn), platforms=["tpu"])(*args)
    hlo = exported.mlir_module()
    match = re.search(r'backend_config = "((?:[^"\\]|\\.)*)"', hlo)
    if not match:
        raise ValueError("no tpu_custom_call in the lowered module")
    # MLIR escapes quotes in string attributes as \22.
    config = re.sub(r"\\([0-9A-Fa-f]{2})", lambda m: chr(int(m.group(1), 16)), match.group(1))
    return base64.b64decode(json.loads(config)["custom_call_config"]["body"])


def generic_text(body: bytes) -> str:
    ctx = check.jax_mlir.make_ir_context()
    check.tpu.register_dialect(ctx)
    ctx.allow_unregistered_dialects = True
    with ctx:
        module = check.ir.Module.parse(body)
        return module.operation.get_asm(print_generic_op_form=True, enable_debug_info=False)


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__, file=sys.stderr)
        return 2
    out_dir, names = argv[0], argv[1:] or list(KERNELS)
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        fn, args = KERNELS[name]()
        text = generic_text(mosaic_body(fn, args))
        with open(os.path.join(out_dir, f"{name}.body.generic.mlir"), "w") as f:
            f.write(text)
        with open(os.path.join(out_dir, f"{name}.body.pretty.mlir"), "w") as f:
            f.write(check.check(text))
        print(f"wrote {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
