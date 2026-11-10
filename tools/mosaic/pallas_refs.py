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

# Host devices give `remote_copy` (2) and the mesh kernels (8) a mesh to be
# lowered against.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=8")

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec as P
from jax._src import tpu_custom_call
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

sys.path.insert(0, os.path.dirname(__file__))
import check  # noqa: E402

# Version emitted on the Colab TPU (jax 0.11.2, libtpu 0.0.50).
MOSAIC_VERSION = 17
tpu_custom_call.get_ir_version = lambda ctx: MOSAIC_VERSION

# Pallas asks the device for VMEM sizes while lowering `run_scoped`; there is no TPU here.
from jax._src import tpu_info  # noqa: E402
from jax._src.pallas.mosaic import tpu_info as pallas_tpu_info  # noqa: E402

pallas_tpu_info.get_tpu_info = lambda: tpu_info.get_tpu_info_for_chip(
    tpu_info.ChipVersion.TPU_V5E, 1
)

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


def more_math():
    """sin, cos, tan, floor, ceil, round (half to even), erf, log1p, pow and atan2."""

    def more_math_kernel(x_ref, y_ref, *o_refs):
        x = x_ref[...]
        y = y_ref[...]
        results = [
            jnp.sin(x),
            jnp.cos(x),
            jnp.tan(x),
            jnp.floor(x),
            jnp.ceil(x),
            jnp.round(x),
            jax.lax.erf(x),
            jnp.log1p(x),
            jnp.power(x, y),
            jnp.arctan2(x, y),
        ]
        for o_ref, result in zip(o_refs, results):
            o_ref[...] = result

    def fn(x, y):
        return pl.pallas_call(more_math_kernel, out_shape=[f32(8, 128)] * 10)(x, y)

    return fn, (f32(8, 128), f32(8, 128))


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


def dot_high():
    """A matrix product at `Precision.HIGH` (three bf16 passes)."""

    def dot_high_kernel(a_ref, b_ref, o_ref):
        o_ref[...] = jax.lax.dot_general(
            a_ref[...], b_ref[...], (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32, precision=jax.lax.Precision.HIGH,
        )

    def fn(a, b):
        return pl.pallas_call(dot_high_kernel, out_shape=f32(128, 128))(a, b)

    return fn, (f32(128, 128), f32(128, 128))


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


def tile_shapes():
    """Value-level shape ops: 2-D transpose, reshape, static slice, lane roll, reciprocal."""

    def tile_shapes_kernel(x_ref, t_ref, r_ref, s_ref, roll_ref, inv_ref):
        x = x_ref[...]
        t_ref[...] = x.T
        r_ref[...] = x[0:8, 0:128].reshape(2, 4, 128)
        s_ref[...] = x[0:8, 0:128] + x[8:16, 128:256]
        roll_ref[...] = pltpu.roll(x, 3, 1)
        inv_ref[...] = 1.0 / x

    def fn(x):
        return pl.pallas_call(
            tile_shapes_kernel,
            out_shape=[f32(256, 128), f32(2, 4, 128), f32(8, 128), f32(128, 256), f32(128, 256)],
        )(x)

    return fn, (f32(128, 256),)


def bitwise():
    """Integer remainder, bitwise ops, shifts, logical not, exp2 / log2, bitcast, reciprocal and u32 ops."""

    def bitwise_kernel(i_ref, x_ref, u_ref, *o_refs):
        i = i_ref[...]
        x = x_ref[...]
        u = u_ref[...]
        results = [
            i % 7,
            i & 0xFF,
            i | 3,
            i ^ 5,
            i << 2,
            i >> 1,
            jnp.where(~(i > 4), 1, 0),
            jnp.exp2(x),
            jnp.log2(x),
            jax.lax.bitcast_convert_type(x, jnp.int32),
            pltpu.reciprocal(x, approx=False),
            pltpu.reciprocal(x, approx=True),
            u >> 1,
            u % 7,
            u // 3,
            jnp.maximum(u, 5).astype(jnp.int32),
            (u < 9).astype(jnp.int32),
        ]
        for o_ref, result in zip(o_refs, results):
            o_ref[...] = result

    def fn(i, x, u):
        s32 = jax.ShapeDtypeStruct((8, 128), jnp.int32)
        u32 = jax.ShapeDtypeStruct((8, 128), jnp.uint32)
        return pl.pallas_call(
            bitwise_kernel,
            out_shape=[s32] * 7 + [f32(8, 128)] * 2 + [s32] + [f32(8, 128)] * 2 + [u32] * 3 + [s32] * 2,
        )(i, x, u)

    return fn, (
        jax.ShapeDtypeStruct((8, 128), jnp.int32),
        f32(8, 128),
        jax.ShapeDtypeStruct((8, 128), jnp.uint32),
    )


def when_else():
    """`lax.cond` with two branches, and a `fori_loop` with a dynamic bound."""

    def when_else_kernel(x_ref, o_ref):
        k = pl.program_id(0)

        @pl.when(k == 0)
        def _():
            o_ref[...] = x_ref[...]

        @pl.when(k != 0)
        def _():
            o_ref[...] = -x_ref[...]

        def branch(carry):
            return carry + 1.0

        o_ref[...] = jax.lax.cond(k == 1, branch, lambda c: c * 2.0, o_ref[...])

    def fn(x):
        return pl.pallas_call(
            when_else_kernel,
            out_shape=f32(8, 128),
            grid=(2,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    return fn, (f32(8, 128),)


def gather_extract():
    """`take_along_axis` on lanes (tpu.dynamic_gather) and a scalar read of a vector."""

    def gather_kernel(x_ref, idx_ref, o_ref, s_ref):
        x = x_ref[...]
        o_ref[...] = jnp.take_along_axis(x, idx_ref[...], axis=1)
        s_ref[0, 0] = x[0, 0]

    def fn(x, idx):
        return pl.pallas_call(
            gather_kernel,
            out_shape=[f32(8, 128), f32(1, 1)],
            out_specs=[pl.BlockSpec(memory_space=pltpu.VMEM), pl.BlockSpec(memory_space=pltpu.SMEM)],
        )(x, idx)

    return fn, (f32(8, 128), jax.ShapeDtypeStruct((8, 128), jnp.int32))


def run_scoped():
    """`pl.run_scoped` allocating a VMEM buffer and a DMA semaphore for a region."""

    def scoped_kernel(x_hbm, o_ref):
        def body(buf, sem):
            copy = pltpu.make_async_copy(x_hbm, buf, sem)
            copy.start()
            copy.wait()
            o_ref[...] = buf[...] * 2.0

        pl.run_scoped(body, pltpu.VMEM((8, 128), jnp.float32), pltpu.SemaphoreType.DMA)

    def fn(x):
        return pl.pallas_call(
            scoped_kernel,
            out_shape=f32(8, 128),
            in_specs=[pl.BlockSpec(memory_space=ANY)],
        )(x)

    return fn, (f32(8, 128),)


def scalar_prefetch():
    """Scalar prefetch in SMEM drives the index map; SMEM scratch holds scalars."""

    def prefetch_kernel(table_ref, x_ref, o_ref, smem_ref):
        i = pl.program_id(0)
        smem_ref[0] = table_ref[i]
        o_ref[...] = x_ref[...] * smem_ref[0].astype(jnp.float32)

    def fn(table, x):
        return pl.pallas_call(
            prefetch_kernel,
            out_shape=f32(32, 128),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1,
                grid=(4,),
                in_specs=[pl.BlockSpec((8, 128), lambda i, table: (3 - i, 0))],
                out_specs=pl.BlockSpec((8, 128), lambda i, table: (i, 0)),
                scratch_shapes=[pltpu.SMEM((1,), jnp.int32)],
            ),
        )(table, x)

    return fn, (jax.ShapeDtypeStruct((4,), jnp.int32), f32(32, 128))


def smem_grid():
    """A whole-array SMEM operand in a kernel with a grid, next to a blocked one."""

    def smem_grid_kernel(s_ref, x_ref, o_ref):
        o_ref[...] = x_ref[...] * s_ref[pl.program_id(0)].astype(jnp.float32)

    def fn(s, x):
        return pl.pallas_call(
            smem_grid_kernel,
            out_shape=f32(16, 128),
            grid=(2,),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec((8, 128), lambda i: (i, 0)),
            ],
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        )(s, x)

    return fn, (jax.ShapeDtypeStruct((2,), jnp.int32), f32(16, 128))


def semaphores():
    """A regular semaphore: signal, read and wait inside a kernel."""

    def semaphore_kernel(x_ref, o_ref, sem_ref):
        pl.semaphore_signal(sem_ref, 2)
        pl.semaphore_wait(sem_ref, 1)
        left = pl.semaphore_read(sem_ref)
        o_ref[...] = x_ref[...] + left.astype(jnp.float32)
        pl.semaphore_wait(sem_ref, 1)

    def fn(x):
        return pl.pallas_call(
            semaphore_kernel,
            out_shape=f32(8, 128),
            scratch_shapes=[pltpu.SemaphoreType.REGULAR],
        )(x)

    return fn, (f32(8, 128),)


def masked_store():
    """Stores and loads under a lane mask."""

    def masked_kernel(x_ref, o_ref):
        x = x_ref[...]
        lane = jax.lax.broadcasted_iota(jnp.int32, x.shape, 1)
        pltpu.store(o_ref, x * 2.0, mask=lane < 100)

    def fn(x):
        return pl.pallas_call(masked_kernel, out_shape=f32(8, 128))(x)

    return fn, (f32(8, 128),)


def stream_out():
    """Results written back to HBM chunk by chunk, overlapping the next chunk's work."""

    def stream_out_kernel(x_ref, o_hbm, buf, sems):
        def copy(i, slot):
            return pltpu.make_async_copy(
                buf.at[slot], o_hbm.at[pl.ds(pl.multiple_of(i * 8, 8), 8)], sems.at[slot]
            )

        def body(i, carry):
            slot = jax.lax.rem(i, 2)

            @pl.when(i >= 2)
            def _():
                copy(i - 2, slot).wait()

            rows = pl.ds(pl.multiple_of(i * 8, 8), 8)
            buf[slot] = x_ref[rows, :] + 1.0
            copy(i, slot).start()
            return carry

        jax.lax.fori_loop(0, 4, body, None)
        copy(2, 0).wait()
        copy(3, 1).wait()

    def fn(x):
        return pl.pallas_call(
            stream_out_kernel,
            out_shape=f32(32, 128),
            out_specs=pl.BlockSpec(memory_space=ANY),
            scratch_shapes=[pltpu.VMEM((2, 8, 128), jnp.float32), pltpu.SemaphoreType.DMA((2,))],
        )(x)

    return fn, (f32(32, 128),)


def remote_copy():
    """Barrier with a peer, then a remote DMA of the whole array to it."""

    def remote_kernel(x_hbm, o_hbm, send_sem, recv_sem):
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(
            barrier, 1, device_id=1, device_id_type=pl.DeviceIdType.LOGICAL
        )
        pl.semaphore_wait(barrier, 1)
        copy = pltpu.make_async_remote_copy(
            x_hbm, o_hbm, send_sem, recv_sem, device_id=1,
            device_id_type=pl.DeviceIdType.LOGICAL,
        )
        copy.start()
        copy.wait()

    def fn(x):
        mesh = Mesh(jax.devices()[:2], ("d",))

        def per_device(block):
            return pl.pallas_call(
                remote_kernel,
                out_shape=f32(8, 128),
                in_specs=[pl.BlockSpec(memory_space=ANY)],
                out_specs=pl.BlockSpec(memory_space=ANY),
                scratch_shapes=[pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA],
                compiler_params=pltpu.CompilerParams(collective_id=0),
            )(block)

        return jax.shard_map(
            per_device, mesh=mesh, in_specs=P("d"), out_specs=P("d"), check_vma=False
        )(x)

    return fn, (f32(16, 128),)


def mesh_ring():
    """A ring over a 1D mesh of 8 devices, addressed by mesh coordinate.

    As torch_tpu's `jax_1d_mesh_kernel`: `axis_index` of the axis, then a remote
    copy to `{"x": right}` (`DeviceIdType.MESH`), without barrier.
    """

    def mesh_ring_kernel(x_hbm, o_hbm, send_sem, recv_sem):
        me = jax.lax.axis_index("x")
        right = jax.lax.rem(me + 1, jax.lax.axis_size("x"))
        copy = pltpu.make_async_remote_copy(
            x_hbm, o_hbm, send_sem, recv_sem, device_id={"x": right},
            device_id_type=pl.DeviceIdType.MESH,
        )
        copy.start()
        copy.wait()

    def fn(x):
        mesh = Mesh(jax.devices()[:8], ("x",))

        def per_device(block):
            return pl.pallas_call(
                mesh_ring_kernel,
                out_shape=f32(8, 128),
                in_specs=[pl.BlockSpec(memory_space=ANY)],
                out_specs=pl.BlockSpec(memory_space=ANY),
                scratch_shapes=[pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA],
            )(block)

        return jax.shard_map(
            per_device, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_vma=False
        )(x)

    return fn, (f32(64, 128),)


def mesh_2d():
    """A (dp, tp) = (2, 4) mesh: an exchange along each axis.

    The barrier is signaled by mesh coordinate (a dict naming one axis, the
    other being the device's own); the copy along `tp` names one axis, the
    copy along `dp` gives both coordinates (a tuple).
    """

    def mesh_2d_kernel(x_hbm, tp_hbm, dp_hbm, sems):
        dp = jax.lax.axis_index("dp")
        tp = jax.lax.axis_index("tp")
        tp_right = jax.lax.rem(tp + 1, 4)
        tp_left = jax.lax.rem(tp + 3, 4)
        dp_other = 1 - dp
        barrier = pltpu.get_barrier_semaphore()
        pl.semaphore_signal(
            barrier, 1, device_id={"tp": tp_left}, device_id_type=pl.DeviceIdType.MESH
        )
        pl.semaphore_signal(
            barrier, 1, device_id={"dp": dp_other}, device_id_type=pl.DeviceIdType.MESH
        )
        pl.semaphore_wait(barrier, 2)
        along_tp = pltpu.make_async_remote_copy(
            x_hbm, tp_hbm, sems.at[0], sems.at[1], device_id={"tp": tp_right},
            device_id_type=pl.DeviceIdType.MESH,
        )
        along_dp = pltpu.make_async_remote_copy(
            x_hbm, dp_hbm, sems.at[2], sems.at[3], device_id=(dp_other, tp),
            device_id_type=pl.DeviceIdType.MESH,
        )
        along_tp.start()
        along_dp.start()
        along_tp.wait()
        along_dp.wait()

    def fn(x):
        import numpy as np

        mesh = Mesh(np.array(jax.devices()[:8]).reshape(2, 4), ("dp", "tp"))
        both = P(("dp", "tp"))

        def per_device(block):
            return pl.pallas_call(
                mesh_2d_kernel,
                out_shape=(f32(8, 128), f32(8, 128)),
                in_specs=[pl.BlockSpec(memory_space=ANY)],
                out_specs=(pl.BlockSpec(memory_space=ANY), pl.BlockSpec(memory_space=ANY)),
                scratch_shapes=[pltpu.SemaphoreType.DMA((4,))],
                compiler_params=pltpu.CompilerParams(collective_id=0),
            )(block)

        return jax.shard_map(
            per_device, mesh=mesh, in_specs=both, out_specs=(both, both), check_vma=False
        )(x)

    return fn, (f32(64, 128),)


def narrow_casts():
    """Conversions between 8/16-bit integers, f16, f32, bf16 and s32."""

    def narrow_casts_kernel(s8_ref, u8_ref, s16_ref, u16_ref, h_ref, x_ref, *o_refs):
        s8, u8, s16, u16, h, x = (r[...] for r in (s8_ref, u8_ref, s16_ref, u16_ref, h_ref, x_ref))
        results = [
            s8.astype(jnp.float32),
            u8.astype(jnp.float32),
            s8.astype(jnp.int32),
            u8.astype(jnp.int32),
            x.astype(jnp.int8),
            x.astype(jnp.uint8),
            (s8.astype(jnp.int32) * 3).astype(jnp.int8),
            s16.astype(jnp.float32),
            u16.astype(jnp.int32),
            h.astype(jnp.float32),
            x.astype(jnp.float16),
            s8.astype(jnp.uint8),
            s8.astype(jnp.bfloat16),
            x.astype(jnp.int16),
            x.astype(jnp.uint16),
        ]
        for o_ref, result in zip(o_refs, results):
            o_ref[...] = result

    def fn(s8, u8, s16, u16, h, x):
        def out(dtype):
            return jax.ShapeDtypeStruct((32, 128), dtype)

        return pl.pallas_call(
            narrow_casts_kernel,
            out_shape=[
                out(jnp.float32), out(jnp.float32), out(jnp.int32), out(jnp.int32),
                out(jnp.int8), out(jnp.uint8), out(jnp.int8), out(jnp.float32),
                out(jnp.int32), out(jnp.float32), out(jnp.float16), out(jnp.uint8),
                out(jnp.bfloat16), out(jnp.int16), out(jnp.uint16),
            ],
        )(s8, u8, s16, u16, h, x)

    def arg(dtype):
        return jax.ShapeDtypeStruct((32, 128), dtype)

    return fn, (
        arg(jnp.int8), arg(jnp.uint8), arg(jnp.int16), arg(jnp.uint16), arg(jnp.float16),
        f32(32, 128),
    )


def narrow_arith():
    """Arithmetic, comparisons and selects on int16 / uint16 tiles, and int8 data widened to int32."""

    def narrow_arith_kernel(a_ref, b_ref, u_ref, c_ref, d_ref, *o_refs):
        a, b, u = a_ref[...], b_ref[...], u_ref[...]
        wide = c_ref[...].astype(jnp.int32) + d_ref[...].astype(jnp.int32)
        results = [
            a + b,
            a * b,
            jnp.where(u > jnp.uint16(100), a, b),
            a & b,
            wide.astype(jnp.int8),
        ]
        for o_ref, result in zip(o_refs, results):
            o_ref[...] = result

    def fn(a, b, u, c, d):
        def out(dtype):
            return jax.ShapeDtypeStruct((32, 128), dtype)

        i16, i8 = out(jnp.int16), out(jnp.int8)
        return pl.pallas_call(
            narrow_arith_kernel, out_shape=[i16, i16, i16, i16, i8]
        )(a, b, u, c, d)

    def arg(dtype):
        return jax.ShapeDtypeStruct((32, 128), dtype)

    return fn, (arg(jnp.int16), arg(jnp.int16), arg(jnp.uint16), arg(jnp.int8), arg(jnp.int8))


def int8_dot():
    """`int8 x int8 -> int32` on the MXU."""

    def int8_dot_kernel(a_ref, b_ref, o_ref):
        o_ref[...] = jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.int32)

    def fn(a, b):
        out = jax.ShapeDtypeStruct((128, 128), jnp.int32)
        return pl.pallas_call(int8_dot_kernel, out_shape=out)(a, b)

    i8 = jax.ShapeDtypeStruct((128, 128), jnp.int8)
    return fn, (i8, i8)


def tile_extras():
    """Concatenation, tiling along lanes, `where` with a literal, and a -inf tile."""

    def tile_extras_kernel(x_ref, y_ref, cat_ref, tile_ref, sel_ref, rev_ref, ninf_ref):
        x, y = x_ref[...], y_ref[...]
        cat_ref[...] = jnp.concatenate([x, y], axis=1)
        tile_ref[...] = jnp.tile(x, (1, 2))
        sel_ref[...] = jnp.where(x > y, x, 0.0)
        rev_ref[...] = jnp.where(x > y, 1.0, y)
        ninf_ref[...] = jnp.full((8, 128), -jnp.inf, jnp.float32)

    def fn(x, y):
        return pl.pallas_call(
            tile_extras_kernel,
            out_shape=[f32(8, 256), f32(8, 256), f32(8, 128), f32(8, 128), f32(8, 128)],
        )(x, y)

    return fn, (f32(8, 128), f32(8, 128))


def while_loop():
    """`lax.while_loop` that is not a counted loop: `scf.while` with a vector carry."""

    def while_loop_kernel(x_ref, o_ref):
        def cond(carry):
            i, _ = carry
            return i * i < 50

        def body(carry):
            i, acc = carry
            return i + 1, acc + x_ref[...]

        init = (jnp.int32(0), jnp.zeros((8, 128), jnp.float32))
        _, acc = jax.lax.while_loop(cond, body, init)
        o_ref[...] = acc

    def fn(x):
        return pl.pallas_call(while_loop_kernel, out_shape=f32(8, 128))(x)

    return fn, (f32(8, 128),)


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
    "more_math": more_math,
    "casts": casts,
    "reductions": reductions,
    "ref_slices": ref_slices,
    "double_buffer": double_buffer,
    "dot_options": dot_options,
    "dot_high": dot_high,
    "smem_grid": smem_grid,
    "remote_copy": remote_copy,
    "flash_attention": flash_attention,
    "tile_shapes": tile_shapes,
    "tile_extras": tile_extras,
    "bitwise": bitwise,
    "when_else": when_else,
    "while_loop": while_loop,
    "gather_extract": gather_extract,
    "run_scoped": run_scoped,
    "scalar_prefetch": scalar_prefetch,
    "semaphores": semaphores,
    "masked_store": masked_store,
    "stream_out": stream_out,
    "narrow_casts": narrow_casts,
    "narrow_arith": narrow_arith,
    "int8_dot": int8_dot,
    "mesh_ring": mesh_ring,
    "mesh_2d": mesh_2d,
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
