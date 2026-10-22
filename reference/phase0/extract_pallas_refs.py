import os, re, json, base64, functools
import numpy as np, jax, jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax._src.lib.mlir import ir

OUT = "/content/ref"; os.makedirs(OUT, exist_ok=True)

# 1. elementwise add, single block
def add_kernel(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]
def add(x, y):
    return pl.pallas_call(add_kernel, out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype))(x, y)

# 2. blocked matmul with grid + VMEM accumulator
def mm_kernel(a_ref, b_ref, o_ref, acc_ref):
    k = pl.program_id(2)
    @pl.when(k == 0)
    def _(): acc_ref[...] = jnp.zeros_like(acc_ref)
    acc_ref[...] += jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)
    @pl.when(k == pl.num_programs(2) - 1)
    def _(): o_ref[...] = acc_ref[...]
def matmul(a, b, tm=128, tn=128, tk=128):
    M, K = a.shape; _, N = b.shape
    return pl.pallas_call(
        mm_kernel,
        out_shape=jax.ShapeDtypeStruct((M, N), jnp.float32),
        grid=(M // tm, N // tn, K // tk),
        in_specs=[pl.BlockSpec((tm, tk), lambda i, j, k: (i, k)),
                  pl.BlockSpec((tk, tn), lambda i, j, k: (k, j))],
        out_specs=pl.BlockSpec((tm, tn), lambda i, j, k: (i, j)),
        scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary")),
    )(a, b)

ANYMS = getattr(pl, 'ANY', None) or getattr(pltpu, 'HBM', None) or pltpu.MemorySpace.ANY
print('ANY memory space =', ANYMS)
# 3. manual DMA: HBM -> VMEM copy, compute, VMEM -> HBM
def dma_kernel(x_hbm, o_hbm, buf, sem):
    c = pltpu.make_async_copy(x_hbm, buf, sem); c.start(); c.wait()
    buf[...] = buf[...] * 2.0
    c2 = pltpu.make_async_copy(buf, o_hbm, sem); c2.start(); c2.wait()
def dma(x):
    return pl.pallas_call(
        dma_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        in_specs=[pl.BlockSpec(memory_space=ANYMS)],
        out_specs=pl.BlockSpec(memory_space=ANYMS),
        scratch_shapes=[pltpu.VMEM(x.shape, x.dtype), pltpu.SemaphoreType.DMA],
    )(x)

x = jnp.arange(8*128, dtype=jnp.float32).reshape(8, 128); y = jnp.ones((8,128), jnp.float32)
a = jax.random.normal(jax.random.key(0), (256, 256), jnp.float32)
b = jax.random.normal(jax.random.key(1), (256, 256), jnp.float32)
cases = {"add": (add, (x, y)), "matmul": (matmul, (a, b)), "dma": (dma, (x,))}

def to_text(body: bytes, generic=True):
    from jax._src.interpreters import mlir as jmlir
    from jax._src.lib import tpu
    ctx = jmlir.make_ir_context(); tpu.register_dialect(ctx)
    with ctx:
        ctx.allow_unregistered_dialects = True
        m = ir.Module.parse(body)
        return m.operation.get_asm(print_generic_op_form=generic, enable_debug_info=False)

for name, (fn, args) in cases.items():
    lowered = jax.jit(fn).lower(*args)
    hlo = lowered.as_text()
    open(f"{OUT}/{name}.stablehlo.mlir", "w").write(hlo)
    m = re.search(r'backend_config = "((?:[^"\\]|\\.)*)"', hlo)
    cfg_s = re.sub(r"\\([0-9A-Fa-f]{2})", lambda mm: chr(int(mm.group(1), 16)), m.group(1))
    cfg = json.loads(cfg_s)
    body = base64.b64decode(cfg["custom_call_config"]["body"])
    open(f"{OUT}/{name}.body.bin", "wb").write(body)
    is_bc = body[:4] == b"ML\xefR"
    txt = to_text(body)
    open(f"{OUT}/{name}.body.generic.mlir", "w").write(txt)
    cfg["custom_call_config"]["body"] = "<%d bytes>" % len(body)
    json.dump(cfg, open(f"{OUT}/{name}.config.json", "w"), indent=1)
    # correctness
    got = np.asarray(jax.jit(fn)(*args))
    ref = {"add": lambda: x + y, "matmul": lambda: a @ b, "dma": lambda: x * 2}[name]()
    err = float(np.max(np.abs(got - np.asarray(ref))))
    print(f"== {name}: bytecode={is_bc} body={len(body)}B maxerr={err:.2e} cfg={json.dumps(cfg)}")
print(open(f"{OUT}/add.body.generic.mlir").read())
