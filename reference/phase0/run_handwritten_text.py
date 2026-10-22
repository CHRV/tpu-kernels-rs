import base64, json, numpy as np, jax, jax.numpy as jnp
from jax._src import xla_bridge
from jax._src.lib import xla_client as xc
be = xla_bridge.get_backend(); dev = be.devices()[0]

def stablehlo(body_text: str, name: str) -> str:
    cfg = json.dumps({"custom_call_config": {"body": base64.b64encode(body_text.encode()).decode(),
                      "serialization_format": 1, "needs_layout_passes": True}})
    cfg = cfg.replace('"', '\\"')
    t = "tensor<8x128xf32>"
    return f'''module @{name} attributes {{mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32}} {{
  func.func public @main(%arg0: {t}, %arg1: {t}) -> {t} {{
    %0 = stablehlo.custom_call @tpu_custom_call(%arg0, %arg1) {{backend_config = "{cfg}", kernel_name = "{name}"}} : ({t}, {t}) -> {t}
    return %0 : {t}
  }}
}}'''

def run(text, name, x, y):
    exe = be.compile_and_load(stablehlo(text, name).encode(), xc.DeviceList((dev,)), xc.CompileOptions())
    out = exe.execute_sharded([jax.device_put(x, dev), jax.device_put(y, dev)])
    return np.asarray(out.disassemble_into_single_device_arrays()[0][0])

x = np.arange(8*128, dtype=np.float32).reshape(8,128); y = np.full((8,128), 3.0, np.float32)

# A: JAX's generic text with addf -> subf
gen = open("/content/ref/add.body.generic.mlir").read().replace("arith.addf", "arith.subf")
r = run(gen, "sub_from_text", x, y); print("A text(JAX generic, subf) maxerr vs x-y:", float(np.abs(r-(x-y)).max()))

# B: fully hand-written minimal body, mul, version 17
V = "memref<8x128xf32, #tpu.memory_space<vmem>>"; VT = "vector<8x128xf32>"
hand = f'''"builtin.module"() ({{
  "stable_mosaic.func.func"() ({{
  ^bb0(%a: {V}, %b: {V}, %o: {V}):
    %c0 = "stable_mosaic.arith.constant"() {{value = 0 : index}} : () -> index
    %x = "stable_mosaic.vector.load"(%a, %c0, %c0) : ({V}, index, index) -> {VT}
    %y = "stable_mosaic.vector.load"(%b, %c0, %c0) : ({V}, index, index) -> {VT}
    %z = "stable_mosaic.arith.mulf"(%x, %y) {{fastmath = #arith.fastmath<none>}} : ({VT}, {VT}) -> {VT}
    "stable_mosaic.tpu.vector_store"(%z, %o, %c0, %c0) {{add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>}} : ({VT}, {V}, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }}) {{dimension_semantics = [], function_type = ({V}, {V}, {V}) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "hand_mul", tpu.core_type = #tpu.core_type<tc>}} : () -> ()
}}) {{stable_mosaic.version = 17 : i64}} : () -> ()
'''
open("/content/ref/hand_mul.body.generic.mlir","w").write(hand)
r = run(hand, "hand_mul", x, y); print("B hand-written text (mulf) maxerr vs x*y:", float(np.abs(r-(x*y)).max()))

# C: same hand body at an older version (15) -> exercises libtpu upgrade path
r = run(hand.replace("stable_mosaic.version = 17", "stable_mosaic.version = 15"), "hand_mul_v15", x, y)
print("C version 15 maxerr:", float(np.abs(r-(x*y)).max()))
open("/content/ref/hand_mul.stablehlo.mlir","w").write(stablehlo(hand, "hand_mul"))
