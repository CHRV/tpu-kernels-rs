"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<128x2048xf32, #tpu.memory_space<vmem>>, %arg1: memref<1x2048xf32, #tpu.memory_space<vmem>>, %arg2: memref<128x2048xf32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.vector.load"(%arg0, %0, %0) : (memref<128x2048xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x2048xf32>
    %2 = "stable_mosaic.vector.load"(%arg1, %0, %0) : (memref<1x2048xf32, #tpu.memory_space<vmem>>, index, index) -> vector<1x2048xf32>
    %3 = "stable_mosaic.arith.mulf"(%1, %1) {fastmath = #arith.fastmath<none>} : (vector<128x2048xf32>, vector<128x2048xf32>) -> vector<128x2048xf32>
    %4 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128xf32>} : () -> vector<128xf32>
    %5 = "stable_mosaic.vector.multi_reduction"(%3, %4) {kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<128x2048xf32>, vector<128xf32>) -> vector<128xf32>
    %6 = "stable_mosaic.vector.shape_cast"(%5) : (vector<128xf32>) -> vector<128x1xf32>
    %7 = "stable_mosaic.arith.constant"() {value = 2.048000e+03 : f32} : () -> f32
    %8 = "stable_mosaic.vector.broadcast"(%7) : (f32) -> vector<128x1xf32>
    %9 = "stable_mosaic.arith.divf"(%6, %8) {fastmath = #arith.fastmath<none>} : (vector<128x1xf32>, vector<128x1xf32>) -> vector<128x1xf32>
    %10 = "stable_mosaic.arith.constant"() {value = 9.99999997E-7 : f32} : () -> f32
    %11 = "stable_mosaic.vector.broadcast"(%10) : (f32) -> vector<128x1xf32>
    %12 = "stable_mosaic.arith.addf"(%9, %11) {fastmath = #arith.fastmath<none>} : (vector<128x1xf32>, vector<128x1xf32>) -> vector<128x1xf32>
    %13 = "stable_mosaic.math.rsqrt"(%12) {fastmath = #arith.fastmath<none>} : (vector<128x1xf32>) -> vector<128x1xf32>
    %14 = "stable_mosaic.vector.broadcast"(%13) : (vector<128x1xf32>) -> vector<128x2048xf32>
    %15 = "stable_mosaic.vector.broadcast"(%2) : (vector<1x2048xf32>) -> vector<128x2048xf32>
    %16 = "stable_mosaic.arith.mulf"(%1, %14) {fastmath = #arith.fastmath<none>} : (vector<128x2048xf32>, vector<128x2048xf32>) -> vector<128x2048xf32>
    %17 = "stable_mosaic.arith.mulf"(%16, %15) {fastmath = #arith.fastmath<none>} : (vector<128x2048xf32>, vector<128x2048xf32>) -> vector<128x2048xf32>
    "stable_mosaic.tpu.vector_store"(%17, %arg2, %0, %0) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x2048xf32>, memref<128x2048xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<128x2048xf32, #tpu.memory_space<vmem>>, memref<1x2048xf32, #tpu.memory_space<vmem>>, memref<128x2048xf32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "rmsnorm", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
