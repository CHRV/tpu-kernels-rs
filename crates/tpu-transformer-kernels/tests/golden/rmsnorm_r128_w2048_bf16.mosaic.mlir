"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<128x2048xbf16, #tpu.memory_space<vmem>>, %arg1: memref<1x2048xf32, #tpu.memory_space<vmem>>, %arg2: memref<128x2048xbf16, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.vector.load"(%arg0, %0, %0) : (memref<128x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<128x2048xbf16>
    %2 = "stable_mosaic.arith.extf"(%1) : (vector<128x2048xbf16>) -> vector<128x2048xf32>
    %3 = "stable_mosaic.vector.load"(%arg1, %0, %0) : (memref<1x2048xf32, #tpu.memory_space<vmem>>, index, index) -> vector<1x2048xf32>
    %4 = "stable_mosaic.arith.mulf"(%2, %2) {fastmath = #arith.fastmath<none>} : (vector<128x2048xf32>, vector<128x2048xf32>) -> vector<128x2048xf32>
    %5 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128xf32>} : () -> vector<128xf32>
    %6 = "stable_mosaic.vector.multi_reduction"(%4, %5) {kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<128x2048xf32>, vector<128xf32>) -> vector<128xf32>
    %7 = "stable_mosaic.vector.shape_cast"(%6) : (vector<128xf32>) -> vector<128x1xf32>
    %8 = "stable_mosaic.arith.constant"() {value = 2.048000e+03 : f32} : () -> f32
    %9 = "stable_mosaic.vector.broadcast"(%8) : (f32) -> vector<128x1xf32>
    %10 = "stable_mosaic.arith.divf"(%7, %9) {fastmath = #arith.fastmath<none>} : (vector<128x1xf32>, vector<128x1xf32>) -> vector<128x1xf32>
    %11 = "stable_mosaic.arith.constant"() {value = 9.99999997E-7 : f32} : () -> f32
    %12 = "stable_mosaic.vector.broadcast"(%11) : (f32) -> vector<128x1xf32>
    %13 = "stable_mosaic.arith.addf"(%10, %12) {fastmath = #arith.fastmath<none>} : (vector<128x1xf32>, vector<128x1xf32>) -> vector<128x1xf32>
    %14 = "stable_mosaic.math.rsqrt"(%13) {fastmath = #arith.fastmath<none>} : (vector<128x1xf32>) -> vector<128x1xf32>
    %15 = "stable_mosaic.vector.broadcast"(%14) : (vector<128x1xf32>) -> vector<128x2048xf32>
    %16 = "stable_mosaic.vector.broadcast"(%3) : (vector<1x2048xf32>) -> vector<128x2048xf32>
    %17 = "stable_mosaic.arith.mulf"(%2, %15) {fastmath = #arith.fastmath<none>} : (vector<128x2048xf32>, vector<128x2048xf32>) -> vector<128x2048xf32>
    %18 = "stable_mosaic.arith.mulf"(%17, %16) {fastmath = #arith.fastmath<none>} : (vector<128x2048xf32>, vector<128x2048xf32>) -> vector<128x2048xf32>
    %19 = "stable_mosaic.arith.truncf"(%18) : (vector<128x2048xf32>) -> vector<128x2048xbf16>
    "stable_mosaic.tpu.vector_store"(%19, %arg2, %0, %0) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x2048xbf16>, memref<128x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<128x2048xbf16, #tpu.memory_space<vmem>>, memref<1x2048xf32, #tpu.memory_space<vmem>>, memref<128x2048xbf16, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "rmsnorm", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
