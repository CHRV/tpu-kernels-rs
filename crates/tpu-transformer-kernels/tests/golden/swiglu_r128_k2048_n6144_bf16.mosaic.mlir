"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg4: i32, %arg5: memref<128x2048xbf16, #tpu.memory_space<vmem>>, %arg6: memref<256x2048xbf16, #tpu.memory_space<vmem>>, %arg7: memref<256x2048xbf16, #tpu.memory_space<vmem>>, %arg8: memref<128x256xbf16, #tpu.memory_space<vmem>>):
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.vector.load"(%arg5, %4, %4) : (memref<128x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<128x2048xbf16>
    %6 = "stable_mosaic.vector.load"(%arg6, %4, %4) : (memref<256x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<256x2048xbf16>
    %7 = "stable_mosaic.vector.load"(%arg7, %4, %4) : (memref<256x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<256x2048xbf16>
    %8 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128x256xf32>} : () -> vector<128x256xf32>
    %9 = "stable_mosaic.tpu.matmul"(%5, %6, %8) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<128x2048xbf16>, vector<256x2048xbf16>, vector<128x256xf32>) -> vector<128x256xf32>
    %10 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128x256xf32>} : () -> vector<128x256xf32>
    %11 = "stable_mosaic.tpu.matmul"(%5, %7, %10) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<128x2048xbf16>, vector<256x2048xbf16>, vector<128x256xf32>) -> vector<128x256xf32>
    %12 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %13 = "stable_mosaic.vector.broadcast"(%12) : (f32) -> vector<128x256xf32>
    %14 = "stable_mosaic.arith.subf"(%13, %9) {fastmath = #arith.fastmath<none>} : (vector<128x256xf32>, vector<128x256xf32>) -> vector<128x256xf32>
    %15 = "stable_mosaic.math.exp"(%14) {fastmath = #arith.fastmath<none>} : (vector<128x256xf32>) -> vector<128x256xf32>
    %16 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
    %17 = "stable_mosaic.vector.broadcast"(%16) : (f32) -> vector<128x256xf32>
    %18 = "stable_mosaic.arith.addf"(%17, %15) {fastmath = #arith.fastmath<none>} : (vector<128x256xf32>, vector<128x256xf32>) -> vector<128x256xf32>
    %19 = "stable_mosaic.arith.divf"(%9, %18) {fastmath = #arith.fastmath<none>} : (vector<128x256xf32>, vector<128x256xf32>) -> vector<128x256xf32>
    %20 = "stable_mosaic.arith.mulf"(%19, %11) {fastmath = #arith.fastmath<none>} : (vector<128x256xf32>, vector<128x256xf32>) -> vector<128x256xf32>
    %21 = "stable_mosaic.arith.truncf"(%20) : (vector<128x256xf32>) -> vector<128x256xbf16>
    "stable_mosaic.tpu.vector_store"(%21, %arg8, %4, %4) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x256xbf16>, memref<128x256xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>], function_type = (i32, memref<128x2048xbf16, #tpu.memory_space<vmem>>, memref<256x2048xbf16, #tpu.memory_space<vmem>>, memref<256x2048xbf16, #tpu.memory_space<vmem>>, memref<128x256xbf16, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 24>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "swiglu", tpu.core_type = #tpu.core_type<tc>, window_params = [{pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_0, window_bounds = array<i64: 128, 2048>}, {transform_indices = @transform_1, window_bounds = array<i64: 256, 2048>}, {transform_indices = @transform_2, window_bounds = array<i64: 256, 2048>}, {transform_indices = @transform_3, window_bounds = array<i64: 128, 256>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg3: i32):
    %3 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%3, %3) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32):
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg2, %2) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg1: i32):
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg1, %1) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_2"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%0, %arg0) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_3"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
