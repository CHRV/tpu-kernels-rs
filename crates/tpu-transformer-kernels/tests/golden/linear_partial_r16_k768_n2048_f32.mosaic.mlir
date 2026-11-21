"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg3: i32, %arg4: memref<16x768xf32, #tpu.memory_space<vmem>>, %arg5: memref<1024x768xbf16, #tpu.memory_space<vmem>>, %arg6: memref<16x1024xf32, #tpu.memory_space<vmem>>):
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.vector.load"(%arg4, %3, %3) : (memref<16x768xf32, #tpu.memory_space<vmem>>, index, index) -> vector<16x768xf32>
    %5 = "stable_mosaic.vector.load"(%arg5, %3, %3) : (memref<1024x768xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<1024x768xbf16>
    %6 = "stable_mosaic.arith.truncf"(%4) : (vector<16x768xf32>) -> vector<16x768xbf16>
    %7 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<16x1024xf32>} : () -> vector<16x1024xf32>
    %8 = "stable_mosaic.tpu.matmul"(%6, %5, %7) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<16x768xbf16>, vector<1024x768xbf16>, vector<16x1024xf32>) -> vector<16x1024xf32>
    "stable_mosaic.tpu.vector_store"(%8, %arg6, %3, %3) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<16x1024xf32>, memref<16x1024xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>], function_type = (i32, memref<16x768xf32, #tpu.memory_space<vmem>>, memref<1024x768xbf16, #tpu.memory_space<vmem>>, memref<16x1024xf32, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "linear_partial", tpu.core_type = #tpu.core_type<tc>, window_params = [{pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_0, window_bounds = array<i64: 16, 768>}, {transform_indices = @transform_1, window_bounds = array<i64: 1024, 768>}, {transform_indices = @transform_2, window_bounds = array<i64: 16, 1024>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32):
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%2, %2) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg1: i32):
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg1, %1) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%0, %arg0) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_2"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
