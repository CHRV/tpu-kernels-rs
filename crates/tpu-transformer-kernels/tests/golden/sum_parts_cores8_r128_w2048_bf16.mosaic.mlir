"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg3: i32, %arg4: memref<1024x1024xf32, #tpu.memory_space<vmem>>, %arg5: memref<128x1024xbf16, #tpu.memory_space<vmem>>, %arg6: memref<128x1024xbf16, #tpu.memory_space<vmem>>):
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.vector.load"(%arg4, %3, %3) : (memref<1024x1024xf32, #tpu.memory_space<vmem>>, index, index) -> vector<1024x1024xf32>
    %5 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [0, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %6 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [128, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %7 = "stable_mosaic.arith.addf"(%5, %6) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %8 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [256, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %9 = "stable_mosaic.arith.addf"(%7, %8) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %10 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [384, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %11 = "stable_mosaic.arith.addf"(%9, %10) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %12 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [512, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %13 = "stable_mosaic.arith.addf"(%11, %12) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %14 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [640, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %15 = "stable_mosaic.arith.addf"(%13, %14) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %16 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [768, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %17 = "stable_mosaic.arith.addf"(%15, %16) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %18 = "stable_mosaic.vector.extract_strided_slice"(%4) {offsets = [896, 0], sizes = [128, 1024], strides = [1, 1]} : (vector<1024x1024xf32>) -> vector<128x1024xf32>
    %19 = "stable_mosaic.arith.addf"(%17, %18) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %20 = "stable_mosaic.vector.load"(%arg5, %3, %3) : (memref<128x1024xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<128x1024xbf16>
    %21 = "stable_mosaic.arith.extf"(%20) : (vector<128x1024xbf16>) -> vector<128x1024xf32>
    %22 = "stable_mosaic.arith.addf"(%19, %21) {fastmath = #arith.fastmath<none>} : (vector<128x1024xf32>, vector<128x1024xf32>) -> vector<128x1024xf32>
    %23 = "stable_mosaic.arith.truncf"(%22) : (vector<128x1024xf32>) -> vector<128x1024xbf16>
    "stable_mosaic.tpu.vector_store"(%23, %arg6, %3, %3) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x1024xbf16>, memref<128x1024xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>], function_type = (i32, memref<1024x1024xf32, #tpu.memory_space<vmem>>, memref<128x1024xbf16, #tpu.memory_space<vmem>>, memref<128x1024xbf16, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "sum_parts", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 1024, 1024>}, {transform_indices = @transform_1, window_bounds = array<i64: 128, 1024>}, {transform_indices = @transform_2, window_bounds = array<i64: 128, 1024>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32):
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%2, %arg2) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg1: i32):
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%1, %arg1) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%0, %arg0) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_2"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
