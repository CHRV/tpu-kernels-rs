"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<1xi32, #tpu.memory_space<smem>>, %arg1: memref<128x2048xbf16, #tpu.memory_space<vmem>>, %arg2: memref<16x2048xbf16, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %2 = "stable_mosaic.arith.index_cast"(%1) : (i32) -> index
    %3 = "stable_mosaic.memref.load"(%arg0, %2) : (memref<1xi32, #tpu.memory_space<smem>>, index) -> i32
    %4 = "stable_mosaic.vector.load"(%arg1, %0, %0) : (memref<128x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<128x2048xbf16>
    %5 = "stable_mosaic.arith.extf"(%4) : (vector<128x2048xbf16>) -> vector<128x2048xf32>
    %6 = "stable_mosaic.arith.constant"() {value = 128 : i32} : () -> i32
    %7 = "stable_mosaic.arith.subi"(%6, %3) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %8 = "stable_mosaic.arith.constant"() {value = 128 : i32} : () -> i32
    %9 = "stable_mosaic.arith.remsi"(%7, %8) : (i32, i32) -> i32
    %10 = "stable_mosaic.tpu.dynamic_rotate"(%5, %9) {dimension = 0 : si32} : (vector<128x2048xf32>, i32) -> vector<128x2048xf32>
    %11 = "stable_mosaic.vector.extract_strided_slice"(%10) {offsets = [0, 0], sizes = [16, 2048], strides = [1, 1]} : (vector<128x2048xf32>) -> vector<16x2048xf32>
    %12 = "stable_mosaic.arith.truncf"(%11) : (vector<16x2048xf32>) -> vector<16x2048xbf16>
    "stable_mosaic.tpu.vector_store"(%12, %arg2, %0, %0) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<16x2048xbf16>, memref<16x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<1xi32, #tpu.memory_space<smem>>, memref<128x2048xbf16, #tpu.memory_space<vmem>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 1 : i64, scratch_operands = 0 : i64, sym_name = "take_rows", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
