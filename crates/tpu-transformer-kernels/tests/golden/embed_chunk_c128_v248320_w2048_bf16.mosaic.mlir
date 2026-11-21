"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg4: i32, %arg5: memref<256xi32, #tpu.memory_space<smem>>, %arg6: memref<16x2048xbf16, #tpu.memory_space<vmem>>, %arg7: memref<16x2048xbf16, #tpu.memory_space<vmem>>):
    %8 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %9 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %10 = "stable_mosaic.arith.muli"(%arg4, %9) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %11 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %12 = "stable_mosaic.arith.addi"(%10, %11) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %13 = "stable_mosaic.arith.index_cast"(%12) : (i32) -> index
    %14 = "stable_mosaic.memref.load"(%arg5, %13) : (memref<256xi32, #tpu.memory_space<smem>>, index) -> i32
    %15 = "stable_mosaic.vector.load"(%arg6, %8, %8) : (memref<16x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<16x2048xbf16>
    %16 = "stable_mosaic.arith.extf"(%15) : (vector<16x2048xbf16>) -> vector<16x2048xf32>
    %17 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<16x2048xi32>
    %18 = "stable_mosaic.vector.broadcast"(%14) : (i32) -> vector<16x2048xi32>
    %19 = "stable_mosaic.arith.cmpi"(%17, %18) {predicate = 0 : i64} : (vector<16x2048xi32>, vector<16x2048xi32>) -> vector<16x2048xi1>
    %20 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %21 = "stable_mosaic.vector.broadcast"(%20) : (f32) -> vector<16x2048xf32>
    %22 = "stable_mosaic.arith.select"(%19, %16, %21) : (vector<16x2048xi1>, vector<16x2048xf32>, vector<16x2048xf32>) -> vector<16x2048xf32>
    %23 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<2048xf32>} : () -> vector<2048xf32>
    %24 = "stable_mosaic.vector.multi_reduction"(%22, %23) {kind = #vector.kind<add>, reduction_dims = array<i64: 0>} : (vector<16x2048xf32>, vector<2048xf32>) -> vector<2048xf32>
    %25 = "stable_mosaic.vector.shape_cast"(%24) : (vector<2048xf32>) -> vector<1x2048xf32>
    %26 = "stable_mosaic.vector.broadcast"(%25) : (vector<1x2048xf32>) -> vector<16x2048xf32>
    %27 = "stable_mosaic.vector.load"(%arg7, %8, %8) : (memref<16x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<16x2048xbf16>
    %28 = "stable_mosaic.arith.extf"(%27) : (vector<16x2048xbf16>) -> vector<16x2048xf32>
    %29 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %30 = "stable_mosaic.arith.remsi"(%arg4, %29) : (i32, i32) -> i32
    %31 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<16x2048xi32>
    %32 = "stable_mosaic.vector.broadcast"(%30) : (i32) -> vector<16x2048xi32>
    %33 = "stable_mosaic.arith.cmpi"(%31, %32) {predicate = 0 : i64} : (vector<16x2048xi32>, vector<16x2048xi32>) -> vector<16x2048xi1>
    %34 = "stable_mosaic.arith.select"(%33, %26, %28) : (vector<16x2048xi1>, vector<16x2048xf32>, vector<16x2048xf32>) -> vector<16x2048xf32>
    %35 = "stable_mosaic.arith.truncf"(%34) : (vector<16x2048xf32>) -> vector<16x2048xbf16>
    "stable_mosaic.tpu.vector_store"(%35, %arg7, %8, %8) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<16x2048xbf16>, memref<16x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], function_type = (i32, memref<256xi32, #tpu.memory_space<smem>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 128>, scalar_prefetch = 1 : i64, scratch_operands = 0 : i64, sym_name = "embed_chunk", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 16, 2048>}, {transform_indices = @transform_1, window_bounds = array<i64: 16, 2048>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32, %arg3: memref<256xi32, #tpu.memory_space<smem>>):
    %3 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %4 = "stable_mosaic.arith.muli"(%arg2, %3) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %5 = "stable_mosaic.arith.index_cast"(%4) : (i32) -> index
    %6 = "stable_mosaic.memref.load"(%arg3, %5) : (memref<256xi32, #tpu.memory_space<smem>>, index) -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%6, %7) : (i32, i32) -> ()
  }) {function_type = (i32, memref<256xi32, #tpu.memory_space<smem>>) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: memref<256xi32, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %1 = "stable_mosaic.arith.divsi"(%arg0, %0) : (i32, i32) -> i32
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%1, %2) : (i32, i32) -> ()
  }) {function_type = (i32, memref<256xi32, #tpu.memory_space<smem>>) -> (i32, i32), sym_name = "transform_1"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
