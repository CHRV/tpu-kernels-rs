"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg4: i32, %arg5: memref<2xi32, #tpu.memory_space<smem>>, %arg6: memref<16x2048xbf16, #tpu.memory_space<vmem>>, %arg7: memref<16x2048xbf16, #tpu.memory_space<vmem>>):
    %6 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %7 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %8 = "stable_mosaic.arith.index_cast"(%7) : (i32) -> index
    %9 = "stable_mosaic.memref.load"(%arg5, %8) : (memref<2xi32, #tpu.memory_space<smem>>, index) -> i32
    %10 = "stable_mosaic.vector.load"(%arg6, %6, %6) : (memref<16x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<16x2048xbf16>
    %11 = "stable_mosaic.arith.extf"(%10) : (vector<16x2048xbf16>) -> vector<16x2048xf32>
    %12 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<16x2048xi32>
    %13 = "stable_mosaic.vector.broadcast"(%9) : (i32) -> vector<16x2048xi32>
    %14 = "stable_mosaic.arith.cmpi"(%12, %13) {predicate = 0 : i64} : (vector<16x2048xi32>, vector<16x2048xi32>) -> vector<16x2048xi1>
    %15 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %16 = "stable_mosaic.vector.broadcast"(%15) : (f32) -> vector<16x2048xf32>
    %17 = "stable_mosaic.arith.select"(%14, %11, %16) : (vector<16x2048xi1>, vector<16x2048xf32>, vector<16x2048xf32>) -> vector<16x2048xf32>
    %18 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<2048xf32>} : () -> vector<2048xf32>
    %19 = "stable_mosaic.vector.multi_reduction"(%17, %18) {kind = #vector.kind<add>, reduction_dims = array<i64: 0>} : (vector<16x2048xf32>, vector<2048xf32>) -> vector<2048xf32>
    %20 = "stable_mosaic.vector.shape_cast"(%19) : (vector<2048xf32>) -> vector<1x2048xf32>
    %21 = "stable_mosaic.vector.broadcast"(%20) : (vector<1x2048xf32>) -> vector<16x2048xf32>
    %22 = "stable_mosaic.arith.truncf"(%21) : (vector<16x2048xf32>) -> vector<16x2048xbf16>
    "stable_mosaic.tpu.vector_store"(%22, %arg7, %6, %6) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<16x2048xbf16>, memref<16x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], function_type = (i32, memref<2xi32, #tpu.memory_space<smem>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 1>, scalar_prefetch = 1 : i64, scratch_operands = 0 : i64, sym_name = "embed", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 16, 2048>}, {transform_indices = @transform_1, window_bounds = array<i64: 16, 2048>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32, %arg3: memref<2xi32, #tpu.memory_space<smem>>):
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %3 = "stable_mosaic.arith.index_cast"(%2) : (i32) -> index
    %4 = "stable_mosaic.memref.load"(%arg3, %3) : (memref<2xi32, #tpu.memory_space<smem>>, index) -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%4, %5) : (i32, i32) -> ()
  }) {function_type = (i32, memref<2xi32, #tpu.memory_space<smem>>) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: memref<2xi32, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%0, %1) : (i32, i32) -> ()
  }) {function_type = (i32, memref<2xi32, #tpu.memory_space<smem>>) -> (i32, i32), sym_name = "transform_1"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
