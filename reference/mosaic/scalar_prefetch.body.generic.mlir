"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg4: i32, %arg5: memref<4xi32, #tpu.memory_space<smem>>, %arg6: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg7: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg8: memref<1xi32, #tpu.memory_space<smem>>):
    %6 = "stable_mosaic.arith.index_cast"(%arg4) : (i32) -> index
    %7 = "stable_mosaic.memref.load"(%arg5, %6) : (memref<4xi32, #tpu.memory_space<smem>>, index) -> i32
    %8 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %9 = "stable_mosaic.memref.load"(%arg8, %8) : (memref<1xi32, #tpu.memory_space<smem>>, index) -> i32
    "stable_mosaic.memref.store"(%7, %arg8, %8) : (i32, memref<1xi32, #tpu.memory_space<smem>>, index) -> ()
    %10 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %11 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %12 = "stable_mosaic.vector.load"(%arg6, %10, %11) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %13 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %14 = "stable_mosaic.memref.load"(%arg8, %13) : (memref<1xi32, #tpu.memory_space<smem>>, index) -> i32
    %15 = "stable_mosaic.arith.sitofp"(%14) : (i32) -> f32
    %16 = "stable_mosaic.vector.broadcast"(%15) : (f32) -> vector<8x128xf32>
    %17 = "stable_mosaic.arith.mulf"(%12, %16) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
    %18 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %19 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %20 = "stable_mosaic.vector.load"(%arg7, %18, %19) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%17, %arg7, %18, %19) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], function_type = (i32, memref<4xi32, #tpu.memory_space<smem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<1xi32, #tpu.memory_space<smem>>) -> (), iteration_bounds = array<i64: 4>, scalar_prefetch = 1 : i64, scratch_operands = 1 : i64, sym_name = "prefetch_kernel", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32, %arg3: memref<4xi32, #tpu.memory_space<smem>>):
    %2 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %3 = "stable_mosaic.arith.subi"(%2, %arg2) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %4 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%3, %4) : (i32, i32) -> ()
  }) {function_type = (i32, memref<4xi32, #tpu.memory_space<smem>>) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: memref<4xi32, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %0) : (i32, i32) -> ()
  }) {function_type = (i32, memref<4xi32, #tpu.memory_space<smem>>) -> (i32, i32), sym_name = "transform_1"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
