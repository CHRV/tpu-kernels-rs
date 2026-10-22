"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32, %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<8x128xf32, #tpu.memory_space<vmem>>):
    %24 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %25 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %26 = "stable_mosaic.vector.load"(%arg3, %24, %25) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %27 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
    %28 = "stable_mosaic.vector.broadcast"(%27) : (f32) -> vector<8x128xf32>
    %29 = "stable_mosaic.arith.addf"(%26, %28) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
    %30 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %31 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %32 = "stable_mosaic.vector.load"(%arg4, %30, %31) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%29, %arg4, %30, %31) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], function_type = (i32, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 4>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "index_map_arith_kernel", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg1: i32):
    %2 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %3 = "stable_mosaic.arith.muli"(%arg1, %2) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %4 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %5 = "stable_mosaic.arith.addi"(%3, %4) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %6 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %8 = "stable_mosaic.arith.cmpi"(%6, %7) {predicate = 0 : i64} : (i32, i32) -> i1
    %9 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %10 = "stable_mosaic.arith.select"(%8, %9, %6) : (i1, i32, i32) -> i32
    %11 = "stable_mosaic.arith.remsi"(%5, %10) : (i32, i32) -> i32
    %12 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %13 = "stable_mosaic.arith.cmpi"(%11, %12) {predicate = 1 : i64} : (i32, i32) -> i1
    %14 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %15 = "stable_mosaic.arith.cmpi"(%11, %14) {predicate = 2 : i64} : (i32, i32) -> i1
    %16 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %17 = "stable_mosaic.arith.cmpi"(%10, %16) {predicate = 2 : i64} : (i32, i32) -> i1
    %18 = "stable_mosaic.arith.xori"(%15, %17) : (i1, i1) -> i1
    %19 = "stable_mosaic.arith.andi"(%18, %13) : (i1, i1) -> i1
    %20 = "stable_mosaic.arith.addi"(%11, %10) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %21 = "stable_mosaic.arith.select"(%19, %20, %11) : (i1, i32, i32) -> i32
    %22 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %23 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%21, %22) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %0) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
