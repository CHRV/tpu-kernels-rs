"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg2: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<1x1xf32, #tpu.memory_space<smem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.vector.load"(%arg1, %3, %4) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.vector.broadcast"(%6) : (i32) -> vector<8x128xi32>
    %8 = "stable_mosaic.arith.cmpi"(%5, %7) {predicate = 2 : i64} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi1>
    %9 = "stable_mosaic.arith.constant"() {value = 128 : i32} : () -> i32
    %10 = "stable_mosaic.vector.broadcast"(%9) : (i32) -> vector<8x128xi32>
    %11 = "stable_mosaic.arith.addi"(%5, %10) {overflowFlags = #arith.overflow<none>} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %12 = "stable_mosaic.arith.select"(%8, %11, %5) : (vector<8x128xi1>, vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %13 = "stable_mosaic.vector.shape_cast"(%12) : (vector<8x128xi32>) -> vector<8x128x1xi32>
    %14 = "stable_mosaic.vector.shape_cast"(%13) : (vector<8x128x1xi32>) -> vector<8x128xi32>
    %15 = "stable_mosaic.tpu.dynamic_gather"(%2, %14) {dimensions = array<i32: 1>} : (vector<8x128xf32>, vector<8x128xi32>) -> vector<8x128xf32>
    %16 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %17 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %18 = "stable_mosaic.vector.load"(%arg2, %16, %17) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%15, %arg2, %16, %17) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %19 = "stable_mosaic.vector.extract_strided_slice"(%2) {offsets = [0, 0], sizes = [1, 1], strides = [1, 1]} : (vector<8x128xf32>) -> vector<1x1xf32>
    %20 = "stable_mosaic.vector.extract"(%19) {static_position = array<i64: 0, 0>} : (vector<1x1xf32>) -> f32
    %21 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %22 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %23 = "stable_mosaic.memref.load"(%arg3, %21, %22) : (memref<1x1xf32, #tpu.memory_space<smem>>, index, index) -> f32
    "stable_mosaic.memref.store"(%20, %arg3, %21, %22) : (f32, memref<1x1xf32, #tpu.memory_space<smem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<1x1xf32, #tpu.memory_space<smem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "gather_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
