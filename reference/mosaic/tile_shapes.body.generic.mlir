"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<128x256xf32, #tpu.memory_space<vmem>>, %arg1: memref<256x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<2x4x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<128x256xf32, #tpu.memory_space<vmem>>, %arg5: memref<128x256xf32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<128x256xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x256xf32>
    %3 = "stable_mosaic.tpu.transpose"(%2) {permutation = array<i64: 1, 0>} : (vector<128x256xf32>) -> vector<256x128xf32>
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %6 = "stable_mosaic.vector.load"(%arg1, %4, %5) : (memref<256x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<256x128xf32>
    "stable_mosaic.tpu.vector_store"(%3, %arg1, %4, %5) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<256x128xf32>, memref<256x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %7 = "stable_mosaic.vector.extract_strided_slice"(%2) {offsets = [0, 0], sizes = [8, 128], strides = [1, 1]} : (vector<128x256xf32>) -> vector<8x128xf32>
    %8 = "stable_mosaic.vector.shape_cast"(%7) : (vector<8x128xf32>) -> vector<2x4x128xf32>
    %9 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %10 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %11 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %12 = "stable_mosaic.vector.load"(%arg2, %9, %10, %11) : (memref<2x4x128xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<2x4x128xf32>
    "stable_mosaic.tpu.vector_store"(%8, %arg2, %9, %10, %11) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<2x4x128xf32>, memref<2x4x128xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
    %13 = "stable_mosaic.vector.extract_strided_slice"(%2) {offsets = [0, 0], sizes = [8, 128], strides = [1, 1]} : (vector<128x256xf32>) -> vector<8x128xf32>
    %14 = "stable_mosaic.vector.extract_strided_slice"(%2) {offsets = [8, 128], sizes = [8, 128], strides = [1, 1]} : (vector<128x256xf32>) -> vector<8x128xf32>
    %15 = "stable_mosaic.arith.addf"(%13, %14) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
    %16 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %17 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %18 = "stable_mosaic.vector.load"(%arg3, %16, %17) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%15, %arg3, %16, %17) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %19 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %20 = "stable_mosaic.tpu.dynamic_rotate"(%2, %19) {dimension = 1 : si32} : (vector<128x256xf32>, i32) -> vector<128x256xf32>
    %21 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %22 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %23 = "stable_mosaic.vector.load"(%arg4, %21, %22) : (memref<128x256xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x256xf32>
    "stable_mosaic.tpu.vector_store"(%20, %arg4, %21, %22) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x256xf32>, memref<128x256xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %24 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
    %25 = "stable_mosaic.vector.broadcast"(%24) : (f32) -> vector<128x256xf32>
    %26 = "stable_mosaic.arith.divf"(%25, %2) {fastmath = #arith.fastmath<none>} : (vector<128x256xf32>, vector<128x256xf32>) -> vector<128x256xf32>
    %27 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %28 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %29 = "stable_mosaic.vector.load"(%arg5, %27, %28) : (memref<128x256xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x256xf32>
    "stable_mosaic.tpu.vector_store"(%26, %arg5, %27, %28) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x256xf32>, memref<128x256xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<128x256xf32, #tpu.memory_space<vmem>>, memref<256x128xf32, #tpu.memory_space<vmem>>, memref<2x4x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<128x256xf32, #tpu.memory_space<vmem>>, memref<128x256xf32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "tile_shapes_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
