"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<8x256xf32, #tpu.memory_space<vmem>>, %arg3: memref<8x256xf32, #tpu.memory_space<vmem>>, %arg4: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg5: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg6: memref<8x128xf32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.vector.load"(%arg1, %3, %4) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %6 = "stable_mosaic.tpu.concatenate"(%2, %5) {dimension = 1 : i32} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x256xf32>
    %7 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %8 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %9 = "stable_mosaic.vector.load"(%arg2, %7, %8) : (memref<8x256xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x256xf32>
    "stable_mosaic.tpu.vector_store"(%6, %arg2, %7, %8) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x256xf32>, memref<8x256xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %10 = "stable_mosaic.tpu.concatenate"(%2, %2) {dimension = 1 : i32} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x256xf32>
    %11 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %12 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %13 = "stable_mosaic.vector.load"(%arg3, %11, %12) : (memref<8x256xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x256xf32>
    "stable_mosaic.tpu.vector_store"(%10, %arg3, %11, %12) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x256xf32>, memref<8x256xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %14 = "stable_mosaic.arith.cmpf"(%2, %5) {fastmath = #arith.fastmath<none>, predicate = 2 : i64} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xi1>
    %15 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %16 = "stable_mosaic.vector.broadcast"(%15) : (f32) -> vector<8x128xf32>
    %17 = "stable_mosaic.arith.select"(%14, %2, %16) : (vector<8x128xi1>, vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
    %18 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %19 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %20 = "stable_mosaic.vector.load"(%arg4, %18, %19) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%17, %arg4, %18, %19) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %21 = "stable_mosaic.arith.cmpf"(%2, %5) {fastmath = #arith.fastmath<none>, predicate = 2 : i64} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xi1>
    %22 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
    %23 = "stable_mosaic.vector.broadcast"(%22) : (f32) -> vector<8x128xf32>
    %24 = "stable_mosaic.arith.select"(%21, %23, %5) : (vector<8x128xi1>, vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
    %25 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %26 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %27 = "stable_mosaic.vector.load"(%arg5, %25, %26) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%24, %arg5, %25, %26) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %28 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
    %29 = "stable_mosaic.vector.broadcast"(%28) : (f32) -> vector<8x128xf32>
    %30 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %31 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %32 = "stable_mosaic.vector.load"(%arg6, %30, %31) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%29, %arg6, %30, %31) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x256xf32, #tpu.memory_space<vmem>>, memref<8x256xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "tile_extras_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
