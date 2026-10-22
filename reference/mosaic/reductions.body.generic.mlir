"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg2: memref<1x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<1x128xi32, #tpu.memory_space<vmem>>, %arg4: memref<1x128xi32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %3 = "stable_mosaic.arith.constant"() {value = dense<0x7F800000> : vector<128xf32>} : () -> vector<128xf32>
    %4 = "stable_mosaic.vector.multi_reduction"(%2, %3) {kind = #vector.kind<minimumf>, reduction_dims = array<i64: 0>} : (vector<8x128xf32>, vector<128xf32>) -> vector<128xf32>
    %5 = "stable_mosaic.vector.shape_cast"(%4) : (vector<128xf32>) -> vector<1x128xf32>
    %6 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %7 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %8 = "stable_mosaic.vector.load"(%arg2, %6, %7) : (memref<1x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<1x128xf32>
    "stable_mosaic.tpu.vector_store"(%5, %arg2, %6, %7) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<1x128xf32>, memref<1x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %9 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %10 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %11 = "stable_mosaic.vector.load"(%arg1, %9, %10) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    %12 = "stable_mosaic.arith.constant"() {value = dense<0> : vector<128xi32>} : () -> vector<128xi32>
    %13 = "stable_mosaic.vector.multi_reduction"(%11, %12) {kind = #vector.kind<add>, reduction_dims = array<i64: 0>} : (vector<8x128xi32>, vector<128xi32>) -> vector<128xi32>
    %14 = "stable_mosaic.vector.shape_cast"(%13) : (vector<128xi32>) -> vector<1x128xi32>
    %15 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %16 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %17 = "stable_mosaic.vector.load"(%arg3, %15, %16) : (memref<1x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<1x128xi32>
    "stable_mosaic.tpu.vector_store"(%14, %arg3, %15, %16) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<1x128xi32>, memref<1x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %18 = "stable_mosaic.arith.constant"() {value = dense<-2147483648> : vector<128xi32>} : () -> vector<128xi32>
    %19 = "stable_mosaic.vector.multi_reduction"(%11, %18) {kind = #vector.kind<maxsi>, reduction_dims = array<i64: 0>} : (vector<8x128xi32>, vector<128xi32>) -> vector<128xi32>
    %20 = "stable_mosaic.vector.shape_cast"(%19) : (vector<128xi32>) -> vector<1x128xi32>
    %21 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %22 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %23 = "stable_mosaic.vector.load"(%arg4, %21, %22) : (memref<1x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<1x128xi32>
    "stable_mosaic.tpu.vector_store"(%20, %arg4, %21, %22) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<1x128xi32>, memref<1x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<1x128xf32, #tpu.memory_space<vmem>>, memref<1x128xi32, #tpu.memory_space<vmem>>, memref<1x128xi32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "reductions_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
