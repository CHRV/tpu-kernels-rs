"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<64x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<64x128xf32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 56 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.vector.load"(%arg1, %3, %4) : (memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%2, %arg1, %3, %4) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %6 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 7 : i32} : () -> i32
    %8 = "stable_mosaic.arith.addi"(%6, %7) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %9 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    "stable_mosaic.scf.for"(%6, %8, %9) ({
    ^bb0(%arg2: i32):
      %11 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
      %12 = "stable_mosaic.arith.muli"(%arg2, %11) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %13 = "stable_mosaic.tpu.assume_multiple"(%12) {multiple = 8 : i32} : (i32) -> i32
      %14 = "stable_mosaic.arith.index_cast"(%13) : (i32) -> index
      %15 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %16 = "stable_mosaic.vector.load"(%arg0, %14, %15) : (memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      %17 = "stable_mosaic.arith.constant"() {value = 2.000000e+00 : f32} : () -> f32
      %18 = "stable_mosaic.vector.broadcast"(%17) : (f32) -> vector<8x128xf32>
      %19 = "stable_mosaic.arith.mulf"(%16, %18) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      %20 = "stable_mosaic.arith.index_cast"(%13) : (i32) -> index
      %21 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %22 = "stable_mosaic.vector.load"(%arg1, %20, %21) : (memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      "stable_mosaic.tpu.vector_store"(%19, %arg1, %20, %21) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i32, i32, i32) -> ()
    %10 = "stable_mosaic.arith.constant"() {value = 7 : i32} : () -> i32
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<64x128xf32, #tpu.memory_space<vmem>>, memref<64x128xf32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "ref_slices_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
