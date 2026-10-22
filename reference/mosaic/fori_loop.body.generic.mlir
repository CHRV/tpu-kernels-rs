"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %1 = "stable_mosaic.vector.broadcast"(%0) : (f32) -> vector<8x128xf32>
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %3 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %4 = "stable_mosaic.arith.addi"(%2, %3) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %6 = "stable_mosaic.scf.for"(%2, %4, %5, %1) ({
    ^bb0(%arg2: i32, %arg3: vector<8x128xf32>):
      %11 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %12 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %13 = "stable_mosaic.vector.load"(%arg0, %11, %12) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      %14 = "stable_mosaic.arith.sitofp"(%arg2) : (i32) -> f32
      %15 = "stable_mosaic.vector.broadcast"(%14) : (f32) -> vector<8x128xf32>
      %16 = "stable_mosaic.arith.mulf"(%13, %15) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      %17 = "stable_mosaic.arith.addf"(%arg3, %16) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      "stable_mosaic.scf.yield"(%17) : (vector<8x128xf32>) -> ()
    }) : (i32, i32, i32, vector<8x128xf32>) -> vector<8x128xf32>
    %7 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %8 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %9 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %10 = "stable_mosaic.vector.load"(%arg1, %8, %9) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%6, %arg1, %8, %9) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "fori_loop_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
