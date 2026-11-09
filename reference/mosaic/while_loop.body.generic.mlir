"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
    %1 = "stable_mosaic.vector.broadcast"(%0) : (f32) -> vector<8x128xf32>
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %3:2 = "stable_mosaic.scf.while"(%2, %1) ({
    ^bb0(%arg4: i32, %arg5: vector<8x128xf32>):
      %13 = "stable_mosaic.arith.muli"(%arg4, %arg4) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %14 = "stable_mosaic.arith.constant"() {value = 50 : i32} : () -> i32
      %15 = "stable_mosaic.arith.cmpi"(%13, %14) {predicate = 2 : i64} : (i32, i32) -> i1
      "stable_mosaic.scf.condition"(%15, %arg4, %arg5) : (i1, i32, vector<8x128xf32>) -> ()
    }, {
    ^bb0(%arg2: i32, %arg3: vector<8x128xf32>):
      %7 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
      %8 = "stable_mosaic.arith.addi"(%arg2, %7) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %9 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %10 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %11 = "stable_mosaic.vector.load"(%arg0, %9, %10) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      %12 = "stable_mosaic.arith.addf"(%arg3, %11) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      "stable_mosaic.scf.yield"(%8, %12) : (i32, vector<8x128xf32>) -> ()
    }) : (i32, vector<8x128xf32>) -> (i32, vector<8x128xf32>)
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %6 = "stable_mosaic.vector.load"(%arg1, %4, %5) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%3#1, %arg1, %4, %5) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "while_loop_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
