module attributes {stable_mosaic.version = 17 : i64} {
  func.func @fori_loop_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = vector.broadcast %cst : f32 to vector<8x128xf32>
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %1 = arith.addi %c0_i32, %c4_i32 : i32
    %c1_i32 = arith.constant 1 : i32
    %2 = scf.for %arg2 = %c0_i32 to %1 step %c1_i32 iter_args(%arg3 = %0) -> (vector<8x128xf32>)  : i32 {
      %c0_2 = arith.constant 0 : index
      %c0_3 = arith.constant 0 : index
      %4 = vector.load %arg0[%c0_2, %c0_3] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      %5 = arith.sitofp %arg2 : i32 to f32
      %6 = vector.broadcast %5 : f32 to vector<8x128xf32>
      %7 = arith.mulf %4, %6 : vector<8x128xf32>
      %8 = arith.addf %arg3, %7 : vector<8x128xf32>
      scf.yield %8 : vector<8x128xf32>
    }
    %c4_i32_0 = arith.constant 4 : i32
    %c0 = arith.constant 0 : index
    %c0_1 = arith.constant 0 : index
    %3 = vector.load %arg1[%c0, %c0_1] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg1[%c0, %c0_1], %2 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    return
  }
}
