module attributes {stable_mosaic.version = 17 : i64} {
  func.func @ref_slices_kernel(%arg0: memref<64x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<64x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c56 = arith.constant 56 : index
    %c0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c56, %c0] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %c0_0 = arith.constant 0 : index
    %c0_1 = arith.constant 0 : index
    %1 = vector.load %arg1[%c0_0, %c0_1] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg1[%c0_0, %c0_1], %0 {strides = array<i32>} : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    %c1_i32 = arith.constant 1 : i32
    %c7_i32 = arith.constant 7 : i32
    %2 = arith.addi %c1_i32, %c7_i32 : i32
    %c1_i32_2 = arith.constant 1 : i32
    scf.for %arg2 = %c1_i32 to %2 step %c1_i32_2  : i32 {
      %c8_i32 = arith.constant 8 : i32
      %3 = arith.muli %arg2, %c8_i32 : i32
      %4 = tpu.assume_multiple %3, 8 : i32
      %5 = arith.index_cast %4 : i32 to index
      %c0_4 = arith.constant 0 : index
      %6 = vector.load %arg0[%5, %c0_4] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      %cst = arith.constant 2.000000e+00 : f32
      %7 = vector.broadcast %cst : f32 to vector<8x128xf32>
      %8 = arith.mulf %6, %7 : vector<8x128xf32>
      %9 = arith.index_cast %4 : i32 to index
      %c0_5 = arith.constant 0 : index
      %10 = vector.load %arg1[%9, %c0_5] : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      tpu.vector_store %arg1[%9, %c0_5], %8 {strides = array<i32>} : memref<64x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    }
    %c7_i32_3 = arith.constant 7 : i32
    return
  }
}
