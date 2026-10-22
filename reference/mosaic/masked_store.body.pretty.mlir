module attributes {stable_mosaic.version = 17 : i64} {
  func.func @masked_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %1 = tpu.iota {dimensions = array<i32: 1>} : vector<8x128xi32>
    %cst = arith.constant 2.000000e+00 : f32
    %2 = vector.broadcast %cst : f32 to vector<8x128xf32>
    %3 = arith.mulf %0, %2 : vector<8x128xf32>
    %c100_i32 = arith.constant 100 : i32
    %4 = vector.broadcast %c100_i32 : i32 to vector<8x128xi32>
    %5 = arith.cmpi slt, %1, %4 : vector<8x128xi32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %6 = vector.load %arg1[%c0_1, %c0_2] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg1[%c0_1, %c0_2], %3 masked %5 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, vector<8x128xi1>
    return
  }
}
