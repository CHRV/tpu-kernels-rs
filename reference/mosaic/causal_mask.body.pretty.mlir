module attributes {stable_mosaic.version = 17 : i64} {
  func.func @causal_mask_kernel(%arg0: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<128x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c0, %c0_0] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
    %1 = tpu.iota {dimensions = array<i32: 0>} : vector<128x128xi32>
    %2 = tpu.iota {dimensions = array<i32: 1>} : vector<128x128xi32>
    %3 = arith.cmpi sle, %2, %1 : vector<128x128xi32>
    %cst = arith.constant 0xFF800000 : f32
    %4 = vector.broadcast %cst : f32 to vector<128x128xf32>
    %5 = arith.select %3, %0, %4 : vector<128x128xi1>, vector<128x128xf32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %6 = vector.load %arg1[%c0_1, %c0_2] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
    tpu.vector_store %arg1[%c0_1, %c0_2], %5 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
    return
  }
}
