module attributes {stable_mosaic.version = 17 : i64} {
  func.func @casts_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg2: memref<8x128xbf16, #tpu.memory_space<vmem>>, %arg3: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg4: memref<8x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %1 = arith.truncf %0 : vector<8x128xf32> to vector<8x128xbf16>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %2 = vector.load %arg2[%c0_1, %c0_2] : memref<8x128xbf16, #tpu.memory_space<vmem>>, vector<8x128xbf16>
    tpu.vector_store %arg2[%c0_1, %c0_2], %1 {strides = array<i32>} : memref<8x128xbf16, #tpu.memory_space<vmem>>, vector<8x128xbf16>, 
    %3 = arith.fptosi %0 : vector<8x128xf32> to vector<8x128xi32>
    %c0_3 = arith.constant 0 : index
    %c0_4 = arith.constant 0 : index
    %4 = vector.load %arg3[%c0_3, %c0_4] : memref<8x128xi32, #tpu.memory_space<vmem>>, vector<8x128xi32>
    tpu.vector_store %arg3[%c0_3, %c0_4], %3 {strides = array<i32>} : memref<8x128xi32, #tpu.memory_space<vmem>>, vector<8x128xi32>, 
    %c0_5 = arith.constant 0 : index
    %c0_6 = arith.constant 0 : index
    %5 = vector.load %arg1[%c0_5, %c0_6] : memref<8x128xi32, #tpu.memory_space<vmem>>, vector<8x128xi32>
    %6 = arith.sitofp %5 : vector<8x128xi32> to vector<8x128xf32>
    %c0_7 = arith.constant 0 : index
    %c0_8 = arith.constant 0 : index
    %7 = vector.load %arg4[%c0_7, %c0_8] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg4[%c0_7, %c0_8], %6 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    return
  }
}
