module attributes {stable_mosaic.version = 17 : i64} {
  func.func @tile_extras_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<8x256xf32, #tpu.memory_space<vmem>>, %arg3: memref<8x256xf32, #tpu.memory_space<vmem>>, %arg4: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg5: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg6: memref<8x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %1 = vector.load %arg1[%c0_1, %c0_2] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %2 = tpu.concatenate %0, %1 in 1 : vector<8x128xf32>, vector<8x128xf32> -> vector<8x256xf32>
    %c0_3 = arith.constant 0 : index
    %c0_4 = arith.constant 0 : index
    %3 = vector.load %arg2[%c0_3, %c0_4] : memref<8x256xf32, #tpu.memory_space<vmem>>, vector<8x256xf32>
    tpu.vector_store %arg2[%c0_3, %c0_4], %2 {strides = array<i32>} : memref<8x256xf32, #tpu.memory_space<vmem>>, vector<8x256xf32>, 
    %4 = tpu.concatenate %0, %0 in 1 : vector<8x128xf32>, vector<8x128xf32> -> vector<8x256xf32>
    %c0_5 = arith.constant 0 : index
    %c0_6 = arith.constant 0 : index
    %5 = vector.load %arg3[%c0_5, %c0_6] : memref<8x256xf32, #tpu.memory_space<vmem>>, vector<8x256xf32>
    tpu.vector_store %arg3[%c0_5, %c0_6], %4 {strides = array<i32>} : memref<8x256xf32, #tpu.memory_space<vmem>>, vector<8x256xf32>, 
    %6 = arith.cmpf ogt, %0, %1 : vector<8x128xf32>
    %cst = arith.constant 0.000000e+00 : f32
    %7 = vector.broadcast %cst : f32 to vector<8x128xf32>
    %8 = arith.select %6, %0, %7 : vector<8x128xi1>, vector<8x128xf32>
    %c0_7 = arith.constant 0 : index
    %c0_8 = arith.constant 0 : index
    %9 = vector.load %arg4[%c0_7, %c0_8] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg4[%c0_7, %c0_8], %8 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    %10 = arith.cmpf ogt, %0, %1 : vector<8x128xf32>
    %cst_9 = arith.constant 1.000000e+00 : f32
    %11 = vector.broadcast %cst_9 : f32 to vector<8x128xf32>
    %12 = arith.select %10, %11, %1 : vector<8x128xi1>, vector<8x128xf32>
    %c0_10 = arith.constant 0 : index
    %c0_11 = arith.constant 0 : index
    %13 = vector.load %arg5[%c0_10, %c0_11] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg5[%c0_10, %c0_11], %12 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    %cst_12 = arith.constant 0xFF800000 : f32
    %14 = vector.broadcast %cst_12 : f32 to vector<8x128xf32>
    %c0_13 = arith.constant 0 : index
    %c0_14 = arith.constant 0 : index
    %15 = vector.load %arg6[%c0_13, %c0_14] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg6[%c0_13, %c0_14], %14 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    return
  }
}
