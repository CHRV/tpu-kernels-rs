module attributes {stable_mosaic.version = 17 : i64} {
  func.func @tile_shapes_kernel(%arg0: memref<128x256xf32, #tpu.memory_space<vmem>>, %arg1: memref<256x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<2x4x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<128x256xf32, #tpu.memory_space<vmem>>, %arg5: memref<128x256xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c0, %c0_0] : memref<128x256xf32, #tpu.memory_space<vmem>>, vector<128x256xf32>
    %1 = tpu.transpose %0, [1, 0] : vector<128x256xf32> -> vector<256x128xf32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %2 = vector.load %arg1[%c0_1, %c0_2] : memref<256x128xf32, #tpu.memory_space<vmem>>, vector<256x128xf32>
    tpu.vector_store %arg1[%c0_1, %c0_2], %1 {strides = array<i32>} : memref<256x128xf32, #tpu.memory_space<vmem>>, vector<256x128xf32>, 
    %3 = vector.extract_strided_slice %0 offsets = [0, 0], sizes = [8, 128], strides = [1, 1] : vector<128x256xf32> to vector<8x128xf32>
    %4 = vector.shape_cast %3 : vector<8x128xf32> to vector<2x4x128xf32>
    %c0_3 = arith.constant 0 : index
    %c0_4 = arith.constant 0 : index
    %c0_5 = arith.constant 0 : index
    %5 = vector.load %arg2[%c0_3, %c0_4, %c0_5] : memref<2x4x128xf32, #tpu.memory_space<vmem>>, vector<2x4x128xf32>
    tpu.vector_store %arg2[%c0_3, %c0_4, %c0_5], %4 {strides = array<i32>} : memref<2x4x128xf32, #tpu.memory_space<vmem>>, vector<2x4x128xf32>, 
    %6 = vector.extract_strided_slice %0 offsets = [0, 0], sizes = [8, 128], strides = [1, 1] : vector<128x256xf32> to vector<8x128xf32>
    %7 = vector.extract_strided_slice %0 offsets = [8, 128], sizes = [8, 128], strides = [1, 1] : vector<128x256xf32> to vector<8x128xf32>
    %8 = arith.addf %6, %7 : vector<8x128xf32>
    %c0_6 = arith.constant 0 : index
    %c0_7 = arith.constant 0 : index
    %9 = vector.load %arg3[%c0_6, %c0_7] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg3[%c0_6, %c0_7], %8 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    %c3_i32 = arith.constant 3 : i32
    %10 = tpu.dynamic_rotate %0 by %c3_i32 dim 1 : vector<128x256xf32>, i32 -> vector<128x256xf32>
    %c0_8 = arith.constant 0 : index
    %c0_9 = arith.constant 0 : index
    %11 = vector.load %arg4[%c0_8, %c0_9] : memref<128x256xf32, #tpu.memory_space<vmem>>, vector<128x256xf32>
    tpu.vector_store %arg4[%c0_8, %c0_9], %10 {strides = array<i32>} : memref<128x256xf32, #tpu.memory_space<vmem>>, vector<128x256xf32>, 
    %cst = arith.constant 1.000000e+00 : f32
    %12 = vector.broadcast %cst : f32 to vector<128x256xf32>
    %13 = arith.divf %12, %0 : vector<128x256xf32>
    %c0_10 = arith.constant 0 : index
    %c0_11 = arith.constant 0 : index
    %14 = vector.load %arg5[%c0_10, %c0_11] : memref<128x256xf32, #tpu.memory_space<vmem>>, vector<128x256xf32>
    tpu.vector_store %arg5[%c0_10, %c0_11], %13 {strides = array<i32>} : memref<128x256xf32, #tpu.memory_space<vmem>>, vector<128x256xf32>, 
    return
  }
}
