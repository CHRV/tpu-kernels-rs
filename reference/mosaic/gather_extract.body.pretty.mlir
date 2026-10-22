module attributes {stable_mosaic.version = 17 : i64} {
  func.func @gather_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg2: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<1x1xf32, #tpu.memory_space<smem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %1 = vector.load %arg1[%c0_1, %c0_2] : memref<8x128xi32, #tpu.memory_space<vmem>>, vector<8x128xi32>
    %c0_i32 = arith.constant 0 : i32
    %2 = vector.broadcast %c0_i32 : i32 to vector<8x128xi32>
    %3 = arith.cmpi slt, %1, %2 : vector<8x128xi32>
    %c128_i32 = arith.constant 128 : i32
    %4 = vector.broadcast %c128_i32 : i32 to vector<8x128xi32>
    %5 = arith.addi %1, %4 : vector<8x128xi32>
    %6 = arith.select %3, %5, %1 : vector<8x128xi1>, vector<8x128xi32>
    %7 = vector.shape_cast %6 : vector<8x128xi32> to vector<8x128x1xi32>
    %8 = vector.shape_cast %7 : vector<8x128x1xi32> to vector<8x128xi32>
    %9 = tpu.dynamic_gather %0[%8] in [1] : vector<8x128xf32>, vector<8x128xi32> -> vector<8x128xf32>
    %c0_3 = arith.constant 0 : index
    %c0_4 = arith.constant 0 : index
    %10 = vector.load %arg2[%c0_3, %c0_4] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg2[%c0_3, %c0_4], %9 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    %11 = vector.extract_strided_slice %0 offsets = [0, 0], sizes = [1, 1], strides = [1, 1] : vector<8x128xf32> to vector<1x1xf32>
    %12 = vector.extract %11[0, 0] : f32 from vector<1x1xf32>
    %c0_5 = arith.constant 0 : index
    %c0_6 = arith.constant 0 : index
    %13 = memref.load %arg3[%c0_5, %c0_6] : memref<1x1xf32, #tpu.memory_space<smem>>
    memref.store %12, %arg3[%c0_5, %c0_6] : memref<1x1xf32, #tpu.memory_space<smem>>
    return
  }
}
