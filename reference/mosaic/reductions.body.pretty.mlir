module attributes {stable_mosaic.version = 17 : i64} {
  func.func @reductions_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg2: memref<1x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<1x128xi32, #tpu.memory_space<vmem>>, %arg4: memref<1x128xi32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg0[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %cst = arith.constant dense<0x7F800000> : vector<128xf32>
    %1 = vector.multi_reduction <minimumf>, %0, %cst [0] : vector<8x128xf32> to vector<128xf32>
    %2 = vector.shape_cast %1 : vector<128xf32> to vector<1x128xf32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %3 = vector.load %arg2[%c0_1, %c0_2] : memref<1x128xf32, #tpu.memory_space<vmem>>, vector<1x128xf32>
    tpu.vector_store %arg2[%c0_1, %c0_2], %2 {strides = array<i32>} : memref<1x128xf32, #tpu.memory_space<vmem>>, vector<1x128xf32>, 
    %c0_3 = arith.constant 0 : index
    %c0_4 = arith.constant 0 : index
    %4 = vector.load %arg1[%c0_3, %c0_4] : memref<8x128xi32, #tpu.memory_space<vmem>>, vector<8x128xi32>
    %cst_5 = arith.constant dense<0> : vector<128xi32>
    %5 = vector.multi_reduction <add>, %4, %cst_5 [0] : vector<8x128xi32> to vector<128xi32>
    %6 = vector.shape_cast %5 : vector<128xi32> to vector<1x128xi32>
    %c0_6 = arith.constant 0 : index
    %c0_7 = arith.constant 0 : index
    %7 = vector.load %arg3[%c0_6, %c0_7] : memref<1x128xi32, #tpu.memory_space<vmem>>, vector<1x128xi32>
    tpu.vector_store %arg3[%c0_6, %c0_7], %6 {strides = array<i32>} : memref<1x128xi32, #tpu.memory_space<vmem>>, vector<1x128xi32>, 
    %cst_8 = arith.constant dense<-2147483648> : vector<128xi32>
    %8 = vector.multi_reduction <maxsi>, %4, %cst_8 [0] : vector<8x128xi32> to vector<128xi32>
    %9 = vector.shape_cast %8 : vector<128xi32> to vector<1x128xi32>
    %c0_9 = arith.constant 0 : index
    %c0_10 = arith.constant 0 : index
    %10 = vector.load %arg4[%c0_9, %c0_10] : memref<1x128xi32, #tpu.memory_space<vmem>>, vector<1x128xi32>
    tpu.vector_store %arg4[%c0_9, %c0_10], %9 {strides = array<i32>} : memref<1x128xi32, #tpu.memory_space<vmem>>, vector<1x128xi32>, 
    return
  }
}
