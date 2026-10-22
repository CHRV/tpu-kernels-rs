module attributes {stable_mosaic.version = 17 : i64} {
  func.func @semaphore_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 1 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c2_i32 = arith.constant 2 : i32
    tpu.sem_signal %arg2, %c2_i32 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c1_i32 = arith.constant 1 : i32
    %true = arith.constant true
    tpu.sem_wait %arg2, %c1_i32 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %0 = tpu.sem_read %arg2 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>> -> i32
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %1 = vector.load %arg0[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %2 = arith.sitofp %0 : i32 to f32
    %3 = vector.broadcast %2 : f32 to vector<8x128xf32>
    %4 = arith.addf %1, %3 : vector<8x128xf32>
    %c0_1 = arith.constant 0 : index
    %c0_2 = arith.constant 0 : index
    %5 = vector.load %arg1[%c0_1, %c0_2] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg1[%c0_1, %c0_2], %4 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    %c1_i32_3 = arith.constant 1 : i32
    %true_4 = arith.constant true
    tpu.sem_wait %arg2, %c1_i32_3 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    return
  }
}
