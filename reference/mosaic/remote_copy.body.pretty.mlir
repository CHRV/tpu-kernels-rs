module attributes {stable_mosaic.version = 17 : i64} {
  func.func @remote_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<any>>, %arg1: memref<8x128xf32, #tpu.memory_space<any>>, %arg2: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, %arg3: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 2 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %0 = tpu.sem_barrier : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c1_i32 = arith.constant 1 : i32
    %c1_i32_0 = arith.constant 1 : i32
    tpu.sem_signal %0, %c1_i32 device_id %c1_i32_0 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c1_i32_1 = arith.constant 1 : i32
    %true = arith.constant true
    tpu.sem_wait %0, %c1_i32_1 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c1_i32_2 = arith.constant 1 : i32
    tpu.enqueue_dma source(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) target(%arg1 : memref<8x128xf32, #tpu.memory_space<any>>) source_semaphore(%arg2 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) target_semaphore(%arg3 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) device_id(%c1_i32_2)
    %c1_i32_3 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    tpu.wait_dma2 semaphore(%arg2 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%arg1 : memref<8x128xf32, #tpu.memory_space<any>>) dst(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) device_id(%c0_i32) core_id(%c0_i32)
    %c1_i32_4 = arith.constant 1 : i32
    tpu.wait_dma2 semaphore(%arg3 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) dst(%arg1 : memref<8x128xf32, #tpu.memory_space<any>>) device_id(%c1_i32_4)
    return
  }
}
