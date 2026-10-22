module attributes {stable_mosaic.version = 17 : i64} {
  func.func @scoped_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<any>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>} {
    "tpu.region"() ({
      %alloca = memref.alloca() : memref<8x128xf32, #tpu.memory_space<vmem>>
      %0 = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
      tpu.enqueue_dma source(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) target(%alloca : memref<8x128xf32, #tpu.memory_space<vmem>>) target_semaphore(%0 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>)
      tpu.wait_dma2 semaphore(%0 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) dst(%alloca : memref<8x128xf32, #tpu.memory_space<vmem>>)
      %c0 = arith.constant 0 : index
      %c0_0 = arith.constant 0 : index
      %1 = vector.load %alloca[%c0, %c0_0] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      %cst = arith.constant 2.000000e+00 : f32
      %2 = vector.broadcast %cst : f32 to vector<8x128xf32>
      %3 = arith.mulf %1, %2 : vector<8x128xf32>
      %c0_1 = arith.constant 0 : index
      %c0_2 = arith.constant 0 : index
      %4 = vector.load %arg1[%c0_1, %c0_2] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      tpu.vector_store %arg1[%c0_1, %c0_2], %3 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
      tpu.yield
    }) : () -> ()
    return
  }
}
