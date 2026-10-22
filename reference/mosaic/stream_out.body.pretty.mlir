module attributes {stable_mosaic.version = 17 : i64} {
  func.func @stream_out_kernel(%arg0: memref<32x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<32x128xf32, #tpu.memory_space<any>>, %arg2: memref<2x8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 2 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %c0_i32 = arith.constant 0 : i32
    %c4_i32 = arith.constant 4 : i32
    %0 = arith.addi %c0_i32, %c4_i32 : i32
    %c1_i32 = arith.constant 1 : i32
    scf.for %arg4 = %c0_i32 to %0 step %c1_i32  : i32 {
      %c2_i32 = arith.constant 2 : i32
      %13 = arith.remsi %arg4, %c2_i32 : i32
      %c2_i32_11 = arith.constant 2 : i32
      %14 = arith.cmpi sge, %arg4, %c2_i32_11 : i32
      %15 = arith.extui %14 : i1 to i32
      %c0_i32_12 = arith.constant 0 : i32
      %16 = arith.cmpi ne, %15, %c0_i32_12 : i32
      scf.if %16 {
        %c2_i32_19 = arith.constant 2 : i32
        %34 = arith.subi %arg4, %c2_i32_19 : i32
        %c8_i32_20 = arith.constant 8 : i32
        %35 = arith.muli %34, %c8_i32_20 : i32
        %36 = tpu.assume_multiple %35, 8 : i32
        %37 = tpu.memref_slice %arg3[%13] : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
        %38 = tpu.memref_squeeze %37 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
        %c0_i32_21 = arith.constant 0 : i32
        %39 = tpu.memref_slice %arg1[%36, %c0_i32_21] : memref<32x128xf32, #tpu.memory_space<any>> -> memref<8x128xf32, #tpu.memory_space<any>>
        %c0_i32_22 = arith.constant 0 : i32
        %c0_i32_23 = arith.constant 0 : i32
        %40 = tpu.memref_slice %arg2[%13, %c0_i32_22, %c0_i32_23] : memref<2x8x128xf32, #tpu.memory_space<vmem>> -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
        %41 = tpu.memref_squeeze %40 : memref<1x8x128xf32, #tpu.memory_space<vmem>> -> memref<8x128xf32, #tpu.memory_space<vmem>>
        tpu.wait_dma2 semaphore(%38 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%41 : memref<8x128xf32, #tpu.memory_space<vmem>>) dst(%39 : memref<8x128xf32, #tpu.memory_space<any>>)
      } else {
      }
      %c8_i32 = arith.constant 8 : i32
      %17 = arith.muli %arg4, %c8_i32 : i32
      %18 = tpu.assume_multiple %17, 8 : i32
      %19 = arith.index_cast %18 : i32 to index
      %c0 = arith.constant 0 : index
      %20 = vector.load %arg0[%19, %c0] : memref<32x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      %cst = arith.constant 1.000000e+00 : f32
      %21 = vector.broadcast %cst : f32 to vector<8x128xf32>
      %22 = arith.addf %20, %21 : vector<8x128xf32>
      %23 = arith.index_cast %13 : i32 to index
      %c0_13 = arith.constant 0 : index
      %c0_14 = arith.constant 0 : index
      %24 = vector.load %arg2[%23, %c0_13, %c0_14] : memref<2x8x128xf32, #tpu.memory_space<vmem>>, vector<1x8x128xf32>
      %25 = vector.shape_cast %24 : vector<1x8x128xf32> to vector<8x128xf32>
      %26 = vector.shape_cast %22 : vector<8x128xf32> to vector<1x8x128xf32>
      tpu.vector_store %arg2[%23, %c0_13, %c0_14], %26 {strides = array<i32>} : memref<2x8x128xf32, #tpu.memory_space<vmem>>, vector<1x8x128xf32>, 
      %c8_i32_15 = arith.constant 8 : i32
      %27 = arith.muli %arg4, %c8_i32_15 : i32
      %28 = tpu.assume_multiple %27, 8 : i32
      %29 = tpu.memref_slice %arg3[%13] : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
      %30 = tpu.memref_squeeze %29 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
      %c0_i32_16 = arith.constant 0 : i32
      %31 = tpu.memref_slice %arg1[%28, %c0_i32_16] : memref<32x128xf32, #tpu.memory_space<any>> -> memref<8x128xf32, #tpu.memory_space<any>>
      %c0_i32_17 = arith.constant 0 : i32
      %c0_i32_18 = arith.constant 0 : i32
      %32 = tpu.memref_slice %arg2[%13, %c0_i32_17, %c0_i32_18] : memref<2x8x128xf32, #tpu.memory_space<vmem>> -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
      %33 = tpu.memref_squeeze %32 : memref<1x8x128xf32, #tpu.memory_space<vmem>> -> memref<8x128xf32, #tpu.memory_space<vmem>>
      tpu.enqueue_dma source(%33 : memref<8x128xf32, #tpu.memory_space<vmem>>) target(%31 : memref<8x128xf32, #tpu.memory_space<any>>) target_semaphore(%30 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>)
    }
    %c4_i32_0 = arith.constant 4 : i32
    %c16_i32 = arith.constant 16 : i32
    %1 = tpu.assume_multiple %c16_i32, 8 : i32
    %c0_i32_1 = arith.constant 0 : i32
    %c0_i32_2 = arith.constant 0 : i32
    %2 = tpu.memref_slice %arg3[%c0_i32_2] : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %3 = tpu.memref_squeeze %2 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %c0_i32_3 = arith.constant 0 : i32
    %4 = tpu.memref_slice %arg1[%1, %c0_i32_3] : memref<32x128xf32, #tpu.memory_space<any>> -> memref<8x128xf32, #tpu.memory_space<any>>
    %c0_i32_4 = arith.constant 0 : i32
    %c0_i32_5 = arith.constant 0 : i32
    %5 = tpu.memref_slice %arg2[%c0_i32_1, %c0_i32_4, %c0_i32_5] : memref<2x8x128xf32, #tpu.memory_space<vmem>> -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
    %6 = tpu.memref_squeeze %5 : memref<1x8x128xf32, #tpu.memory_space<vmem>> -> memref<8x128xf32, #tpu.memory_space<vmem>>
    tpu.wait_dma2 semaphore(%3 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%6 : memref<8x128xf32, #tpu.memory_space<vmem>>) dst(%4 : memref<8x128xf32, #tpu.memory_space<any>>)
    %c24_i32 = arith.constant 24 : i32
    %7 = tpu.assume_multiple %c24_i32, 8 : i32
    %c1_i32_6 = arith.constant 1 : i32
    %c1_i32_7 = arith.constant 1 : i32
    %8 = tpu.memref_slice %arg3[%c1_i32_7] : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %9 = tpu.memref_squeeze %8 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %c0_i32_8 = arith.constant 0 : i32
    %10 = tpu.memref_slice %arg1[%7, %c0_i32_8] : memref<32x128xf32, #tpu.memory_space<any>> -> memref<8x128xf32, #tpu.memory_space<any>>
    %c0_i32_9 = arith.constant 0 : i32
    %c0_i32_10 = arith.constant 0 : i32
    %11 = tpu.memref_slice %arg2[%c1_i32_6, %c0_i32_9, %c0_i32_10] : memref<2x8x128xf32, #tpu.memory_space<vmem>> -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
    %12 = tpu.memref_squeeze %11 : memref<1x8x128xf32, #tpu.memory_space<vmem>> -> memref<8x128xf32, #tpu.memory_space<vmem>>
    tpu.wait_dma2 semaphore(%9 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%12 : memref<8x128xf32, #tpu.memory_space<vmem>>) dst(%10 : memref<8x128xf32, #tpu.memory_space<any>>)
    return
  }
}
