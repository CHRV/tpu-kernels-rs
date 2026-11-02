module attributes {stable_mosaic.version = 17 : i64} {
  func.func @mesh_2d_kernel(%arg0: memref<8x128xf32, #tpu.memory_space<any>>, %arg1: memref<8x128xf32, #tpu.memory_space<any>>, %arg2: memref<8x128xf32, #tpu.memory_space<any>>, %arg3: memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 1 : i64, tpu.core_type = #tpu.core_type<tc>} {
    %0 = tpu.device_id : i32
    %c2_i32 = arith.constant 2 : i32
    %c4_i32 = arith.constant 4 : i32
    %1 = arith.divsi %0, %c4_i32 : i32
    %2 = arith.remsi %1, %c2_i32 : i32
    %3 = tpu.device_id : i32
    %c4_i32_0 = arith.constant 4 : i32
    %c1_i32 = arith.constant 1 : i32
    %4 = arith.divsi %3, %c1_i32 : i32
    %5 = arith.remsi %4, %c4_i32_0 : i32
    %c1_i32_1 = arith.constant 1 : i32
    %6 = arith.addi %5, %c1_i32_1 : i32
    %c4_i32_2 = arith.constant 4 : i32
    %7 = arith.remsi %6, %c4_i32_2 : i32
    %c3_i32 = arith.constant 3 : i32
    %8 = arith.addi %5, %c3_i32 : i32
    %c4_i32_3 = arith.constant 4 : i32
    %9 = arith.remsi %8, %c4_i32_3 : i32
    %c1_i32_4 = arith.constant 1 : i32
    %10 = arith.subi %c1_i32_4, %2 : i32
    %11 = tpu.sem_barrier : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c1_i32_5 = arith.constant 1 : i32
    %12 = tpu.device_id : i32
    %c2_i32_6 = arith.constant 2 : i32
    %c4_i32_7 = arith.constant 4 : i32
    %13 = arith.divsi %12, %c4_i32_7 : i32
    %14 = arith.remsi %13, %c2_i32_6 : i32
    %c4_i32_8 = arith.constant 4 : i32
    %15 = arith.muli %14, %c4_i32_8 : i32
    %c0_i32 = arith.constant 0 : i32
    %16 = arith.addi %c0_i32, %15 : i32
    %c1_i32_9 = arith.constant 1 : i32
    %17 = arith.muli %9, %c1_i32_9 : i32
    %18 = arith.addi %16, %17 : i32
    tpu.sem_signal %11, %c1_i32_5 device_id %18 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c1_i32_10 = arith.constant 1 : i32
    %19 = tpu.device_id : i32
    %c4_i32_11 = arith.constant 4 : i32
    %c1_i32_12 = arith.constant 1 : i32
    %20 = arith.divsi %19, %c1_i32_12 : i32
    %21 = arith.remsi %20, %c4_i32_11 : i32
    %c4_i32_13 = arith.constant 4 : i32
    %22 = arith.muli %10, %c4_i32_13 : i32
    %c0_i32_14 = arith.constant 0 : i32
    %23 = arith.addi %c0_i32_14, %22 : i32
    %c1_i32_15 = arith.constant 1 : i32
    %24 = arith.muli %21, %c1_i32_15 : i32
    %25 = arith.addi %23, %24 : i32
    tpu.sem_signal %11, %c1_i32_10 device_id %25 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c2_i32_16 = arith.constant 2 : i32
    %true = arith.constant true
    tpu.sem_wait %11, %c2_i32_16 : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %c1_i32_17 = arith.constant 1 : i32
    %c0_i32_18 = arith.constant 0 : i32
    %26 = tpu.device_id : i32
    %c2_i32_19 = arith.constant 2 : i32
    %c4_i32_20 = arith.constant 4 : i32
    %27 = arith.divsi %26, %c4_i32_20 : i32
    %28 = arith.remsi %27, %c2_i32_19 : i32
    %c4_i32_21 = arith.constant 4 : i32
    %29 = arith.muli %28, %c4_i32_21 : i32
    %c0_i32_22 = arith.constant 0 : i32
    %30 = arith.addi %c0_i32_22, %29 : i32
    %c1_i32_23 = arith.constant 1 : i32
    %31 = arith.muli %7, %c1_i32_23 : i32
    %32 = arith.addi %30, %31 : i32
    %33 = tpu.memref_slice %arg3[%c0_i32_18] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %34 = tpu.memref_squeeze %33 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %35 = tpu.memref_slice %arg3[%c1_i32_17] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %36 = tpu.memref_squeeze %35 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.enqueue_dma source(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) target(%arg1 : memref<8x128xf32, #tpu.memory_space<any>>) source_semaphore(%34 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) target_semaphore(%36 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) device_id(%32)
    %c3_i32_24 = arith.constant 3 : i32
    %c2_i32_25 = arith.constant 2 : i32
    %c4_i32_26 = arith.constant 4 : i32
    %37 = arith.muli %10, %c4_i32_26 : i32
    %c0_i32_27 = arith.constant 0 : i32
    %38 = arith.addi %c0_i32_27, %37 : i32
    %c1_i32_28 = arith.constant 1 : i32
    %39 = arith.muli %5, %c1_i32_28 : i32
    %40 = arith.addi %38, %39 : i32
    %41 = tpu.memref_slice %arg3[%c2_i32_25] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %42 = tpu.memref_squeeze %41 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %43 = tpu.memref_slice %arg3[%c3_i32_24] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %44 = tpu.memref_squeeze %43 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.enqueue_dma source(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) target(%arg2 : memref<8x128xf32, #tpu.memory_space<any>>) source_semaphore(%42 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) target_semaphore(%44 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) device_id(%40)
    %c0_i32_29 = arith.constant 0 : i32
    %c1_i32_30 = arith.constant 1 : i32
    %c0_i32_31 = arith.constant 0 : i32
    %45 = tpu.memref_slice %arg3[%c0_i32_29] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %46 = tpu.memref_squeeze %45 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.wait_dma2 semaphore(%46 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%arg1 : memref<8x128xf32, #tpu.memory_space<any>>) dst(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) device_id(%c0_i32_31) core_id(%c0_i32_31)
    %c1_i32_32 = arith.constant 1 : i32
    %c0_i32_33 = arith.constant 0 : i32
    %47 = tpu.device_id : i32
    %c2_i32_34 = arith.constant 2 : i32
    %c4_i32_35 = arith.constant 4 : i32
    %48 = arith.divsi %47, %c4_i32_35 : i32
    %49 = arith.remsi %48, %c2_i32_34 : i32
    %c4_i32_36 = arith.constant 4 : i32
    %50 = arith.muli %49, %c4_i32_36 : i32
    %c0_i32_37 = arith.constant 0 : i32
    %51 = arith.addi %c0_i32_37, %50 : i32
    %c1_i32_38 = arith.constant 1 : i32
    %52 = arith.muli %7, %c1_i32_38 : i32
    %53 = arith.addi %51, %52 : i32
    %54 = tpu.memref_slice %arg3[%c1_i32_32] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %55 = tpu.memref_squeeze %54 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.wait_dma2 semaphore(%55 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) dst(%arg1 : memref<8x128xf32, #tpu.memory_space<any>>) device_id(%53)
    %c2_i32_39 = arith.constant 2 : i32
    %c3_i32_40 = arith.constant 3 : i32
    %c0_i32_41 = arith.constant 0 : i32
    %56 = tpu.memref_slice %arg3[%c2_i32_39] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %57 = tpu.memref_squeeze %56 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.wait_dma2 semaphore(%57 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%arg2 : memref<8x128xf32, #tpu.memory_space<any>>) dst(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) device_id(%c0_i32_41) core_id(%c0_i32_41)
    %c3_i32_42 = arith.constant 3 : i32
    %c2_i32_43 = arith.constant 2 : i32
    %c4_i32_44 = arith.constant 4 : i32
    %58 = arith.muli %10, %c4_i32_44 : i32
    %c0_i32_45 = arith.constant 0 : i32
    %59 = arith.addi %c0_i32_45, %58 : i32
    %c1_i32_46 = arith.constant 1 : i32
    %60 = arith.muli %5, %c1_i32_46 : i32
    %61 = arith.addi %59, %60 : i32
    %62 = tpu.memref_slice %arg3[%c3_i32_42] : memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %63 = tpu.memref_squeeze %62 : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    tpu.wait_dma2 semaphore(%63 : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) src(%arg0 : memref<8x128xf32, #tpu.memory_space<any>>) dst(%arg2 : memref<8x128xf32, #tpu.memory_space<any>>) device_id(%61)
    return
  }
}
