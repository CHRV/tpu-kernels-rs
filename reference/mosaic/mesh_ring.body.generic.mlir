"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xf32, #tpu.memory_space<any>>, %arg1: memref<8x128xf32, #tpu.memory_space<any>>, %arg2: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, %arg3: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>):
    %0 = "stable_mosaic.tpu.device_id"() : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %2 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %3 = "stable_mosaic.arith.divsi"(%0, %2) : (i32, i32) -> i32
    %4 = "stable_mosaic.arith.remsi"(%3, %1) : (i32, i32) -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %6 = "stable_mosaic.arith.addi"(%4, %5) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %8 = "stable_mosaic.arith.remsi"(%6, %7) : (i32, i32) -> i32
    %9 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %10 = "stable_mosaic.arith.muli"(%8, %9) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %11 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %12 = "stable_mosaic.arith.addi"(%11, %10) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    "stable_mosaic.tpu.enqueue_dma"(%arg0, %arg2, %arg1, %arg3, %12) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> ()
    %13 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.tpu.wait_dma2"(%arg2, %arg1, %arg0, %13, %13) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, i32, i32) -> ()
    %14 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %15 = "stable_mosaic.arith.muli"(%8, %14) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %16 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %17 = "stable_mosaic.arith.addi"(%16, %15) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    "stable_mosaic.tpu.wait_dma2"(%arg3, %arg0, %arg1, %17) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, i32) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 2 : i64, sym_name = "mesh_ring_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
