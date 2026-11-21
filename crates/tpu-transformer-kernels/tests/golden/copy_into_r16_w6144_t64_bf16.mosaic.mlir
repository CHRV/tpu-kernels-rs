"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<1xi32, #tpu.memory_space<smem>>, %arg1: memref<16x6144xbf16, #tpu.memory_space<any>>, %arg2: memref<64x6144xbf16, #tpu.memory_space<any>>, %arg3: memref<64x6144xbf16, #tpu.memory_space<any>>, %arg4: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.index_cast"(%0) : (i32) -> index
    %2 = "stable_mosaic.memref.load"(%arg0, %1) : (memref<1xi32, #tpu.memory_space<smem>>, index) -> i32
    %3 = "stable_mosaic.tpu.assume_multiple"(%2) {multiple = 16 : i32} : (i32) -> i32
    %4 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %5 = "stable_mosaic.tpu.memref_slice"(%arg3, %3, %4) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<64x6144xbf16, #tpu.memory_space<any>>, i32, i32) -> memref<16x6144xbf16, #tpu.memory_space<any>>
    "stable_mosaic.tpu.enqueue_dma"(%arg1, %5, %arg4) {operandSegmentSizes = array<i32: 1, 0, 1, 1, 0, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<16x6144xbf16, #tpu.memory_space<any>>, memref<16x6144xbf16, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> ()
    "stable_mosaic.tpu.wait_dma2"(%arg4, %arg1, %5) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<16x6144xbf16, #tpu.memory_space<any>>, memref<16x6144xbf16, #tpu.memory_space<any>>) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<1xi32, #tpu.memory_space<smem>>, memref<16x6144xbf16, #tpu.memory_space<any>>, memref<64x6144xbf16, #tpu.memory_space<any>>, memref<64x6144xbf16, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> (), scalar_prefetch = 1 : i64, scratch_operands = 1 : i64, sym_name = "copy_into", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
