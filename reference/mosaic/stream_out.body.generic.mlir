"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<32x128xf32, #tpu.memory_space<vmem>>, %arg1: memref<32x128xf32, #tpu.memory_space<any>>, %arg2: memref<2x8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %2 = "stable_mosaic.arith.addi"(%0, %1) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %3 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    "stable_mosaic.scf.for"(%0, %2, %3) ({
    ^bb0(%arg4: i32):
      %29 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
      %30 = "stable_mosaic.arith.remsi"(%arg4, %29) : (i32, i32) -> i32
      %31 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
      %32 = "stable_mosaic.arith.cmpi"(%arg4, %31) {predicate = 5 : i64} : (i32, i32) -> i1
      %33 = "stable_mosaic.arith.extui"(%32) : (i1) -> i32
      %34 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %35 = "stable_mosaic.arith.cmpi"(%33, %34) {predicate = 1 : i64} : (i32, i32) -> i1
      "stable_mosaic.scf.if"(%35) ({
        %62 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
        %63 = "stable_mosaic.arith.subi"(%arg4, %62) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
        %64 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
        %65 = "stable_mosaic.arith.muli"(%63, %64) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
        %66 = "stable_mosaic.tpu.assume_multiple"(%65) {multiple = 8 : i32} : (i32) -> i32
        %67 = "stable_mosaic.tpu.memref_slice"(%arg3, %30) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
        %68 = "stable_mosaic.tpu.memref_squeeze"(%67) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
        %69 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
        %70 = "stable_mosaic.tpu.memref_slice"(%arg1, %66, %69) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<32x128xf32, #tpu.memory_space<any>>, i32, i32) -> memref<8x128xf32, #tpu.memory_space<any>>
        %71 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
        %72 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
        %73 = "stable_mosaic.tpu.memref_slice"(%arg2, %30, %71, %72) {operandSegmentSizes = array<i32: 1, 3, 0>} : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, i32, i32, i32) -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
        %74 = "stable_mosaic.tpu.memref_squeeze"(%73) : (memref<1x8x128xf32, #tpu.memory_space<vmem>>) -> memref<8x128xf32, #tpu.memory_space<vmem>>
        "stable_mosaic.tpu.wait_dma2"(%68, %74, %70) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<any>>) -> ()
        "stable_mosaic.scf.yield"() : () -> ()
      }, {
        "stable_mosaic.scf.yield"() : () -> ()
      }) : (i1) -> ()
      %36 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
      %37 = "stable_mosaic.arith.muli"(%arg4, %36) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %38 = "stable_mosaic.tpu.assume_multiple"(%37) {multiple = 8 : i32} : (i32) -> i32
      %39 = "stable_mosaic.arith.index_cast"(%38) : (i32) -> index
      %40 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %41 = "stable_mosaic.vector.load"(%arg0, %39, %40) : (memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      %42 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
      %43 = "stable_mosaic.vector.broadcast"(%42) : (f32) -> vector<8x128xf32>
      %44 = "stable_mosaic.arith.addf"(%41, %43) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      %45 = "stable_mosaic.arith.index_cast"(%30) : (i32) -> index
      %46 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %47 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %48 = "stable_mosaic.vector.load"(%arg2, %45, %46, %47) : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x8x128xf32>
      %49 = "stable_mosaic.vector.shape_cast"(%48) : (vector<1x8x128xf32>) -> vector<8x128xf32>
      %50 = "stable_mosaic.vector.shape_cast"(%44) : (vector<8x128xf32>) -> vector<1x8x128xf32>
      "stable_mosaic.tpu.vector_store"(%50, %arg2, %45, %46, %47) {add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>} : (vector<1x8x128xf32>, memref<2x8x128xf32, #tpu.memory_space<vmem>>, index, index, index) -> ()
      %51 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
      %52 = "stable_mosaic.arith.muli"(%arg4, %51) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %53 = "stable_mosaic.tpu.assume_multiple"(%52) {multiple = 8 : i32} : (i32) -> i32
      %54 = "stable_mosaic.tpu.memref_slice"(%arg3, %30) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
      %55 = "stable_mosaic.tpu.memref_squeeze"(%54) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
      %56 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %57 = "stable_mosaic.tpu.memref_slice"(%arg1, %53, %56) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<32x128xf32, #tpu.memory_space<any>>, i32, i32) -> memref<8x128xf32, #tpu.memory_space<any>>
      %58 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %59 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %60 = "stable_mosaic.tpu.memref_slice"(%arg2, %30, %58, %59) {operandSegmentSizes = array<i32: 1, 3, 0>} : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, i32, i32, i32) -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
      %61 = "stable_mosaic.tpu.memref_squeeze"(%60) : (memref<1x8x128xf32, #tpu.memory_space<vmem>>) -> memref<8x128xf32, #tpu.memory_space<vmem>>
      "stable_mosaic.tpu.enqueue_dma"(%61, %57, %55) {operandSegmentSizes = array<i32: 1, 0, 1, 1, 0, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i32, i32, i32) -> ()
    %4 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %6 = "stable_mosaic.tpu.assume_multiple"(%5) {multiple = 8 : i32} : (i32) -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %8 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %9 = "stable_mosaic.tpu.memref_slice"(%arg3, %8) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %10 = "stable_mosaic.tpu.memref_squeeze"(%9) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %11 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %12 = "stable_mosaic.tpu.memref_slice"(%arg1, %6, %11) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<32x128xf32, #tpu.memory_space<any>>, i32, i32) -> memref<8x128xf32, #tpu.memory_space<any>>
    %13 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %14 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %15 = "stable_mosaic.tpu.memref_slice"(%arg2, %7, %13, %14) {operandSegmentSizes = array<i32: 1, 3, 0>} : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, i32, i32, i32) -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
    %16 = "stable_mosaic.tpu.memref_squeeze"(%15) : (memref<1x8x128xf32, #tpu.memory_space<vmem>>) -> memref<8x128xf32, #tpu.memory_space<vmem>>
    "stable_mosaic.tpu.wait_dma2"(%10, %16, %12) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<any>>) -> ()
    %17 = "stable_mosaic.arith.constant"() {value = 24 : i32} : () -> i32
    %18 = "stable_mosaic.tpu.assume_multiple"(%17) {multiple = 8 : i32} : (i32) -> i32
    %19 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %20 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %21 = "stable_mosaic.tpu.memref_slice"(%arg3, %20) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %22 = "stable_mosaic.tpu.memref_squeeze"(%21) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %23 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %24 = "stable_mosaic.tpu.memref_slice"(%arg1, %18, %23) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<32x128xf32, #tpu.memory_space<any>>, i32, i32) -> memref<8x128xf32, #tpu.memory_space<any>>
    %25 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %26 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %27 = "stable_mosaic.tpu.memref_slice"(%arg2, %19, %25, %26) {operandSegmentSizes = array<i32: 1, 3, 0>} : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, i32, i32, i32) -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
    %28 = "stable_mosaic.tpu.memref_squeeze"(%27) : (memref<1x8x128xf32, #tpu.memory_space<vmem>>) -> memref<8x128xf32, #tpu.memory_space<vmem>>
    "stable_mosaic.tpu.wait_dma2"(%22, %28, %24) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<any>>) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<32x128xf32, #tpu.memory_space<vmem>>, memref<32x128xf32, #tpu.memory_space<any>>, memref<2x8x128xf32, #tpu.memory_space<vmem>>, memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 2 : i64, sym_name = "stream_out_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
