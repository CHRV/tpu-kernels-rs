"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<64x128xf32, #tpu.memory_space<any>>, %arg1: memref<64x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<2x8x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %2 = "stable_mosaic.tpu.memref_slice"(%arg3, %1) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %3 = "stable_mosaic.tpu.memref_squeeze"(%2) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %4 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %6 = "stable_mosaic.tpu.memref_slice"(%arg2, %0, %4, %5) {operandSegmentSizes = array<i32: 1, 3, 0>} : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, i32, i32, i32) -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
    %7 = "stable_mosaic.tpu.memref_squeeze"(%6) : (memref<1x8x128xf32, #tpu.memory_space<vmem>>) -> memref<8x128xf32, #tpu.memory_space<vmem>>
    %8 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %9 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %10 = "stable_mosaic.tpu.memref_slice"(%arg0, %8, %9) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<64x128xf32, #tpu.memory_space<any>>, i32, i32) -> memref<8x128xf32, #tpu.memory_space<any>>
    "stable_mosaic.tpu.enqueue_dma"(%10, %7, %3) {operandSegmentSizes = array<i32: 1, 0, 1, 1, 0, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> ()
    %11 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %12 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %13 = "stable_mosaic.arith.addi"(%11, %12) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %14 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    "stable_mosaic.scf.for"(%11, %13, %14) ({
    ^bb0(%arg4: i32):
      %16 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
      %17 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %18 = "stable_mosaic.arith.cmpi"(%16, %17) {predicate = 0 : i64} : (i32, i32) -> i1
      %19 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
      %20 = "stable_mosaic.arith.select"(%18, %19, %16) : (i1, i32, i32) -> i32
      %21 = "stable_mosaic.arith.remsi"(%arg4, %20) : (i32, i32) -> i32
      %22 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %23 = "stable_mosaic.arith.cmpi"(%21, %22) {predicate = 1 : i64} : (i32, i32) -> i1
      %24 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %25 = "stable_mosaic.arith.cmpi"(%21, %24) {predicate = 2 : i64} : (i32, i32) -> i1
      %26 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %27 = "stable_mosaic.arith.cmpi"(%20, %26) {predicate = 2 : i64} : (i32, i32) -> i1
      %28 = "stable_mosaic.arith.xori"(%25, %27) : (i1, i1) -> i1
      %29 = "stable_mosaic.arith.andi"(%28, %23) : (i1, i1) -> i1
      %30 = "stable_mosaic.arith.addi"(%21, %20) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %31 = "stable_mosaic.arith.select"(%29, %30, %21) : (i1, i32, i32) -> i32
      %32 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
      %33 = "stable_mosaic.arith.addi"(%arg4, %32) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %34 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
      %35 = "stable_mosaic.arith.cmpi"(%33, %34) {predicate = 2 : i64} : (i32, i32) -> i1
      %36 = "stable_mosaic.arith.extui"(%35) : (i1) -> i32
      %37 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %38 = "stable_mosaic.arith.cmpi"(%36, %37) {predicate = 1 : i64} : (i32, i32) -> i1
      "stable_mosaic.scf.if"(%38) ({
        %63 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
        %64 = "stable_mosaic.arith.addi"(%arg4, %63) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
        %65 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
        %66 = "stable_mosaic.arith.subi"(%65, %31) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
        %67 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
        %68 = "stable_mosaic.arith.muli"(%64, %67) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
        %69 = "stable_mosaic.tpu.memref_slice"(%arg3, %66) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
        %70 = "stable_mosaic.tpu.memref_squeeze"(%69) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
        %71 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
        %72 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
        %73 = "stable_mosaic.tpu.memref_slice"(%arg2, %66, %71, %72) {operandSegmentSizes = array<i32: 1, 3, 0>} : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, i32, i32, i32) -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
        %74 = "stable_mosaic.tpu.memref_squeeze"(%73) : (memref<1x8x128xf32, #tpu.memory_space<vmem>>) -> memref<8x128xf32, #tpu.memory_space<vmem>>
        %75 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
        %76 = "stable_mosaic.tpu.memref_slice"(%arg0, %68, %75) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<64x128xf32, #tpu.memory_space<any>>, i32, i32) -> memref<8x128xf32, #tpu.memory_space<any>>
        "stable_mosaic.tpu.enqueue_dma"(%76, %74, %70) {operandSegmentSizes = array<i32: 1, 0, 1, 1, 0, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> ()
        "stable_mosaic.scf.yield"() : () -> ()
      }, {
        "stable_mosaic.scf.yield"() : () -> ()
      }) : (i1) -> ()
      %39 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
      %40 = "stable_mosaic.arith.muli"(%arg4, %39) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %41 = "stable_mosaic.tpu.memref_slice"(%arg3, %31) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
      %42 = "stable_mosaic.tpu.memref_squeeze"(%41) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
      %43 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %44 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %45 = "stable_mosaic.tpu.memref_slice"(%arg2, %31, %43, %44) {operandSegmentSizes = array<i32: 1, 3, 0>} : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, i32, i32, i32) -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
      %46 = "stable_mosaic.tpu.memref_squeeze"(%45) : (memref<1x8x128xf32, #tpu.memory_space<vmem>>) -> memref<8x128xf32, #tpu.memory_space<vmem>>
      %47 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %48 = "stable_mosaic.tpu.memref_slice"(%arg0, %40, %47) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<64x128xf32, #tpu.memory_space<any>>, i32, i32) -> memref<8x128xf32, #tpu.memory_space<any>>
      "stable_mosaic.tpu.wait_dma2"(%42, %48, %46) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<vmem>>) -> ()
      %49 = "stable_mosaic.arith.index_cast"(%31) : (i32) -> index
      %50 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %51 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %52 = "stable_mosaic.vector.load"(%arg2, %49, %50, %51) : (memref<2x8x128xf32, #tpu.memory_space<vmem>>, index, index, index) -> vector<1x8x128xf32>
      %53 = "stable_mosaic.vector.shape_cast"(%52) : (vector<1x8x128xf32>) -> vector<8x128xf32>
      %54 = "stable_mosaic.arith.constant"() {value = 2.000000e+00 : f32} : () -> f32
      %55 = "stable_mosaic.vector.broadcast"(%54) : (f32) -> vector<8x128xf32>
      %56 = "stable_mosaic.arith.mulf"(%53, %55) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      %57 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
      %58 = "stable_mosaic.arith.muli"(%arg4, %57) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %59 = "stable_mosaic.tpu.assume_multiple"(%58) {multiple = 8 : i32} : (i32) -> i32
      %60 = "stable_mosaic.arith.index_cast"(%59) : (i32) -> index
      %61 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %62 = "stable_mosaic.vector.load"(%arg1, %60, %61) : (memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      "stable_mosaic.tpu.vector_store"(%56, %arg1, %60, %61) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<64x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i32, i32, i32) -> ()
    %15 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<64x128xf32, #tpu.memory_space<any>>, memref<64x128xf32, #tpu.memory_space<vmem>>, memref<2x8x128xf32, #tpu.memory_space<vmem>>, memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 2 : i64, sym_name = "double_buffer_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
