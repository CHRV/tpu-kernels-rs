"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xf32, #tpu.memory_space<any>>, %arg1: memref<8x128xf32, #tpu.memory_space<any>>, %arg2: memref<8x128xf32, #tpu.memory_space<any>>, %arg3: memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>):
    %0 = "stable_mosaic.tpu.device_id"() : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %2 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %3 = "stable_mosaic.arith.divsi"(%0, %2) : (i32, i32) -> i32
    %4 = "stable_mosaic.arith.remsi"(%3, %1) : (i32, i32) -> i32
    %5 = "stable_mosaic.tpu.device_id"() : () -> i32
    %6 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %8 = "stable_mosaic.arith.divsi"(%5, %7) : (i32, i32) -> i32
    %9 = "stable_mosaic.arith.remsi"(%8, %6) : (i32, i32) -> i32
    %10 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %11 = "stable_mosaic.arith.addi"(%9, %10) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %12 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %13 = "stable_mosaic.arith.remsi"(%11, %12) : (i32, i32) -> i32
    %14 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %15 = "stable_mosaic.arith.addi"(%9, %14) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %16 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %17 = "stable_mosaic.arith.remsi"(%15, %16) : (i32, i32) -> i32
    %18 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %19 = "stable_mosaic.arith.subi"(%18, %4) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %20 = "stable_mosaic.tpu.sem_barrier"() : () -> memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    %21 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %22 = "stable_mosaic.tpu.device_id"() : () -> i32
    %23 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %24 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %25 = "stable_mosaic.arith.divsi"(%22, %24) : (i32, i32) -> i32
    %26 = "stable_mosaic.arith.remsi"(%25, %23) : (i32, i32) -> i32
    %27 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %28 = "stable_mosaic.arith.muli"(%26, %27) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %29 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %30 = "stable_mosaic.arith.addi"(%29, %28) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %31 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %32 = "stable_mosaic.arith.muli"(%17, %31) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %33 = "stable_mosaic.arith.addi"(%30, %32) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    "stable_mosaic.tpu.sem_signal"(%20, %21, %33) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>} : (memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>, i32, i32) -> ()
    %34 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %35 = "stable_mosaic.tpu.device_id"() : () -> i32
    %36 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %37 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %38 = "stable_mosaic.arith.divsi"(%35, %37) : (i32, i32) -> i32
    %39 = "stable_mosaic.arith.remsi"(%38, %36) : (i32, i32) -> i32
    %40 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %41 = "stable_mosaic.arith.muli"(%19, %40) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %42 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %43 = "stable_mosaic.arith.addi"(%42, %41) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %44 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %45 = "stable_mosaic.arith.muli"(%39, %44) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %46 = "stable_mosaic.arith.addi"(%43, %45) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    "stable_mosaic.tpu.sem_signal"(%20, %34, %46) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>} : (memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>, i32, i32) -> ()
    %47 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %48 = "stable_mosaic.arith.constant"() {value = true} : () -> i1
    "stable_mosaic.tpu.sem_wait"(%20, %47) : (memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> ()
    %49 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %50 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %51 = "stable_mosaic.tpu.device_id"() : () -> i32
    %52 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %53 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %54 = "stable_mosaic.arith.divsi"(%51, %53) : (i32, i32) -> i32
    %55 = "stable_mosaic.arith.remsi"(%54, %52) : (i32, i32) -> i32
    %56 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %57 = "stable_mosaic.arith.muli"(%55, %56) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %58 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %59 = "stable_mosaic.arith.addi"(%58, %57) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %60 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %61 = "stable_mosaic.arith.muli"(%13, %60) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %62 = "stable_mosaic.arith.addi"(%59, %61) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %63 = "stable_mosaic.tpu.memref_slice"(%arg3, %50) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %64 = "stable_mosaic.tpu.memref_squeeze"(%63) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %65 = "stable_mosaic.tpu.memref_slice"(%arg3, %49) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %66 = "stable_mosaic.tpu.memref_squeeze"(%65) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    "stable_mosaic.tpu.enqueue_dma"(%arg0, %64, %arg1, %66, %62) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> ()
    %67 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %68 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %69 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %70 = "stable_mosaic.arith.muli"(%19, %69) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %71 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %72 = "stable_mosaic.arith.addi"(%71, %70) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %73 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %74 = "stable_mosaic.arith.muli"(%9, %73) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %75 = "stable_mosaic.arith.addi"(%72, %74) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %76 = "stable_mosaic.tpu.memref_slice"(%arg3, %68) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %77 = "stable_mosaic.tpu.memref_squeeze"(%76) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %78 = "stable_mosaic.tpu.memref_slice"(%arg3, %67) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %79 = "stable_mosaic.tpu.memref_squeeze"(%78) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    "stable_mosaic.tpu.enqueue_dma"(%arg0, %77, %arg2, %79, %75) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> ()
    %80 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %81 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %82 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %83 = "stable_mosaic.tpu.memref_slice"(%arg3, %80) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %84 = "stable_mosaic.tpu.memref_squeeze"(%83) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    "stable_mosaic.tpu.wait_dma2"(%84, %arg1, %arg0, %82, %82) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, i32, i32) -> ()
    %85 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %86 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %87 = "stable_mosaic.tpu.device_id"() : () -> i32
    %88 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %89 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %90 = "stable_mosaic.arith.divsi"(%87, %89) : (i32, i32) -> i32
    %91 = "stable_mosaic.arith.remsi"(%90, %88) : (i32, i32) -> i32
    %92 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %93 = "stable_mosaic.arith.muli"(%91, %92) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %94 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %95 = "stable_mosaic.arith.addi"(%94, %93) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %96 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %97 = "stable_mosaic.arith.muli"(%13, %96) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %98 = "stable_mosaic.arith.addi"(%95, %97) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %99 = "stable_mosaic.tpu.memref_slice"(%arg3, %85) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %100 = "stable_mosaic.tpu.memref_squeeze"(%99) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    "stable_mosaic.tpu.wait_dma2"(%100, %arg0, %arg1, %98) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, i32) -> ()
    %101 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %102 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %103 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %104 = "stable_mosaic.tpu.memref_slice"(%arg3, %101) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %105 = "stable_mosaic.tpu.memref_squeeze"(%104) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    "stable_mosaic.tpu.wait_dma2"(%105, %arg2, %arg0, %103, %103) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 1>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, i32, i32) -> ()
    %106 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %107 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %108 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %109 = "stable_mosaic.arith.muli"(%19, %108) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %110 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %111 = "stable_mosaic.arith.addi"(%110, %109) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %112 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %113 = "stable_mosaic.arith.muli"(%9, %112) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %114 = "stable_mosaic.arith.addi"(%111, %113) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %115 = "stable_mosaic.tpu.memref_slice"(%arg3, %106) {operandSegmentSizes = array<i32: 1, 1, 0>} : (memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, i32) -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    %116 = "stable_mosaic.tpu.memref_squeeze"(%115) : (memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    "stable_mosaic.tpu.wait_dma2"(%116, %arg0, %arg2, %114) {operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, i32) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<8x128xf32, #tpu.memory_space<any>>, memref<4x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 1 : i64, sym_name = "mesh_2d_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
