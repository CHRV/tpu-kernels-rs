"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<3xi32, #tpu.memory_space<smem>>, %arg1: memref<128x2048xbf16, #tpu.memory_space<vmem>>, %arg2: memref<640x2048xbf16, #tpu.memory_space<any>>, %arg3: memref<128x2048xbf16, #tpu.memory_space<vmem>>, %arg4: memref<16x2048xbf16, #tpu.memory_space<vmem>>, %arg5: memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %2 = "stable_mosaic.arith.index_cast"(%1) : (i32) -> index
    %3 = "stable_mosaic.memref.load"(%arg0, %2) : (memref<3xi32, #tpu.memory_space<smem>>, index) -> i32
    %4 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %5 = "stable_mosaic.arith.index_cast"(%4) : (i32) -> index
    %6 = "stable_mosaic.memref.load"(%arg0, %5) : (memref<3xi32, #tpu.memory_space<smem>>, index) -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %8 = "stable_mosaic.arith.index_cast"(%7) : (i32) -> index
    %9 = "stable_mosaic.memref.load"(%arg0, %8) : (memref<3xi32, #tpu.memory_space<smem>>, index) -> i32
    %10 = "stable_mosaic.vector.load"(%arg1, %0, %0) : (memref<128x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<128x2048xbf16>
    %11 = "stable_mosaic.arith.extf"(%10) : (vector<128x2048xbf16>) -> vector<128x2048xf32>
    %12 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<128x2048xi32>
    %13 = "stable_mosaic.arith.subi"(%6, %3) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %14 = "stable_mosaic.vector.broadcast"(%13) : (i32) -> vector<128x2048xi32>
    %15 = "stable_mosaic.arith.addi"(%12, %14) {overflowFlags = #arith.overflow<none>} : (vector<128x2048xi32>, vector<128x2048xi32>) -> vector<128x2048xi32>
    %16 = "stable_mosaic.vector.broadcast"(%3) : (i32) -> vector<128x2048xi32>
    %17 = "stable_mosaic.arith.addi"(%3, %9) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %18 = "stable_mosaic.vector.broadcast"(%17) : (i32) -> vector<128x2048xi32>
    %19 = "stable_mosaic.arith.cmpi"(%12, %16) {predicate = 5 : i64} : (vector<128x2048xi32>, vector<128x2048xi32>) -> vector<128x2048xi1>
    %20 = "stable_mosaic.arith.cmpi"(%12, %18) {predicate = 2 : i64} : (vector<128x2048xi32>, vector<128x2048xi32>) -> vector<128x2048xi1>
    %21 = "stable_mosaic.arith.andi"(%19, %20) : (vector<128x2048xi1>, vector<128x2048xi1>) -> vector<128x2048xi1>
    %22 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<128x16xi32>
    %23 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 1>} : () -> vector<128x16xi32>
    %24 = "stable_mosaic.vector.broadcast"(%13) : (i32) -> vector<128x16xi32>
    %25 = "stable_mosaic.arith.addi"(%22, %24) {overflowFlags = #arith.overflow<none>} : (vector<128x16xi32>, vector<128x16xi32>) -> vector<128x16xi32>
    %26 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : bf16} : () -> bf16
    %27 = "stable_mosaic.vector.broadcast"(%26) : (bf16) -> vector<128x16xbf16>
    %28 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : bf16} : () -> bf16
    %29 = "stable_mosaic.vector.broadcast"(%28) : (bf16) -> vector<128x16xbf16>
    %30 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %31 = "stable_mosaic.arith.divsi"(%6, %30) : (i32, i32) -> i32
    %32 = "stable_mosaic.arith.addi"(%6, %9) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %33 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %34 = "stable_mosaic.arith.subi"(%32, %33) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %35 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %36 = "stable_mosaic.arith.divsi"(%34, %35) : (i32, i32) -> i32
    %37 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %38 = "stable_mosaic.arith.addi"(%36, %37) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
    %39 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %40 = "stable_mosaic.scf.for"(%31, %38, %39, %11) ({
    ^bb0(%arg6: i32, %arg7: vector<128x2048xf32>):
      %42 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
      %43 = "stable_mosaic.arith.muli"(%arg6, %42) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %44 = "stable_mosaic.tpu.assume_multiple"(%43) {multiple = 16 : i32} : (i32) -> i32
      %45 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
      %46 = "stable_mosaic.tpu.memref_slice"(%arg2, %44, %45) {operandSegmentSizes = array<i32: 1, 2, 0>} : (memref<640x2048xbf16, #tpu.memory_space<any>>, i32, i32) -> memref<16x2048xbf16, #tpu.memory_space<any>>
      "stable_mosaic.tpu.enqueue_dma"(%46, %arg4, %arg5) {operandSegmentSizes = array<i32: 1, 0, 1, 1, 0, 0, 0>, priority = 0 : i32, strict_ordering = false} : (memref<16x2048xbf16, #tpu.memory_space<any>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> ()
      "stable_mosaic.tpu.wait_dma2"(%arg5, %46, %arg4) {operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, strict_ordering = false} : (memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>, memref<16x2048xbf16, #tpu.memory_space<any>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>) -> ()
      %47 = "stable_mosaic.vector.load"(%arg4, %0, %0) : (memref<16x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<16x2048xbf16>
      %48 = "stable_mosaic.vector.broadcast"(%44) : (i32) -> vector<128x16xi32>
      %49 = "stable_mosaic.arith.addi"(%23, %48) {overflowFlags = #arith.overflow<none>} : (vector<128x16xi32>, vector<128x16xi32>) -> vector<128x16xi32>
      %50 = "stable_mosaic.arith.cmpi"(%49, %25) {predicate = 0 : i64} : (vector<128x16xi32>, vector<128x16xi32>) -> vector<128x16xi1>
      %51 = "stable_mosaic.arith.select"(%50, %27, %29) : (vector<128x16xi1>, vector<128x16xbf16>, vector<128x16xbf16>) -> vector<128x16xbf16>
      %52 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128x2048xf32>} : () -> vector<128x2048xf32>
      %53 = "stable_mosaic.tpu.matmul"(%51, %47, %52) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<128x16xbf16>, vector<16x2048xbf16>, vector<128x2048xf32>) -> vector<128x2048xf32>
      %54 = "stable_mosaic.vector.broadcast"(%44) : (i32) -> vector<128x2048xi32>
      %55 = "stable_mosaic.arith.cmpi"(%15, %54) {predicate = 5 : i64} : (vector<128x2048xi32>, vector<128x2048xi32>) -> vector<128x2048xi1>
      %56 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
      %57 = "stable_mosaic.arith.addi"(%44, %56) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %58 = "stable_mosaic.vector.broadcast"(%57) : (i32) -> vector<128x2048xi32>
      %59 = "stable_mosaic.arith.cmpi"(%15, %58) {predicate = 2 : i64} : (vector<128x2048xi32>, vector<128x2048xi32>) -> vector<128x2048xi1>
      %60 = "stable_mosaic.arith.andi"(%55, %59) : (vector<128x2048xi1>, vector<128x2048xi1>) -> vector<128x2048xi1>
      %61 = "stable_mosaic.arith.andi"(%60, %21) : (vector<128x2048xi1>, vector<128x2048xi1>) -> vector<128x2048xi1>
      %62 = "stable_mosaic.arith.select"(%61, %53, %arg7) : (vector<128x2048xi1>, vector<128x2048xf32>, vector<128x2048xf32>) -> vector<128x2048xf32>
      "stable_mosaic.scf.yield"(%62) : (vector<128x2048xf32>) -> ()
    }) : (i32, i32, i32, vector<128x2048xf32>) -> vector<128x2048xf32>
    %41 = "stable_mosaic.arith.truncf"(%40) : (vector<128x2048xf32>) -> vector<128x2048xbf16>
    "stable_mosaic.tpu.vector_store"(%41, %arg3, %0, %0) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x2048xbf16>, memref<128x2048xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<3xi32, #tpu.memory_space<smem>>, memref<128x2048xbf16, #tpu.memory_space<vmem>>, memref<640x2048xbf16, #tpu.memory_space<any>>, memref<128x2048xbf16, #tpu.memory_space<vmem>>, memref<16x2048xbf16, #tpu.memory_space<vmem>>, memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>) -> (), scalar_prefetch = 1 : i64, scratch_operands = 2 : i64, sym_name = "insert_rows", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
