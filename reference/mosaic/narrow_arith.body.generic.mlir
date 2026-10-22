"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg1: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg2: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg3: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg4: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg5: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg6: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg7: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg8: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg9: memref<32x128xi8, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.vector.load"(%arg1, %3, %4) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    %6 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %7 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %8 = "stable_mosaic.vector.load"(%arg2, %6, %7) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    %9 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %10 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %11 = "stable_mosaic.vector.load"(%arg3, %9, %10) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    %12 = "stable_mosaic.arith.extsi"(%11) : (vector<32x128xi8>) -> vector<32x128xi32>
    %13 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %14 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %15 = "stable_mosaic.vector.load"(%arg4, %13, %14) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    %16 = "stable_mosaic.arith.extsi"(%15) : (vector<32x128xi8>) -> vector<32x128xi32>
    %17 = "stable_mosaic.arith.addi"(%12, %16) {overflowFlags = #arith.overflow<none>} : (vector<32x128xi32>, vector<32x128xi32>) -> vector<32x128xi32>
    %18 = "stable_mosaic.arith.addi"(%2, %5) {overflowFlags = #arith.overflow<none>} : (vector<32x128xi16>, vector<32x128xi16>) -> vector<32x128xi16>
    %19 = "stable_mosaic.arith.muli"(%2, %5) {overflowFlags = #arith.overflow<none>} : (vector<32x128xi16>, vector<32x128xi16>) -> vector<32x128xi16>
    %20 = "stable_mosaic.arith.constant"() {value = 100 : i16} : () -> i16
    %21 = "stable_mosaic.vector.broadcast"(%20) : (i16) -> vector<32x128xi16>
    %22 = "stable_mosaic.arith.cmpi"(%8, %21) {predicate = 8 : i64} : (vector<32x128xi16>, vector<32x128xi16>) -> vector<32x128xi1>
    %23 = "stable_mosaic.arith.select"(%22, %2, %5) : (vector<32x128xi1>, vector<32x128xi16>, vector<32x128xi16>) -> vector<32x128xi16>
    %24 = "stable_mosaic.arith.andi"(%2, %5) : (vector<32x128xi16>, vector<32x128xi16>) -> vector<32x128xi16>
    %25 = "stable_mosaic.arith.trunci"(%17) {overflowFlags = #arith.overflow<none>} : (vector<32x128xi32>) -> vector<32x128xi8>
    %26 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %27 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %28 = "stable_mosaic.vector.load"(%arg5, %26, %27) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    "stable_mosaic.tpu.vector_store"(%18, %arg5, %26, %27) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi16>, memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> ()
    %29 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %30 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %31 = "stable_mosaic.vector.load"(%arg6, %29, %30) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    "stable_mosaic.tpu.vector_store"(%19, %arg6, %29, %30) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi16>, memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> ()
    %32 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %33 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %34 = "stable_mosaic.vector.load"(%arg7, %32, %33) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    "stable_mosaic.tpu.vector_store"(%23, %arg7, %32, %33) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi16>, memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> ()
    %35 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %36 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %37 = "stable_mosaic.vector.load"(%arg8, %35, %36) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    "stable_mosaic.tpu.vector_store"(%24, %arg8, %35, %36) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi16>, memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> ()
    %38 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %39 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %40 = "stable_mosaic.vector.load"(%arg9, %38, %39) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    "stable_mosaic.tpu.vector_store"(%25, %arg9, %38, %39) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi8>, memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "narrow_arith_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
