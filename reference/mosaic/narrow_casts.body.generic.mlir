"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg1: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg2: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg3: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg4: memref<32x128xf16, #tpu.memory_space<vmem>>, %arg5: memref<32x128xf32, #tpu.memory_space<vmem>>, %arg6: memref<32x128xf32, #tpu.memory_space<vmem>>, %arg7: memref<32x128xf32, #tpu.memory_space<vmem>>, %arg8: memref<32x128xi32, #tpu.memory_space<vmem>>, %arg9: memref<32x128xi32, #tpu.memory_space<vmem>>, %arg10: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg11: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg12: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg13: memref<32x128xf32, #tpu.memory_space<vmem>>, %arg14: memref<32x128xi32, #tpu.memory_space<vmem>>, %arg15: memref<32x128xf32, #tpu.memory_space<vmem>>, %arg16: memref<32x128xf16, #tpu.memory_space<vmem>>, %arg17: memref<32x128xi8, #tpu.memory_space<vmem>>, %arg18: memref<32x128xbf16, #tpu.memory_space<vmem>>, %arg19: memref<32x128xi16, #tpu.memory_space<vmem>>, %arg20: memref<32x128xi16, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.vector.load"(%arg1, %3, %4) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    %6 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %7 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %8 = "stable_mosaic.vector.load"(%arg2, %6, %7) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    %9 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %10 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %11 = "stable_mosaic.vector.load"(%arg3, %9, %10) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    %12 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %13 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %14 = "stable_mosaic.vector.load"(%arg4, %12, %13) : (memref<32x128xf16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xf16>
    %15 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %16 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %17 = "stable_mosaic.vector.load"(%arg5, %15, %16) : (memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xf32>
    %18 = "stable_mosaic.arith.sitofp"(%2) : (vector<32x128xi8>) -> vector<32x128xf32>
    %19 = "stable_mosaic.arith.uitofp"(%5) : (vector<32x128xi8>) -> vector<32x128xf32>
    %20 = "stable_mosaic.arith.extsi"(%2) : (vector<32x128xi8>) -> vector<32x128xi32>
    %21 = "stable_mosaic.arith.extui"(%5) : (vector<32x128xi8>) -> vector<32x128xi32>
    %22 = "stable_mosaic.arith.fptosi"(%17) : (vector<32x128xf32>) -> vector<32x128xi8>
    %23 = "stable_mosaic.arith.fptoui"(%17) : (vector<32x128xf32>) -> vector<32x128xi8>
    %24 = "stable_mosaic.arith.extsi"(%2) : (vector<32x128xi8>) -> vector<32x128xi32>
    %25 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %26 = "stable_mosaic.vector.broadcast"(%25) : (i32) -> vector<32x128xi32>
    %27 = "stable_mosaic.arith.muli"(%24, %26) {overflowFlags = #arith.overflow<none>} : (vector<32x128xi32>, vector<32x128xi32>) -> vector<32x128xi32>
    %28 = "stable_mosaic.arith.trunci"(%27) {overflowFlags = #arith.overflow<none>} : (vector<32x128xi32>) -> vector<32x128xi8>
    %29 = "stable_mosaic.arith.sitofp"(%8) : (vector<32x128xi16>) -> vector<32x128xf32>
    %30 = "stable_mosaic.arith.extui"(%11) : (vector<32x128xi16>) -> vector<32x128xi32>
    %31 = "stable_mosaic.arith.extf"(%14) : (vector<32x128xf16>) -> vector<32x128xf32>
    %32 = "stable_mosaic.arith.truncf"(%17) : (vector<32x128xf32>) -> vector<32x128xf16>
    %33 = "stable_mosaic.arith.sitofp"(%2) : (vector<32x128xi8>) -> vector<32x128xbf16>
    %34 = "stable_mosaic.arith.fptosi"(%17) : (vector<32x128xf32>) -> vector<32x128xi16>
    %35 = "stable_mosaic.arith.fptoui"(%17) : (vector<32x128xf32>) -> vector<32x128xi16>
    %36 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %37 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %38 = "stable_mosaic.vector.load"(%arg6, %36, %37) : (memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xf32>
    "stable_mosaic.tpu.vector_store"(%18, %arg6, %36, %37) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xf32>, memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %39 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %40 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %41 = "stable_mosaic.vector.load"(%arg7, %39, %40) : (memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xf32>
    "stable_mosaic.tpu.vector_store"(%19, %arg7, %39, %40) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xf32>, memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %42 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %43 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %44 = "stable_mosaic.vector.load"(%arg8, %42, %43) : (memref<32x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi32>
    "stable_mosaic.tpu.vector_store"(%20, %arg8, %42, %43) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi32>, memref<32x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %45 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %46 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %47 = "stable_mosaic.vector.load"(%arg9, %45, %46) : (memref<32x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi32>
    "stable_mosaic.tpu.vector_store"(%21, %arg9, %45, %46) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi32>, memref<32x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %48 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %49 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %50 = "stable_mosaic.vector.load"(%arg10, %48, %49) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    "stable_mosaic.tpu.vector_store"(%22, %arg10, %48, %49) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi8>, memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> ()
    %51 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %52 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %53 = "stable_mosaic.vector.load"(%arg11, %51, %52) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    "stable_mosaic.tpu.vector_store"(%23, %arg11, %51, %52) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi8>, memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> ()
    %54 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %56 = "stable_mosaic.vector.load"(%arg12, %54, %55) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    "stable_mosaic.tpu.vector_store"(%28, %arg12, %54, %55) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi8>, memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> ()
    %57 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %58 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %59 = "stable_mosaic.vector.load"(%arg13, %57, %58) : (memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xf32>
    "stable_mosaic.tpu.vector_store"(%29, %arg13, %57, %58) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xf32>, memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %60 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %61 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %62 = "stable_mosaic.vector.load"(%arg14, %60, %61) : (memref<32x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi32>
    "stable_mosaic.tpu.vector_store"(%30, %arg14, %60, %61) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi32>, memref<32x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %63 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %64 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %65 = "stable_mosaic.vector.load"(%arg15, %63, %64) : (memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xf32>
    "stable_mosaic.tpu.vector_store"(%31, %arg15, %63, %64) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xf32>, memref<32x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %66 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %67 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %68 = "stable_mosaic.vector.load"(%arg16, %66, %67) : (memref<32x128xf16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xf16>
    "stable_mosaic.tpu.vector_store"(%32, %arg16, %66, %67) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xf16>, memref<32x128xf16, #tpu.memory_space<vmem>>, index, index) -> ()
    %69 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %70 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %71 = "stable_mosaic.vector.load"(%arg17, %69, %70) : (memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi8>
    "stable_mosaic.tpu.vector_store"(%2, %arg17, %69, %70) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi8>, memref<32x128xi8, #tpu.memory_space<vmem>>, index, index) -> ()
    %72 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %73 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %74 = "stable_mosaic.vector.load"(%arg18, %72, %73) : (memref<32x128xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xbf16>
    "stable_mosaic.tpu.vector_store"(%33, %arg18, %72, %73) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xbf16>, memref<32x128xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    %75 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %76 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %77 = "stable_mosaic.vector.load"(%arg19, %75, %76) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    "stable_mosaic.tpu.vector_store"(%34, %arg19, %75, %76) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi16>, memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> ()
    %78 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %79 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %80 = "stable_mosaic.vector.load"(%arg20, %78, %79) : (memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> vector<32x128xi16>
    "stable_mosaic.tpu.vector_store"(%35, %arg20, %78, %79) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<32x128xi16>, memref<32x128xi16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xf16, #tpu.memory_space<vmem>>, memref<32x128xf32, #tpu.memory_space<vmem>>, memref<32x128xf32, #tpu.memory_space<vmem>>, memref<32x128xf32, #tpu.memory_space<vmem>>, memref<32x128xi32, #tpu.memory_space<vmem>>, memref<32x128xi32, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xf32, #tpu.memory_space<vmem>>, memref<32x128xi32, #tpu.memory_space<vmem>>, memref<32x128xf32, #tpu.memory_space<vmem>>, memref<32x128xf16, #tpu.memory_space<vmem>>, memref<32x128xi8, #tpu.memory_space<vmem>>, memref<32x128xbf16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>, memref<32x128xi16, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "narrow_casts_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
