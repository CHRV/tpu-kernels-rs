"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg3: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg4: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg5: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg6: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg7: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg8: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg9: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg10: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg11: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg12: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg13: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg14: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg15: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg16: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg17: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg18: memref<8x128xi32, #tpu.memory_space<vmem>>, %arg19: memref<8x128xi32, #tpu.memory_space<vmem>>):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %1 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %2 = "stable_mosaic.vector.load"(%arg0, %0, %1) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    %3 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %4 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %5 = "stable_mosaic.vector.load"(%arg1, %3, %4) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %6 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %7 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %8 = "stable_mosaic.vector.load"(%arg2, %6, %7) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    %9 = "stable_mosaic.arith.constant"() {value = 7 : i32} : () -> i32
    %10 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %11 = "stable_mosaic.arith.cmpi"(%9, %10) {predicate = 0 : i64} : (i32, i32) -> i1
    %12 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %13 = "stable_mosaic.arith.select"(%11, %12, %9) : (i1, i32, i32) -> i32
    %14 = "stable_mosaic.vector.broadcast"(%13) : (i32) -> vector<8x128xi32>
    %15 = "stable_mosaic.arith.remsi"(%2, %14) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %16 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %17 = "stable_mosaic.vector.broadcast"(%16) : (i32) -> vector<8x128xi32>
    %18 = "stable_mosaic.arith.cmpi"(%15, %17) {predicate = 1 : i64} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi1>
    %19 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %20 = "stable_mosaic.vector.broadcast"(%19) : (i32) -> vector<8x128xi32>
    %21 = "stable_mosaic.arith.cmpi"(%15, %20) {predicate = 2 : i64} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi1>
    %22 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %23 = "stable_mosaic.arith.cmpi"(%13, %22) {predicate = 2 : i64} : (i32, i32) -> i1
    %24 = "stable_mosaic.vector.broadcast"(%23) : (i1) -> vector<8x128xi1>
    %25 = "stable_mosaic.vector.broadcast"(%24) : (vector<8x128xi1>) -> vector<8x128xi1>
    %26 = "stable_mosaic.arith.xori"(%21, %25) : (vector<8x128xi1>, vector<8x128xi1>) -> vector<8x128xi1>
    %27 = "stable_mosaic.arith.andi"(%26, %18) : (vector<8x128xi1>, vector<8x128xi1>) -> vector<8x128xi1>
    %28 = "stable_mosaic.vector.broadcast"(%13) : (i32) -> vector<8x128xi32>
    %29 = "stable_mosaic.arith.addi"(%15, %28) {overflowFlags = #arith.overflow<none>} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %30 = "stable_mosaic.arith.select"(%27, %29, %15) : (vector<8x128xi1>, vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %31 = "stable_mosaic.arith.constant"() {value = 255 : i32} : () -> i32
    %32 = "stable_mosaic.vector.broadcast"(%31) : (i32) -> vector<8x128xi32>
    %33 = "stable_mosaic.arith.andi"(%2, %32) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %34 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %35 = "stable_mosaic.vector.broadcast"(%34) : (i32) -> vector<8x128xi32>
    %36 = "stable_mosaic.arith.ori"(%2, %35) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %37 = "stable_mosaic.arith.constant"() {value = 5 : i32} : () -> i32
    %38 = "stable_mosaic.vector.broadcast"(%37) : (i32) -> vector<8x128xi32>
    %39 = "stable_mosaic.arith.xori"(%2, %38) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %40 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %41 = "stable_mosaic.vector.broadcast"(%40) : (i32) -> vector<8x128xi32>
    %42 = "stable_mosaic.arith.shli"(%2, %41) {overflowFlags = #arith.overflow<none>} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %43 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %44 = "stable_mosaic.vector.broadcast"(%43) : (i32) -> vector<8x128xi32>
    %45 = "stable_mosaic.arith.shrsi"(%2, %44) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %46 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %47 = "stable_mosaic.vector.broadcast"(%46) : (i32) -> vector<8x128xi32>
    %48 = "stable_mosaic.arith.cmpi"(%2, %47) {predicate = 4 : i64} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi1>
    %49 = "stable_mosaic.arith.constant"() {value = dense<true> : vector<8x128xi1>} : () -> vector<8x128xi1>
    %50 = "stable_mosaic.arith.xori"(%48, %49) : (vector<8x128xi1>, vector<8x128xi1>) -> vector<8x128xi1>
    %51 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %52 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %53 = "stable_mosaic.vector.broadcast"(%51) : (i32) -> vector<8x128xi32>
    %54 = "stable_mosaic.vector.broadcast"(%52) : (i32) -> vector<8x128xi32>
    %55 = "stable_mosaic.arith.select"(%50, %53, %54) : (vector<8x128xi1>, vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %56 = "stable_mosaic.math.exp2"(%5) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>) -> vector<8x128xf32>
    %57 = "stable_mosaic.arith.constant"() {value = 1.44269502 : f32} : () -> f32
    %58 = "stable_mosaic.vector.broadcast"(%57) : (f32) -> vector<8x128xf32>
    %59 = "stable_mosaic.math.log"(%5) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>) -> vector<8x128xf32>
    %60 = "stable_mosaic.arith.mulf"(%59, %58) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
    %61 = "stable_mosaic.tpu.bitcast"(%5) : (vector<8x128xf32>) -> vector<8x128xi32>
    %62 = "stable_mosaic.tpu.reciprocal"(%5) {approx = false, full_range = true} : (vector<8x128xf32>) -> vector<8x128xf32>
    %63 = "stable_mosaic.tpu.reciprocal"(%5) {approx = true, full_range = true} : (vector<8x128xf32>) -> vector<8x128xf32>
    %64 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %65 = "stable_mosaic.vector.broadcast"(%64) : (i32) -> vector<8x128xi32>
    %66 = "stable_mosaic.arith.shrui"(%8, %65) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %67 = "stable_mosaic.arith.constant"() {value = 7 : i32} : () -> i32
    %68 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %69 = "stable_mosaic.arith.cmpi"(%67, %68) {predicate = 0 : i64} : (i32, i32) -> i1
    %70 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %71 = "stable_mosaic.arith.select"(%69, %70, %67) : (i1, i32, i32) -> i32
    %72 = "stable_mosaic.vector.broadcast"(%71) : (i32) -> vector<8x128xi32>
    %73 = "stable_mosaic.arith.remui"(%8, %72) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %74 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %75 = "stable_mosaic.vector.broadcast"(%74) : (i32) -> vector<8x128xi32>
    %76 = "stable_mosaic.arith.cmpi"(%73, %75) {predicate = 1 : i64} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi1>
    %77 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %78 = "stable_mosaic.vector.broadcast"(%77) : (i32) -> vector<8x128xi32>
    %79 = "stable_mosaic.arith.cmpi"(%73, %78) {predicate = 6 : i64} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi1>
    %80 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %81 = "stable_mosaic.arith.cmpi"(%71, %80) {predicate = 6 : i64} : (i32, i32) -> i1
    %82 = "stable_mosaic.vector.broadcast"(%81) : (i1) -> vector<8x128xi1>
    %83 = "stable_mosaic.vector.broadcast"(%82) : (vector<8x128xi1>) -> vector<8x128xi1>
    %84 = "stable_mosaic.arith.xori"(%79, %83) : (vector<8x128xi1>, vector<8x128xi1>) -> vector<8x128xi1>
    %85 = "stable_mosaic.arith.andi"(%84, %76) : (vector<8x128xi1>, vector<8x128xi1>) -> vector<8x128xi1>
    %86 = "stable_mosaic.vector.broadcast"(%71) : (i32) -> vector<8x128xi32>
    %87 = "stable_mosaic.arith.addi"(%73, %86) {overflowFlags = #arith.overflow<none>} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %88 = "stable_mosaic.arith.select"(%85, %87, %73) : (vector<8x128xi1>, vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %89 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %90 = "stable_mosaic.vector.broadcast"(%89) : (i32) -> vector<8x128xi32>
    %91 = "stable_mosaic.arith.divui"(%8, %90) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %92 = "stable_mosaic.arith.constant"() {value = 5 : i32} : () -> i32
    %93 = "stable_mosaic.vector.broadcast"(%92) : (i32) -> vector<8x128xi32>
    %94 = "stable_mosaic.arith.maxui"(%8, %93) : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi32>
    %95 = "stable_mosaic.arith.constant"() {value = 9 : i32} : () -> i32
    %96 = "stable_mosaic.vector.broadcast"(%95) : (i32) -> vector<8x128xi32>
    %97 = "stable_mosaic.arith.cmpi"(%8, %96) {predicate = 6 : i64} : (vector<8x128xi32>, vector<8x128xi32>) -> vector<8x128xi1>
    %98 = "stable_mosaic.arith.extui"(%97) : (vector<8x128xi1>) -> vector<8x128xi32>
    %99 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %100 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %101 = "stable_mosaic.vector.load"(%arg3, %99, %100) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%30, %arg3, %99, %100) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %102 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %103 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %104 = "stable_mosaic.vector.load"(%arg4, %102, %103) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%33, %arg4, %102, %103) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %105 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %106 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %107 = "stable_mosaic.vector.load"(%arg5, %105, %106) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%36, %arg5, %105, %106) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %108 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %109 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %110 = "stable_mosaic.vector.load"(%arg6, %108, %109) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%39, %arg6, %108, %109) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %111 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %112 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %113 = "stable_mosaic.vector.load"(%arg7, %111, %112) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%42, %arg7, %111, %112) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %114 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %115 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %116 = "stable_mosaic.vector.load"(%arg8, %114, %115) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%45, %arg8, %114, %115) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %117 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %118 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %119 = "stable_mosaic.vector.load"(%arg9, %117, %118) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%55, %arg9, %117, %118) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %120 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %121 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %122 = "stable_mosaic.vector.load"(%arg10, %120, %121) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%56, %arg10, %120, %121) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %123 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %124 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %125 = "stable_mosaic.vector.load"(%arg11, %123, %124) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%60, %arg11, %123, %124) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %126 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %127 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %128 = "stable_mosaic.vector.load"(%arg12, %126, %127) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%61, %arg12, %126, %127) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %129 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %130 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %131 = "stable_mosaic.vector.load"(%arg13, %129, %130) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%62, %arg13, %129, %130) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %132 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %133 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %134 = "stable_mosaic.vector.load"(%arg14, %132, %133) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%63, %arg14, %132, %133) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    %135 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %136 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %137 = "stable_mosaic.vector.load"(%arg15, %135, %136) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%66, %arg15, %135, %136) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %138 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %139 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %140 = "stable_mosaic.vector.load"(%arg16, %138, %139) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%88, %arg16, %138, %139) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %141 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %142 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %143 = "stable_mosaic.vector.load"(%arg17, %141, %142) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%91, %arg17, %141, %142) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %144 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %145 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %146 = "stable_mosaic.vector.load"(%arg18, %144, %145) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%94, %arg18, %144, %145) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    %147 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %148 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %149 = "stable_mosaic.vector.load"(%arg19, %147, %148) : (memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xi32>
    "stable_mosaic.tpu.vector_store"(%98, %arg19, %147, %148) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xi32>, memref<8x128xi32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [], function_type = (memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>, memref<8x128xi32, #tpu.memory_space<vmem>>) -> (), scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "bitwise_kernel", tpu.core_type = #tpu.core_type<tc>} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
