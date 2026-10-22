"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg8: i32, %arg9: i32, %arg10: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg11: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg12: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg13: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg14: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg15: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg16: memref<128x128xf32, #tpu.memory_space<vmem>>):
    %8 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %9 = "stable_mosaic.arith.cmpi"(%arg9, %8) {predicate = 0 : i64} : (i32, i32) -> i1
    %10 = "stable_mosaic.arith.extui"(%9) : (i1) -> i32
    %11 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %12 = "stable_mosaic.arith.cmpi"(%10, %11) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%12) ({
      %97 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
      %98 = "stable_mosaic.vector.broadcast"(%97) : (f32) -> vector<128x128xf32>
      %99 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %100 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %101 = "stable_mosaic.vector.load"(%arg14, %99, %100) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      "stable_mosaic.tpu.vector_store"(%98, %arg14, %99, %100) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      %102 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %103 = "stable_mosaic.vector.broadcast"(%102) : (f32) -> vector<128x128xf32>
      %104 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %105 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %106 = "stable_mosaic.vector.load"(%arg15, %104, %105) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      "stable_mosaic.tpu.vector_store"(%103, %arg15, %104, %105) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      %107 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %108 = "stable_mosaic.vector.broadcast"(%107) : (f32) -> vector<128x128xf32>
      %109 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %110 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %111 = "stable_mosaic.vector.load"(%arg16, %109, %110) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      "stable_mosaic.tpu.vector_store"(%108, %arg16, %109, %110) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %13 = "stable_mosaic.arith.cmpi"(%arg9, %arg8) {predicate = 3 : i64} : (i32, i32) -> i1
    %14 = "stable_mosaic.arith.extui"(%13) : (i1) -> i32
    %15 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %16 = "stable_mosaic.arith.cmpi"(%14, %15) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%16) ({
      %32 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %33 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %34 = "stable_mosaic.vector.load"(%arg10, %32, %33) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %35 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %36 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %37 = "stable_mosaic.vector.load"(%arg11, %35, %36) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %38 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128x128xf32>} : () -> vector<128x128xf32>
      %39 = "stable_mosaic.tpu.matmul"(%34, %37, %38) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<128x128xf32>, vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %40 = "stable_mosaic.arith.constant"() {value = 0.0883883461 : f32} : () -> f32
      %41 = "stable_mosaic.vector.broadcast"(%40) : (f32) -> vector<128x128xf32>
      %42 = "stable_mosaic.arith.mulf"(%39, %41) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %43 = "stable_mosaic.arith.constant"() {value = 128 : i32} : () -> i32
      %44 = "stable_mosaic.arith.muli"(%arg8, %43) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %45 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 0>} : () -> vector<128x128xi32>
      %46 = "stable_mosaic.vector.broadcast"(%44) : (i32) -> vector<128x128xi32>
      %47 = "stable_mosaic.arith.addi"(%46, %45) {overflowFlags = #arith.overflow<none>} : (vector<128x128xi32>, vector<128x128xi32>) -> vector<128x128xi32>
      %48 = "stable_mosaic.arith.constant"() {value = 128 : i32} : () -> i32
      %49 = "stable_mosaic.arith.muli"(%arg9, %48) {overflowFlags = #arith.overflow<none>} : (i32, i32) -> i32
      %50 = "stable_mosaic.tpu.iota"() {dimensions = array<i32: 1>} : () -> vector<128x128xi32>
      %51 = "stable_mosaic.vector.broadcast"(%49) : (i32) -> vector<128x128xi32>
      %52 = "stable_mosaic.arith.addi"(%51, %50) {overflowFlags = #arith.overflow<none>} : (vector<128x128xi32>, vector<128x128xi32>) -> vector<128x128xi32>
      %53 = "stable_mosaic.arith.cmpi"(%52, %47) {predicate = 3 : i64} : (vector<128x128xi32>, vector<128x128xi32>) -> vector<128x128xi1>
      %54 = "stable_mosaic.arith.constant"() {value = 0xFF800000 : f32} : () -> f32
      %55 = "stable_mosaic.vector.broadcast"(%54) : (f32) -> vector<128x128xf32>
      %56 = "stable_mosaic.arith.select"(%53, %42, %55) : (vector<128x128xi1>, vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %57 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %58 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %59 = "stable_mosaic.vector.load"(%arg14, %57, %58) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %60 = "stable_mosaic.arith.constant"() {value = dense<0xFF800000> : vector<128xf32>} : () -> vector<128xf32>
      %61 = "stable_mosaic.vector.multi_reduction"(%56, %60) {kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>} : (vector<128x128xf32>, vector<128xf32>) -> vector<128xf32>
      %62 = "stable_mosaic.vector.shape_cast"(%61) : (vector<128xf32>) -> vector<128x1xf32>
      %63 = "stable_mosaic.vector.broadcast"(%62) : (vector<128x1xf32>) -> vector<128x128xf32>
      %64 = "stable_mosaic.arith.maximumf"(%59, %63) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %65 = "stable_mosaic.arith.subf"(%56, %64) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %66 = "stable_mosaic.math.exp"(%65) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>) -> vector<128x128xf32>
      %67 = "stable_mosaic.arith.subf"(%59, %64) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %68 = "stable_mosaic.math.exp"(%67) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>) -> vector<128x128xf32>
      %69 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %70 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %71 = "stable_mosaic.vector.load"(%arg15, %69, %70) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %72 = "stable_mosaic.arith.mulf"(%68, %71) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %73 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128xf32>} : () -> vector<128xf32>
      %74 = "stable_mosaic.vector.multi_reduction"(%66, %73) {kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<128x128xf32>, vector<128xf32>) -> vector<128xf32>
      %75 = "stable_mosaic.vector.shape_cast"(%74) : (vector<128xf32>) -> vector<128x1xf32>
      %76 = "stable_mosaic.vector.broadcast"(%75) : (vector<128x1xf32>) -> vector<128x128xf32>
      %77 = "stable_mosaic.arith.addf"(%72, %76) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %78 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %79 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %80 = "stable_mosaic.vector.load"(%arg15, %78, %79) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      "stable_mosaic.tpu.vector_store"(%77, %arg15, %78, %79) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      %81 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %82 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %83 = "stable_mosaic.vector.load"(%arg16, %81, %82) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %84 = "stable_mosaic.arith.mulf"(%83, %68) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %85 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %86 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %87 = "stable_mosaic.vector.load"(%arg12, %85, %86) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %88 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<128x128xf32>} : () -> vector<128x128xf32>
      %89 = "stable_mosaic.tpu.matmul"(%66, %87, %88) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (vector<128x128xf32>, vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %90 = "stable_mosaic.arith.addf"(%84, %89) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %91 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %92 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %93 = "stable_mosaic.vector.load"(%arg16, %91, %92) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      "stable_mosaic.tpu.vector_store"(%90, %arg16, %91, %92) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      %94 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %95 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %96 = "stable_mosaic.vector.load"(%arg14, %94, %95) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      "stable_mosaic.tpu.vector_store"(%64, %arg14, %94, %95) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %17 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %18 = "stable_mosaic.arith.cmpi"(%arg9, %17) {predicate = 0 : i64} : (i32, i32) -> i1
    %19 = "stable_mosaic.arith.extui"(%18) : (i1) -> i32
    %20 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %21 = "stable_mosaic.arith.cmpi"(%19, %20) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%21) ({
      %22 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %23 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %24 = "stable_mosaic.vector.load"(%arg16, %22, %23) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %25 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %26 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %27 = "stable_mosaic.vector.load"(%arg15, %25, %26) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      %28 = "stable_mosaic.arith.divf"(%24, %27) {fastmath = #arith.fastmath<none>} : (vector<128x128xf32>, vector<128x128xf32>) -> vector<128x128xf32>
      %29 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %30 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %31 = "stable_mosaic.vector.load"(%arg13, %29, %30) : (memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<128x128xf32>
      "stable_mosaic.tpu.vector_store"(%28, %arg13, %29, %30) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<128x128xf32>, memref<128x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>], function_type = (i32, i32, memref<128x128xf32, #tpu.memory_space<vmem>>, memref<128x128xf32, #tpu.memory_space<vmem>>, memref<128x128xf32, #tpu.memory_space<vmem>>, memref<128x128xf32, #tpu.memory_space<vmem>>, memref<128x128xf32, #tpu.memory_space<vmem>>, memref<128x128xf32, #tpu.memory_space<vmem>>, memref<128x128xf32, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 4, 4>, scalar_prefetch = 0 : i64, scratch_operands = 3 : i64, sym_name = "flash_attention_kernel", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 128, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 128, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 128, 128>}, {transform_indices = @transform_3, window_bounds = array<i64: 128, 128>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg6: i32, %arg7: i32):
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg6, %6) : (i32, i32) -> ()
  }) {function_type = (i32, i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg4: i32, %arg5: i32):
    %4 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg5, %4) : (i32, i32) -> ()
  }) {function_type = (i32, i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32, %arg3: i32):
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %3 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg3, %2) : (i32, i32) -> ()
  }) {function_type = (i32, i32) -> (i32, i32), sym_name = "transform_2"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %0) : (i32, i32) -> ()
  }) {function_type = (i32, i32) -> (i32, i32), sym_name = "transform_3"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
