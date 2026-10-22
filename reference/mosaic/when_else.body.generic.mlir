"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32, %arg3: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<8x128xf32, #tpu.memory_space<vmem>>):
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.arith.cmpi"(%arg2, %6) {predicate = 0 : i64} : (i32, i32) -> i1
    %8 = "stable_mosaic.arith.extui"(%7) : (i1) -> i32
    %9 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %10 = "stable_mosaic.arith.cmpi"(%8, %9) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%10) ({
      %43 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %44 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %45 = "stable_mosaic.vector.load"(%arg3, %43, %44) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      %46 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %47 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %48 = "stable_mosaic.vector.load"(%arg4, %46, %47) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      "stable_mosaic.tpu.vector_store"(%45, %arg4, %46, %47) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %11 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %12 = "stable_mosaic.arith.cmpi"(%arg2, %11) {predicate = 1 : i64} : (i32, i32) -> i1
    %13 = "stable_mosaic.arith.extui"(%12) : (i1) -> i32
    %14 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %15 = "stable_mosaic.arith.cmpi"(%13, %14) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%15) ({
      %34 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %35 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %36 = "stable_mosaic.vector.load"(%arg3, %34, %35) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      %37 = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %38 = "stable_mosaic.vector.broadcast"(%37) : (f32) -> vector<8x128xf32>
      %39 = "stable_mosaic.arith.subf"(%38, %36) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      %40 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %41 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %42 = "stable_mosaic.vector.load"(%arg4, %40, %41) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
      "stable_mosaic.tpu.vector_store"(%39, %arg4, %40, %41) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %16 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %17 = "stable_mosaic.arith.cmpi"(%arg2, %16) {predicate = 0 : i64} : (i32, i32) -> i1
    %18 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %19 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %20 = "stable_mosaic.vector.load"(%arg4, %18, %19) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    %21 = "stable_mosaic.arith.extui"(%17) : (i1) -> i32
    %22 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %23 = "stable_mosaic.arith.cmpi"(%21, %22) {predicate = 1 : i64} : (i32, i32) -> i1
    %24 = "stable_mosaic.scf.if"(%23) ({
      %31 = "stable_mosaic.arith.constant"() {value = 1.000000e+00 : f32} : () -> f32
      %32 = "stable_mosaic.vector.broadcast"(%31) : (f32) -> vector<8x128xf32>
      %33 = "stable_mosaic.arith.addf"(%20, %32) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      "stable_mosaic.scf.yield"(%33) : (vector<8x128xf32>) -> ()
    }, {
      %28 = "stable_mosaic.arith.constant"() {value = 2.000000e+00 : f32} : () -> f32
      %29 = "stable_mosaic.vector.broadcast"(%28) : (f32) -> vector<8x128xf32>
      %30 = "stable_mosaic.arith.mulf"(%20, %29) {fastmath = #arith.fastmath<none>} : (vector<8x128xf32>, vector<8x128xf32>) -> vector<8x128xf32>
      "stable_mosaic.scf.yield"(%30) : (vector<8x128xf32>) -> ()
    }) : (i1) -> vector<8x128xf32>
    %25 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %26 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %27 = "stable_mosaic.vector.load"(%arg4, %25, %26) : (memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> vector<8x128xf32>
    "stable_mosaic.tpu.vector_store"(%24, %arg4, %25, %26) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<8x128xf32>, memref<8x128xf32, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], function_type = (i32, memref<8x128xf32, #tpu.memory_space<vmem>>, memref<8x128xf32, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "when_else_kernel", tpu.core_type = #tpu.core_type<tc>, window_params = [{pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, {pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg1: i32):
    %3 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %4 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %5 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%3, %4) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%0, %1) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
