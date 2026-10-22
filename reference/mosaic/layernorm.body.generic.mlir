"builtin.module"() ({
  "stable_mosaic.func.func"() ({
  ^bb0(%arg4: i32, %arg5: memref<16x256xbf16, #tpu.memory_space<vmem>>, %arg6: memref<1x256xf32, #tpu.memory_space<vmem>>, %arg7: memref<1x256xf32, #tpu.memory_space<vmem>>, %arg8: memref<16x256xbf16, #tpu.memory_space<vmem>>):
    %10 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %11 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %12 = "stable_mosaic.vector.load"(%arg5, %10, %11) : (memref<16x256xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<16x256xbf16>
    %13 = "stable_mosaic.arith.extf"(%12) : (vector<16x256xbf16>) -> vector<16x256xf32>
    %14 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<16xf32>} : () -> vector<16xf32>
    %15 = "stable_mosaic.vector.multi_reduction"(%13, %14) {kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<16x256xf32>, vector<16xf32>) -> vector<16xf32>
    %16 = "stable_mosaic.vector.shape_cast"(%15) : (vector<16xf32>) -> vector<16x1xf32>
    %17 = "stable_mosaic.arith.constant"() {value = 2.560000e+02 : f32} : () -> f32
    %18 = "stable_mosaic.vector.broadcast"(%17) : (f32) -> vector<16x1xf32>
    %19 = "stable_mosaic.arith.divf"(%16, %18) {fastmath = #arith.fastmath<none>} : (vector<16x1xf32>, vector<16x1xf32>) -> vector<16x1xf32>
    %20 = "stable_mosaic.vector.broadcast"(%19) : (vector<16x1xf32>) -> vector<16x256xf32>
    %21 = "stable_mosaic.arith.subf"(%13, %20) {fastmath = #arith.fastmath<none>} : (vector<16x256xf32>, vector<16x256xf32>) -> vector<16x256xf32>
    %22 = "stable_mosaic.arith.mulf"(%21, %21) {fastmath = #arith.fastmath<none>} : (vector<16x256xf32>, vector<16x256xf32>) -> vector<16x256xf32>
    %23 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : vector<16xf32>} : () -> vector<16xf32>
    %24 = "stable_mosaic.vector.multi_reduction"(%22, %23) {kind = #vector.kind<add>, reduction_dims = array<i64: 1>} : (vector<16x256xf32>, vector<16xf32>) -> vector<16xf32>
    %25 = "stable_mosaic.vector.shape_cast"(%24) : (vector<16xf32>) -> vector<16x1xf32>
    %26 = "stable_mosaic.arith.constant"() {value = 2.560000e+02 : f32} : () -> f32
    %27 = "stable_mosaic.vector.broadcast"(%26) : (f32) -> vector<16x1xf32>
    %28 = "stable_mosaic.arith.divf"(%25, %27) {fastmath = #arith.fastmath<none>} : (vector<16x1xf32>, vector<16x1xf32>) -> vector<16x1xf32>
    %29 = "stable_mosaic.arith.constant"() {value = 9.99999974E-6 : f32} : () -> f32
    %30 = "stable_mosaic.vector.broadcast"(%29) : (f32) -> vector<16x1xf32>
    %31 = "stable_mosaic.arith.addf"(%28, %30) {fastmath = #arith.fastmath<none>} : (vector<16x1xf32>, vector<16x1xf32>) -> vector<16x1xf32>
    %32 = "stable_mosaic.math.rsqrt"(%31) {fastmath = #arith.fastmath<none>} : (vector<16x1xf32>) -> vector<16x1xf32>
    %33 = "stable_mosaic.vector.broadcast"(%32) : (vector<16x1xf32>) -> vector<16x256xf32>
    %34 = "stable_mosaic.arith.mulf"(%21, %33) {fastmath = #arith.fastmath<none>} : (vector<16x256xf32>, vector<16x256xf32>) -> vector<16x256xf32>
    %35 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %36 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %37 = "stable_mosaic.vector.load"(%arg6, %35, %36) : (memref<1x256xf32, #tpu.memory_space<vmem>>, index, index) -> vector<1x256xf32>
    %38 = "stable_mosaic.vector.broadcast"(%37) : (vector<1x256xf32>) -> vector<16x256xf32>
    %39 = "stable_mosaic.arith.mulf"(%34, %38) {fastmath = #arith.fastmath<none>} : (vector<16x256xf32>, vector<16x256xf32>) -> vector<16x256xf32>
    %40 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %41 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %42 = "stable_mosaic.vector.load"(%arg7, %40, %41) : (memref<1x256xf32, #tpu.memory_space<vmem>>, index, index) -> vector<1x256xf32>
    %43 = "stable_mosaic.vector.broadcast"(%42) : (vector<1x256xf32>) -> vector<16x256xf32>
    %44 = "stable_mosaic.arith.addf"(%39, %43) {fastmath = #arith.fastmath<none>} : (vector<16x256xf32>, vector<16x256xf32>) -> vector<16x256xf32>
    %45 = "stable_mosaic.arith.truncf"(%44) : (vector<16x256xf32>) -> vector<16x256xbf16>
    %46 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %47 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %48 = "stable_mosaic.vector.load"(%arg8, %46, %47) : (memref<16x256xbf16, #tpu.memory_space<vmem>>, index, index) -> vector<16x256xbf16>
    "stable_mosaic.tpu.vector_store"(%45, %arg8, %46, %47) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (vector<16x256xbf16>, memref<16x256xbf16, #tpu.memory_space<vmem>>, index, index) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>], function_type = (i32, memref<16x256xbf16, #tpu.memory_space<vmem>>, memref<1x256xf32, #tpu.memory_space<vmem>>, memref<1x256xf32, #tpu.memory_space<vmem>>, memref<16x256xbf16, #tpu.memory_space<vmem>>) -> (), iteration_bounds = array<i64: 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, sym_name = "layernorm_kernel", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 16, 256>}, {pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_1, window_bounds = array<i64: 1, 256>}, {pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_2, window_bounds = array<i64: 1, 256>}, {transform_indices = @transform_3, window_bounds = array<i64: 16, 256>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg3: i32):
    %8 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %9 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg3, %8) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg2: i32):
    %5 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %6 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %7 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%5, %6) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg1: i32):
    %2 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %3 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %4 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%2, %3) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_2"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg0, %0) : (i32, i32) -> ()
  }) {function_type = (i32) -> (i32, i32), sym_name = "transform_3"} : () -> ()
}) {stable_mosaic.version = 17 : i64} : () -> ()
