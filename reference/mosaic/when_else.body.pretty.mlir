module attributes {stable_mosaic.version = 17 : i64} {
  func.func @when_else_kernel(%arg0: i32, %arg1: memref<8x128xf32, #tpu.memory_space<vmem>>, %arg2: memref<8x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [#tpu.dimension_semantics<arbitrary>], iteration_bounds = array<i64: 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_0, window_bounds = array<i64: 8, 128>}, {pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_1, window_bounds = array<i64: 8, 128>}]} {
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.cmpi eq, %arg0, %c0_i32 : i32
    %1 = arith.extui %0 : i1 to i32
    %c0_i32_0 = arith.constant 0 : i32
    %2 = arith.cmpi ne, %1, %c0_i32_0 : i32
    scf.if %2 {
      %c0_7 = arith.constant 0 : index
      %c0_8 = arith.constant 0 : index
      %12 = vector.load %arg1[%c0_7, %c0_8] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      %c0_9 = arith.constant 0 : index
      %c0_10 = arith.constant 0 : index
      %13 = vector.load %arg2[%c0_9, %c0_10] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      tpu.vector_store %arg2[%c0_9, %c0_10], %12 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    } else {
    }
    %c0_i32_1 = arith.constant 0 : i32
    %3 = arith.cmpi ne, %arg0, %c0_i32_1 : i32
    %4 = arith.extui %3 : i1 to i32
    %c0_i32_2 = arith.constant 0 : i32
    %5 = arith.cmpi ne, %4, %c0_i32_2 : i32
    scf.if %5 {
      %c0_7 = arith.constant 0 : index
      %c0_8 = arith.constant 0 : index
      %12 = vector.load %arg1[%c0_7, %c0_8] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      %cst = arith.constant 0.000000e+00 : f32
      %13 = vector.broadcast %cst : f32 to vector<8x128xf32>
      %14 = arith.subf %13, %12 : vector<8x128xf32>
      %c0_9 = arith.constant 0 : index
      %c0_10 = arith.constant 0 : index
      %15 = vector.load %arg2[%c0_9, %c0_10] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
      tpu.vector_store %arg2[%c0_9, %c0_10], %14 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    } else {
    }
    %c1_i32 = arith.constant 1 : i32
    %6 = arith.cmpi eq, %arg0, %c1_i32 : i32
    %c0 = arith.constant 0 : index
    %c0_3 = arith.constant 0 : index
    %7 = vector.load %arg2[%c0, %c0_3] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    %8 = arith.extui %6 : i1 to i32
    %c0_i32_4 = arith.constant 0 : i32
    %9 = arith.cmpi ne, %8, %c0_i32_4 : i32
    %10 = scf.if %9 -> (vector<8x128xf32>) {
      %cst = arith.constant 1.000000e+00 : f32
      %12 = vector.broadcast %cst : f32 to vector<8x128xf32>
      %13 = arith.addf %7, %12 : vector<8x128xf32>
      scf.yield %13 : vector<8x128xf32>
    } else {
      %cst = arith.constant 2.000000e+00 : f32
      %12 = vector.broadcast %cst : f32 to vector<8x128xf32>
      %13 = arith.mulf %7, %12 : vector<8x128xf32>
      scf.yield %13 : vector<8x128xf32>
    }
    %c0_5 = arith.constant 0 : index
    %c0_6 = arith.constant 0 : index
    %11 = vector.load %arg2[%c0_5, %c0_6] : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>
    tpu.vector_store %arg2[%c0_5, %c0_6], %10 {strides = array<i32>} : memref<8x128xf32, #tpu.memory_space<vmem>>, vector<8x128xf32>, 
    return
  }
  func.func @transform_0(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    %c0_i32_1 = arith.constant 0 : i32
    return %c0_i32, %c0_i32_0 : i32, i32
  }
  func.func @transform_1(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    %c0_i32_1 = arith.constant 0 : i32
    return %c0_i32, %c0_i32_0 : i32, i32
  }
}
