module attributes {stable_mosaic.version = 17 : i64} {
  func.func @softmax_kernel(%arg0: i32, %arg1: memref<16x256xf32, #tpu.memory_space<vmem>>, %arg2: memref<16x256xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>], iteration_bounds = array<i64: 4>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 16, 256>}, {transform_indices = @transform_1, window_bounds = array<i64: 16, 256>}]} {
    %c0 = arith.constant 0 : index
    %c0_0 = arith.constant 0 : index
    %0 = vector.load %arg1[%c0, %c0_0] : memref<16x256xf32, #tpu.memory_space<vmem>>, vector<16x256xf32>
    %cst = arith.constant dense<0xFF800000> : vector<16xf32>
    %1 = vector.multi_reduction <maximumf>, %0, %cst [1] : vector<16x256xf32> to vector<16xf32>
    %2 = vector.shape_cast %1 : vector<16xf32> to vector<16x1xf32>
    %3 = vector.broadcast %2 : vector<16x1xf32> to vector<16x256xf32>
    %4 = arith.subf %0, %3 : vector<16x256xf32>
    %5 = math.exp %4 : vector<16x256xf32>
    %cst_1 = arith.constant dense<0.000000e+00> : vector<16xf32>
    %6 = vector.multi_reduction <add>, %5, %cst_1 [1] : vector<16x256xf32> to vector<16xf32>
    %7 = vector.shape_cast %6 : vector<16xf32> to vector<16x1xf32>
    %8 = vector.broadcast %7 : vector<16x1xf32> to vector<16x256xf32>
    %9 = arith.divf %5, %8 : vector<16x256xf32>
    %c0_2 = arith.constant 0 : index
    %c0_3 = arith.constant 0 : index
    %10 = vector.load %arg2[%c0_2, %c0_3] : memref<16x256xf32, #tpu.memory_space<vmem>>, vector<16x256xf32>
    tpu.vector_store %arg2[%c0_2, %c0_3], %9 {strides = array<i32>} : memref<16x256xf32, #tpu.memory_space<vmem>>, vector<16x256xf32>, 
    return
  }
  func.func @transform_0(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
  func.func @transform_1(%arg0: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
}
