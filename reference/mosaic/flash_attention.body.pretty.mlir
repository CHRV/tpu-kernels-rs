module attributes {stable_mosaic.version = 17 : i64} {
  func.func @flash_attention_kernel(%arg0: i32, %arg1: i32, %arg2: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg3: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg4: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg5: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg6: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg7: memref<128x128xf32, #tpu.memory_space<vmem>>, %arg8: memref<128x128xf32, #tpu.memory_space<vmem>>) attributes {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>], iteration_bounds = array<i64: 4, 4>, scalar_prefetch = 0 : i64, scratch_operands = 3 : i64, tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: 128, 128>}, {transform_indices = @transform_1, window_bounds = array<i64: 128, 128>}, {transform_indices = @transform_2, window_bounds = array<i64: 128, 128>}, {transform_indices = @transform_3, window_bounds = array<i64: 128, 128>}]} {
    %c0_i32 = arith.constant 0 : i32
    %0 = arith.cmpi eq, %arg1, %c0_i32 : i32
    %1 = arith.extui %0 : i1 to i32
    %c0_i32_0 = arith.constant 0 : i32
    %2 = arith.cmpi ne, %1, %c0_i32_0 : i32
    scf.if %2 {
      %cst = arith.constant 0xFF800000 : f32
      %9 = vector.broadcast %cst : f32 to vector<128x128xf32>
      %c0 = arith.constant 0 : index
      %c0_3 = arith.constant 0 : index
      %10 = vector.load %arg6[%c0, %c0_3] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      tpu.vector_store %arg6[%c0, %c0_3], %9 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
      %cst_4 = arith.constant 0.000000e+00 : f32
      %11 = vector.broadcast %cst_4 : f32 to vector<128x128xf32>
      %c0_5 = arith.constant 0 : index
      %c0_6 = arith.constant 0 : index
      %12 = vector.load %arg7[%c0_5, %c0_6] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      tpu.vector_store %arg7[%c0_5, %c0_6], %11 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
      %cst_7 = arith.constant 0.000000e+00 : f32
      %13 = vector.broadcast %cst_7 : f32 to vector<128x128xf32>
      %c0_8 = arith.constant 0 : index
      %c0_9 = arith.constant 0 : index
      %14 = vector.load %arg8[%c0_8, %c0_9] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      tpu.vector_store %arg8[%c0_8, %c0_9], %13 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
    } else {
    }
    %3 = arith.cmpi sle, %arg1, %arg0 : i32
    %4 = arith.extui %3 : i1 to i32
    %c0_i32_1 = arith.constant 0 : i32
    %5 = arith.cmpi ne, %4, %c0_i32_1 : i32
    scf.if %5 {
      %c0 = arith.constant 0 : index
      %c0_3 = arith.constant 0 : index
      %9 = vector.load %arg2[%c0, %c0_3] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %c0_4 = arith.constant 0 : index
      %c0_5 = arith.constant 0 : index
      %10 = vector.load %arg3[%c0_4, %c0_5] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %cst = arith.constant dense<0.000000e+00> : vector<128x128xf32>
      %11 = tpu.matmul %9, %10, %cst {dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, transpose_lhs_hint = false} : vector<128x128xf32>, vector<128x128xf32>, vector<128x128xf32> -> vector<128x128xf32>
      %cst_6 = arith.constant 0.0883883461 : f32
      %12 = vector.broadcast %cst_6 : f32 to vector<128x128xf32>
      %13 = arith.mulf %11, %12 : vector<128x128xf32>
      %c128_i32 = arith.constant 128 : i32
      %14 = arith.muli %arg0, %c128_i32 : i32
      %15 = tpu.iota {dimensions = array<i32: 0>} : vector<128x128xi32>
      %16 = vector.broadcast %14 : i32 to vector<128x128xi32>
      %17 = arith.addi %16, %15 : vector<128x128xi32>
      %c128_i32_7 = arith.constant 128 : i32
      %18 = arith.muli %arg1, %c128_i32_7 : i32
      %19 = tpu.iota {dimensions = array<i32: 1>} : vector<128x128xi32>
      %20 = vector.broadcast %18 : i32 to vector<128x128xi32>
      %21 = arith.addi %20, %19 : vector<128x128xi32>
      %22 = arith.cmpi sle, %21, %17 : vector<128x128xi32>
      %cst_8 = arith.constant 0xFF800000 : f32
      %23 = vector.broadcast %cst_8 : f32 to vector<128x128xf32>
      %24 = arith.select %22, %13, %23 : vector<128x128xi1>, vector<128x128xf32>
      %c0_9 = arith.constant 0 : index
      %c0_10 = arith.constant 0 : index
      %25 = vector.load %arg6[%c0_9, %c0_10] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %cst_11 = arith.constant dense<0xFF800000> : vector<128xf32>
      %26 = vector.multi_reduction <maximumf>, %24, %cst_11 [1] : vector<128x128xf32> to vector<128xf32>
      %27 = vector.shape_cast %26 : vector<128xf32> to vector<128x1xf32>
      %28 = vector.broadcast %27 : vector<128x1xf32> to vector<128x128xf32>
      %29 = arith.maximumf %25, %28 : vector<128x128xf32>
      %30 = arith.subf %24, %29 : vector<128x128xf32>
      %31 = math.exp %30 : vector<128x128xf32>
      %32 = arith.subf %25, %29 : vector<128x128xf32>
      %33 = math.exp %32 : vector<128x128xf32>
      %c0_12 = arith.constant 0 : index
      %c0_13 = arith.constant 0 : index
      %34 = vector.load %arg7[%c0_12, %c0_13] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %35 = arith.mulf %33, %34 : vector<128x128xf32>
      %cst_14 = arith.constant dense<0.000000e+00> : vector<128xf32>
      %36 = vector.multi_reduction <add>, %31, %cst_14 [1] : vector<128x128xf32> to vector<128xf32>
      %37 = vector.shape_cast %36 : vector<128xf32> to vector<128x1xf32>
      %38 = vector.broadcast %37 : vector<128x1xf32> to vector<128x128xf32>
      %39 = arith.addf %35, %38 : vector<128x128xf32>
      %c0_15 = arith.constant 0 : index
      %c0_16 = arith.constant 0 : index
      %40 = vector.load %arg7[%c0_15, %c0_16] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      tpu.vector_store %arg7[%c0_15, %c0_16], %39 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
      %c0_17 = arith.constant 0 : index
      %c0_18 = arith.constant 0 : index
      %41 = vector.load %arg8[%c0_17, %c0_18] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %42 = arith.mulf %41, %33 : vector<128x128xf32>
      %c0_19 = arith.constant 0 : index
      %c0_20 = arith.constant 0 : index
      %43 = vector.load %arg4[%c0_19, %c0_20] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %cst_21 = arith.constant dense<0.000000e+00> : vector<128x128xf32>
      %44 = tpu.matmul %31, %43, %cst_21 {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs_hint = false} : vector<128x128xf32>, vector<128x128xf32>, vector<128x128xf32> -> vector<128x128xf32>
      %45 = arith.addf %42, %44 : vector<128x128xf32>
      %c0_22 = arith.constant 0 : index
      %c0_23 = arith.constant 0 : index
      %46 = vector.load %arg8[%c0_22, %c0_23] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      tpu.vector_store %arg8[%c0_22, %c0_23], %45 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
      %c0_24 = arith.constant 0 : index
      %c0_25 = arith.constant 0 : index
      %47 = vector.load %arg6[%c0_24, %c0_25] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      tpu.vector_store %arg6[%c0_24, %c0_25], %29 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
    } else {
    }
    %c3_i32 = arith.constant 3 : i32
    %6 = arith.cmpi eq, %arg1, %c3_i32 : i32
    %7 = arith.extui %6 : i1 to i32
    %c0_i32_2 = arith.constant 0 : i32
    %8 = arith.cmpi ne, %7, %c0_i32_2 : i32
    scf.if %8 {
      %c0 = arith.constant 0 : index
      %c0_3 = arith.constant 0 : index
      %9 = vector.load %arg8[%c0, %c0_3] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %c0_4 = arith.constant 0 : index
      %c0_5 = arith.constant 0 : index
      %10 = vector.load %arg7[%c0_4, %c0_5] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      %11 = arith.divf %9, %10 : vector<128x128xf32>
      %c0_6 = arith.constant 0 : index
      %c0_7 = arith.constant 0 : index
      %12 = vector.load %arg5[%c0_6, %c0_7] : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>
      tpu.vector_store %arg5[%c0_6, %c0_7], %11 {strides = array<i32>} : memref<128x128xf32, #tpu.memory_space<vmem>>, vector<128x128xf32>, 
    } else {
    }
    return
  }
  func.func @transform_0(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
  func.func @transform_1(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    return %arg1, %c0_i32 : i32, i32
  }
  func.func @transform_2(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    return %arg1, %c0_i32 : i32, i32
  }
  func.func @transform_3(%arg0: i32, %arg1: i32) -> (i32, i32) {
    %c0_i32 = arith.constant 0 : i32
    %c0_i32_0 = arith.constant 0 : i32
    return %arg0, %c0_i32 : i32, i32
  }
}
