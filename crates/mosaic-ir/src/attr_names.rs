//! Attribute keys and their MLIR names.

use pliron::dict_key;

dict_key!(
    /// `value` of `arith.constant`.
    VALUE, "value"
);
dict_key!(
    /// `fastmath` flags of float arithmetic.
    FASTMATH, "fastmath"
);
dict_key!(
    /// Symbol name of a function.
    SYM_NAME, "sym_name"
);
dict_key!(
    /// Signature of a function.
    FUNCTION_TYPE, "function_type"
);
dict_key!(
    /// Per grid axis parallel / arbitrary semantics of a kernel.
    DIMENSION_SEMANTICS, "dimension_semantics"
);
dict_key!(
    /// Number of leading scalar-prefetch kernel arguments.
    SCALAR_PREFETCH, "scalar_prefetch"
);
dict_key!(
    /// Number of trailing scratch kernel arguments.
    SCRATCH_OPERANDS, "scratch_operands"
);
dict_key!(
    /// TPU core the kernel runs on (`tpu.core_type`).
    TPU_CORE_TYPE, "tpu__core_type"
);
dict_key!(
    /// Grid of the kernel.
    ITERATION_BOUNDS, "iteration_bounds"
);
dict_key!(
    /// Block windows of the kernel operands.
    WINDOW_PARAMS, "window_params"
);
dict_key!(
    /// Sizes of variadic operand groups (`operandSegmentSizes`).
    OPERAND_SEGMENT_SIZES, "operandSegmentSizes"
);
dict_key!(
    /// Accumulate instead of overwrite, on `tpu.vector_store`.
    ADD, "add"
);
dict_key!(
    /// Store strides, on `tpu.vector_store`.
    STRIDES, "strides"
);

dict_key!(
    /// Overflow flags of integer arithmetic (`overflowFlags`).
    OVERFLOW_FLAGS, "overflowFlags"
);
dict_key!(
    /// Comparison predicate of `arith.cmpi`.
    PREDICATE, "predicate"
);
dict_key!(
    /// Dimension numbers of `tpu.matmul`.
    DIMENSION_NUMBERS, "dimension_numbers"
);
dict_key!(
    /// Whether `tpu.matmul` transposes its left operand.
    TRANSPOSE_LHS, "transpose_lhs"
);
dict_key!(
    /// Layout hint of `tpu.matmul`.
    TRANSPOSE_LHS_HINT, "transpose_lhs_hint"
);
dict_key!(
    /// Whether `tpu.matmul` transposes its right operand.
    TRANSPOSE_RHS, "transpose_rhs"
);
dict_key!(
    /// DMA priority of `tpu.enqueue_dma`.
    PRIORITY, "priority"
);
dict_key!(
    /// Ordering flag of DMA operations.
    STRICT_ORDERING, "strict_ordering"
);
dict_key!(
    /// Index map function of a window, in `window_params`.
    TRANSFORM_INDICES, "transform_indices"
);
dict_key!(
    /// Block shape of a window, in `window_params`.
    WINDOW_BOUNDS, "window_bounds"
);
dict_key!(
    /// Buffering of a window, in `window_params`.
    PIPELINE_MODE, "pipeline_mode"
);
dict_key!(
    /// Combining kind of `vector.multi_reduction`.
    KIND, "kind"
);
dict_key!(
    /// Reduced dimensions of `vector.multi_reduction`.
    REDUCTION_DIMS, "reduction_dims"
);
dict_key!(
    /// Dimensions along which `tpu.iota` counts.
    DIMENSIONS, "dimensions"
);

dict_key!(
    /// Divisor promised by `tpu.assume_multiple`.
    MULTIPLE, "multiple"
);
dict_key!(
    /// MXU precision of `tpu.matmul`.
    PRECISION, "precision"
);
dict_key!(
    /// Start of a static slice, on `vector.extract_strided_slice`.
    OFFSETS, "offsets"
);
dict_key!(
    /// Extent of a static slice, on `vector.extract_strided_slice`.
    SIZES, "sizes"
);
dict_key!(
    /// Constant position of `vector.extract`.
    STATIC_POSITION, "static_position"
);
dict_key!(
    /// Axis order of `tpu.transpose`.
    PERMUTATION, "permutation"
);
dict_key!(
    /// Axis a `tpu.dynamic_rotate` rotates along.
    DIMENSION, "dimension"
);
dict_key!(
    /// Whether `tpu.reciprocal` may be approximate.
    APPROX, "approx"
);
dict_key!(
    /// Whether `tpu.reciprocal` must be accurate over the whole float range.
    FULL_RANGE, "full_range"
);

/// MLIR name of the attribute stored under the pliron key `key`.
///
/// pliron identifiers cannot contain `.`, so `__` stands for it.
pub fn mlir_attr_name(key: &str) -> String {
    key.replace("__", ".")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_underscore_is_a_dot() {
        assert_eq!(mlir_attr_name("tpu__core_type"), "tpu.core_type");
        assert_eq!(mlir_attr_name("operandSegmentSizes"), "operandSegmentSizes");
    }
}
