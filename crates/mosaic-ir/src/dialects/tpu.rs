//! `tpu` dialect: TPU-specific operations of Mosaic.

use pliron::builtin::attributes::BoolAttr;
use pliron::builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface};
use pliron::builtin::types::{IntegerType, Signedness};
use pliron::context::Context;
use pliron::derive::pliron_op;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;

use crate::attr_names;
use crate::attributes::{
    ContractPrecision, ContractPrecisionAttr, DenseArrayAttr, DotDimensionNumbersAttr, TypedIntAttr,
};
use crate::dialects::set_attr;

/// `tpu.vector_store`: stores a vector into a memref, optionally masked.
///
/// Operand groups are `value`, `memref`, `indices...` and an optional `mask`,
/// described by `operandSegmentSizes`.
#[pliron_op(name = "tpu.vector_store", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct VectorStoreOp;

impl VectorStoreOp {
    /// Stores `value` into `memref[indices...]`, overwriting it.
    pub fn new(
        ctx: &mut Context,
        value: Value,
        memref: Value,
        indices: Vec<Value>,
        mask: Option<Value>,
    ) -> Self {
        let num_indices = indices.len() as i64;
        let has_mask = i64::from(mask.is_some());
        let mut operands = vec![value, memref];
        operands.extend(indices);
        operands.extend(mask);
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], operands, vec![], 0);
        set_attr(op, ctx, &attr_names::ADD, BoolAttr::new(false));
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, 1, num_indices, has_mask]),
        );
        set_attr(op, ctx, &attr_names::STRIDES, DenseArrayAttr::i32(vec![]));
        Self { op }
    }
}

/// `tpu.iota`: an integer vector whose elements are their own index along
/// `dimensions`.
#[pliron_op(name = "tpu.iota", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct IotaOp;

impl IotaOp {
    /// Creates a `result_ty` vector counting along `dimensions`.
    pub fn new(ctx: &mut Context, result_ty: TypeHandle, dimensions: Vec<i64>) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], vec![], vec![], 0);
        set_attr(op, ctx, &attr_names::DIMENSIONS, DenseArrayAttr::i32(dimensions));
        Self { op }
    }

    /// The index vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.assume_multiple`: promises Mosaic that an `i32` is a multiple of
/// `multiple`, so that a dynamic offset can be proven tile-aligned
/// (`pl.multiple_of`).
#[pliron_op(
    name = "tpu.assume_multiple",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct AssumeMultipleOp;

impl AssumeMultipleOp {
    /// Returns `value`, known to be a multiple of `multiple`.
    pub fn new(ctx: &mut Context, value: Value, multiple: i64) -> Self {
        let ty: TypeHandle = value.get_type(ctx);
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![ty], vec![value], vec![], 0);
        set_attr(op, ctx, &attr_names::MULTIPLE, TypedIntAttr::new(multiple, i32_ty));
        Self { op }
    }

    /// The same value.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.memref_slice`: a view of `source` starting at `base_indices`
/// (`i32`), with the static shape of `result_ty`.
///
/// Operand groups: source, base indices, dynamic sizes (always empty here).
#[pliron_op(name = "tpu.memref_slice", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct MemRefSliceOp;

impl MemRefSliceOp {
    /// Slices `source` at `base_indices`, one per dimension.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        base_indices: Vec<Value>,
        result_ty: TypeHandle,
    ) -> Self {
        let num_indices = base_indices.len() as i64;
        let mut operands = vec![source];
        operands.extend(base_indices);
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], operands, vec![], 0);
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, num_indices, 0]),
        );
        Self { op }
    }

    /// The view.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.memref_squeeze`: drops size-1 dimensions of a memref.
#[pliron_op(
    name = "tpu.memref_squeeze",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct MemRefSqueezeOp;

impl MemRefSqueezeOp {
    /// Reshapes `source` to `result_ty`, which lacks some of its size-1
    /// dimensions.
    pub fn new(ctx: &mut Context, source: Value, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![source],
            vec![],
            0,
        );
        Self { op }
    }

    /// The squeezed view.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.matmul`: `acc + lhs x rhs` on the MXU.
///
/// The result has the type of `acc`; Pallas passes a zero constant as `acc`
/// and adds the previous accumulator separately.
#[pliron_op(
    name = "tpu.matmul",
    format,
    interfaces = [NOpdsInterface<3>, OneResultInterface],
    verifier = "succ"
)]
pub struct MatmulOp;

impl MatmulOp {
    /// Creates the product with the given dimension numbers.
    pub fn new(
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        acc: Value,
        dimension_numbers: DotDimensionNumbersAttr,
    ) -> Self {
        let result_ty: TypeHandle = acc.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![lhs, rhs, acc],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::DIMENSION_NUMBERS, dimension_numbers);
        set_attr(op, ctx, &attr_names::TRANSPOSE_LHS, BoolAttr::new(false));
        set_attr(op, ctx, &attr_names::TRANSPOSE_LHS_HINT, BoolAttr::new(false));
        set_attr(op, ctx, &attr_names::TRANSPOSE_RHS, BoolAttr::new(false));
        Self { op }
    }

    /// Sets the MXU precision; without it, Mosaic picks the default for the
    /// operand types.
    pub fn set_precision(&self, ctx: &Context, precision: ContractPrecision) {
        set_attr(self.op, ctx, &attr_names::PRECISION, ContractPrecisionAttr(precision));
    }

    /// The product.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.enqueue_dma`: starts a copy from `source` to `target` on the local
/// chip; `target_semaphore` is signaled as data lands.
///
/// Operand groups: source, source semaphore, target, target semaphore,
/// device id, core id and one more optional group, all absent but the
/// three used here.
#[pliron_op(name = "tpu.enqueue_dma", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct EnqueueDmaOp;

impl EnqueueDmaOp {
    /// Starts a local DMA.
    pub fn new(ctx: &mut Context, source: Value, target: Value, target_semaphore: Value) -> Self {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![source, target, target_semaphore],
            vec![],
            0,
        );
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, 0, 1, 1, 0, 0, 0]),
        );
        set_attr(op, ctx, &attr_names::PRIORITY, TypedIntAttr::new(0, i32_ty));
        set_attr(op, ctx, &attr_names::STRICT_ORDERING, BoolAttr::new(false));
        Self { op }
    }
}

/// `tpu.wait_dma2`: waits until the DMA `src -> dst` signaled `semaphore`.
///
/// Operand groups: semaphore, src, dst, device id, core id.
#[pliron_op(name = "tpu.wait_dma2", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct WaitDma2Op;

impl WaitDma2Op {
    /// Waits for a local DMA.
    pub fn new(ctx: &mut Context, semaphore: Value, src: Value, dst: Value) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![semaphore, src, dst],
            vec![],
            0,
        );
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, 1, 1, 0, 0]),
        );
        set_attr(op, ctx, &attr_names::STRICT_ORDERING, BoolAttr::new(false));
        Self { op }
    }
}
