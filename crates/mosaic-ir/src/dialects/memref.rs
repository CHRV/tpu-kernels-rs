//! `memref` dialect: scratch allocation and scalar accesses (SMEM).

use pliron::builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface};
use pliron::context::Context;
use pliron::derive::pliron_op;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::TypeHandle;
use pliron::value::Value;

use crate::attr_names;
use crate::attributes::DenseArrayAttr;
use crate::dialects::set_attr;

/// `memref.alloca`: a buffer living until the end of the enclosing
/// `tpu.region`.
#[pliron_op(
    name = "memref.alloca",
    format,
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ"
)]
pub struct AllocaOp;

impl AllocaOp {
    /// Allocates a buffer of the static memref type `result_ty`.
    pub fn new(ctx: &mut Context, result_ty: TypeHandle) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], vec![], vec![], 0);
        // No dynamic sizes, no symbol operands.
        set_attr(op, ctx, &attr_names::OPERAND_SEGMENT_SIZES, DenseArrayAttr::i32(vec![0, 0]));
        Self { op }
    }

    /// The buffer.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `memref.load`: a scalar from a memref (SMEM) at `index` values.
#[pliron_op(name = "memref.load", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct LoadOp;

impl LoadOp {
    /// Reads `memref[indices...]`, of type `result_ty`.
    pub fn new(
        ctx: &mut Context,
        memref: Value,
        indices: Vec<Value>,
        result_ty: TypeHandle,
    ) -> Self {
        let mut operands = vec![memref];
        operands.extend(indices);
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], operands, vec![], 0);
        Self { op }
    }

    /// The element.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `memref.store`: a scalar into a memref (SMEM).
#[pliron_op(name = "memref.store", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct StoreOp;

impl StoreOp {
    /// Writes `value` to `memref[indices...]`.
    pub fn new(ctx: &mut Context, value: Value, memref: Value, indices: Vec<Value>) -> Self {
        let mut operands = vec![value, memref];
        operands.extend(indices);
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], operands, vec![], 0);
        Self { op }
    }
}

/// `memref.dim`: the size of dimension `index` of a memref, as an `index`.
#[pliron_op(name = "memref.dim", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct DimOp;

impl DimOp {
    /// Reads the size of the dimension `index` (an `index` value) of
    /// `memref`.
    pub fn new(ctx: &mut Context, memref: Value, index: Value, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![memref, index],
            vec![],
            0,
        );
        Self { op }
    }

    /// The size.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}
