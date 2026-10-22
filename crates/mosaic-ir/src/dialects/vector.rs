//! `vector` dialect: loads, broadcasts, reshapes and reductions of vectors.

use pliron::builtin::op_interfaces::{NOpdsInterface, OneResultInterface};
use pliron::context::Context;
use pliron::derive::pliron_op;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;

use crate::attr_names;
use crate::attributes::{CombiningKind, CombiningKindAttr, DenseArrayAttr};
use crate::dialects::set_attr;

/// `vector.load`: loads a vector from a memref at the given indices.
#[pliron_op(name = "vector.load", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct LoadOp;

impl LoadOp {
    /// Loads a `result_ty` vector from `memref[indices...]`.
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

    /// The loaded vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `vector.broadcast`: splats a scalar (or smaller vector) to a vector.
#[pliron_op(
    name = "vector.broadcast",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct BroadcastOp;

impl BroadcastOp {
    /// Broadcasts `source` to `result_ty`.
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

    /// The broadcast vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `vector.shape_cast`: reshapes a vector, keeping its elements in order.
#[pliron_op(
    name = "vector.shape_cast",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct ShapeCastOp;

impl ShapeCastOp {
    /// Reshapes `source` to `result_ty`, which has as many elements.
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

    /// The reshaped vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `vector.multi_reduction`: combines `source` along some dimensions into
/// `acc`; the result has the type of `acc` (the source without those
/// dimensions).
#[pliron_op(
    name = "vector.multi_reduction",
    format,
    interfaces = [NOpdsInterface<2>, OneResultInterface],
    verifier = "succ"
)]
pub struct MultiReductionOp;

impl MultiReductionOp {
    /// Reduces `source` along `dims`, starting from `acc`.
    pub fn new(
        ctx: &mut Context,
        kind: CombiningKind,
        source: Value,
        acc: Value,
        dims: Vec<i64>,
    ) -> Self {
        let result_ty = acc.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![source, acc],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::KIND, CombiningKindAttr(kind));
        set_attr(op, ctx, &attr_names::REDUCTION_DIMS, DenseArrayAttr::i64(dims));
        Self { op }
    }

    /// The reduced vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}
