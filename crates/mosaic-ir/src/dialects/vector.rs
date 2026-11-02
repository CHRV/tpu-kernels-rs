//! `vector` dialect: loads, broadcasts, reshapes and reductions of vectors,
//! and the transfers between vectors and tensors that bridge spliced
//! StableHLO ([`crate::dialects::stablehlo`]).

use pliron::attribute::AttrObj;
use pliron::builtin::attributes::{BoolAttr, VecAttr};
use pliron::builtin::op_interfaces::{NOpdsInterface, OneResultInterface};
use pliron::context::{Context, Ptr};
use pliron::derive::{attr_interface_impl, pliron_attr, pliron_op};
use pliron::dict_key;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;

use crate::attr_names;
use crate::attributes::{CombiningKind, CombiningKindAttr, DenseArrayAttr, IntArrayAttr};
use crate::dialects::set_attr;
use crate::syntax::{MlirAttr, SyntaxError};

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

/// `vector.extract_strided_slice`: a static window of a vector.
#[pliron_op(
    name = "vector.extract_strided_slice",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct ExtractStridedSliceOp;

impl ExtractStridedSliceOp {
    /// Extracts the `sizes` elements starting at `offsets` of `source`
    /// (unit strides); `result_ty` is the window's vector type.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        offsets: Vec<i64>,
        sizes: Vec<i64>,
        result_ty: TypeHandle,
    ) -> Self {
        let strides = vec![1; offsets.len()];
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![source],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::OFFSETS, IntArrayAttr::new(offsets));
        set_attr(op, ctx, &attr_names::SIZES, IntArrayAttr::new(sizes));
        set_attr(op, ctx, &attr_names::STRIDES, IntArrayAttr::new(strides));
        Self { op }
    }

    /// The window.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `vector.extract`: the element of a vector at a constant position.
#[pliron_op(
    name = "vector.extract",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct ExtractOp;

impl ExtractOp {
    /// Extracts `source[position...]`, a scalar of type `result_ty`.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        position: Vec<i64>,
        result_ty: TypeHandle,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![source],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::STATIC_POSITION, DenseArrayAttr::i64(position));
        Self { op }
    }

    /// The element.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

dict_key!(
    /// Per-dimension in-bounds flags of `vector.transfer_read` / `_write`.
    IN_BOUNDS, "in_bounds"
);
dict_key!(
    /// Dimension map of `vector.transfer_read` / `_write`.
    PERMUTATION_MAP, "permutation_map"
);

/// The identity affine map of `rank` dimensions, e.g.
/// `affine_map<(d0, d1) -> (d0, d1)>`: the permutation map of a transfer
/// that covers a whole tensor.
#[pliron_attr(name = "mosaic.identity_map", format = "$rank", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct IdentityMapAttr {
    rank: i64,
}

impl IdentityMapAttr {
    /// The identity map of `rank` dimensions.
    pub fn new(rank: i64) -> Self {
        Self { rank }
    }
}

#[attr_interface_impl]
impl MlirAttr for IdentityMapAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let dims: Vec<String> = (0..self.rank).map(|d| format!("d{d}")).collect();
        let dims = dims.join(", ");
        Ok(format!("affine_map<({dims}) -> ({dims})>"))
    }
}

/// Attributes of a transfer of a whole tensor: every dimension in bounds,
/// the identity map, and the operand groups.
fn set_whole_transfer(op: Ptr<Operation>, ctx: &Context, rank: usize, segments: Vec<i64>) {
    let in_bounds: Vec<AttrObj> =
        (0..rank).map(|_| Box::new(BoolAttr::new(true)) as AttrObj).collect();
    set_attr(op, ctx, &IN_BOUNDS, VecAttr::new(in_bounds));
    set_attr(op, ctx, &attr_names::OPERAND_SEGMENT_SIZES, DenseArrayAttr::i32(segments));
    set_attr(op, ctx, &PERMUTATION_MAP, IdentityMapAttr::new(rank as i64));
}

/// `vector.transfer_write`: writes a vector into a tensor, giving the new
/// tensor. Here it always covers the whole tensor, from index 0.
#[pliron_op(
    name = "vector.transfer_write",
    format,
    interfaces = [OneResultInterface],
    verifier = "succ"
)]
pub struct TransferWriteOp;

impl TransferWriteOp {
    /// Writes `vector` into `tensor` (of the vector's shape and element
    /// type `tensor_ty`) at the `index` values `indices`, one per dimension.
    pub fn new(
        ctx: &mut Context,
        vector: Value,
        tensor: Value,
        indices: Vec<Value>,
        tensor_ty: TypeHandle,
    ) -> Self {
        let rank = indices.len();
        let mut operands = vec![vector, tensor];
        operands.extend(indices);
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![tensor_ty], operands, vec![], 0);
        // Groups: vector, destination, indices, mask (absent).
        set_whole_transfer(op, ctx, rank, vec![1, 1, rank as i64, 0]);
        Self { op }
    }

    /// The tensor holding the vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `vector.transfer_read`: reads a vector out of a tensor. Here it always
/// covers the whole tensor, from index 0, so `padding` is never used.
#[pliron_op(
    name = "vector.transfer_read",
    format,
    interfaces = [OneResultInterface],
    verifier = "succ"
)]
pub struct TransferReadOp;

impl TransferReadOp {
    /// Reads a `vector_ty` vector from `tensor` at the `index` values
    /// `indices`, one per dimension; `padding` is a scalar of the element
    /// type.
    pub fn new(
        ctx: &mut Context,
        tensor: Value,
        indices: Vec<Value>,
        padding: Value,
        vector_ty: TypeHandle,
    ) -> Self {
        let rank = indices.len();
        let mut operands = vec![tensor];
        operands.extend(indices);
        operands.push(padding);
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![vector_ty], operands, vec![], 0);
        // Groups: source, indices, padding, mask (absent).
        set_whole_transfer(op, ctx, rank, vec![1, rank as i64, 1, 0]);
        Self { op }
    }

    /// The vector read.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}
