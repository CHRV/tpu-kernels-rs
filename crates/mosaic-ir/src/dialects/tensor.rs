//! `tensor` dialect: the tensor type and `tensor.empty`, which bridge Mosaic
//! vectors and the StableHLO ops spliced into a kernel body (see
//! [`crate::dialects::stablehlo`]).
//!
//! The type lives here rather than in [`crate::types`] because only spliced
//! StableHLO uses it: Mosaic itself never sees a tensor once libtpu's HLO
//! passes (`needs_hlo_passes`) have legalized the body.

use pliron::builtin::op_interfaces::{NOpdsInterface, OneResultInterface};
use pliron::context::Context;
use pliron::derive::{pliron_op, pliron_type, type_interface_impl};
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{Type, TypeHandle, TypedHandle};
use pliron::value::Value;

use crate::syntax::{MlirType, SyntaxError, type_syntax};
use crate::types::DYNAMIC;

/// MLIR `tensor<AxBxT>`: a ranked tensor, the value type of StableHLO.
#[pliron_type(
    name = "mosaic.tensor",
    format = "`<` vec($shape, Char(`,`)) `;` $elem `>`",
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug)]
pub struct TensorType {
    shape: Vec<i64>,
    elem: TypeHandle,
}

impl TensorType {
    /// Uniqued tensor type with the given shape and element type.
    pub fn get(ctx: &Context, shape: Vec<i64>, elem: TypeHandle) -> TypedHandle<Self> {
        Self::instantiate(Self { shape, elem }, ctx)
    }

    /// Static shape, outermost first; empty for a 0-d tensor.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Element type.
    pub fn elem(&self) -> TypeHandle {
        self.elem
    }
}

#[type_interface_impl]
impl MlirType for TensorType {
    fn mlir_syntax(&self, ctx: &Context) -> Result<String, SyntaxError> {
        let dims: String = self
            .shape
            .iter()
            .map(|&d| if d == DYNAMIC { "?x".to_owned() } else { format!("{d}x") })
            .collect();
        Ok(format!("tensor<{dims}{}>", type_syntax(self.elem, ctx)?))
    }
}

/// `tensor.empty`: a tensor of unspecified contents, the destination that
/// `vector.transfer_write` turns a vector into a tensor with.
#[pliron_op(
    name = "tensor.empty",
    format,
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ"
)]
pub struct EmptyOp;

impl EmptyOp {
    /// An empty tensor of the static tensor type `result_ty`.
    pub fn new(ctx: &mut Context, result_ty: TypeHandle) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], vec![], vec![], 0);
        Self { op }
    }

    /// The tensor.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}
