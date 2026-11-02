//! StableHLO ops spliced into a kernel body (Kiln's `SpliceStablehlo`).
//!
//! Mosaic legalizes StableHLO inside a kernel when the custom call says
//! `"needs_hlo_passes": true`. The ops come from MLIR text and are many, so
//! one pliron op, [`HloOp`], stands for all of them: it carries its MLIR name
//! (`stablehlo.add`) and its attributes spelled verbatim ([`RawAttr`]), and
//! its operands and result are ordinary values, numbered by the exporter like
//! every other op. [`mlir_op_name`] gives the name an op is printed with.
//! Tensors meet vectors through `vector.transfer_write` into a
//! `tensor.empty` and `vector.transfer_read` ([`crate::dialects::vector`],
//! [`crate::dialects::tensor`]).

use pliron::builtin::attributes::StringAttr;
use pliron::builtin::op_interfaces::OneResultInterface;
use pliron::context::{Context, Ptr};
use pliron::derive::{attr_interface_impl, pliron_attr, pliron_op};
use pliron::dict_key;
use pliron::identifier::Identifier;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::TypeHandle;
use pliron::value::Value;

use crate::dialects::set_attr;
use crate::syntax::{MlirAttr, SyntaxError};

/// Key of the attribute holding an [`HloOp`]'s MLIR name. It is not an MLIR
/// attribute: the exporter prints it as the op name instead.
pub const HLO_OP_NAME_KEY: &str = "hlo_op_name";

dict_key!(
    /// MLIR name of an [`HloOp`] (see [`HLO_OP_NAME_KEY`]).
    HLO_OP_NAME, "hlo_op_name"
);

/// An attribute printed exactly as given, e.g.
/// `#stablehlo<comparison_direction GT>` or `dense<2.0> : tensor<f32>`.
#[pliron_attr(name = "mosaic.raw_attr", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct RawAttr(pub String);

#[attr_interface_impl]
impl MlirAttr for RawAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        Ok(self.0.clone())
    }
}

/// A StableHLO op of one result, whose MLIR name and attributes are data:
/// `stablehlo.add`, `stablehlo.constant`, `stablehlo.compare`...
#[pliron_op(
    name = "stablehlo.spliced",
    format,
    interfaces = [OneResultInterface],
    verifier = "succ"
)]
pub struct HloOp;

impl HloOp {
    /// The op `name` (e.g. `stablehlo.multiply`) of `operands`, giving a
    /// `result_ty` tensor, with the given attributes (key, MLIR spelling).
    pub fn new(
        ctx: &mut Context,
        name: &str,
        operands: Vec<Value>,
        result_ty: TypeHandle,
        attributes: Vec<(Identifier, String)>,
    ) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], operands, vec![], 0);
        set_attr(op, ctx, &HLO_OP_NAME, StringAttr::new(name.to_owned()));
        for (key, value) in attributes {
            op.deref_mut(ctx).attributes.set(key, RawAttr(value));
        }
        Self { op }
    }

    /// The MLIR name of the op.
    pub fn mlir_name(&self, ctx: &Context) -> String {
        let operation = self.op.deref(ctx);
        let name = operation.attributes.get::<StringAttr>(&HLO_OP_NAME);
        name.map(|n| String::from(n.clone())).unwrap_or_default()
    }

    /// The result tensor.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// The name `op` is printed with in MLIR: the name an [`HloOp`] carries, or
/// the op's own name (`arith.addf`).
pub fn mlir_op_name(op: Ptr<Operation>, ctx: &Context) -> String {
    match Operation::get_op::<HloOp>(op, ctx) {
        Some(hlo) => hlo.mlir_name(ctx),
        None => Operation::get_opid(op, ctx).to_string(),
    }
}

/// Whether `op` was spliced in from StableHLO (an [`HloOp`] or one of the
/// tensor bridges), which makes the kernel need libtpu's HLO passes.
pub fn is_spliced(op: Ptr<Operation>, ctx: &Context) -> bool {
    Operation::is_op::<HloOp>(op, ctx)
        || Operation::is_op::<crate::dialects::tensor::EmptyOp>(op, ctx)
}
