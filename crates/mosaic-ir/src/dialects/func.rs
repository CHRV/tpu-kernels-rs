//! `func` dialect: kernel functions and their terminator.

use pliron::basic_block::BasicBlock;
use pliron::builtin::attributes::{StringAttr, TypeAttr};
use pliron::builtin::op_interfaces::{
    IsTerminatorInterface, NOpdsInterface, NResultsInterface, OneRegionInterface,
};
use pliron::builtin::type_interfaces::FunctionTypeInterface;
use pliron::builtin::types::FunctionType;
use pliron::context::{Context, Ptr};
use pliron::derive::pliron_op;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::TypedHandle;
use pliron::value::Value;

use crate::attr_names;
use crate::dialects::set_attr;

/// `func.func`: a function with one region whose entry block arguments are
/// the function arguments.
#[pliron_op(
    name = "func.func",
    format,
    interfaces = [OneRegionInterface, NOpdsInterface<0>, NResultsInterface<0>],
    verifier = "succ"
)]
pub struct FuncOp;

impl FuncOp {
    /// Creates a function with an empty entry block.
    pub fn new(ctx: &mut Context, name: &str, ty: TypedHandle<FunctionType>) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 1);
        let arg_types = ty.deref(ctx).arg_types();
        let region = op.deref(ctx).get_region(0);
        let entry = BasicBlock::new(ctx, None, arg_types);
        entry.insert_at_front(region, ctx);
        set_attr(op, ctx, &attr_names::SYM_NAME, StringAttr::new(name.to_owned()));
        set_attr(op, ctx, &attr_names::FUNCTION_TYPE, TypeAttr::new(ty.into()));
        Self { op }
    }

    /// The entry block, whose arguments are the function arguments.
    pub fn entry_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        let region = self.op.deref(ctx).get_region(0);
        let head = region.deref(ctx).get_head();
        // `new` always creates the entry block.
        head.unwrap_or_else(|| unreachable!("func.func without entry block"))
    }

    /// The `index`-th function argument.
    pub fn argument(&self, ctx: &Context, index: usize) -> Value {
        self.entry_block(ctx).deref(ctx).get_argument(index)
    }
}

/// `func.return`: terminator of a function body.
#[pliron_op(
    name = "func.return",
    format,
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ"
)]
pub struct ReturnOp;

impl ReturnOp {
    /// Returns `values` from the enclosing function.
    pub fn new(ctx: &mut Context, values: Vec<Value>) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], values, vec![], 0);
        Self { op }
    }
}
