//! Operations, grouped by MLIR dialect.
//!
//! Each op is a pliron op whose name is the MLIR op name. Constructors set
//! every attribute Mosaic expects, with the same values JAX/Pallas produce,
//! so that exported kernels match `reference/mosaic/*.body.generic.mlir`.

pub mod arith;
pub mod func;
pub mod math;
pub mod memref;
pub mod scf;
pub mod stablehlo;
pub mod tensor;
pub mod tpu;
pub mod vector;

use pliron::attribute::Attribute;
use pliron::basic_block::BasicBlock;
use pliron::context::{Context, Ptr};
use pliron::identifier::Identifier;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::TypeHandle;
use pliron::value::Value;

/// Sets attribute `key` of `op` to `value`, replacing any previous value.
pub fn set_attr<T: Attribute>(op: Ptr<Operation>, ctx: &Context, key: &Identifier, value: T) {
    op.deref_mut(ctx).attributes.set(key.clone(), value);
}

/// A new operation of the op `T`, without successors or regions.
pub(crate) fn new_op<T: Op>(
    ctx: &mut Context,
    results: Vec<TypeHandle>,
    operands: Vec<Value>,
) -> Ptr<Operation> {
    Operation::new(ctx, T::get_concrete_op_info(), results, operands, vec![], 0)
}

/// The block of region `index` of `op`, which the op's constructor created.
pub(crate) fn region_block(op: Ptr<Operation>, ctx: &Context, index: usize) -> Ptr<BasicBlock> {
    let region = op.deref(ctx).get_region(index);
    let head = region.deref(ctx).get_head();
    head.unwrap_or_else(|| unreachable!("region {index} of an op without its block"))
}
