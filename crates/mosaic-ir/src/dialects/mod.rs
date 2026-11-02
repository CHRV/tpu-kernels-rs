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
use pliron::context::{Context, Ptr};
use pliron::identifier::Identifier;
use pliron::operation::Operation;

/// Sets attribute `key` of `op` to `value`, replacing any previous value.
pub fn set_attr<T: Attribute>(op: Ptr<Operation>, ctx: &Context, key: &Identifier, value: T) {
    op.deref_mut(ctx).attributes.set(key.clone(), value);
}
