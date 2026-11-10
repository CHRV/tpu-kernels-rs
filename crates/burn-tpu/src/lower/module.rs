//! Neural-network modules (`ModuleOperationIr`): linear layers,
//! embeddings, normalizations, convolutions, pooling, attention.

use burn_ir::ModuleOperationIr as Op;

use super::{Lowering, unsupported};
use crate::Error;

pub(crate) fn lower(_cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    Err(unsupported(op))
}
