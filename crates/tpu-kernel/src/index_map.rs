//! Recording index map functions.

use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::op::Op;

use crate::scalar::scalar_methods;

/// Records the operations of an index map function: scalar arithmetic on
/// the grid indices (`constant`, `iadd`, `imul`, `imod`...).
pub struct IndexBuilder<'a> {
    pub(crate) ctx: &'a mut Context,
    pub(crate) block: Ptr<BasicBlock>,
}

impl IndexBuilder<'_> {
    fn push<T: Op>(&mut self, op: T) -> T {
        op.get_operation().insert_at_back(self.block, self.ctx);
        op
    }
}

scalar_methods!(IndexBuilder<'_>);
