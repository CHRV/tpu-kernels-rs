//! Recording index map functions.

use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::op::Op;

use crate::KernelError;
use crate::scalar::scalar_methods;
use crate::values::SmemRef;

/// Records the operations of an index map function: scalar arithmetic on
/// the grid indices (`constant`, `iadd`, `imul`, `imod`...).
pub struct IndexBuilder<'a> {
    pub(crate) ctx: &'a mut Context,
    pub(crate) block: Ptr<BasicBlock>,
    pub(crate) prefetch: Vec<SmemRef>,
}

impl IndexBuilder<'_> {
    /// Scalar-prefetch array `index` (see [`crate::KernelDef::scalar_prefetch`]),
    /// readable with [`IndexBuilder::smem_load`].
    pub fn prefetch(&self, index: usize) -> Result<SmemRef, KernelError> {
        self.prefetch.get(index).copied().ok_or_else(|| {
            KernelError::IndexMap(format!("there is no scalar-prefetch array {index}"))
        })
    }

    fn push<T: Op>(&mut self, op: T) -> T {
        op.get_operation().insert_at_back(self.block, self.ctx);
        op
    }
}

scalar_methods!(IndexBuilder<'_>);
