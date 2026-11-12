//! Scalars a program takes as an operand instead of baking them into its
//! kernels. A training loop changes some scalars at every step (Adam divides
//! by `1 - beta^t`): baked in, each step would be a new program, compiled
//! again. These scalars are left out of the cache's key ([`crate::cache`]),
//! given to the program in one `f32` array, its first argument
//! ([`crate::trace`]), and read by the kernels from SMEM
//! ([`crate::lower::Lowering::operand`]).
//!
//! [`operand_mut`] is the one list of these scalars: the key leaves out what
//! it names, and the lowering of each operation it names must take its
//! scalar as an operand (the tracer refuses a lowering that does not, since
//! the key would then match runs whose program is wrong for them).

use burn_ir::{NumericOperationIr, OperationIr, ScalarIr};

/// The scalar of `op` that its program takes as an operand, if it has one:
/// the scalar of `+`, `-`, `*` and `/` on floats.
pub(crate) fn operand_mut(op: &mut OperationIr) -> Option<&mut ScalarIr> {
    use NumericOperationIr as N;
    match op {
        OperationIr::NumericFloat(
            _,
            N::AddScalar(op) | N::SubScalar(op) | N::MulScalar(op) | N::DivScalar(op),
        ) => Some(&mut op.rhs),
        _ => None,
    }
}

/// The scalar operands of a run of operations.
#[derive(Debug, Default)]
pub(crate) struct Operands {
    /// Their values, in order: the program's first argument.
    pub(crate) values: Vec<f64>,
    /// For each operation of the run, the position of its operand in
    /// `values`, if it has one.
    pub(crate) slots: Vec<Option<usize>>,
}

impl Operands {
    /// The scalar operands of `operations`.
    pub(crate) fn of(operations: &mut [OperationIr]) -> Self {
        let mut operands = Self::default();
        for op in operations {
            let slot = operand_mut(op).map(|scalar| {
                operands.values.push(crate::lower::scalar(*scalar));
                operands.values.len() - 1
            });
            operands.slots.push(slot);
        }
        operands
    }
}
