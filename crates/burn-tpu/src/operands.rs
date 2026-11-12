//! Scalars a program takes as an operand instead of baking them into its
//! kernels. A training loop changes some scalars at every step (Adam divides
//! by `1 - beta^t`): baked in, each step would be a new program, compiled
//! again. These scalars are left out of the cache's key ([`crate::cache`]),
//! given to the program in one `f32` array, its first argument
//! ([`crate::trace`]), and read by the kernels from SMEM
//! ([`crate::lower::Lowering::take_operand`]).
//!
//! [`operand_mut`] is the one list of these scalars: the key leaves out what
//! it names, and the lowering of each operation it names must take its
//! scalar as an operand (the tracer refuses a lowering that does not, since
//! the key would then match runs whose program is wrong for them).
//!
//! A random operation takes a scalar operand too, which is not in Burn's IR:
//! a key drawn for each run ([`Keys`]), from which its kernel hashes the
//! values. Its program is the same at each step, its values are not.

use std::hash::{BuildHasher, Hasher};

use burn_ir::{FloatOperationIr, NumericOperationIr, OperationIr, ScalarIr};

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

/// Whether `op` draws random values, and so takes a key as its operand.
pub(crate) fn is_random(op: &OperationIr) -> bool {
    matches!(
        op,
        OperationIr::Float(_, FloatOperationIr::Random(_))
            | OperationIr::NumericInt(_, NumericOperationIr::IntRandom(_))
    )
}

/// The keys of random operations: a SplitMix64 sequence, from Burn's seed
/// (`Backend::seed`) or else from the process's entropy.
#[derive(Debug)]
pub(crate) struct Keys {
    state: u64,
}

impl Default for Keys {
    fn default() -> Self {
        Self::seeded(std::collections::hash_map::RandomState::new().build_hasher().finish())
    }
}

impl Keys {
    /// The keys of `seed`.
    pub(crate) fn seeded(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next key: an integer below 2^24, which an `f32` holds exactly.
    pub(crate) fn next(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 40) as f64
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
    /// The scalar operands of `operations`, random operations taking theirs
    /// from `keys`.
    pub(crate) fn of(operations: &mut [OperationIr], keys: &mut Keys) -> Self {
        let mut operands = Self::default();
        for op in operations {
            let value = if is_random(op) {
                Some(keys.next())
            } else {
                operand_mut(op).map(|scalar| crate::lower::scalar(*scalar))
            };
            let slot = value.map(|value| {
                operands.values.push(value);
                operands.values.len() - 1
            });
            operands.slots.push(slot);
        }
        operands
    }
}
