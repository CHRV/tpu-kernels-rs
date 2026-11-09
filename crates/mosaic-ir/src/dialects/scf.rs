//! `scf` dialect: structured control flow.

use pliron::basic_block::BasicBlock;
use pliron::builtin::op_interfaces::{IsTerminatorInterface, NResultsInterface};
use pliron::context::{Context, Ptr};
use pliron::derive::pliron_op;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;

/// `scf.if`: runs the `then` or the `else` region, optionally yielding values.
///
/// Both regions hold one block terminated by `scf.yield`; Mosaic expects the
/// `else` region to exist even when empty, as Pallas emits it.
#[pliron_op(name = "scf.if", format, verifier = "succ")]
pub struct IfOp;

impl IfOp {
    /// Creates `if (condition)` with empty `then` and `else` blocks, each
    /// already terminated by `scf.yield`.
    pub fn new(ctx: &mut Context, condition: Value) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![condition], vec![], 2);
        for index in 0..2 {
            let region = op.deref(ctx).get_region(index);
            let block = BasicBlock::new(ctx, None, vec![]);
            block.insert_at_front(region, ctx);
            YieldOp::new(ctx).get_operation().insert_at_back(block, ctx);
        }
        Self { op }
    }

    /// Creates `if (condition) -> results` with empty, *unterminated* `then`
    /// and `else` blocks; each must end with an `scf.yield` of values of
    /// `result_types`.
    pub fn with_results(
        ctx: &mut Context,
        condition: Value,
        result_types: Vec<TypeHandle>,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            result_types,
            vec![condition],
            vec![],
            2,
        );
        for index in 0..2 {
            let region = op.deref(ctx).get_region(index);
            let block = BasicBlock::new(ctx, None, vec![]);
            block.insert_at_front(region, ctx);
        }
        Self { op }
    }

    /// Creates `if (condition) -> results` around two blocks recorded
    /// beforehand, outside any region; each must end with an `scf.yield` of
    /// values of `result_types`.
    pub fn with_blocks(
        ctx: &mut Context,
        condition: Value,
        result_types: Vec<TypeHandle>,
        then_block: Ptr<BasicBlock>,
        else_block: Ptr<BasicBlock>,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            result_types,
            vec![condition],
            vec![],
            2,
        );
        for (index, block) in [then_block, else_block].into_iter().enumerate() {
            let region = op.deref(ctx).get_region(index);
            block.insert_at_front(region, ctx);
        }
        Self { op }
    }

    /// The `index`-th result.
    pub fn result(&self, ctx: &Context, index: usize) -> Value {
        self.op.deref(ctx).get_result(index)
    }

    /// Block of the `then` region.
    pub fn then_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.block(ctx, 0)
    }

    /// Block of the `else` region.
    pub fn else_block(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.block(ctx, 1)
    }

    fn block(&self, ctx: &Context, index: usize) -> Ptr<BasicBlock> {
        let region = self.op.deref(ctx).get_region(index);
        let head = region.deref(ctx).get_head();
        head.unwrap_or_else(|| unreachable!("scf.if region without block"))
    }

    /// The terminator of `block`, before which new ops must be inserted.
    pub fn terminator(block: Ptr<BasicBlock>, ctx: &Context) -> Ptr<Operation> {
        let tail = block.deref(ctx).get_tail();
        tail.unwrap_or_else(|| unreachable!("scf.if block without scf.yield"))
    }
}

/// `scf.while`: a loop that runs as long as a condition computed from its
/// carried values holds (`lax.while_loop` that is not a counted loop).
///
/// The `before` region receives the carried values and ends with
/// `scf.condition`, which tests them and passes them on; while the condition
/// holds, the `after` region (the body) receives them and ends with an
/// `scf.yield` of the next carried values. The op returns the values passed
/// on when the condition fails.
#[pliron_op(name = "scf.while", format, verifier = "succ")]
pub struct WhileOp;

impl WhileOp {
    /// Creates the loop carrying values of the types of `init`, with empty,
    /// unterminated `before` and `after` blocks that take them as arguments.
    pub fn new(ctx: &mut Context, init: Vec<Value>) -> Self {
        let types: Vec<TypeHandle> = init.iter().map(|v| v.get_type(ctx)).collect();
        let op = Operation::new(ctx, Self::get_concrete_op_info(), types.clone(), init, vec![], 2);
        for index in 0..2 {
            let region = op.deref(ctx).get_region(index);
            let block = BasicBlock::new(ctx, None, types.clone());
            block.insert_at_front(region, ctx);
        }
        Self { op }
    }

    /// The block that computes the condition.
    pub fn before(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.block(ctx, 0)
    }

    /// The body block.
    pub fn after(&self, ctx: &Context) -> Ptr<BasicBlock> {
        self.block(ctx, 1)
    }

    fn block(&self, ctx: &Context, index: usize) -> Ptr<BasicBlock> {
        let region = self.op.deref(ctx).get_region(index);
        let head = region.deref(ctx).get_head();
        head.unwrap_or_else(|| unreachable!("scf.while region without block"))
    }

    /// The `index`-th carried value after the loop.
    pub fn result(&self, ctx: &Context, index: usize) -> Value {
        self.op.deref(ctx).get_result(index)
    }
}

/// `scf.condition`: terminator of the `before` region of `scf.while`, which
/// continues the loop with `values` while `condition` holds.
#[pliron_op(
    name = "scf.condition",
    format,
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ"
)]
pub struct ConditionOp;

impl ConditionOp {
    /// Tests `condition` (an `i1`) and passes `values` on.
    pub fn new(ctx: &mut Context, condition: Value, values: Vec<Value>) -> Self {
        let mut operands = vec![condition];
        operands.extend(values);
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], operands, vec![], 0);
        Self { op }
    }
}

/// `scf.yield`: terminator of `scf` regions.
#[pliron_op(
    name = "scf.yield",
    format,
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ"
)]
pub struct YieldOp;

impl YieldOp {
    /// Yields no value.
    pub fn new(ctx: &mut Context) -> Self {
        Self::with_values(ctx, vec![])
    }

    /// Yields `values` to the enclosing op (the next iteration of a loop).
    pub fn with_values(ctx: &mut Context, values: Vec<Value>) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], values, vec![], 0);
        Self { op }
    }
}

/// `scf.for`: a counted loop carrying values from one iteration to the next.
///
/// Operands are the lower bound, upper bound and step (all of the same
/// integer or `index` type), then the initial carried values. The body block
/// receives the induction variable and the carried values, and must end with
/// an `scf.yield` of the next carried values; the op returns the last ones.
#[pliron_op(name = "scf.for", format, verifier = "succ")]
pub struct ForOp;

impl ForOp {
    /// Creates the loop with an empty, unterminated body block.
    pub fn new(
        ctx: &mut Context,
        lower: Value,
        upper: Value,
        step: Value,
        init: Vec<Value>,
    ) -> Self {
        let carried: Vec<TypeHandle> = init.iter().map(|v| v.get_type(ctx)).collect();
        let mut block_args = vec![lower.get_type(ctx)];
        block_args.extend(carried.iter().copied());
        let mut operands = vec![lower, upper, step];
        operands.extend(init);
        let op = Operation::new(ctx, Self::get_concrete_op_info(), carried, operands, vec![], 1);
        let region = op.deref(ctx).get_region(0);
        let block = BasicBlock::new(ctx, None, block_args);
        block.insert_at_front(region, ctx);
        Self { op }
    }

    /// The body block.
    pub fn body(&self, ctx: &Context) -> Ptr<BasicBlock> {
        let region = self.op.deref(ctx).get_region(0);
        let head = region.deref(ctx).get_head();
        head.unwrap_or_else(|| unreachable!("scf.for without body"))
    }

    /// The induction variable.
    pub fn induction_var(&self, ctx: &Context) -> Value {
        self.body(ctx).deref(ctx).get_argument(0)
    }

    /// The `index`-th carried value inside the body.
    pub fn iter_arg(&self, ctx: &Context, index: usize) -> Value {
        self.body(ctx).deref(ctx).get_argument(index + 1)
    }

    /// The `index`-th carried value after the loop.
    pub fn result(&self, ctx: &Context, index: usize) -> Value {
        self.op.deref(ctx).get_result(index)
    }
}
