use std::cell::RefCell;
use std::collections::HashSet;

use tpu_kernel::{
    Args, Carried, CmpIPredicate, Comparison, Dma, DmaSemaphore, FloatScalar, HbmRef,
    KernelBuilder, OperandSpec, Pred, Ref, Scalar, ScalarArg, ScratchSpec, Tile, VmemBuffer,
};
use tpu_types::{DType, TensorSpec};

use super::{Kernel, KernelError, Result, error};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Space {
    Vmem,
    Hbm,
    Semaphore,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Role {
    Input,
    Output,
    Scratch,
}
pub(super) struct Allocation {
    pub spec: Option<TensorSpec>,
    pub space: Space,
    pub role: Role,
    pub initialized: bool,
}
/// Binary operations of tiles and scalars; the operands' kinds pick the op.
#[derive(Clone, Copy)]
pub(super) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    And,
    Or,
    Xor,
    Shl,
    Shr,
    Min,
    Max,
}
#[derive(Clone, Copy)]
pub(super) enum Unary {
    Neg,
    Not,
    Exp,
    Sqrt,
    Tanh,
}
pub(super) enum Expression {
    Load(usize),
    Full {
        spec: TensorSpec,
        value: f64,
    },
    Splat {
        value: f64,
        like: usize,
    },
    Binary {
        op: Binary,
        lhs: usize,
        rhs: usize,
    },
    Unary {
        op: Unary,
        value: usize,
    },
    Cast {
        value: usize,
        dtype: DType,
    },
    Transpose(usize),
    Dot {
        lhs: usize,
        rhs: usize,
    },
    Int(i32),
    Float(f32),
    Bool(bool),
    Compare {
        comparison: Comparison,
        lhs: usize,
        rhs: usize,
    },
    ToFloat(usize),
    ToInt(usize),
    /// A tile of the shape and type of `like`, every element `scalar`.
    Broadcast {
        scalar: usize,
        like: usize,
    },
}
pub(super) struct Transfer {
    pub hbm: usize,
    pub buffer: usize,
    pub semaphore: usize,
    pub incoming: bool,
}
/// A loop bound: a constant, or an `i32` computed on the device.
#[derive(Clone, Copy)]
pub(super) enum Operand {
    Const(i32),
    Value(usize),
}
/// The body of a loop or branch: the values it starts with, its
/// instructions, and the values it hands back.
pub(super) struct Region {
    pub arguments: Vec<usize>,
    pub body: Vec<Instruction>,
    pub yields: Vec<usize>,
}
pub(super) enum Instruction {
    Value(usize, Expression),
    Store {
        allocation: usize,
        value: usize,
    },
    Start(usize),
    Wait(usize),
    /// `scf.for`; the body's arguments are the index, then the carry.
    For {
        lower: Operand,
        upper: Operand,
        step: Operand,
        init: Vec<usize>,
        body: Region,
        results: Vec<usize>,
    },
    If {
        condition: usize,
        then: Region,
        otherwise: Region,
        results: Vec<usize>,
    },
    /// `scf.while`; `before` yields the condition, `after` the next carry.
    While {
        init: Vec<usize>,
        before: Region,
        after: Region,
        results: Vec<usize>,
    },
}
/// What a region puts back when it ends: the DMAs in flight and the written
/// allocations at its start.
pub(super) struct Mark {
    pending: HashSet<usize>,
    written: Vec<bool>,
}
pub(super) struct Graph {
    pub allocations: Vec<Allocation>,
    /// The kernel body, then one block per open region.
    blocks: Vec<Vec<Instruction>>,
    values: usize,
    transfers: Vec<Transfer>,
    pending: HashSet<usize>,
    poison: Option<KernelError>,
}
impl Default for Graph {
    fn default() -> Self {
        Self {
            allocations: Vec::new(),
            blocks: vec![Vec::new()],
            values: 0,
            transfers: Vec::new(),
            pending: HashSet::new(),
            poison: None,
        }
    }
}
impl Graph {
    pub fn allocate(&mut self, allocation: Allocation) -> usize {
        let id = self.allocations.len();
        self.allocations.push(allocation);
        id
    }
    /// A value id with no instruction yet: a region argument or a result.
    pub fn fresh(&mut self) -> usize {
        let id = self.values;
        self.values += 1;
        id
    }
    pub fn value(&mut self, value: Expression) -> usize {
        let id = self.fresh();
        self.push(Instruction::Value(id, value));
        id
    }
    pub fn push(&mut self, instruction: Instruction) {
        if let Some(block) = self.blocks.last_mut() {
            block.push(instruction);
        }
    }
    pub fn poison(&mut self, error: KernelError) {
        if self.poison.is_none() {
            self.poison = Some(error);
        }
    }
    /// Opens a region: instructions go to a new block until [`Self::end`].
    pub fn begin(&mut self) -> Mark {
        self.blocks.push(Vec::new());
        Mark { pending: self.pending.clone(), written: self.written() }
    }
    /// Closes the region `mark` opened and returns its block and the
    /// allocations written at its end. Writes are put back as they were at
    /// its start: whether they count after it depends on the construct.
    pub fn end(&mut self, mark: Mark) -> Result<(Vec<Instruction>, Vec<bool>)> {
        if self.blocks.len() < 2 {
            return Err(error("no device region to close"));
        }
        let body = self.blocks.pop().unwrap_or_default();
        let written = self.written();
        self.restore(&mark.written);
        if self.pending != mark.pending {
            self.pending = mark.pending;
            return Err(error(
                "a DMA started inside a device loop or branch must be waited for inside it, \
                 and one started outside cannot be waited for inside",
            ));
        }
        Ok((body, written))
    }
    pub fn written(&self) -> Vec<bool> {
        self.allocations.iter().map(|a| a.initialized).collect()
    }
    /// Sets the written allocations; one created since `written` was taken
    /// counts as unwritten unless it is an input.
    pub fn restore(&mut self, written: &[bool]) {
        for (i, a) in self.allocations.iter_mut().enumerate() {
            a.initialized = written.get(i).copied().unwrap_or(a.role == Role::Input);
        }
    }
    pub fn store(&mut self, allocation: usize, value: usize) -> Result<()> {
        self.allocations
            .get_mut(allocation)
            .ok_or_else(|| error("unknown store allocation"))?
            .initialized = true;
        self.push(Instruction::Store { allocation, value });
        Ok(())
    }
    pub fn start(&mut self, transfer: Transfer) -> usize {
        let id = self.transfers.len();
        self.transfers.push(transfer);
        self.pending.insert(id);
        self.push(Instruction::Start(id));
        id
    }
    pub fn wait(&mut self, id: usize) -> Result<()> {
        if !self.pending.remove(&id) {
            return Err(error("DMA is not pending"));
        }
        let transfer = self.transfers.get(id).ok_or_else(|| error("unknown DMA"))?;
        let destination = if transfer.incoming { transfer.buffer } else { transfer.hbm };
        self.allocations
            .get_mut(destination)
            .ok_or_else(|| error("unknown DMA destination"))?
            .initialized = true;
        self.push(Instruction::Wait(id));
        Ok(())
    }
    pub fn lower(mut self, name: String) -> Result<Kernel> {
        if let Some(error) = self.poison {
            return Err(error);
        }
        if self.blocks.len() != 1 {
            return Err(error("a device region was left open"));
        }
        if !self.pending.is_empty() {
            return Err(error(
                "all DMAs must be waited for, including dropped or forgotten descriptors",
            ));
        }
        if !self.allocations.iter().any(|a| a.role == Role::Output) {
            return Err(error("kernel needs an output"));
        }
        if self.allocations.iter().any(|a| a.role == Role::Output && !a.initialized) {
            return Err(error("every output must be initialized on every path"));
        }
        let body = self.blocks.pop().unwrap_or_default();
        let mut definition = Kernel::builder(name).checked_memory();
        for a in &self.allocations {
            if a.space == Space::Semaphore {
                definition = definition.scratch(ScratchSpec::DmaSemaphore);
                continue;
            }
            let spec = a.spec.clone().ok_or_else(|| error("allocation has no tensor spec"))?;
            if a.role == Role::Scratch {
                definition = definition.scratch(ScratchSpec::Vmem(spec));
                continue;
            }
            let operand = if a.space == Space::Hbm {
                OperandSpec::hbm(spec)
            } else {
                OperandSpec::vmem(spec)
            };
            definition = if a.role == Role::Input {
                definition.input(operand)
            } else {
                definition.output(operand)
            };
        }
        definition.build(|k, args| self.emit(k, args, &body))
    }
    fn emit(&self, k: &mut KernelBuilder<'_>, args: &mut Args, body: &[Instruction]) -> Result<()> {
        let mut memory = Vec::new();
        let (mut inputs, mut outputs, mut scratch) = (0, 0, 0);
        for a in &self.allocations {
            let handle = match (a.role, a.space) {
                (Role::Scratch, Space::Vmem) => {
                    let b = args.take_vmem(scratch)?;
                    scratch += 1;
                    Memory::Buffer(Some(b))
                }
                (Role::Scratch, Space::Semaphore) => {
                    let s = args.take_semaphore(scratch)?;
                    scratch += 1;
                    Memory::Semaphore(Some(s))
                }
                (role, space) => {
                    let index = if role == Role::Input {
                        let i = inputs;
                        inputs += 1;
                        i
                    } else {
                        let i = outputs;
                        outputs += 1;
                        i
                    };
                    match (role, space) {
                        (Role::Input, Space::Vmem) => Memory::Vmem(args.input(index)?),
                        (Role::Output, Space::Vmem) => Memory::Vmem(args.output(index)?),
                        (Role::Input, Space::Hbm) => Memory::Hbm(args.hbm_input(index)?),
                        (Role::Output, Space::Hbm) => Memory::Hbm(args.hbm_output(index)?),
                        _ => return Err(error("invalid allocation kind")),
                    }
                }
            };
            memory.push(handle);
        }
        let env = RefCell::new(Env {
            values: vec![None; self.values],
            defined: Vec::new(),
            memory,
            transfers: (0..self.transfers.len()).map(|_| None).collect(),
        });
        self.block(k, &env, body)
    }
    fn block(
        &self,
        k: &mut KernelBuilder<'_>,
        env: &RefCell<Env>,
        body: &[Instruction],
    ) -> Result<()> {
        body.iter().try_for_each(|instruction| self.instruction(k, env, instruction))
    }
    /// Lowers `region` with its arguments bound to `arguments`, and returns
    /// its yields. Its values are forgotten afterwards: MLIR regions do not
    /// export them.
    fn region(
        &self,
        k: &mut KernelBuilder<'_>,
        env: &RefCell<Env>,
        region: &Region,
        arguments: Vec<Lowered>,
    ) -> Result<Vec<Lowered>> {
        if arguments.len() != region.arguments.len() {
            return Err(error("a region got the wrong number of arguments"));
        }
        let mark = env.borrow().defined.len();
        let result = region
            .arguments
            .iter()
            .zip(arguments)
            .try_for_each(|(id, value)| env.borrow_mut().define(*id, value))
            .and_then(|()| self.block(k, env, &region.body))
            .and_then(|()| region.yields.iter().map(|id| env.borrow().get(*id)).collect());
        env.borrow_mut().forget(mark);
        result
    }
    fn instruction(
        &self,
        k: &mut KernelBuilder<'_>,
        env: &RefCell<Env>,
        instruction: &Instruction,
    ) -> Result<()> {
        match instruction {
            Instruction::Value(id, expression) => {
                let value = expression_value(k, &env.borrow(), expression)?;
                env.borrow_mut().define(*id, value)?;
            }
            Instruction::Store { allocation, value } => {
                let env = env.borrow();
                let value = env.tile(*value)?;
                match env.memory.get(*allocation) {
                    Some(Memory::Vmem(r)) => k.store(r, value)?,
                    Some(Memory::Buffer(Some(r))) => k.store(r, value)?,
                    _ => return Err(error("allocation unavailable for store")),
                }
            }
            Instruction::Start(id) => {
                let env = &mut *env.borrow_mut();
                let t = self.transfers.get(*id).ok_or_else(|| error("unknown transfer"))?;
                let hbm = match env.memory.get(t.hbm) {
                    Some(Memory::Hbm(r)) => *r,
                    _ => return Err(error("expected HBM allocation")),
                };
                let buffer = match env.memory.get_mut(t.buffer) {
                    Some(Memory::Buffer(buffer)) => {
                        buffer.take().ok_or_else(|| error("buffer already in use"))?
                    }
                    _ => return Err(error("expected VMEM scratch")),
                };
                let semaphore = match env.memory.get_mut(t.semaphore) {
                    Some(Memory::Semaphore(s)) => {
                        s.take().ok_or_else(|| error("semaphore already in use"))?
                    }
                    _ => return Err(error("expected semaphore")),
                };
                let dma = if t.incoming {
                    k.copy_in(hbm, buffer, semaphore)?
                } else {
                    k.copy_out(buffer, hbm, semaphore)?
                };
                *env.transfers.get_mut(*id).ok_or_else(|| error("invalid transfer id"))? =
                    Some(dma);
            }
            Instruction::Wait(id) => {
                let env = &mut *env.borrow_mut();
                let t = self.transfers.get(*id).ok_or_else(|| error("unknown transfer"))?;
                let dma = env
                    .transfers
                    .get_mut(*id)
                    .and_then(Option::take)
                    .ok_or_else(|| error("transfer already waited for"))?;
                let (buffer, semaphore) = k.wait(dma);
                match env.memory.get_mut(t.buffer) {
                    Some(Memory::Buffer(slot)) if slot.is_none() => *slot = Some(buffer),
                    _ => return Err(error("buffer ownership conflict")),
                }
                match env.memory.get_mut(t.semaphore) {
                    Some(Memory::Semaphore(slot)) if slot.is_none() => *slot = Some(semaphore),
                    _ => return Err(error("semaphore ownership conflict")),
                }
            }
            Instruction::For { lower, upper, step, init, body, results } => {
                let (lower, upper, step, init) = {
                    let env = env.borrow();
                    (env.bound(*lower)?, env.bound(*upper)?, env.bound(*step)?, env.carried(init)?)
                };
                let out = k.fori_loop_dynamic(lower, upper, step, init, |k, index, carried| {
                    let mut arguments = vec![Lowered::Int(index)];
                    arguments.extend(uncarry(carried)?);
                    carry(self.region(k, env, body, arguments)?)
                })?;
                env.borrow_mut().define_all(results, out)?;
            }
            Instruction::If { condition, then, otherwise, results } => {
                let condition = env.borrow().pred(*condition)?;
                if results.is_empty() && otherwise.body.is_empty() {
                    // `pl.when`: no else region.
                    k.when(condition, |k| self.region(k, env, then, Vec::new()).map(drop))?;
                } else {
                    let out = k.cond_inferred(
                        condition,
                        |k| carry(self.region(k, env, then, Vec::new())?),
                        |k| carry(self.region(k, env, otherwise, Vec::new())?),
                    )?;
                    env.borrow_mut().define_all(results, out)?;
                }
            }
            Instruction::While { init, before, after, results } => {
                let init = env.borrow().carried(init)?;
                let out = k.while_loop(
                    init,
                    |k, current| {
                        let arguments = uncarry(current)?;
                        match self.region(k, env, before, arguments)?.as_slice() {
                            [Lowered::Bool(test)] => Ok(*test),
                            _ => Err(error("a loop condition must be one device bool")),
                        }
                    },
                    |k, current| {
                        let arguments = uncarry(current)?;
                        carry(self.region(k, env, after, arguments)?)
                    },
                )?;
                env.borrow_mut().define_all(results, out)?;
            }
        }
        Ok(())
    }
}

/// A lowered value of the kernel.
#[derive(Clone, Copy)]
enum Lowered {
    Tile(Tile),
    Int(Scalar),
    Float(FloatScalar),
    Bool(Pred),
}
/// The lowered values of a carry.
fn uncarry(values: Vec<Carried>) -> Result<Vec<Lowered>> {
    values
        .into_iter()
        .map(|value| match value {
            Carried::Tile(t) => Ok(Lowered::Tile(t)),
            Carried::Scalar(s) => Ok(Lowered::Int(s)),
            Carried::Float(f) => Ok(Lowered::Float(f)),
            // Kiln has no unsigned scalars.
            Carried::Unsigned(_) => Err(error("unexpected unsigned scalar")),
        })
        .collect()
}
/// The carry of a region's yields; a device bool is not one.
fn carry(values: Vec<Lowered>) -> Result<Vec<Carried>> {
    values
        .into_iter()
        .map(|value| match value {
            Lowered::Tile(t) => Ok(Carried::Tile(t)),
            Lowered::Int(s) => Ok(Carried::Scalar(s)),
            Lowered::Float(f) => Ok(Carried::Float(f)),
            Lowered::Bool(_) => Err(error("a device bool cannot leave a loop or branch")),
        })
        .collect()
}

/// The lowered values, memory and DMAs while the body is emitted.
struct Env {
    values: Vec<Option<Lowered>>,
    /// The ids defined so far, in order, so that a region forgets its own.
    defined: Vec<usize>,
    memory: Vec<Memory>,
    transfers: Vec<Option<Dma>>,
}
impl Env {
    fn define(&mut self, id: usize, value: Lowered) -> Result<()> {
        let slot = self.values.get_mut(id).ok_or_else(|| error("unknown value"))?;
        *slot = Some(value);
        self.defined.push(id);
        Ok(())
    }
    fn define_all(&mut self, ids: &[usize], values: Vec<Carried>) -> Result<()> {
        if ids.len() != values.len() {
            return Err(error("a region returned the wrong number of values"));
        }
        ids.iter().zip(uncarry(values)?).try_for_each(|(id, value)| self.define(*id, value))
    }
    fn forget(&mut self, mark: usize) {
        for id in self.defined.drain(mark..) {
            if let Some(slot) = self.values.get_mut(id) {
                *slot = None;
            }
        }
    }
    fn get(&self, id: usize) -> Result<Lowered> {
        self.values.get(id).copied().flatten().ok_or_else(|| {
            error("a value is used outside the device loop or branch that computed it")
        })
    }
    fn tile(&self, id: usize) -> Result<Tile> {
        match self.get(id)? {
            Lowered::Tile(t) => Ok(t),
            _ => Err(error("expected a tile")),
        }
    }
    fn int(&self, id: usize) -> Result<Scalar> {
        match self.get(id)? {
            Lowered::Int(s) => Ok(s),
            _ => Err(error("expected an i32 scalar")),
        }
    }
    fn float(&self, id: usize) -> Result<FloatScalar> {
        match self.get(id)? {
            Lowered::Float(f) => Ok(f),
            _ => Err(error("expected an f32 scalar")),
        }
    }
    fn pred(&self, id: usize) -> Result<Pred> {
        match self.get(id)? {
            Lowered::Bool(p) => Ok(p),
            _ => Err(error("expected a bool scalar")),
        }
    }
    fn bound(&self, operand: Operand) -> Result<ScalarArg> {
        Ok(match operand {
            Operand::Const(c) => ScalarArg::Const(c),
            Operand::Value(id) => ScalarArg::Value(self.int(id)?),
        })
    }
    fn carried(&self, ids: &[usize]) -> Result<Vec<Carried>> {
        carry(ids.iter().map(|id| self.get(*id)).collect::<Result<_>>()?)
    }
}

fn expression_value(
    k: &mut KernelBuilder<'_>,
    env: &Env,
    expression: &Expression,
) -> Result<Lowered> {
    Ok(match expression {
        Expression::Load(id) => Lowered::Tile(match env.memory.get(*id) {
            Some(Memory::Vmem(r)) => k.load(r)?,
            Some(Memory::Buffer(Some(r))) => k.load(r)?,
            _ => return Err(error("allocation unavailable for load")),
        }),
        Expression::Full { spec, value } => Lowered::Tile(k.full(&spec.dims, spec.dtype, *value)?),
        Expression::Splat { value, like } => Lowered::Tile(k.splat(*value, env.tile(*like)?)?),
        Expression::Binary { op, lhs, rhs } => binary(k, *op, env.get(*lhs)?, env.get(*rhs)?)?,
        Expression::Unary { op, value } => unary(k, *op, env.get(*value)?)?,
        Expression::Cast { value, dtype } => Lowered::Tile(k.cast(env.tile(*value)?, *dtype)?),
        Expression::Transpose(value) => Lowered::Tile(k.transpose(env.tile(*value)?)?),
        Expression::Dot { lhs, rhs } => Lowered::Tile(k.dot(env.tile(*lhs)?, env.tile(*rhs)?)?),
        Expression::Int(value) => Lowered::Int(k.constant(*value)),
        Expression::Float(value) => Lowered::Float(k.float_constant(*value)),
        Expression::Bool(value) => Lowered::Bool(constant_pred(k, *value)),
        Expression::Compare { comparison, lhs, rhs } => {
            Lowered::Bool(compare(k, *comparison, env.get(*lhs)?, env.get(*rhs)?)?)
        }
        Expression::ToFloat(value) => Lowered::Float(k.to_float(env.int(*value)?)),
        Expression::ToInt(value) => Lowered::Int(k.to_int(env.float(*value)?)),
        Expression::Broadcast { scalar, like } => {
            let like = env.tile(*like)?;
            Lowered::Tile(match env.get(*scalar)? {
                Lowered::Int(s) => k.broadcast(s, like)?,
                Lowered::Float(f) => crate::__private::broadcast_float(k, f, like)?,
                _ => return Err(error("only i32 and f32 scalars fill tiles")),
            })
        }
    })
}

fn constant_pred(k: &mut KernelBuilder<'_>, value: bool) -> Pred {
    k.compare(i32::from(value), CmpIPredicate::Eq, 1)
}

fn binary(k: &mut KernelBuilder<'_>, op: Binary, lhs: Lowered, rhs: Lowered) -> Result<Lowered> {
    Ok(match (lhs, rhs) {
        (Lowered::Tile(a), Lowered::Tile(b)) => Lowered::Tile(match op {
            Binary::Add => k.add(a, b)?,
            Binary::Sub => k.sub(a, b)?,
            Binary::Mul => k.mul(a, b)?,
            Binary::Div => k.div(a, b)?,
            Binary::Rem => k.rem(a, b)?,
            Binary::And => k.bit_and(a, b)?,
            Binary::Or => k.bit_or(a, b)?,
            Binary::Xor => k.bit_xor(a, b)?,
            Binary::Shl => k.shift_left(a, b)?,
            Binary::Shr => k.shift_right(a, b)?,
            Binary::Min => k.min(a, b)?,
            Binary::Max => k.max(a, b)?,
        }),
        (Lowered::Int(a), Lowered::Int(b)) => Lowered::Int(match op {
            Binary::Add => k.iadd(a, b),
            Binary::Sub => k.isub(a, b),
            Binary::Mul => k.imul(a, b),
            Binary::Div => k.idiv(a, b),
            Binary::Rem => k.irem(a, b),
            Binary::And => k.iand(a, b),
            Binary::Or => k.ior(a, b),
            Binary::Xor => k.ixor(a, b),
            Binary::Shl => k.ishl(a, b),
            Binary::Shr => k.ishr(a, b),
            Binary::Min => k.imin(a, b),
            Binary::Max => k.imax(a, b),
        }),
        (Lowered::Float(a), Lowered::Float(b)) => Lowered::Float(match op {
            Binary::Add => k.fadd(a, b),
            Binary::Sub => k.fsub(a, b),
            Binary::Mul => k.fmul(a, b),
            Binary::Div => k.fdiv(a, b),
            Binary::Min => k.fmin(a, b),
            Binary::Max => k.fmax(a, b),
            _ => return Err(error("no such f32 scalar operation")),
        }),
        (Lowered::Bool(a), Lowered::Bool(b)) => Lowered::Bool(match op {
            Binary::And => k.and(a, b),
            Binary::Or => k.or(a, b),
            Binary::Xor => k.xor(a, b),
            _ => return Err(error("no such bool operation")),
        }),
        _ => return Err(error("operands of different kinds")),
    })
}

fn unary(k: &mut KernelBuilder<'_>, op: Unary, value: Lowered) -> Result<Lowered> {
    Ok(match (value, op) {
        (Lowered::Tile(a), op) => Lowered::Tile(match op {
            Unary::Neg => k.neg(a)?,
            Unary::Not => {
                let mask = k.splat(-1.0, a)?;
                k.bit_xor(a, mask)?
            }
            Unary::Exp => k.exp(a)?,
            Unary::Sqrt => k.sqrt(a)?,
            Unary::Tanh => k.tanh(a)?,
        }),
        (Lowered::Int(a), Unary::Neg) => Lowered::Int(k.isub(0, a)),
        (Lowered::Int(a), Unary::Not) => Lowered::Int(k.ixor(a, -1)),
        (Lowered::Float(a), Unary::Neg) => Lowered::Float(k.fneg(a)),
        (Lowered::Float(a), Unary::Exp) => Lowered::Float(k.fexp(a)),
        (Lowered::Float(a), Unary::Sqrt) => Lowered::Float(k.fsqrt(a)),
        (Lowered::Bool(a), Unary::Not) => {
            let all = constant_pred(k, true);
            Lowered::Bool(k.xor(a, all))
        }
        _ => return Err(error("no such scalar operation")),
    })
}

fn compare(
    k: &mut KernelBuilder<'_>,
    comparison: Comparison,
    lhs: Lowered,
    rhs: Lowered,
) -> Result<Pred> {
    Ok(match (lhs, rhs) {
        (Lowered::Int(a), Lowered::Int(b)) => {
            let predicate = match comparison {
                Comparison::Eq => CmpIPredicate::Eq,
                Comparison::Ne => CmpIPredicate::Ne,
                Comparison::Lt => CmpIPredicate::Slt,
                Comparison::Le => CmpIPredicate::Sle,
                Comparison::Gt => CmpIPredicate::Sgt,
                Comparison::Ge => CmpIPredicate::Sge,
            };
            k.compare(a, predicate, b)
        }
        (Lowered::Float(a), Lowered::Float(b)) => k.fcompare(a, comparison, b),
        (Lowered::Bool(a), Lowered::Bool(b)) => {
            let differ = k.xor(a, b);
            match comparison {
                Comparison::Ne => differ,
                Comparison::Eq => {
                    let all = constant_pred(k, true);
                    k.xor(differ, all)
                }
                _ => return Err(error("bools are only compared for equality")),
            }
        }
        _ => return Err(error("compared values of different kinds")),
    })
}

enum Memory {
    Vmem(Ref),
    Hbm(HbmRef),
    Buffer(Option<VmemBuffer>),
    Semaphore(Option<DmaSemaphore>),
}
