use std::collections::HashSet;

use tpu_kernel::{
    Args, Dma, DmaSemaphore, HbmRef, KernelBuilder, OperandSpec, Ref, ScratchSpec, VmemBuffer,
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
    Full { spec: TensorSpec, value: f64 },
    Splat { value: f64, like: usize },
    Binary { op: Binary, lhs: usize, rhs: usize },
    Unary { op: Unary, value: usize },
    Cast { value: usize, dtype: DType },
    Transpose(usize),
    Dot { lhs: usize, rhs: usize },
}
pub(super) struct Transfer {
    pub hbm: usize,
    pub buffer: usize,
    pub semaphore: usize,
    pub incoming: bool,
}
enum Instruction {
    Value(Expression),
    Store { allocation: usize, value: usize },
    Start(usize),
    Wait(usize),
}
#[derive(Default)]
pub(super) struct Graph {
    pub allocations: Vec<Allocation>,
    instructions: Vec<Instruction>,
    values: usize,
    transfers: Vec<Transfer>,
    pending: HashSet<usize>,
    poison: Option<KernelError>,
}
impl Graph {
    pub fn allocate(&mut self, allocation: Allocation) -> usize {
        let id = self.allocations.len();
        self.allocations.push(allocation);
        id
    }
    pub fn value(&mut self, value: Expression) -> usize {
        let id = self.values;
        self.values += 1;
        self.instructions.push(Instruction::Value(value));
        id
    }
    pub fn poison(&mut self, error: KernelError) {
        if self.poison.is_none() {
            self.poison = Some(error);
        }
    }
    pub fn store(&mut self, allocation: usize, value: usize) -> Result<()> {
        self.allocations
            .get_mut(allocation)
            .ok_or_else(|| error("unknown store allocation"))?
            .initialized = true;
        self.instructions.push(Instruction::Store { allocation, value });
        Ok(())
    }
    pub fn start(&mut self, transfer: Transfer) -> usize {
        let id = self.transfers.len();
        self.transfers.push(transfer);
        self.pending.insert(id);
        self.instructions.push(Instruction::Start(id));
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
        self.instructions.push(Instruction::Wait(id));
        Ok(())
    }
    pub fn lower(self, name: String) -> Result<Kernel> {
        if let Some(error) = self.poison {
            return Err(error);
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
            return Err(error("every output must be initialized"));
        }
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
        definition.build(|k, args| self.emit(k, args))
    }
    fn emit(&self, k: &mut KernelBuilder<'_>, args: &mut Args) -> Result<()> {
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
        let mut values = Vec::new();
        let mut transfers: Vec<Option<Dma>> = (0..self.transfers.len()).map(|_| None).collect();
        for instruction in &self.instructions {
            match instruction {
                Instruction::Value(expression) => {
                    let get = |id: usize| {
                        values.get(id).copied().ok_or_else(|| error("undefined tile value"))
                    };
                    let value = match expression {
                        Expression::Load(id) => match memory.get(*id) {
                            Some(Memory::Vmem(r)) => k.load(r)?,
                            Some(Memory::Buffer(Some(r))) => k.load(r)?,
                            _ => return Err(error("allocation unavailable for load")),
                        },
                        Expression::Full { spec, value } => {
                            k.full(&spec.dims, spec.dtype, *value)?
                        }
                        Expression::Splat { value, like } => k.splat(*value, get(*like)?)?,
                        Expression::Binary { op, lhs, rhs } => {
                            let (a, b) = (get(*lhs)?, get(*rhs)?);
                            match op {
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
                            }
                        }
                        Expression::Unary { op, value } => {
                            let a = get(*value)?;
                            match op {
                                Unary::Neg => k.neg(a)?,
                                Unary::Not => {
                                    let mask = k.splat(-1.0, a)?;
                                    k.bit_xor(a, mask)?
                                }
                                Unary::Exp => k.exp(a)?,
                                Unary::Sqrt => k.sqrt(a)?,
                                Unary::Tanh => k.tanh(a)?,
                            }
                        }
                        Expression::Cast { value, dtype } => k.cast(get(*value)?, *dtype)?,
                        Expression::Transpose(value) => k.transpose(get(*value)?)?,
                        Expression::Dot { lhs, rhs } => k.dot(get(*lhs)?, get(*rhs)?)?,
                    };
                    values.push(value);
                }
                Instruction::Store { allocation, value } => {
                    let value = values
                        .get(*value)
                        .copied()
                        .ok_or_else(|| error("undefined store value"))?;
                    match memory.get(*allocation) {
                        Some(Memory::Vmem(r)) => k.store(r, value)?,
                        Some(Memory::Buffer(Some(r))) => k.store(r, value)?,
                        _ => return Err(error("allocation unavailable for store")),
                    }
                }
                Instruction::Start(id) => {
                    let t = self.transfers.get(*id).ok_or_else(|| error("unknown transfer"))?;
                    let hbm = match memory.get(t.hbm) {
                        Some(Memory::Hbm(r)) => *r,
                        _ => return Err(error("expected HBM allocation")),
                    };
                    let buffer = take_buffer(&mut memory, t.buffer)?;
                    let semaphore = match memory.get_mut(t.semaphore) {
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
                    *transfers.get_mut(*id).ok_or_else(|| error("invalid transfer id"))? =
                        Some(dma);
                }
                Instruction::Wait(id) => {
                    let t = self.transfers.get(*id).ok_or_else(|| error("unknown transfer"))?;
                    let dma = transfers
                        .get_mut(*id)
                        .and_then(Option::take)
                        .ok_or_else(|| error("transfer already waited for"))?;
                    let (buffer, semaphore) = k.wait(dma);
                    match memory.get_mut(t.buffer) {
                        Some(Memory::Buffer(slot)) if slot.is_none() => *slot = Some(buffer),
                        _ => return Err(error("buffer ownership conflict")),
                    }
                    match memory.get_mut(t.semaphore) {
                        Some(Memory::Semaphore(slot)) if slot.is_none() => *slot = Some(semaphore),
                        _ => return Err(error("semaphore ownership conflict")),
                    }
                }
            }
        }
        Ok(())
    }
}
enum Memory {
    Vmem(Ref),
    Hbm(HbmRef),
    Buffer(Option<VmemBuffer>),
    Semaphore(Option<DmaSemaphore>),
}
fn take_buffer(memory: &mut [Memory], id: usize) -> Result<VmemBuffer> {
    match memory.get_mut(id) {
        Some(Memory::Buffer(buffer)) => buffer.take().ok_or_else(|| error("buffer already in use")),
        _ => Err(error("expected VMEM scratch")),
    }
}
