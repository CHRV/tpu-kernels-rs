//! Kernel declaration and construction.

use mosaic_ir::attr_names;
use mosaic_ir::attributes::{
    CoreType, CoreTypeAttr, DenseArrayAttr, DimensionSemantics, DimensionSemanticsAttr,
    PipelineMode, PipelineModeAttr, SymbolRefAttr, TypedIntAttr,
};
use mosaic_ir::dialects::func::{FuncOp, ReturnOp};
use mosaic_ir::dialects::set_attr;
use mosaic_ir::pliron::attribute::AttrObj;
use mosaic_ir::pliron::builtin::attributes::{DictAttr, VecAttr};
use mosaic_ir::pliron::builtin::op_interfaces::SingleBlockRegionInterface;
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::builtin::types::{FunctionType, IntegerType, Signedness};
use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::types::{DmaSemaphoreType, MemRefType, MemorySpace, VectorType, scalar_type};
use tpu_types::TensorSpec;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::index_map::IndexBuilder;
use crate::spec::{Grid, OperandSpec, Placement, ScratchSpec};
use crate::values::{DmaSemaphore, DmaSemaphores, HbmRef, Ref, Scalar, VmemAccess, VmemBuffer};

/// A built kernel: a Mosaic module plus the signature of its call.
pub struct Kernel {
    name: String,
    ctx: Context,
    module: ModuleOp,
    inputs: Vec<OperandSpec>,
    outputs: Vec<OperandSpec>,
}

/// Declaration of a kernel being assembled; see [`Kernel::builder`].
#[derive(Clone, Debug)]
pub struct KernelDef {
    name: String,
    grid: Grid,
    inputs: Vec<OperandSpec>,
    outputs: Vec<OperandSpec>,
    scratch: Vec<ScratchSpec>,
}

/// What the body receives: one handle per operand and scratch buffer.
pub struct Args {
    inputs: Vec<Operand>,
    outputs: Vec<Operand>,
    scratch: Vec<Option<ScratchHandle>>,
}

#[derive(Clone, Copy)]
enum Operand {
    Vmem(Ref),
    Hbm(HbmRef),
}

enum ScratchHandle {
    Vmem(VmemBuffer),
    Semaphore(DmaSemaphore),
    Semaphores(DmaSemaphores),
}

impl Args {
    fn operand(list: &[Operand], kind: &str, index: usize) -> Result<Operand, KernelError> {
        list.get(index)
            .copied()
            .ok_or_else(|| KernelError::Operand(format!("there is no {kind} {index}")))
    }

    /// Input `index`, which must be in VMEM (whole or blocked).
    pub fn input(&self, index: usize) -> Result<Ref, KernelError> {
        match Self::operand(&self.inputs, "input", index)? {
            Operand::Vmem(r) => Ok(r),
            Operand::Hbm(_) => Err(KernelError::Operand(format!(
                "input {index} is in HBM; use hbm_input and DMAs"
            ))),
        }
    }

    /// Output `index`, which must be in VMEM (whole or blocked).
    pub fn output(&self, index: usize) -> Result<Ref, KernelError> {
        match Self::operand(&self.outputs, "output", index)? {
            Operand::Vmem(r) => Ok(r),
            Operand::Hbm(_) => Err(KernelError::Operand(format!(
                "output {index} is in HBM; use hbm_output and DMAs"
            ))),
        }
    }

    /// Input `index`, which must be declared with [`OperandSpec::hbm`].
    pub fn hbm_input(&self, index: usize) -> Result<HbmRef, KernelError> {
        match Self::operand(&self.inputs, "input", index)? {
            Operand::Hbm(r) => Ok(r),
            Operand::Vmem(_) => Err(KernelError::Operand(format!("input {index} is in VMEM"))),
        }
    }

    /// Output `index`, which must be declared with [`OperandSpec::hbm`].
    pub fn hbm_output(&self, index: usize) -> Result<HbmRef, KernelError> {
        match Self::operand(&self.outputs, "output", index)? {
            Operand::Hbm(r) => Ok(r),
            Operand::Vmem(_) => Err(KernelError::Operand(format!("output {index} is in VMEM"))),
        }
    }

    /// Takes scratch buffer `index`, declared as [`ScratchSpec::Vmem`]. Each
    /// scratch handle can be taken once.
    pub fn take_vmem(&mut self, index: usize) -> Result<VmemBuffer, KernelError> {
        match self.scratch.get_mut(index).and_then(Option::take) {
            Some(ScratchHandle::Vmem(buffer)) => Ok(buffer),
            Some(other) => {
                self.scratch[index] = Some(other);
                Err(KernelError::Operand(format!("scratch {index} is not a VMEM buffer")))
            }
            None => Err(KernelError::Operand(format!("scratch {index} is absent or taken"))),
        }
    }

    /// Takes scratch semaphore `index`, declared as
    /// [`ScratchSpec::DmaSemaphore`].
    pub fn take_semaphore(&mut self, index: usize) -> Result<DmaSemaphore, KernelError> {
        match self.scratch.get_mut(index).and_then(Option::take) {
            Some(ScratchHandle::Semaphore(semaphore)) => Ok(semaphore),
            Some(other) => {
                self.scratch[index] = Some(other);
                Err(KernelError::Operand(format!("scratch {index} is not a semaphore")))
            }
            None => Err(KernelError::Operand(format!("scratch {index} is absent or taken"))),
        }
    }

    /// Takes scratch semaphore array `index`, declared as
    /// [`ScratchSpec::DmaSemaphores`].
    pub fn take_semaphores(&mut self, index: usize) -> Result<DmaSemaphores, KernelError> {
        match self.scratch.get_mut(index).and_then(Option::take) {
            Some(ScratchHandle::Semaphores(semaphores)) => Ok(semaphores),
            Some(other) => {
                self.scratch[index] = Some(other);
                Err(KernelError::Operand(format!("scratch {index} is not a semaphore array")))
            }
            None => Err(KernelError::Operand(format!("scratch {index} is absent or taken"))),
        }
    }
}

impl Kernel {
    /// Starts declaring a kernel named `name`, without grid.
    pub fn builder(name: impl Into<String>) -> KernelDef {
        KernelDef {
            name: name.into(),
            grid: Grid::default(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            scratch: Vec::new(),
        }
    }

    /// Kernel (function) name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The pliron context owning the module.
    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// The Mosaic module, ready to be exported.
    pub fn module(&self) -> &ModuleOp {
        &self.module
    }

    /// Input operand specs, in call order.
    pub fn inputs(&self) -> &[OperandSpec] {
        &self.inputs
    }

    /// Output operand specs, in result order.
    pub fn outputs(&self) -> &[OperandSpec] {
        &self.outputs
    }
}

impl KernelDef {
    /// Sets the grid.
    pub fn grid(mut self, grid: Grid) -> Self {
        self.grid = grid;
        self
    }

    /// Appends an input.
    pub fn input(mut self, spec: OperandSpec) -> Self {
        self.inputs.push(spec);
        self
    }

    /// Appends an output.
    pub fn output(mut self, spec: OperandSpec) -> Self {
        self.outputs.push(spec);
        self
    }

    /// Appends a scratch buffer.
    pub fn scratch(mut self, spec: ScratchSpec) -> Self {
        self.scratch.push(spec);
        self
    }

    /// Records the kernel. `body` runs once, now, and describes what each
    /// grid iteration does.
    pub fn build(
        self,
        body: impl FnOnce(&mut KernelBuilder<'_>, &mut Args) -> Result<(), KernelError>,
    ) -> Result<Kernel, KernelError> {
        self.validate()?;
        let mut ctx = Context::new();
        let i32_ty: TypeHandle = IntegerType::get(&ctx, 32, Signedness::Signless).into();
        let operands: Vec<&OperandSpec> = self.inputs.iter().chain(&self.outputs).collect();

        // Pallas calling convention: grid indices, operands, scratch.
        let mut arg_types: Vec<TypeHandle> = vec![i32_ty; self.grid.rank()];
        for spec in &operands {
            let space = match spec.placement {
                Placement::Hbm => MemorySpace::Any,
                Placement::Whole | Placement::Blocked { .. } => MemorySpace::Vmem,
            };
            arg_types.push(memref_type(&ctx, &spec.array, spec.visible_dims(), space));
        }
        for spec in &self.scratch {
            arg_types.push(match spec {
                ScratchSpec::Vmem(t) => memref_type(&ctx, t, &t.dims, MemorySpace::Vmem),
                ScratchSpec::DmaSemaphore => semaphores_type(&ctx, vec![]),
                ScratchSpec::DmaSemaphores(len) => semaphores_type(&ctx, vec![*len]),
            });
        }

        let module = ModuleOp::new(&mut ctx, mosaic_ir::pliron::ident!("kernel"));
        let fn_ty = FunctionType::get(&ctx, arg_types, vec![]);
        let func = FuncOp::new(&mut ctx, &self.name, fn_ty);
        module.append_operation(&mut ctx, func.get_operation(), 0);
        self.set_kernel_attributes(&mut ctx, &func, &module)?;

        let grid_ids: Vec<Scalar> =
            (0..self.grid.rank()).map(|i| Scalar { value: func.argument(&ctx, i) }).collect();
        let mut next_arg = self.grid.rank();
        let mut handles = Vec::with_capacity(operands.len());
        for spec in &operands {
            let value = func.argument(&ctx, next_arg);
            next_arg += 1;
            handles.push(match spec.placement {
                Placement::Hbm => {
                    let memref_ty =
                        memref_type(&ctx, &spec.array, &spec.array.dims, MemorySpace::Any);
                    Operand::Hbm(HbmRef { value, memref_ty })
                }
                Placement::Whole | Placement::Blocked { .. } => Operand::Vmem(Ref {
                    access: vmem_access(&ctx, value, &spec.array, spec.visible_dims()),
                }),
            });
        }
        let outputs = handles.split_off(self.inputs.len());
        let mut scratch = Vec::with_capacity(self.scratch.len());
        for spec in &self.scratch {
            let value = func.argument(&ctx, next_arg);
            next_arg += 1;
            scratch.push(Some(match spec {
                ScratchSpec::Vmem(t) => ScratchHandle::Vmem(VmemBuffer {
                    access: vmem_access(&ctx, value, t, &t.dims),
                    memref_ty: memref_type(&ctx, t, &t.dims, MemorySpace::Vmem),
                }),
                ScratchSpec::DmaSemaphore => ScratchHandle::Semaphore(DmaSemaphore { value }),
                ScratchSpec::DmaSemaphores(len) => {
                    ScratchHandle::Semaphores(DmaSemaphores { value, len: *len })
                }
            }));
        }
        let mut args = Args { inputs: handles, outputs, scratch };

        let block = func.entry_block(&ctx);
        {
            let mut builder = KernelBuilder::new(&mut ctx, block, self.grid.clone(), grid_ids);
            body(&mut builder, &mut args)?;
            builder.finish()?;
        }
        let ret = ReturnOp::new(&mut ctx, vec![]);
        ret.get_operation().insert_at_back(block, &ctx);

        Ok(Kernel { name: self.name, ctx, module, inputs: self.inputs, outputs: self.outputs })
    }

    fn validate(&self) -> Result<(), KernelError> {
        if !self.grid.semantics.is_empty() && self.grid.semantics.len() != self.grid.rank() {
            return Err(KernelError::Grid(format!(
                "{} semantics given for a rank {} grid",
                self.grid.semantics.len(),
                self.grid.rank()
            )));
        }
        for spec in self.inputs.iter().chain(&self.outputs) {
            if let Placement::Blocked { block, .. } = &spec.placement {
                if self.grid.rank() == 0 {
                    return Err(KernelError::Grid("blocked operands need a grid".to_owned()));
                }
                if block.len() != spec.array.dims.len() {
                    return Err(KernelError::Operand(format!(
                        "block {block:?} and array {:?} differ in rank",
                        spec.array.dims
                    )));
                }
            }
        }
        Ok(())
    }

    /// Function attributes Mosaic reads, with the values Pallas emits.
    fn set_kernel_attributes(
        &self,
        ctx: &mut Context,
        func: &FuncOp,
        module: &ModuleOp,
    ) -> Result<(), KernelError> {
        let i64_ty: TypeHandle = IntegerType::get(ctx, 64, Signedness::Signless).into();
        let op = func.get_operation();
        let semantics: Vec<AttrObj> = (0..self.grid.rank())
            .map(|i| {
                let s =
                    self.grid.semantics.get(i).copied().unwrap_or(DimensionSemantics::Arbitrary);
                Box::new(DimensionSemanticsAttr(s)) as AttrObj
            })
            .collect();
        set_attr(op, ctx, &attr_names::DIMENSION_SEMANTICS, VecAttr::new(semantics));
        set_attr(op, ctx, &attr_names::SCALAR_PREFETCH, TypedIntAttr::new(0, i64_ty));
        let scratch = self.scratch.len() as i64;
        set_attr(op, ctx, &attr_names::SCRATCH_OPERANDS, TypedIntAttr::new(scratch, i64_ty));
        set_attr(op, ctx, &attr_names::TPU_CORE_TYPE, CoreTypeAttr(CoreType::Tc));
        if self.grid.rank() == 0 {
            // Without grid, Pallas emits neither bounds nor windows.
            return Ok(());
        }

        set_attr(
            op,
            ctx,
            &attr_names::ITERATION_BOUNDS,
            DenseArrayAttr::i64(self.grid.bounds.clone()),
        );
        let mut windows: Vec<AttrObj> = Vec::new();
        let mut next_map = 0;
        for spec in self.inputs.iter().chain(&self.outputs) {
            let mut window = DictAttr::new(vec![]);
            let (block, index_map) = match &spec.placement {
                Placement::Hbm => {
                    windows.push(Box::new(window));
                    continue;
                }
                Placement::Blocked { block, index_map } => (block.clone(), Some(index_map)),
                Placement::Whole => {
                    // A window that never moves needs one buffer, not two;
                    // Pallas marks it the same way.
                    window.0.set(
                        attr_names::PIPELINE_MODE.clone(),
                        PipelineModeAttr(PipelineMode::Synchronous),
                    );
                    (spec.array.dims.clone(), None)
                }
            };
            let name = format!("transform_{next_map}");
            next_map += 1;
            self.emit_index_map(ctx, module, &name, block.len(), index_map)?;
            window.0.set(attr_names::TRANSFORM_INDICES.clone(), SymbolRefAttr(name));
            window.0.set(attr_names::WINDOW_BOUNDS.clone(), DenseArrayAttr::i64(block));
            windows.push(Box::new(window));
        }
        set_attr(op, ctx, &attr_names::WINDOW_PARAMS, VecAttr::new(windows));
        Ok(())
    }

    /// Records `name(grid indices...) -> block indices...`. A missing
    /// `index_map` (whole-array operand) always returns block 0.
    fn emit_index_map(
        &self,
        ctx: &mut Context,
        module: &ModuleOp,
        name: &str,
        block_rank: usize,
        index_map: Option<&crate::spec::IndexMap>,
    ) -> Result<(), KernelError> {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let fn_ty =
            FunctionType::get(ctx, vec![i32_ty; self.grid.rank()], vec![i32_ty; block_rank]);
        let func = FuncOp::new(ctx, name, fn_ty);
        module.append_operation(ctx, func.get_operation(), 0);
        let grid: Vec<Scalar> =
            (0..self.grid.rank()).map(|i| Scalar { value: func.argument(ctx, i) }).collect();
        let block = func.entry_block(ctx);
        let mut builder = IndexBuilder { ctx, block };
        let indices = match index_map {
            Some(map) => map.invoke(&mut builder, &grid)?,
            None => {
                let zero = builder.constant(0);
                vec![zero; block_rank]
            }
        };
        if indices.len() != block_rank {
            return Err(KernelError::IndexMap(format!(
                "{name} returns {} indices for a rank {block_rank} block",
                indices.len()
            )));
        }
        let ret = ReturnOp::new(ctx, indices.iter().map(|s| s.value).collect());
        ret.get_operation().insert_at_back(block, ctx);
        Ok(())
    }
}

fn memref_type(ctx: &Context, array: &TensorSpec, dims: &[i64], space: MemorySpace) -> TypeHandle {
    let elem = scalar_type(ctx, array.dtype);
    MemRefType::get(ctx, dims.to_vec(), elem, space).into()
}

fn semaphores_type(ctx: &Context, dims: Vec<i64>) -> TypeHandle {
    let elem = DmaSemaphoreType::get(ctx).into();
    MemRefType::get(ctx, dims, elem, MemorySpace::SemaphoreMem).into()
}

fn vmem_access(
    ctx: &Context,
    value: mosaic_ir::pliron::value::Value,
    array: &TensorSpec,
    dims: &[i64],
) -> VmemAccess {
    let elem = scalar_type(ctx, array.dtype);
    VmemAccess {
        value,
        dtype: array.dtype,
        tile_ty: VectorType::get(ctx, dims.to_vec(), elem).into(),
    }
}
