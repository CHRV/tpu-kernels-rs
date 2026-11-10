//! Kernel declaration and construction.

use mosaic_ir::attr_names;
use mosaic_ir::attributes::{
    CoreType, CoreTypeAttr, DenseArrayAttr, DimensionSemantics, DimensionSemanticsAttr,
    PipelineMode, PipelineModeAttr, SymbolRefAttr, TypedIntAttr,
};
use mosaic_ir::dialects::func::{FuncOp, ReturnOp};
use mosaic_ir::dialects::set_attr;
use mosaic_ir::dialects::stablehlo;
use mosaic_ir::pliron::attribute::AttrObj;
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::builtin::attributes::{DictAttr, VecAttr};
use mosaic_ir::pliron::builtin::op_interfaces::SingleBlockRegionInterface;
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::builtin::types::{FunctionType, IntegerType, Signedness};
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::linked_list::ContainsLinkedList;
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::operation::Operation;
use mosaic_ir::pliron::region::Region;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::MemorySpace;
use tpu_types::TensorSpec;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::index_map::IndexBuilder;
use crate::scratch::{Scratch, memref_type, scratch_handle, scratch_type, vmem_access};
use crate::spec::{Grid, OperandSpec, Placement, ScratchSpec};
use crate::values::{
    DmaSemaphore, DmaSemaphores, HbmRef, Ref, Scalar, Semaphore, Semaphores, SmemRef, VmemBuffer,
};

/// A built kernel: a Mosaic module plus the signature of its call.
pub struct Kernel {
    name: String,
    ctx: Context,
    module: ModuleOp,
    inputs: Vec<OperandSpec>,
    outputs: Vec<OperandSpec>,
    collective_id: Option<u32>,
    communicates: bool,
    aliases: Vec<(usize, usize)>,
    vmem_limit: Option<u64>,
    needs_hlo_passes: bool,
}

/// Declaration of a kernel being assembled; see [`Kernel::builder`].
#[derive(Clone, Debug)]
pub struct KernelDef {
    name: String,
    grid: Grid,
    inputs: Vec<OperandSpec>,
    outputs: Vec<OperandSpec>,
    scratch: Vec<ScratchSpec>,
    prefetch: Vec<TensorSpec>,
    collective_id: Option<u32>,
    aliases: Vec<(usize, usize)>,
    vmem_limit: Option<u64>,
    needs_hlo_passes: bool,
    checked_memory: bool,
    checked_initialization: bool,
}

/// What the body receives: one handle per operand and scratch buffer.
pub struct Args {
    prefetch: Vec<SmemRef>,
    inputs: Vec<Operand>,
    outputs: Vec<Operand>,
    scratch: Scratch,
}

#[derive(Clone, Copy)]
enum Operand {
    Vmem(Ref),
    Hbm(HbmRef),
    Smem(SmemRef),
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
            Operand::Smem(_) => {
                Err(KernelError::Operand(format!("input {index} is in SMEM; use smem_input")))
            }
        }
    }

    /// Output `index`, which must be in VMEM (whole or blocked).
    pub fn output(&self, index: usize) -> Result<Ref, KernelError> {
        match Self::operand(&self.outputs, "output", index)? {
            Operand::Vmem(r) => Ok(r),
            Operand::Hbm(_) => Err(KernelError::Operand(format!(
                "output {index} is in HBM; use hbm_output and DMAs"
            ))),
            Operand::Smem(_) => {
                Err(KernelError::Operand(format!("output {index} is in SMEM; use smem_output")))
            }
        }
    }

    /// Input `index`, which must be declared with [`OperandSpec::hbm`].
    pub fn hbm_input(&self, index: usize) -> Result<HbmRef, KernelError> {
        match Self::operand(&self.inputs, "input", index)? {
            Operand::Hbm(r) => Ok(r),
            _ => Err(KernelError::Operand(format!("input {index} is not in HBM"))),
        }
    }

    /// Output `index`, which must be declared with [`OperandSpec::hbm`].
    pub fn hbm_output(&self, index: usize) -> Result<HbmRef, KernelError> {
        match Self::operand(&self.outputs, "output", index)? {
            Operand::Hbm(r) => Ok(r),
            _ => Err(KernelError::Operand(format!("output {index} is not in HBM"))),
        }
    }

    /// Input `index`, which must be declared with [`OperandSpec::smem`].
    pub fn smem_input(&self, index: usize) -> Result<SmemRef, KernelError> {
        match Self::operand(&self.inputs, "input", index)? {
            Operand::Smem(r) => Ok(r),
            _ => Err(KernelError::Operand(format!("input {index} is not in SMEM"))),
        }
    }

    /// Output `index`, which must be declared with [`OperandSpec::smem`].
    pub fn smem_output(&self, index: usize) -> Result<SmemRef, KernelError> {
        match Self::operand(&self.outputs, "output", index)? {
            Operand::Smem(r) => Ok(r),
            _ => Err(KernelError::Operand(format!("output {index} is not in SMEM"))),
        }
    }

    /// Scalar-prefetch array `index`, declared with
    /// [`KernelDef::scalar_prefetch`].
    pub fn prefetch(&self, index: usize) -> Result<SmemRef, KernelError> {
        self.prefetch
            .get(index)
            .copied()
            .ok_or_else(|| KernelError::Operand(format!("there is no scalar-prefetch {index}")))
    }

    /// Takes scratch buffer `index`, declared as [`ScratchSpec::Vmem`]. Each
    /// scratch handle can be taken once.
    pub fn take_vmem(&mut self, index: usize) -> Result<VmemBuffer, KernelError> {
        self.scratch.take_vmem(index)
    }

    /// Takes scratch semaphore `index`, declared as
    /// [`ScratchSpec::DmaSemaphore`].
    pub fn take_semaphore(&mut self, index: usize) -> Result<DmaSemaphore, KernelError> {
        self.scratch.take_semaphore(index)
    }

    /// Takes scratch semaphore array `index`, declared as
    /// [`ScratchSpec::DmaSemaphores`].
    pub fn take_semaphores(&mut self, index: usize) -> Result<DmaSemaphores, KernelError> {
        self.scratch.take_semaphores(index)
    }

    /// Takes scratch semaphore `index`, declared as [`ScratchSpec::Semaphore`].
    pub fn take_signal_semaphore(&mut self, index: usize) -> Result<Semaphore, KernelError> {
        self.scratch.take_signal_semaphore(index)
    }

    /// Takes scratch semaphore array `index`, declared as
    /// [`ScratchSpec::Semaphores`].
    pub fn take_signal_semaphores(&mut self, index: usize) -> Result<Semaphores, KernelError> {
        self.scratch.take_signal_semaphores(index)
    }

    /// Takes scratch semaphore grid `index`, declared as
    /// [`ScratchSpec::DmaSemaphoreGrid`].
    pub fn take_dma_semaphore_grid(
        &mut self,
        index: usize,
    ) -> Result<crate::DmaSemaphoreGrid, KernelError> {
        self.scratch.take_dma_semaphore_grid(index)
    }

    /// Takes scratch semaphore grid `index`, declared as
    /// [`ScratchSpec::SemaphoreGrid`].
    pub fn take_semaphore_grid(
        &mut self,
        index: usize,
    ) -> Result<crate::SemaphoreGrid, KernelError> {
        self.scratch.take_semaphore_grid(index)
    }

    /// Takes SMEM scratch `index`, declared as [`ScratchSpec::Smem`].
    pub fn take_smem(&mut self, index: usize) -> Result<SmemRef, KernelError> {
        self.scratch.take_smem(index)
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
            prefetch: Vec::new(),
            collective_id: None,
            aliases: Vec::new(),
            vmem_limit: None,
            needs_hlo_passes: false,
            checked_memory: false,
            checked_initialization: false,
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

    /// Whether the kernel talks to other devices (remote DMAs or signals).
    pub fn has_communication(&self) -> bool {
        self.communicates
    }

    /// Id of the barrier semaphore, when the kernel declares one.
    pub fn collective_id(&self) -> Option<u32> {
        self.collective_id
    }

    /// Input operand specs, in call order.
    pub fn inputs(&self) -> &[OperandSpec] {
        &self.inputs
    }

    /// Output operand specs, in result order.
    pub fn outputs(&self) -> &[OperandSpec] {
        &self.outputs
    }

    /// Pairs `(operand, output)`: output `output` lives in the buffer of
    /// call operand `operand` (an index into [`Self::inputs`], so scalar
    /// prefetch arrays count).
    pub fn aliases(&self) -> &[(usize, usize)] {
        &self.aliases
    }

    /// The scoped VMEM the kernel may use, in bytes, when it asks for more
    /// than libtpu's default ([`KernelDef::vmem_limit`]).
    pub fn vmem_limit(&self) -> Option<u64> {
        self.vmem_limit
    }

    /// Whether libtpu must legalize StableHLO in the kernel body
    /// (`"needs_hlo_passes": true` in the custom call): the body holds ops
    /// spliced with [`crate::KernelBuilder::splice_stablehlo`], or the
    /// declaration asked for it ([`KernelDef::needs_hlo_passes`]).
    pub fn needs_hlo_passes(&self) -> bool {
        self.needs_hlo_passes
    }
}

impl KernelDef {
    /// Checks static memory bounds and DMA leases in the constructed IR.
    ///
    /// This conservative subset requires an empty grid and static whole operands.
    /// Bounded loops, conditions and double-buffered streams are checked by
    /// interpreting scalar indices, with a limit of 100,000 visits and depth 64.
    /// Unknown indices, other nested regions, remote DMA and unproved alignment
    /// promises are rejected. Declared aliases are
    /// tracked; callers must not supply undeclared overlapping allocations.
    /// Initialization, hardware isolation and compiler correctness are outside
    /// this check. See `formal/README.md` for its precise scope.
    ///
    /// ```
    /// use tpu_kernel::{Kernel, OperandSpec, ScratchSpec};
    /// use tpu_types::spec;
    /// let t = spec::f32([8, 128]);
    /// let kernel = Kernel::builder("copy")
    ///     .checked_memory()
    ///     .input(OperandSpec::hbm(t.clone()))
    ///     .output(OperandSpec::hbm(t))
    ///     .scratch(ScratchSpec::DmaSemaphore)
    ///     .build(|k, a| {
    ///         let dma = k.copy_hbm(a.hbm_input(0)?, a.hbm_output(0)?, a.take_semaphore(0)?)?;
    ///         let _ = k.wait_hbm(dma);
    ///         Ok(())
    ///     })?;
    /// # Ok::<(), tpu_kernel::KernelError>(())
    /// ```
    pub fn checked_memory(mut self) -> Self {
        self.checked_memory = true;
        self
    }

    /// [`KernelDef::checked_memory`] plus a check of initialization, in the same final-IR
    /// interpretation: a load (or the source of a DMA) must read only elements that something
    /// wrote before, on every path, and every output that is not an alias must be written whole
    /// when the kernel ends. Inputs, scalar-prefetch arrays and aliased outputs start written;
    /// scratch and the other outputs start unwritten.
    ///
    /// A store counts for the window it covers (a masked store counts for nothing, a DMA at
    /// its wait); after a conditional on a value the check cannot compute, only what both arms
    /// wrote counts. A loop is followed iteration by iteration, so a loop that runs zero times
    /// writes nothing. This is an extra opt-in, since it also refuses kernels that leave an
    /// output untouched on purpose (a test of the bounds, say).
    pub fn checked_initialization(mut self) -> Self {
        self.checked_memory = true;
        self.checked_initialization = true;
        self
    }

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

    /// Appends a scalar-prefetch array: an `s32` array copied to SMEM before
    /// the kernel runs, readable by the body and by index maps
    /// ([`IndexBuilder::prefetch`]), so that data decides which blocks are
    /// fetched. It is the first operand of the call, before the inputs.
    pub fn scalar_prefetch(mut self, array: TensorSpec) -> Self {
        self.prefetch.push(array);
        self
    }

    /// Declares the id of the barrier semaphore the devices running the
    /// kernel share (Pallas' `CompilerParams(collective_id=...)`), which
    /// [`crate::KernelBuilder::barrier_semaphore`] needs.
    pub fn collective_id(mut self, id: u32) -> Self {
        self.collective_id = Some(id);
        self
    }

    /// Makes output `output` share the buffer of input `input` (Pallas'
    /// `input_output_aliases`; `input` counts the inputs declared with
    /// [`Self::input`], not the scalar-prefetch arrays). The output starts
    /// with the input's contents, so the body only writes what changes; when
    /// the caller donates the input, nothing is copied.
    pub fn alias(mut self, input: usize, output: usize) -> Self {
        self.aliases.push((input, output));
        self
    }

    /// Lets the kernel use `bytes` of scoped VMEM, its scratch and its
    /// pipelined blocks (Pallas' `CompilerParams(vmem_limit_bytes=...)`),
    /// instead of libtpu's default (16 MiB on a v5e, whose VMEM is 128 MiB).
    pub fn vmem_limit(mut self, bytes: u64) -> Self {
        self.vmem_limit = Some(bytes);
        self
    }

    /// Asks libtpu to run its HLO passes on the kernel body, as for a body
    /// holding StableHLO (Kiln's `needs_hlo_passes`). A kernel that splices
    /// StableHLO needs no call: [`Kernel::needs_hlo_passes`] notices it.
    pub fn needs_hlo_passes(mut self, needed: bool) -> Self {
        self.needs_hlo_passes = needed;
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

        // Pallas calling convention: grid indices, scalar prefetch, operands,
        // scratch.
        let mut arg_types: Vec<TypeHandle> = vec![i32_ty; self.grid.rank()];
        for array in &self.prefetch {
            arg_types.push(memref_type(&ctx, array, &array.dims, MemorySpace::Smem));
        }
        for spec in &operands {
            let space = match spec.placement {
                // `memref.dim` only survives libtpu's memory-space propagation
                // on `hbm` refs (Kiln's choice); Pallas's `any` stays for
                // static arrays.
                Placement::Hbm if !spec.array.is_static() => MemorySpace::Hbm,
                Placement::Hbm => MemorySpace::Any,
                Placement::Smem => MemorySpace::Smem,
                Placement::Whole | Placement::Blocked { .. } => MemorySpace::Vmem,
            };
            arg_types.push(memref_type(&ctx, &spec.array, spec.visible_dims(), space));
        }
        for spec in &self.scratch {
            arg_types.push(scratch_type(&ctx, spec));
        }

        let module = ModuleOp::new(&mut ctx, mosaic_ir::pliron::ident!("kernel"));
        let fn_ty = FunctionType::get(&ctx, arg_types, vec![]);
        let func = FuncOp::new(&mut ctx, &self.name, fn_ty);
        module.append_operation(&mut ctx, func.get_operation(), 0);

        let grid_ids: Vec<Scalar> =
            (0..self.grid.rank()).map(|i| Scalar { value: func.argument(&ctx, i) }).collect();
        let mut next_arg = self.grid.rank();
        let prefetch: Vec<SmemRef> = self
            .prefetch
            .iter()
            .map(|array| {
                let value = func.argument(&ctx, next_arg);
                next_arg += 1;
                smem_ref(&ctx, value, array)
            })
            .collect();
        self.set_kernel_attributes(&mut ctx, &func, &module, &prefetch)?;
        let mut handles = Vec::with_capacity(operands.len());
        for spec in &operands {
            let value = func.argument(&ctx, next_arg);
            next_arg += 1;
            handles.push(match spec.placement {
                Placement::Hbm => {
                    let space =
                        if spec.array.is_static() { MemorySpace::Any } else { MemorySpace::Hbm };
                    let memref_ty = memref_type(&ctx, &spec.array, &spec.array.dims, space);
                    Operand::Hbm(HbmRef {
                        value,
                        memref_ty,
                        dtype: spec.array.dtype,
                        rank: spec.array.dims.len(),
                    })
                }
                Placement::Smem => Operand::Smem(smem_ref(&ctx, value, &spec.array)),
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
            scratch.push(Some(scratch_handle(&ctx, spec, value)));
        }
        let mut args =
            Args { prefetch, inputs: handles, outputs, scratch: Scratch { items: scratch } };

        let block = func.entry_block(&ctx);
        let communicates;
        {
            let mut builder = KernelBuilder::new(&mut ctx, block, self.grid.clone(), grid_ids);
            builder.collective_id = self.collective_id;
            body(&mut builder, &mut args)?;
            builder.finish()?;
            communicates = builder.communicates;
        }
        if self.checked_memory {
            if self.grid.rank() != 0
                || operands.iter().any(|s| matches!(s.placement, Placement::Blocked { .. }))
            {
                return Err(KernelError::Memory(
                    "checked memory requires an empty grid and whole operands".into(),
                ));
            }
            let roots: Vec<Value> = (0..next_arg).map(|i| func.argument(&ctx, i)).collect();
            let aliases: Vec<(usize, usize)> = self
                .aliases
                .iter()
                .map(|&(i, o)| {
                    (self.prefetch.len() + i, self.prefetch.len() + self.inputs.len() + o)
                })
                .collect();
            let initialization = self.checked_initialization.then(|| {
                let first_output = self.prefetch.len() + self.inputs.len();
                (first_output, first_output + self.outputs.len())
            });
            crate::memory_check::verify(&ctx, block, &roots, &aliases, initialization)?;
        }
        let ret = ReturnOp::new(&mut ctx, vec![]);
        ret.get_operation().insert_at_back(block, &ctx);
        let spliced = holds_spliced(&ctx, module.get_operation());

        // Scalar-prefetch arrays are the first operands of the call.
        let mut inputs: Vec<OperandSpec> =
            self.prefetch.iter().cloned().map(OperandSpec::smem).collect();
        inputs.extend(self.inputs);
        let aliases = self.aliases.iter().map(|&(i, o)| (i + self.prefetch.len(), o)).collect();
        Ok(Kernel {
            name: self.name,
            ctx,
            module,
            inputs,
            outputs: self.outputs,
            collective_id: self.collective_id,
            communicates,
            aliases,
            vmem_limit: self.vmem_limit,
            needs_hlo_passes: self.needs_hlo_passes || spliced,
        })
    }

    fn validate(&self) -> Result<(), KernelError> {
        if !self.grid.semantics.is_empty() && self.grid.semantics.len() != self.grid.rank() {
            return Err(KernelError::Grid(format!(
                "{} semantics given for a rank {} grid",
                self.grid.semantics.len(),
                self.grid.rank()
            )));
        }
        if self.prefetch.iter().any(|a| a.dtype != tpu_types::DType::S32) {
            return Err(KernelError::Operand("scalar-prefetch arrays must be s32".to_owned()));
        }
        if self.prefetch.iter().any(|a| !a.is_static()) {
            return Err(KernelError::Operand("scalar-prefetch arrays must be static".to_owned()));
        }
        for (n, &(input, output)) in self.aliases.iter().enumerate() {
            let (Some(i), Some(o)) = (self.inputs.get(input), self.outputs.get(output)) else {
                return Err(KernelError::Operand(format!(
                    "alias of input {input} to output {output}: no such operand"
                )));
            };
            if i.array != o.array {
                return Err(KernelError::Operand(format!(
                    "input {input} and output {output} differ in shape or type and cannot alias"
                )));
            }
            if self.aliases[..n].iter().any(|&(a, b)| a == input || b == output) {
                return Err(KernelError::Operand(format!(
                    "input {input} or output {output} is aliased twice"
                )));
            }
        }
        for spec in self.inputs.iter().chain(&self.outputs) {
            if !spec.array.is_static()
                && !matches!(spec.placement, Placement::Hbm | Placement::Whole)
            {
                return Err(KernelError::Operand(
                    "only operands in HBM or whole in VMEM can have dynamic dimensions".to_owned(),
                ));
            }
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
        prefetch: &[SmemRef],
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
        set_attr(
            op,
            ctx,
            &attr_names::SCALAR_PREFETCH,
            TypedIntAttr::new(prefetch.len() as i64, i64_ty),
        );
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
                // The whole array stays in SMEM; unlike a whole VMEM window
                // it carries no pipeline mode.
                Placement::Smem => (spec.array.dims.clone(), None),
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
            self.emit_index_map(ctx, module, &name, block.len(), index_map, prefetch)?;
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
        prefetch: &[SmemRef],
    ) -> Result<(), KernelError> {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        // Index maps also receive the scalar-prefetch arrays.
        let mut arg_types = vec![i32_ty; self.grid.rank()];
        arg_types.extend(prefetch.iter().map(|p| p.memref_ty));
        let fn_ty = FunctionType::get(ctx, arg_types, vec![i32_ty; block_rank]);
        let func = FuncOp::new(ctx, name, fn_ty);
        module.append_operation(ctx, func.get_operation(), 0);
        let grid: Vec<Scalar> =
            (0..self.grid.rank()).map(|i| Scalar { value: func.argument(ctx, i) }).collect();
        let tables: Vec<SmemRef> = prefetch
            .iter()
            .enumerate()
            .map(|(i, p)| SmemRef { value: func.argument(ctx, self.grid.rank() + i), ..*p })
            .collect();
        let block = func.entry_block(ctx);
        let mut builder = IndexBuilder { ctx, block, prefetch: tables };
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

fn smem_ref(ctx: &Context, value: Value, array: &TensorSpec) -> SmemRef {
    SmemRef {
        value,
        dtype: array.dtype,
        memref_ty: memref_type(ctx, array, &array.dims, MemorySpace::Smem),
    }
}

/// Whether `op`, or an op nested in it, was spliced in from StableHLO.
fn holds_spliced(ctx: &Context, op: Ptr<Operation>) -> bool {
    if stablehlo::is_spliced(op, ctx) {
        return true;
    }
    let regions: Vec<Ptr<Region>> = op.deref(ctx).regions().collect();
    regions.into_iter().any(|region| {
        let blocks: Vec<Ptr<BasicBlock>> = region.deref(ctx).iter(ctx).collect();
        blocks.into_iter().any(|block| {
            let ops: Vec<Ptr<Operation>> = block.deref(ctx).iter(ctx).collect();
            ops.into_iter().any(|inner| holds_spliced(ctx, inner))
        })
    })
}
