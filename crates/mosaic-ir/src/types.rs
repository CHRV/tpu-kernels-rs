//! MLIR builtin and `tpu` types missing from pliron.
//!
//! Scalar float and integer types reuse pliron's builtins (`FP32Type`,
//! `IntegerType` with [`Signedness::Signless`]); see [`scalar_type`].

use pliron::builtin::types::{BF16Type, FP16Type, FP32Type, IntegerType, Signedness};
use pliron::context::Context;
use pliron::derive::{format, pliron_type, type_interface_impl};
use pliron::r#type::{Type, TypeHandle, TypedHandle};
use tpu_types::DType;

use crate::syntax::{MlirType, SyntaxError, type_syntax};

pub use tpu_types::DYNAMIC;

/// MLIR `index`: the integer type of memref indices and loop counters.
#[pliron_type(name = "mosaic.index", format, generate_get = true, verifier = "succ")]
#[derive(Hash, PartialEq, Eq, Debug)]
pub struct IndexType;

#[type_interface_impl]
impl MlirType for IndexType {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        Ok("index".to_owned())
    }
}

/// MLIR `vector<AxBxT>`: a value held in vector registers.
#[pliron_type(
    name = "mosaic.vector",
    format = "`<` vec($shape, Char(`,`)) `;` $elem `>`",
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug)]
pub struct VectorType {
    shape: Vec<i64>,
    elem: TypeHandle,
}

impl VectorType {
    /// Uniqued vector type with the given shape and element type.
    pub fn get(ctx: &Context, shape: Vec<i64>, elem: TypeHandle) -> TypedHandle<Self> {
        Self::instantiate(Self { shape, elem }, ctx)
    }

    /// Static shape, outermost first.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Element type.
    pub fn elem(&self) -> TypeHandle {
        self.elem
    }
}

#[type_interface_impl]
impl MlirType for VectorType {
    fn mlir_syntax(&self, ctx: &Context) -> Result<String, SyntaxError> {
        Ok(format!("vector<{}{}>", shape_prefix(&self.shape), type_syntax(self.elem, ctx)?))
    }
}

/// Memory space of a Mosaic memref (`#tpu.memory_space<...>`).
#[format]
#[derive(Clone, Copy, Hash, PartialEq, Eq, Debug)]
pub enum MemorySpace {
    /// Vector memory, the scratchpad next to the vector units.
    Vmem,
    /// Scalar memory.
    Smem,
    /// Unplaced: the operand stays where XLA put it (usually HBM) and is
    /// only reachable through DMAs.
    Any,
    /// High bandwidth memory.
    Hbm,
    /// Memory holding semaphores.
    SemaphoreMem,
}

impl MemorySpace {
    /// MLIR keyword inside `#tpu.memory_space<...>`.
    pub const fn keyword(self) -> &'static str {
        match self {
            MemorySpace::Vmem => "vmem",
            MemorySpace::Smem => "smem",
            MemorySpace::Any => "any",
            MemorySpace::Hbm => "hbm",
            MemorySpace::SemaphoreMem => "semaphore_mem",
        }
    }
}

/// MLIR `memref<AxBxT, #tpu.memory_space<S>>`: a buffer in a TPU memory.
#[pliron_type(
    name = "mosaic.memref",
    format = "`<` vec($shape, Char(`,`)) `;` $elem `;` $memory_space `>`",
    verifier = "succ"
)]
#[derive(Hash, PartialEq, Eq, Debug)]
pub struct MemRefType {
    shape: Vec<i64>,
    elem: TypeHandle,
    memory_space: MemorySpace,
}

impl MemRefType {
    /// Uniqued memref type.
    pub fn get(
        ctx: &Context,
        shape: Vec<i64>,
        elem: TypeHandle,
        memory_space: MemorySpace,
    ) -> TypedHandle<Self> {
        Self::instantiate(Self { shape, elem, memory_space }, ctx)
    }

    /// Static shape, outermost first.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Element type.
    pub fn elem(&self) -> TypeHandle {
        self.elem
    }

    /// Memory the buffer lives in.
    pub fn memory_space(&self) -> MemorySpace {
        self.memory_space
    }

    /// Whether dimension `axis` is [`DYNAMIC`].
    pub fn is_dynamic_dim(&self, axis: usize) -> bool {
        self.shape.get(axis) == Some(&DYNAMIC)
    }

    /// Whether no dimension is [`DYNAMIC`].
    pub fn has_static_shape(&self) -> bool {
        !self.shape.contains(&DYNAMIC)
    }
}

#[type_interface_impl]
impl MlirType for MemRefType {
    fn mlir_syntax(&self, ctx: &Context) -> Result<String, SyntaxError> {
        Ok(format!(
            "memref<{}{}, #tpu.memory_space<{}>>",
            shape_prefix(&self.shape),
            type_syntax(self.elem, ctx)?,
            self.memory_space.keyword()
        ))
    }
}

/// `!tpu.dma_semaphore`: element type of DMA semaphore memrefs.
#[pliron_type(name = "mosaic.dma_semaphore", format, generate_get = true, verifier = "succ")]
#[derive(Hash, PartialEq, Eq, Debug)]
pub struct DmaSemaphoreType;

#[type_interface_impl]
impl MlirType for DmaSemaphoreType {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        Ok("!tpu.dma_semaphore".to_owned())
    }
}

/// `!tpu.semaphore`: element type of regular semaphore memrefs.
#[pliron_type(name = "mosaic.semaphore", format, generate_get = true, verifier = "succ")]
#[derive(Hash, PartialEq, Eq, Debug)]
pub struct SemaphoreType;

#[type_interface_impl]
impl MlirType for SemaphoreType {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        Ok("!tpu.semaphore".to_owned())
    }
}

/// `8x128x` for shape `[8, 128]`, `?x128x` with a dynamic dimension, empty
/// for a 0-d shape.
pub(crate) fn shape_prefix(shape: &[i64]) -> String {
    shape.iter().map(|&d| if d == DYNAMIC { "?x".to_owned() } else { format!("{d}x") }).collect()
}

/// `elem` if `ty` is a scalar, else a vector of `elem` with the shape of
/// `ty`: the result type of comparisons and conversions.
pub fn same_shape(ctx: &Context, ty: TypeHandle, elem: TypeHandle) -> TypeHandle {
    let shape = ty.deref(ctx).downcast_ref::<VectorType>().map(|v| v.shape().to_vec());
    match shape {
        Some(shape) => VectorType::get(ctx, shape, elem).into(),
        None => elem,
    }
}

/// The pliron type used for an element type inside kernels.
///
/// Mosaic integers are signless, so signed and unsigned integers of the same
/// width map to the same type.
pub fn scalar_type(ctx: &Context, dtype: DType) -> TypeHandle {
    match dtype {
        DType::F32 => FP32Type::get(ctx).into(),
        DType::BF16 => BF16Type::get(ctx).into(),
        DType::F16 => FP16Type::get(ctx).into(),
        DType::Pred => IntegerType::get(ctx, 1, Signedness::Signless).into(),
        DType::S8 | DType::U8 => IntegerType::get(ctx, 8, Signedness::Signless).into(),
        DType::S16 | DType::U16 => IntegerType::get(ctx, 16, Signedness::Signless).into(),
        DType::S32 | DType::U32 => IntegerType::get(ctx, 32, Signedness::Signless).into(),
        DType::S64 | DType::U64 => IntegerType::get(ctx, 64, Signedness::Signless).into(),
    }
}
