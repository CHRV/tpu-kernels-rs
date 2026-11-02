//! `tpu` dialect: TPU-specific operations of Mosaic.

use pliron::basic_block::BasicBlock;
use pliron::builtin::attributes::BoolAttr;
use pliron::builtin::op_interfaces::IsTerminatorInterface;
use pliron::builtin::op_interfaces::{NOpdsInterface, NResultsInterface, OneResultInterface};
use pliron::builtin::types::{IntegerType, Signedness};
use pliron::context::Context;
use pliron::context::Ptr;
use pliron::derive::pliron_op;
use pliron::linked_list::ContainsLinkedList;
use pliron::op::Op;
use pliron::operation::Operation;
use pliron::r#type::{TypeHandle, Typed};
use pliron::value::Value;

use crate::attr_names;
use crate::attributes::{
    ContractPrecision, ContractPrecisionAttr, DenseArrayAttr, DotDimensionNumbersAttr, TypedIntAttr,
};
use crate::dialects::set_attr;
use crate::types::{MemRefType, MemorySpace, SemaphoreType};

/// `tpu.vector_store`: stores a vector into a memref, optionally masked.
///
/// Operand groups are `value`, `memref`, `indices...` and an optional `mask`,
/// described by `operandSegmentSizes`.
#[pliron_op(name = "tpu.vector_store", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct VectorStoreOp;

impl VectorStoreOp {
    /// Stores `value` into `memref[indices...]`, overwriting it.
    pub fn new(
        ctx: &mut Context,
        value: Value,
        memref: Value,
        indices: Vec<Value>,
        mask: Option<Value>,
    ) -> Self {
        let num_indices = indices.len() as i64;
        let has_mask = i64::from(mask.is_some());
        let mut operands = vec![value, memref];
        operands.extend(indices);
        operands.extend(mask);
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], operands, vec![], 0);
        set_attr(op, ctx, &attr_names::ADD, BoolAttr::new(false));
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, 1, num_indices, has_mask]),
        );
        set_attr(op, ctx, &attr_names::STRIDES, DenseArrayAttr::i32(vec![]));
        Self { op }
    }
}

/// `tpu.iota`: an integer vector whose elements are their own index along
/// `dimensions`.
#[pliron_op(name = "tpu.iota", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct IotaOp;

impl IotaOp {
    /// Creates a `result_ty` vector counting along `dimensions`.
    pub fn new(ctx: &mut Context, result_ty: TypeHandle, dimensions: Vec<i64>) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], vec![], vec![], 0);
        set_attr(op, ctx, &attr_names::DIMENSIONS, DenseArrayAttr::i32(dimensions));
        Self { op }
    }

    /// The index vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.assume_multiple`: promises Mosaic that an `i32` is a multiple of
/// `multiple`, so that a dynamic offset can be proven tile-aligned
/// (`pl.multiple_of`).
#[pliron_op(
    name = "tpu.assume_multiple",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct AssumeMultipleOp;

impl AssumeMultipleOp {
    /// Returns `value`, known to be a multiple of `multiple`.
    pub fn new(ctx: &mut Context, value: Value, multiple: i64) -> Self {
        let ty: TypeHandle = value.get_type(ctx);
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![ty], vec![value], vec![], 0);
        set_attr(op, ctx, &attr_names::MULTIPLE, TypedIntAttr::new(multiple, i32_ty));
        Self { op }
    }

    /// The same value.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.memref_slice`: a view of `source` starting at `base_indices`
/// (`i32`), with the static shape of `result_ty`.
///
/// Operand groups: source, base indices, and one `i32` size per dynamic
/// dimension of the result.
#[pliron_op(name = "tpu.memref_slice", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct MemRefSliceOp;

impl MemRefSliceOp {
    /// Slices `source` at `base_indices`, one per dimension, to the static
    /// type `result_ty`.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        base_indices: Vec<Value>,
        result_ty: TypeHandle,
    ) -> Self {
        Self::with_dynamic_sizes(ctx, source, base_indices, vec![], result_ty)
    }

    /// Slices `source` at `base_indices`; `dynamic_sizes` give, in order, the
    /// sizes of the dimensions of `result_ty` that are
    /// [`DYNAMIC`](crate::types::DYNAMIC).
    pub fn with_dynamic_sizes(
        ctx: &mut Context,
        source: Value,
        base_indices: Vec<Value>,
        dynamic_sizes: Vec<Value>,
        result_ty: TypeHandle,
    ) -> Self {
        let num_indices = base_indices.len() as i64;
        let num_sizes = dynamic_sizes.len() as i64;
        let mut operands = vec![source];
        operands.extend(base_indices);
        operands.extend(dynamic_sizes);
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], operands, vec![], 0);
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, num_indices, num_sizes]),
        );
        Self { op }
    }

    /// The view.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.memref_squeeze`: drops size-1 dimensions of a memref.
#[pliron_op(
    name = "tpu.memref_squeeze",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct MemRefSqueezeOp;

impl MemRefSqueezeOp {
    /// Reshapes `source` to `result_ty`, which lacks some of its size-1
    /// dimensions.
    pub fn new(ctx: &mut Context, source: Value, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![source],
            vec![],
            0,
        );
        Self { op }
    }

    /// The squeezed view.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.matmul`: `acc + lhs x rhs` on the MXU.
///
/// The result has the type of `acc`; Pallas passes a zero constant as `acc`
/// and adds the previous accumulator separately.
#[pliron_op(
    name = "tpu.matmul",
    format,
    interfaces = [NOpdsInterface<3>, OneResultInterface],
    verifier = "succ"
)]
pub struct MatmulOp;

impl MatmulOp {
    /// Creates the product with the given dimension numbers.
    pub fn new(
        ctx: &mut Context,
        lhs: Value,
        rhs: Value,
        acc: Value,
        dimension_numbers: DotDimensionNumbersAttr,
    ) -> Self {
        let result_ty: TypeHandle = acc.get_type(ctx);
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![lhs, rhs, acc],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::DIMENSION_NUMBERS, dimension_numbers);
        set_attr(op, ctx, &attr_names::TRANSPOSE_LHS, BoolAttr::new(false));
        set_attr(op, ctx, &attr_names::TRANSPOSE_LHS_HINT, BoolAttr::new(false));
        set_attr(op, ctx, &attr_names::TRANSPOSE_RHS, BoolAttr::new(false));
        Self { op }
    }

    /// Sets the MXU precision; without it, Mosaic picks the default for the
    /// operand types.
    pub fn set_precision(&self, ctx: &Context, precision: ContractPrecision) {
        set_attr(self.op, ctx, &attr_names::PRECISION, ContractPrecisionAttr(precision));
    }

    /// The product.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.enqueue_dma`: starts a copy from `source` to `target` on the local
/// chip; `target_semaphore` is signaled as data lands.
///
/// Operand groups: source, source semaphore, target, target semaphore,
/// device id, core id and one more optional group, all absent but the
/// three used here.
#[pliron_op(name = "tpu.enqueue_dma", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct EnqueueDmaOp;

impl EnqueueDmaOp {
    /// Starts a local DMA.
    pub fn new(ctx: &mut Context, source: Value, target: Value, target_semaphore: Value) -> Self {
        Self::with_priority(ctx, source, target, target_semaphore, 0)
    }

    /// Starts a local DMA of the given `priority` (0 or 1).
    pub fn with_priority(
        ctx: &mut Context,
        source: Value,
        target: Value,
        target_semaphore: Value,
        priority: i32,
    ) -> Self {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![source, target, target_semaphore],
            vec![],
            0,
        );
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, 0, 1, 1, 0, 0, 0]),
        );
        set_attr(op, ctx, &attr_names::PRIORITY, TypedIntAttr::new(priority.into(), i32_ty));
        set_attr(op, ctx, &attr_names::STRICT_ORDERING, BoolAttr::new(false));
        Self { op }
    }
}

impl EnqueueDmaOp {
    /// Starts a DMA to another device (`device_id`, a logical id):
    /// `source_semaphore` counts what was sent, `target_semaphore` is
    /// signaled on the peer as data lands.
    pub fn remote(
        ctx: &mut Context,
        source: Value,
        source_semaphore: Value,
        target: Value,
        target_semaphore: Value,
        device_id: Value,
    ) -> Self {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![source, source_semaphore, target, target_semaphore, device_id],
            vec![],
            0,
        );
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, 1, 1, 1, 1, 0, 0]),
        );
        set_attr(op, ctx, &attr_names::PRIORITY, TypedIntAttr::new(0, i32_ty));
        set_attr(op, ctx, &attr_names::STRICT_ORDERING, BoolAttr::new(false));
        Self { op }
    }
}

/// `tpu.wait_dma2`: waits until the DMA `src -> dst` signaled `semaphore`.
///
/// Operand groups: semaphore, src, dst, device id, core id.
#[pliron_op(name = "tpu.wait_dma2", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct WaitDma2Op;

impl WaitDma2Op {
    /// Waits for a local DMA.
    pub fn new(ctx: &mut Context, semaphore: Value, src: Value, dst: Value) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![semaphore, src, dst],
            vec![],
            0,
        );
        set_attr(
            op,
            ctx,
            &attr_names::OPERAND_SEGMENT_SIZES,
            DenseArrayAttr::i32(vec![1, 1, 1, 0, 0]),
        );
        set_attr(op, ctx, &attr_names::STRICT_ORDERING, BoolAttr::new(false));
        Self { op }
    }
}

impl WaitDma2Op {
    /// Waits for a DMA that involves another device: `device_id` and
    /// `core_id` are the operand groups Pallas passes (all absent for a
    /// local DMA).
    pub fn remote(
        ctx: &mut Context,
        semaphore: Value,
        src: Value,
        dst: Value,
        device_id: Option<Value>,
        core_id: Option<Value>,
    ) -> Self {
        let mut operands = vec![semaphore, src, dst];
        operands.extend(device_id);
        operands.extend(core_id);
        let sizes = vec![1, 1, 1, i64::from(device_id.is_some()), i64::from(core_id.is_some())];
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], operands, vec![], 0);
        set_attr(op, ctx, &attr_names::OPERAND_SEGMENT_SIZES, DenseArrayAttr::i32(sizes));
        set_attr(op, ctx, &attr_names::STRICT_ORDERING, BoolAttr::new(false));
        Self { op }
    }
}

/// `tpu.sem_barrier`: the barrier semaphore shared by the devices of a
/// kernel that declares a collective id.
#[pliron_op(
    name = "tpu.sem_barrier",
    format,
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ"
)]
pub struct SemBarrierOp;

impl SemBarrierOp {
    /// Reads the barrier semaphore.
    pub fn new(ctx: &mut Context) -> Self {
        let elem: TypeHandle = SemaphoreType::get(ctx).into();
        let ty: TypeHandle = MemRefType::get(ctx, vec![], elem, MemorySpace::SemaphoreMem).into();
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![ty], vec![], vec![], 0);
        Self { op }
    }

    /// The semaphore.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.device_id`: the logical id of the device running the kernel, an
/// `i32`: its position in the device assignment, the id remote DMAs and
/// signals address. Pallas lowers `jax.lax.axis_index` of a mesh axis to it
/// (`(id / minor) % size`, `minor` the product of the later axes).
#[pliron_op(
    name = "tpu.device_id",
    format,
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ"
)]
pub struct DeviceIdOp;

impl DeviceIdOp {
    /// Reads the device's logical id.
    pub fn new(ctx: &mut Context) -> Self {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![i32_ty], vec![], vec![], 0);
        Self { op }
    }

    /// The id.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.transpose`: permutes the axes of a vector.
#[pliron_op(
    name = "tpu.transpose",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct TransposeOp;

impl TransposeOp {
    /// Result axis `i` is axis `permutation[i]` of `source`; `result_ty` is
    /// the permuted vector type.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        permutation: Vec<i64>,
        result_ty: TypeHandle,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![source],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::PERMUTATION, DenseArrayAttr::i64(permutation));
        Self { op }
    }

    /// The transposed vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.dynamic_rotate`: rotates a vector along one axis by an `i32`
/// amount (`pltpu.roll`).
#[pliron_op(
    name = "tpu.dynamic_rotate",
    format,
    interfaces = [NOpdsInterface<2>, OneResultInterface],
    verifier = "succ"
)]
pub struct DynamicRotateOp;

impl DynamicRotateOp {
    /// Element `i` of the result is element `i - amount` of `value` along
    /// `dimension`, cyclically.
    pub fn new(ctx: &mut Context, value: Value, amount: Value, dimension: i64) -> Self {
        let ty = value.get_type(ctx);
        let si32: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signed).into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![ty],
            vec![value, amount],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::DIMENSION, TypedIntAttr::new(dimension, si32));
        Self { op }
    }

    /// The rotated vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.dynamic_gather`: `result[..., i, ...] = source[..., indices[..., i,
/// ...], ...]` along `dimensions`.
#[pliron_op(
    name = "tpu.dynamic_gather",
    format,
    interfaces = [NOpdsInterface<2>, OneResultInterface],
    verifier = "succ"
)]
pub struct DynamicGatherOp;

impl DynamicGatherOp {
    /// Gathers from `source` along `dimensions`; the result has the shape of
    /// `indices` (an `i32` vector) and the element type of `source`.
    pub fn new(
        ctx: &mut Context,
        source: Value,
        indices: Value,
        dimensions: Vec<i64>,
        result_ty: TypeHandle,
    ) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![source, indices],
            vec![],
            0,
        );
        set_attr(op, ctx, &attr_names::DIMENSIONS, DenseArrayAttr::i32(dimensions));
        Self { op }
    }

    /// The gathered vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.concatenate`: joins vectors along `dimension` (`jnp.concatenate`,
/// `jnp.tile`).
#[pliron_op(name = "tpu.concatenate", format, interfaces = [OneResultInterface], verifier = "succ")]
pub struct ConcatenateOp;

impl ConcatenateOp {
    /// Joins `sources`, which differ only in the size of `dimension`, into a
    /// vector of type `result_ty`.
    pub fn new(
        ctx: &mut Context,
        sources: Vec<Value>,
        dimension: i64,
        result_ty: TypeHandle,
    ) -> Self {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], sources, vec![], 0);
        set_attr(op, ctx, &attr_names::DIMENSION, TypedIntAttr::new(dimension, i32_ty));
        Self { op }
    }

    /// The joined vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.bitcast`: reinterprets the bits of a vector as another element
/// type of the same width.
#[pliron_op(
    name = "tpu.bitcast",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct BitcastOp;

impl BitcastOp {
    /// Reinterprets `value` as `result_ty`.
    pub fn new(ctx: &mut Context, value: Value, result_ty: TypeHandle) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![result_ty],
            vec![value],
            vec![],
            0,
        );
        Self { op }
    }

    /// The reinterpreted vector.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.reciprocal`: `1 / x`, exact or approximate.
#[pliron_op(
    name = "tpu.reciprocal",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct ReciprocalOp;

impl ReciprocalOp {
    /// Reciprocal of `value`; `approx` trades accuracy for speed.
    pub fn new(ctx: &mut Context, value: Value, approx: bool) -> Self {
        let ty = value.get_type(ctx);
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![ty], vec![value], vec![], 0);
        set_attr(op, ctx, &attr_names::APPROX, BoolAttr::new(approx));
        set_attr(op, ctx, &attr_names::FULL_RANGE, BoolAttr::new(true));
        Self { op }
    }

    /// The reciprocal.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.region`: scopes the buffers and semaphores allocated inside it
/// (`pl.run_scoped`).
#[pliron_op(name = "tpu.region", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct RegionOp;

impl RegionOp {
    /// Creates a region with one block holding only its `tpu.yield`.
    pub fn new(ctx: &mut Context) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 1);
        let region = op.deref(ctx).get_region(0);
        let block = BasicBlock::new(ctx, None, vec![]);
        block.insert_at_front(region, ctx);
        YieldOp::new(ctx).get_operation().insert_at_back(block, ctx);
        Self { op }
    }

    /// The terminator, before which the region's operations go.
    pub fn terminator(&self, ctx: &Context) -> Ptr<Operation> {
        let region = self.op.deref(ctx).get_region(0);
        let block = region.deref(ctx).get_head();
        let tail = block.and_then(|b| b.deref(ctx).get_tail());
        tail.unwrap_or_else(|| unreachable!("tpu.region without tpu.yield"))
    }
}

/// `tpu.yield`: terminator of a `tpu.region`.
#[pliron_op(
    name = "tpu.yield",
    format,
    interfaces = [IsTerminatorInterface, NResultsInterface<0>],
    verifier = "succ"
)]
pub struct YieldOp;

impl YieldOp {
    /// Ends the region.
    pub fn new(ctx: &mut Context) -> Self {
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], vec![], vec![], 0);
        Self { op }
    }
}

/// `tpu.sem_alloc`: a semaphore (or array of them) scoped to the enclosing
/// `tpu.region`.
#[pliron_op(
    name = "tpu.sem_alloc",
    format,
    interfaces = [NOpdsInterface<0>, OneResultInterface],
    verifier = "succ"
)]
pub struct SemAllocOp;

impl SemAllocOp {
    /// Allocates semaphores of the memref type `result_ty`.
    pub fn new(ctx: &mut Context, result_ty: TypeHandle) -> Self {
        let op =
            Operation::new(ctx, Self::get_concrete_op_info(), vec![result_ty], vec![], vec![], 0);
        Self { op }
    }

    /// The semaphore memref.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}

/// `tpu.sem_signal`: adds `amount` to a regular semaphore, possibly on
/// another core or chip.
///
/// Operand groups: semaphore, amount, device id, core id and one more
/// optional group.
#[pliron_op(name = "tpu.sem_signal", format, interfaces = [NResultsInterface<0>], verifier = "succ")]
pub struct SemSignalOp;

impl SemSignalOp {
    /// Signals a semaphore of this core.
    pub fn new(ctx: &mut Context, semaphore: Value, amount: Value) -> Self {
        Self::remote(ctx, semaphore, amount, None, None)
    }

    /// Signals the semaphore of another `device_id` and/or `core_id`.
    pub fn remote(
        ctx: &mut Context,
        semaphore: Value,
        amount: Value,
        device_id: Option<Value>,
        core_id: Option<Value>,
    ) -> Self {
        let mut operands = vec![semaphore, amount];
        operands.extend(device_id);
        operands.extend(core_id);
        let sizes = vec![1, 1, i64::from(device_id.is_some()), i64::from(core_id.is_some()), 0];
        let op = Operation::new(ctx, Self::get_concrete_op_info(), vec![], operands, vec![], 0);
        set_attr(op, ctx, &attr_names::OPERAND_SEGMENT_SIZES, DenseArrayAttr::i32(sizes));
        Self { op }
    }
}

/// `tpu.sem_wait`: blocks until a regular semaphore reaches `amount`, then
/// subtracts it.
#[pliron_op(
    name = "tpu.sem_wait",
    format,
    interfaces = [NOpdsInterface<2>, NResultsInterface<0>],
    verifier = "succ"
)]
pub struct SemWaitOp;

impl SemWaitOp {
    /// Waits for `amount` on `semaphore`.
    pub fn new(ctx: &mut Context, semaphore: Value, amount: Value) -> Self {
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![],
            vec![semaphore, amount],
            vec![],
            0,
        );
        Self { op }
    }
}

/// `tpu.sem_read`: the current value of a semaphore, as an `i32`.
#[pliron_op(
    name = "tpu.sem_read",
    format,
    interfaces = [NOpdsInterface<1>, OneResultInterface],
    verifier = "succ"
)]
pub struct SemReadOp;

impl SemReadOp {
    /// Reads `semaphore`.
    pub fn new(ctx: &mut Context, semaphore: Value) -> Self {
        let i32_ty: TypeHandle = IntegerType::get(ctx, 32, Signedness::Signless).into();
        let op = Operation::new(
            ctx,
            Self::get_concrete_op_info(),
            vec![i32_ty],
            vec![semaphore],
            vec![],
            0,
        );
        Self { op }
    }

    /// The value read.
    pub fn result(&self, ctx: &Context) -> Value {
        self.op.deref(ctx).get_result(0)
    }
}
