//! Conservative validation of straight-line memory operations after authoring.
//!
//! Inspecting final IR also catches low-level helpers that bypass the ordinary
//! DMA builders. Unknown memory operations and nested regions fail closed.
use std::collections::HashMap;

use mosaic_ir::attr_names;
use mosaic_ir::attributes::TypedIntAttr;
use mosaic_ir::dialects::stablehlo::mlir_op_name;
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::linked_list::ContainsLinkedList;
use mosaic_ir::pliron::r#type::Typed;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{MemRefType, VectorType};

use crate::KernelError;

type Result<T> = std::result::Result<T, KernelError>;
fn fail(message: impl Into<String>) -> KernelError {
    KernelError::Memory(message.into())
}

#[derive(Clone)]
struct Region {
    root: Value,
    // Half-open coordinates in the original allocation, retaining squeezed axes.
    bounds: Vec<(i64, i64)>,
    axes: Vec<usize>,
}
impl Region {
    fn overlaps(&self, other: &Self) -> bool {
        self.root == other.root
            && self.bounds.iter().zip(&other.bounds).all(|(&(a, b), &(c, d))| a < d && c < b)
    }
    fn cut(&self, offsets: &[i64], shape: &[i64]) -> Result<Self> {
        if offsets.len() != self.axes.len() || shape.len() != self.axes.len() {
            return Err(fail("access rank differs from allocation view"));
        }
        let mut view = self.clone();
        for ((&axis, &offset), &size) in self.axes.iter().zip(offsets).zip(shape) {
            let (base, end) = self.bounds[axis];
            let start = base.checked_add(offset).ok_or_else(|| fail("offset overflow"))?;
            let stop = start.checked_add(size).ok_or_else(|| fail("extent overflow"))?;
            if offset < 0 || size <= 0 || stop > end {
                return Err(fail("access is outside its allocation view"));
            }
            view.bounds[axis] = (start, stop);
        }
        Ok(view)
    }
}
struct Transfer {
    semaphore: Value,
    source: Value,
    target: Value,
    read: Region,
    write: Region,
}
fn access(region: &Region, write: bool, active: &[Transfer]) -> Result<()> {
    if active.iter().any(|t| region.overlaps(&t.write) || (write && region.overlaps(&t.read))) {
        Err(fail("access conflicts with an outstanding DMA lease"))
    } else {
        Ok(())
    }
}
fn shape(ctx: &Context, value: Value) -> Result<Vec<i64>> {
    let ty = value.get_type(ctx).deref(ctx);
    let dims = ty.downcast_ref::<MemRefType>().ok_or_else(|| fail("expected a memref"))?.shape();
    let mut count = 1i64;
    for &dim in dims {
        if dim <= 0 {
            return Err(fail("dynamic or empty allocations are outside the checked subset"));
        }
        count = count.checked_mul(dim).ok_or_else(|| fail("allocation size overflow"))?;
    }
    // Conservative bound in elements, even before layout-specific byte strides.
    if count > i64::from(i32::MAX) / 8 {
        return Err(fail("allocation exceeds checked address arithmetic limit"));
    }
    Ok(dims.to_vec())
}
fn constants(values: &[Value], known: &HashMap<Value, i64>) -> Result<Vec<i64>> {
    values
        .iter()
        .map(|v| known.get(v).copied().ok_or_else(|| fail("dynamic index lacks a bounds proof")))
        .collect()
}
fn lookup(views: &HashMap<Value, Region>, value: Value) -> Result<Region> {
    views.get(&value).cloned().ok_or_else(|| fail("untracked memory view"))
}

pub(crate) fn verify(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    roots: &[Value],
    aliases: &[(usize, usize)],
) -> Result<()> {
    let mut views = HashMap::new();
    for &value in roots {
        if value.get_type(ctx).deref(ctx).downcast_ref::<MemRefType>().is_some() {
            let dims = shape(ctx, value)?;
            views.insert(
                value,
                Region {
                    root: value,
                    axes: (0..dims.len()).collect(),
                    bounds: dims.iter().map(|&n| (0, n)).collect(),
                },
            );
        }
    }
    for &(input, output) in aliases {
        let src = lookup(&views, roots[input])?;
        let dst = views.get_mut(&roots[output]).ok_or_else(|| fail("unknown alias allocation"))?;
        if src.bounds != dst.bounds {
            return Err(fail("alias layouts differ"));
        }
        dst.root = src.root;
    }
    let mut known = HashMap::new();
    let mut active: Vec<Transfer> = Vec::new();
    for op in block.deref(ctx).iter(ctx) {
        let operation = op.deref(ctx);
        let name = mlir_op_name(op, ctx);
        let args: Vec<Value> = operation.operands().collect();
        let results: Vec<Value> = operation.results().collect();
        if operation.regions().next().is_some() {
            return Err(fail(format!("nested operation {name} requires a control-flow proof")));
        }
        match name.as_str() {
            "arith.constant" => {
                if let Some(attr) = operation
                    .attributes
                    .0
                    .get(&attr_names::VALUE)
                    .and_then(|a| a.downcast_ref::<TypedIntAttr>())
                {
                    known.insert(results[0], attr.value());
                }
            }
            "arith.index_cast" => {
                // Only preserve nonnegative i32 values: no narrowing or sign-wrap proof.
                if let Some(&n) = known.get(&args[0])
                    && (0..=i64::from(i32::MAX)).contains(&n)
                {
                    known.insert(results[0], n);
                }
            }
            "tpu.assume_multiple" => {
                let multiple = operation
                    .attributes
                    .0
                    .get(&attr_names::MULTIPLE)
                    .and_then(|a| a.downcast_ref::<TypedIntAttr>())
                    .map(|a| a.value());
                let n = known.get(&args[0]).copied();
                match (n, multiple) {
                    (Some(n), Some(m)) if m > 0 && n.checked_rem(m) == Some(0) => {
                        known.insert(results[0], n);
                    }
                    _ => return Err(fail("alignment promise lacks a constant divisibility proof")),
                }
            }
            "tpu.memref_slice" => {
                let parent = lookup(&views, args[0])?;
                let dims = shape(ctx, results[0])?;
                let offsets = constants(&args[1..], &known)?;
                views.insert(results[0], parent.cut(&offsets, &dims)?);
            }
            "tpu.memref_squeeze" => {
                let mut parent = lookup(&views, args[0])?;
                let dims = shape(ctx, results[0])?;
                let mut next = 0;
                let mut axes = Vec::new();
                for &axis in &parent.axes {
                    let size = parent.bounds[axis].1 - parent.bounds[axis].0;
                    if dims.get(next) == Some(&size) {
                        axes.push(axis);
                        next += 1;
                    } else if size != 1 {
                        return Err(fail("squeeze changes allocation layout"));
                    }
                }
                if next != dims.len() {
                    return Err(fail("invalid squeeze shape"));
                }
                parent.axes = axes;
                views.insert(results[0], parent);
            }
            "tpu.enqueue_dma" => {
                if args.len() != 3 {
                    return Err(fail("remote DMA requires a peer authorization proof"));
                }
                let read = lookup(&views, args[0])?;
                let write = lookup(&views, args[1])?;
                if read.overlaps(&write) {
                    return Err(fail("DMA source overlaps its destination"));
                }
                access(&read, false, &active)?;
                access(&write, true, &active)?;
                if active.iter().any(|t| t.semaphore == args[2]) {
                    return Err(fail("DMA semaphore reused before wait"));
                }
                active.push(Transfer {
                    semaphore: args[2],
                    source: args[0],
                    target: args[1],
                    read,
                    write,
                });
            }
            "tpu.wait_dma2" => {
                if args.len() != 3 {
                    return Err(fail("remote wait is outside checked subset"));
                }
                let index = active
                    .iter()
                    .position(|t| {
                        t.semaphore == args[0] && t.source == args[1] && t.target == args[2]
                    })
                    .ok_or_else(|| fail("wait does not match an outstanding DMA"))?;
                active.remove(index);
            }
            "vector.load" | "tpu.vector_store" | "memref.load" | "memref.store" => {
                let write = matches!(name.as_str(), "tpu.vector_store" | "memref.store");
                let mem = usize::from(write);
                let parent = lookup(&views, args[mem])?;
                let rank = parent.axes.len();
                let offsets = constants(&args[mem + 1..mem + 1 + rank], &known)?;
                let dims = if name.starts_with("memref.") {
                    vec![1; rank]
                } else {
                    let value = if write { args[0] } else { results[0] };
                    let ty = value.get_type(ctx).deref(ctx);
                    ty.downcast_ref::<VectorType>()
                        .ok_or_else(|| fail("expected vector access"))?
                        .shape()
                        .to_vec()
                };
                access(&parent.cut(&offsets, &dims)?, write, &active)?;
            }
            _ => {
                // Register-only computations cannot touch allocations. Fail closed
                // on new dialects, pointer operands/results, semaphores and regions.
                let register_op = name.starts_with("arith.")
                    || name.starts_with("math.")
                    || name.starts_with("vector.")
                    || matches!(name.as_str(), "tpu.matmul" | "tpu.iota");
                if !register_op
                    || args.iter().chain(&results).any(|v| {
                        let ty = v.get_type(ctx).deref(ctx);
                        ty.downcast_ref::<MemRefType>().is_some()
                            || ty.downcast_ref::<mosaic_ir::types::SemaphoreType>().is_some()
                    })
                {
                    return Err(fail(format!("operation {name} is outside the checked subset")));
                }
            }
        }
    }
    if !active.is_empty() {
        return Err(fail("DMA lease remains outstanding"));
    }
    Ok(())
}
