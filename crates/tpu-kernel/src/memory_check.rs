//! Conservative validation of bounded memory operations after authoring.
//!
//! Inspecting final IR also catches low-level helpers that bypass the ordinary
//! DMA builders. Unknown memory operations and unbounded control flow fail closed.
use std::collections::HashMap;

use mosaic_ir::attr_names;
use mosaic_ir::attributes::TypedIntAttr;
use mosaic_ir::dialects::stablehlo::mlir_op_name;
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::builtin::attributes::BoolAttr;
use mosaic_ir::pliron::builtin::types::IntegerType;
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::identifier::Identifier;
use mosaic_ir::pliron::linked_list::ContainsLinkedList;
use mosaic_ir::pliron::operation::Operation;
use mosaic_ir::pliron::r#type::Typed;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{MemRefType, VectorType};

use crate::KernelError;

type Result<T> = std::result::Result<T, KernelError>;
fn fail(message: impl Into<String>) -> KernelError {
    KernelError::Memory(message.into())
}

#[derive(Clone, PartialEq, Eq)]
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
#[derive(Clone, PartialEq, Eq)]
struct Transfer {
    semaphore: Region,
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

/// The written parts of each allocation, as half-open boxes in its coordinates.
type Written = HashMap<Value, Vec<Vec<(i64, i64)>>>;

/// Most cells of the compressed grid a coverage test visits.
const COVERAGE_CELLS: usize = 1 << 20;

/// Whether `bounds` lies inside the union of `boxes`: the grid cut at every edge of every box has
/// each of its cells inside the region either in some box or outside the region.
fn covered(bounds: &[(i64, i64)], boxes: &[Vec<(i64, i64)>]) -> Result<bool> {
    let cuts: Vec<Vec<i64>> = (0..bounds.len())
        .map(|axis| {
            let (low, high) = bounds[axis];
            let mut edges = vec![low, high];
            for b in boxes {
                edges.extend(
                    [b[axis].0, b[axis].1].into_iter().filter(|e| (low..=high).contains(e)),
                );
            }
            edges.sort_unstable();
            edges.dedup();
            edges
        })
        .collect();
    let cells = cuts.iter().try_fold(1usize, |n, c| n.checked_mul(c.len() - 1));
    if cells.is_none_or(|n| n > COVERAGE_CELLS) {
        return Err(fail("initialization check exceeds its budget"));
    }
    let mut index = vec![0usize; cuts.len()];
    loop {
        let inside = boxes.iter().any(|b| {
            index
                .iter()
                .enumerate()
                .all(|(axis, &i)| b[axis].0 <= cuts[axis][i] && cuts[axis][i + 1] <= b[axis].1)
        });
        if !inside {
            return Ok(false);
        }
        let mut axis = 0;
        loop {
            if axis == index.len() {
                return Ok(true);
            }
            index[axis] += 1;
            if index[axis] + 1 < cuts[axis].len() {
                break;
            }
            index[axis] = 0;
            axis += 1;
        }
    }
}

/// What both of two sets of boxes cover.
fn intersect(a: &[Vec<(i64, i64)>], b: &[Vec<(i64, i64)>]) -> Vec<Vec<(i64, i64)>> {
    let mut out: Vec<Vec<(i64, i64)>> = Vec::new();
    for x in a {
        for y in b {
            let both: Vec<(i64, i64)> =
                x.iter().zip(y).map(|(&(a, b), &(c, d))| (a.max(c), b.min(d))).collect();
            if both.iter().all(|&(low, high)| low < high) && !out.contains(&both) {
                out.push(both);
            }
        }
    }
    out
}

/// Interprets the final IR of a kernel whose roots are `roots` (the function's arguments, in the
/// order prefetch, inputs, outputs, scratch). With `initialization` (the range of the outputs
/// among the roots), also checks that every read finds written memory and every output is written
/// whole.
pub(crate) fn verify(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    roots: &[Value],
    aliases: &[(usize, usize)],
    initialization: Option<(usize, usize)>,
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
    // Inputs and prefetch arrays are written already, and so is an output aliased to one: the
    // alias shares the input's root.
    let written = initialization.map(|(first_output, _)| {
        let mut written = Written::new();
        for (index, &value) in roots.iter().enumerate() {
            if let Some(view) = views.get(&value)
                && (index < first_output || view.root != value)
            {
                written.entry(view.root).or_insert_with(|| vec![view.bounds.clone()]);
            }
        }
        written
    });
    let mut state = State { views, known: HashMap::new(), active: Vec::new(), written };
    let mut budget = 100_000;
    execute(ctx, block, &mut state, &mut budget, 0)?;
    if !state.active.is_empty() {
        return Err(fail("DMA lease remains outstanding"));
    }
    if let (Some((first, end)), Some(written)) = (initialization, &state.written) {
        for &output in &roots[first..end] {
            let Some(view) = state.views.get(&output) else { continue };
            let boxes = written.get(&view.root).map(Vec::as_slice).unwrap_or_default();
            let whole: Vec<(i64, i64)> = view.bounds.clone();
            if !covered(&whole, boxes)? {
                return Err(fail("an output is not written whole on every path"));
            }
        }
    }
    Ok(())
}

#[derive(Clone)]
struct State {
    views: HashMap<Value, Region>,
    known: HashMap<Value, i64>,
    active: Vec<Transfer>,
    /// With the initialization check: what has been written, per allocation.
    written: Option<Written>,
}
impl State {
    fn read(&self, region: &Region) -> Result<()> {
        let Some(written) = &self.written else { return Ok(()) };
        let boxes = written.get(&region.root).map(Vec::as_slice).unwrap_or_default();
        if covered(&region.bounds, boxes)? {
            Ok(())
        } else {
            Err(fail("a read finds memory that was not written on every path"))
        }
    }
    fn write(&mut self, region: &Region) {
        if let Some(written) = &mut self.written {
            let boxes = written.entry(region.root).or_default();
            let inside = |b: &Vec<(i64, i64)>| {
                b.iter().zip(&region.bounds).all(|(&(a, c), &(d, e))| a <= d && e <= c)
            };
            if !boxes.iter().any(inside) {
                boxes.push(region.bounds.clone());
            }
        }
    }
}
fn assign(state: &mut State, value: Value, constant: Option<i64>) {
    state.known.remove(&value);
    if let Some(n) = constant {
        state.known.insert(value, n);
    }
}
/// The integer attribute `key` of `op`.
fn integer_attr(op: Ptr<Operation>, ctx: &Context, key: &Identifier) -> Option<i64> {
    op.deref(ctx)
        .attributes
        .0
        .get(key)
        .and_then(|a| a.downcast_ref::<TypedIntAttr>())
        .map(|a| a.value())
}

/// Spends one visit of the check's budget.
fn spend(budget: &mut usize) -> Result<()> {
    if *budget == 0 {
        return Err(fail("bounded control-flow check budget exhausted"));
    }
    *budget -= 1;
    Ok(())
}

// Exact bounded interpretation of index/control values; vectors remain unknown.
// It verifies each iteration but never unrolls or changes the emitted program.
fn execute(
    ctx: &Context,
    block: Ptr<BasicBlock>,
    state: &mut State,
    budget: &mut usize,
    depth: usize,
) -> Result<Vec<Option<i64>>> {
    if depth > 64 {
        return Err(fail("control-flow nesting exceeds check budget"));
    }

    for op in block.deref(ctx).iter(ctx) {
        let operation = op.deref(ctx);
        let name = mlir_op_name(op, ctx);
        let args: Vec<Value> = operation.operands().collect();
        let results: Vec<Value> = operation.results().collect();
        spend(budget)?;
        for &value in &results {
            state.known.remove(&value);
            state.views.remove(&value);
        }
        if name == "scf.yield" || name == "scf.condition" {
            return Ok(args.iter().map(|v| state.known.get(v).copied()).collect());
        }
        if name == "tpu.yield" {
            return Ok(Vec::new());
        }
        if name == "tpu.region" {
            // A scope (`run_scoped`): its allocations die with it, so no DMA
            // may still be using them when it ends.
            let body = operation
                .get_region(0)
                .deref(ctx)
                .get_head()
                .ok_or_else(|| fail("missing scope body"))?;
            let scoped: Vec<Value> = body
                .deref(ctx)
                .iter(ctx)
                .filter(|op| {
                    matches!(mlir_op_name(*op, ctx).as_str(), "memref.alloca" | "tpu.sem_alloc")
                })
                .map(|op| op.deref(ctx).get_result(0))
                .collect();
            execute(ctx, body, state, budget, depth + 1)?;
            let outlives = |r: &Region| scoped.contains(&r.root);
            if state
                .active
                .iter()
                .any(|t| outlives(&t.semaphore) || outlives(&t.read) || outlives(&t.write))
            {
                return Err(fail("DMA lease outlives the scope of its memory"));
            }
            continue;
        }
        if name == "scf.for" {
            let bounds = constants(&args[..3], &state.known)?;
            let (mut i, end, step) = (bounds[0], bounds[1], bounds[2]);
            if step <= 0 || bounds.iter().any(|n| i32::try_from(*n).is_err()) {
                return Err(fail("loop bounds require positive step and signed i32 range"));
            }
            let body = operation
                .get_region(0)
                .deref(ctx)
                .get_head()
                .ok_or_else(|| fail("missing loop body"))?;
            let mut carry: Vec<Option<i64>> =
                args[3..].iter().map(|v| state.known.get(v).copied()).collect();
            while i < end {
                spend(budget)?;
                assign(state, body.deref(ctx).get_argument(0), Some(i));
                for (n, &value) in carry.iter().enumerate() {
                    assign(state, body.deref(ctx).get_argument(n + 1), value);
                }
                carry = execute(ctx, body, state, budget, depth + 1)?;
                if carry.len() != results.len() {
                    return Err(fail("invalid loop carry"));
                }
                i = i
                    .checked_add(step)
                    .filter(|n| i32::try_from(*n).is_ok())
                    .ok_or_else(|| fail("loop induction overflow"))?;
            }
            for (&result, value) in results.iter().zip(carry) {
                assign(state, result, value);
            }
            continue;
        }
        if name == "scf.while" {
            let blocks: Vec<_> = operation
                .regions()
                .map(|r| r.deref(ctx).get_head().ok_or_else(|| fail("missing loop region")))
                .collect::<Result<_>>()?;
            let [before, after] = blocks[..] else {
                return Err(fail("expected a condition and a loop body"));
            };
            let mut carry: Vec<Option<i64>> =
                args.iter().map(|v| state.known.get(v).copied()).collect();
            loop {
                spend(budget)?;
                for (n, &value) in carry.iter().enumerate() {
                    assign(state, before.deref(ctx).get_argument(n), value);
                }
                let tested = execute(ctx, before, state, budget, depth + 1)?;
                let Some((&condition, passed)) = tested.split_first() else {
                    return Err(fail("missing loop condition"));
                };
                if passed.len() != results.len() {
                    return Err(fail("invalid loop carry"));
                }
                match condition {
                    Some(0) => {
                        carry = passed.to_vec();
                        break;
                    }
                    Some(_) => {}
                    None => return Err(fail("loop condition lacks a bounds proof")),
                }
                for (n, &value) in passed.iter().enumerate() {
                    assign(state, after.deref(ctx).get_argument(n), value);
                }
                carry = execute(ctx, after, state, budget, depth + 1)?;
                if carry.len() != results.len() {
                    return Err(fail("invalid loop carry"));
                }
            }
            for (&result, value) in results.iter().zip(carry) {
                assign(state, result, value);
            }
            continue;
        }
        if name == "scf.if" {
            let branches: Vec<_> = operation
                .regions()
                .map(|r| r.deref(ctx).get_head().ok_or_else(|| fail("missing conditional body")))
                .collect::<Result<_>>()?;
            if branches.len() != 2 {
                return Err(fail("expected two branches"));
            }
            let values = if let Some(&condition) = state.known.get(&args[0]) {
                execute(ctx, branches[usize::from(condition == 0)], state, budget, depth + 1)?
            } else {
                let mut then_state = state.clone();
                let mut else_state = state.clone();
                let lhs = execute(ctx, branches[0], &mut then_state, budget, depth + 1)?;
                let rhs = execute(ctx, branches[1], &mut else_state, budget, depth + 1)?;
                if then_state.active != else_state.active {
                    return Err(fail("conditional branches leave different DMA leases"));
                }
                state.active = then_state.active;
                if let (Some(mine), Some(a), Some(b)) =
                    (&mut state.written, &then_state.written, &else_state.written)
                {
                    for (root, boxes) in a {
                        let other = b.get(root).map(Vec::as_slice).unwrap_or_default();
                        mine.insert(*root, intersect(boxes, other));
                    }
                }
                lhs.iter().zip(rhs).map(|(&a, b)| if a == b { a } else { None }).collect()
            };
            if values.len() != results.len() {
                return Err(fail("invalid conditional yield"));
            }
            for (&result, value) in results.iter().zip(values) {
                assign(state, result, value);
            }
            continue;
        }
        if operation.regions().next().is_some() {
            return Err(fail(format!("nested operation {name} requires a control-flow proof")));
        }
        let (mut reads, mut writes): (Vec<Region>, Vec<Region>) = (Vec::new(), Vec::new());
        let State { views, known, active, written } = &mut *state;
        match name.as_str() {
            "memref.alloca" | "tpu.sem_alloc" => {
                // Scoped scratch: an allocation of its own, unwritten (again,
                // in a loop).
                let dims = shape(ctx, results[0])?;
                if let Some(written) = written {
                    written.remove(&results[0]);
                }
                views.insert(
                    results[0],
                    Region {
                        root: results[0],
                        axes: (0..dims.len()).collect(),
                        bounds: dims.iter().map(|&n| (0, n)).collect(),
                    },
                );
            }
            "arith.constant" => {
                if let Some(attr) = operation
                    .attributes
                    .0
                    .get(&attr_names::VALUE)
                    .and_then(|a| a.downcast_ref::<TypedIntAttr>())
                {
                    let ty = results[0].get_type(ctx).deref(ctx);
                    if ty.downcast_ref::<IntegerType>().is_some_and(|t| t.width() == 32)
                        && i32::try_from(attr.value()).is_ok()
                        || ty.downcast_ref::<mosaic_ir::types::IndexType>().is_some()
                    {
                        known.insert(results[0], attr.value());
                    }
                } else if let Some(attr) = operation
                    .attributes
                    .0
                    .get(&attr_names::VALUE)
                    .and_then(|a| a.downcast_ref::<BoolAttr>())
                {
                    known.insert(results[0], i64::from(bool::from(attr.clone())));
                }
            }
            "arith.addi" | "arith.subi" | "arith.muli" | "arith.remsi" | "arith.divsi"
            | "arith.andi" | "arith.ori" | "arith.xori" | "arith.shli" | "arith.shrsi"
            | "arith.maxsi" | "arith.minsi" | "arith.cmpi" => {
                if let (Some(&a), Some(&b)) = (known.get(&args[0]), known.get(&args[1])) {
                    let shift = u32::try_from(b).ok().filter(|b| *b < 32);
                    let n = match name.as_str() {
                        "arith.addi" => a.checked_add(b),
                        "arith.subi" => a.checked_sub(b),
                        "arith.muli" => a.checked_mul(b),
                        "arith.remsi" if a == i64::from(i32::MIN) && b == -1 => None,
                        "arith.remsi" => a.checked_rem(b),
                        "arith.divsi" => a.checked_div(b),
                        "arith.andi" => Some(a & b),
                        "arith.ori" => Some(a | b),
                        "arith.xori" => Some(a ^ b),
                        "arith.shli" => shift.and_then(|b| a.checked_shl(b)),
                        "arith.shrsi" => shift.map(|b| a >> b),
                        "arith.maxsi" => Some(a.max(b)),
                        "arith.minsi" => Some(a.min(b)),
                        _ => match integer_attr(op, ctx, &attr_names::PREDICATE) {
                            Some(0) => Some(i64::from(a == b)),
                            Some(1) => Some(i64::from(a != b)),
                            Some(2) => Some(i64::from(a < b)),
                            Some(3) => Some(i64::from(a <= b)),
                            Some(4) => Some(i64::from(a > b)),
                            Some(5) => Some(i64::from(a >= b)),
                            _ => None,
                        },
                    };
                    // Only signed i32 arithmetic and i1 logic are interpreted;
                    // other types stay unknown.
                    let width = args[0]
                        .get_type(ctx)
                        .deref(ctx)
                        .downcast_ref::<IntegerType>()
                        .map(|t| t.width());
                    let logic = matches!(name.as_str(), "arith.andi" | "arith.ori" | "arith.xori");
                    let n = match width {
                        Some(32) => n.filter(|n| i32::try_from(*n).is_ok()),
                        Some(1) if logic => n.filter(|n| (0..=1).contains(n)),
                        _ => None,
                    };
                    if let Some(n) = n {
                        known.insert(results[0], n);
                    }
                }
            }
            "arith.select" => {
                if let Some(&condition) = known.get(&args[0])
                    && let Some(&n) = known.get(&args[if condition != 0 { 1 } else { 2 }])
                {
                    known.insert(results[0], n);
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
                let multiple = integer_attr(op, ctx, &attr_names::MULTIPLE);
                let n = known.get(&args[0]).copied();
                match (n, multiple) {
                    (Some(n), Some(m)) if m > 0 && n.checked_rem(m) == Some(0) => {
                        known.insert(results[0], n);
                    }
                    _ => return Err(fail("alignment promise lacks a constant divisibility proof")),
                }
            }
            "tpu.memref_slice" => {
                let parent = lookup(views, args[0])?;
                let dims = shape(ctx, results[0])?;
                let offsets = constants(&args[1..], known)?;
                views.insert(results[0], parent.cut(&offsets, &dims)?);
            }
            "tpu.memref_squeeze" => {
                let mut parent = lookup(views, args[0])?;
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
                let read = lookup(views, args[0])?;
                let write = lookup(views, args[1])?;
                if read.overlaps(&write) {
                    return Err(fail("DMA source overlaps its destination"));
                }
                access(&read, false, active)?;
                access(&write, true, active)?;
                let semaphore = lookup(views, args[2])?;
                if active.iter().any(|t| t.semaphore.overlaps(&semaphore)) {
                    return Err(fail("DMA semaphore reused before wait"));
                }
                reads.push(read.clone());
                active.push(Transfer { semaphore, read, write });
            }
            "tpu.wait_dma2" => {
                if args.len() != 3 {
                    return Err(fail("remote wait is outside checked subset"));
                }
                let semaphore = lookup(views, args[0])?;
                let read = lookup(views, args[1])?;
                let write = lookup(views, args[2])?;
                let index = active
                    .iter()
                    .position(|t| t.semaphore == semaphore && t.read == read && t.write == write)
                    .ok_or_else(|| fail("wait does not match an outstanding DMA"))?;
                // The destination holds the data from the wait on.
                writes.push(active.remove(index).write);
            }
            "vector.load" | "tpu.vector_store" | "memref.load" | "memref.store" => {
                let write = matches!(name.as_str(), "tpu.vector_store" | "memref.store");
                let mem = usize::from(write);
                let parent = lookup(views, args[mem])?;
                let rank = parent.axes.len();
                let offsets = constants(&args[mem + 1..mem + 1 + rank], known)?;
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
                let region = parent.cut(&offsets, &dims)?;
                access(&region, write, active)?;
                // A masked vector store (an operand past the indices) writes some elements only.
                let masked = name == "tpu.vector_store" && args.len() > mem + 1 + rank;
                if !write {
                    reads.push(region);
                } else if !masked {
                    writes.push(region);
                }
            }
            _ => {
                // Register-only computations cannot touch allocations. Fail closed
                // on new dialects, pointer operands/results, semaphores and regions.
                let register_op = name.starts_with("arith.")
                    || name.starts_with("math.")
                    || name.starts_with("vector.")
                    || matches!(name.as_str(), "tpu.matmul" | "tpu.iota" | "tpu.transpose");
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
        for region in &reads {
            state.read(region)?;
        }
        for region in &writes {
            state.write(region);
        }
    }
    Ok(Vec::new())
}
