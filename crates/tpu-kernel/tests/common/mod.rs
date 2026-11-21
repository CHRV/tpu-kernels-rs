//! Inspection of built kernels, standing in for Kiln's FileCheck patterns:
//! the ops of a kernel in order, their nesting, result types and attribute
//! names.
#![allow(dead_code)]

use mosaic_ir::dialects::stablehlo::mlir_op_name;
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::linked_list::ContainsLinkedList;
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::operation::Operation;
use mosaic_ir::pliron::region::Region;
use mosaic_ir::pliron::r#type::{TypeHandle, Typed};
use mosaic_ir::syntax::{attr_syntax, type_syntax};
use mosaic_ir::types::MemRefType;
use tpu_kernel::Kernel;

/// Every op of the module in pre-order, `}` closing each region.
pub fn op_names(kernel: &Kernel) -> Vec<String> {
    let ctx = kernel.context();
    let mut names = Vec::new();
    walk(ctx, kernel.module().get_operation(), &mut |item| {
        names.push(match item {
            Item::Op(op) => mlir_op_name(op, ctx),
            Item::End => "}".to_owned(),
        })
    });
    names
}

/// The ops of the module named `name`, in pre-order.
pub fn ops_named(kernel: &Kernel, name: &str) -> Vec<Ptr<Operation>> {
    let ctx = kernel.context();
    let mut found = Vec::new();
    walk(ctx, kernel.module().get_operation(), &mut |item| {
        if let Item::Op(op) = item
            && mlir_op_name(op, ctx) == name
        {
            found.push(op);
        }
    });
    found
}

/// Shape of the memref each `memref.alloca` allocates.
pub fn alloca_shapes(kernel: &Kernel) -> Vec<Vec<i64>> {
    let ctx = kernel.context();
    ops_named(kernel, "memref.alloca")
        .into_iter()
        .map(|op| {
            let ty = op.deref(ctx).get_result(0).get_type(ctx);
            let ty = ty.deref(ctx);
            ty.downcast_ref::<MemRefType>().map(|m| m.shape().to_vec()).unwrap_or_default()
        })
        .collect()
}

/// Attribute names of the kernel function (the first `func.func`).
pub fn kernel_attributes(kernel: &Kernel) -> Vec<String> {
    let ctx = kernel.context();
    let Some(func) = ops_named(kernel, "func.func").first().copied() else {
        return Vec::new();
    };
    let operation = func.deref(ctx);
    operation.attributes.0.keys().map(|key| key.to_string()).collect()
}

/// For each `tpu.vector_store`, the kernel argument it stores into (grid
/// indices count), if it stores into one.
pub fn store_targets(kernel: &Kernel) -> Vec<Option<usize>> {
    let ctx = kernel.context();
    let Some(func) = ops_named(kernel, "func.func").first().copied() else {
        return Vec::new();
    };
    let Some(region) = func.deref(ctx).regions().next() else {
        return Vec::new();
    };
    let Some(entry) = region.deref(ctx).iter(ctx).next() else {
        return Vec::new();
    };
    let arguments: Vec<_> = entry.deref(ctx).arguments().collect();
    ops_named(kernel, "tpu.vector_store")
        .into_iter()
        .map(|store| {
            let target = store.deref(ctx).get_operand(1);
            arguments.iter().position(|argument| *argument == target)
        })
        .collect()
}

/// The MLIR result types of each op named `name`, in pre-order.
pub fn result_types(kernel: &Kernel, name: &str) -> Vec<Vec<String>> {
    let ctx = kernel.context();
    ops_named(kernel, name)
        .into_iter()
        .map(|op| {
            let op = op.deref(ctx);
            (0..op.get_num_results())
                .map(|i| spelled(ctx, op.get_result(i).get_type(ctx)))
                .collect()
        })
        .collect()
}

/// The MLIR types of the kernel function's arguments.
pub fn argument_types(kernel: &Kernel) -> Vec<String> {
    let ctx = kernel.context();
    let Some(func) = ops_named(kernel, "func.func").first().copied() else {
        return Vec::new();
    };
    let Some(region) = func.deref(ctx).regions().next() else {
        return Vec::new();
    };
    let Some(entry) = region.deref(ctx).iter(ctx).next() else {
        return Vec::new();
    };
    entry.deref(ctx).arguments().map(|argument| spelled(ctx, argument.get_type(ctx))).collect()
}

/// The MLIR spelling of the kernel function's attribute `key`.
pub fn kernel_attribute(kernel: &Kernel, key: &str) -> Option<String> {
    let ctx = kernel.context();
    let func = ops_named(kernel, "func.func").first().copied()?;
    let operation = func.deref(ctx);
    let (_, attr) = operation.attributes.0.iter().find(|(name, _)| name.to_string() == key)?;
    attr_syntax(&**attr, ctx).ok()
}

fn spelled(ctx: &Context, ty: TypeHandle) -> String {
    type_syntax(ty, ctx).unwrap_or_else(|e| e.to_string())
}

/// Asserts that `expected` occurs in `names` in this order, other names
/// possibly in between (FileCheck's `CHECK` lines).
pub fn assert_in_order(names: &[String], expected: &[&str]) {
    let mut rest = names.iter();
    for want in expected {
        assert!(
            rest.any(|name| name == want),
            "`{want}` missing (in order {expected:?}) from:\n{}",
            names.join("\n")
        );
    }
}

/// How many times `name` occurs.
pub fn count(names: &[String], name: &str) -> usize {
    names.iter().filter(|n| *n == name).count()
}

enum Item {
    Op(Ptr<Operation>),
    End,
}

fn walk(ctx: &Context, op: Ptr<Operation>, visit: &mut dyn FnMut(Item)) {
    visit(Item::Op(op));
    let regions: Vec<Ptr<Region>> = op.deref(ctx).regions().collect();
    for region in regions {
        let blocks: Vec<Ptr<BasicBlock>> = region.deref(ctx).iter(ctx).collect();
        for block in blocks {
            let ops: Vec<Ptr<Operation>> = block.deref(ctx).iter(ctx).collect();
            for inner in ops {
                walk(ctx, inner, visit);
            }
        }
        visit(Item::End);
    }
}
