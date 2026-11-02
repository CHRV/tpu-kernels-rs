//! Serialization of `mosaic-ir` modules into the format libtpu accepts.
//!
//! Mosaic's serde pass (`xla/mosaic/dialect/tpu/transforms/serde.cc`) does
//! two things, which [`export`] reproduces without MLIR:
//!
//! 1. it sets `stable_mosaic.version = N : i64` on the module, and
//! 2. it renames every operation but the module to `stable_mosaic.<name>`,
//!    which makes them unregistered, so MLIR prints them in generic form.
//!
//! The result is MLIR text in generic form. libtpu parses it directly (it does
//! not require bytecode) and upgrades older versions itself, so emitting a
//! version at or below the one of the installed libtpu is enough.

use std::collections::HashMap;
use std::fmt::Write as _;

use mosaic_ir::attr_names::mlir_attr_name;
use mosaic_ir::dialects::stablehlo::{HLO_OP_NAME_KEY, mlir_op_name};
use mosaic_ir::pliron::basic_block::BasicBlock;
use mosaic_ir::pliron::builtin::ops::ModuleOp;
use mosaic_ir::pliron::context::{Context, Ptr};
use mosaic_ir::pliron::linked_list::ContainsLinkedList;
use mosaic_ir::pliron::op::Op;
use mosaic_ir::pliron::operation::Operation;
use mosaic_ir::pliron::region::Region;
use mosaic_ir::pliron::r#type::Typed;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::syntax::{SyntaxError, attr_syntax, type_list_syntax, type_syntax};

/// Prefix the serde pass adds to every op name.
pub const MANGLING_PREFIX: &str = "stable_mosaic.";

/// Version JAX 0.11.2 emits with libtpu 0.0.50 (see `reference/README.md`).
pub const DEFAULT_VERSION: i64 = 17;

/// Export options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExportOptions {
    /// Value of `stable_mosaic.version`. Must not exceed the highest version
    /// supported by the libtpu that will run the kernel.
    pub version: i64,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self { version: DEFAULT_VERSION }
    }
}

/// Errors raised while exporting.
#[derive(Debug, thiserror::Error)]
pub enum ExportError {
    /// A type or attribute has no MLIR spelling.
    #[error(transparent)]
    Syntax(#[from] SyntaxError),
    /// An operand is not defined inside the exported module.
    #[error("operation `{0}` uses a value defined outside the module")]
    UndefinedValue(String),
}

/// Serializes `module` as Mosaic expects it in `tpu_custom_call`.
pub fn export(
    ctx: &Context,
    module: &ModuleOp,
    options: ExportOptions,
) -> Result<String, ExportError> {
    let module_op = module.get_operation();
    let mut printer = Printer { ctx, out: String::new(), names: number_values(ctx, module_op) };
    printer.out.push_str("\"builtin.module\"() ({\n");
    for region in module_op.deref(ctx).regions() {
        for block in region.deref(ctx).iter(ctx) {
            for op in block.deref(ctx).iter(ctx) {
                printer.print_op(op, 1)?;
            }
        }
    }
    let _ = writeln!(
        printer.out,
        "}}) {{stable_mosaic.version = {} : i64}} : () -> ()",
        options.version
    );
    Ok(printer.out)
}

/// Names every value of `top` like MLIR's printer (`SSANameState`) does for
/// unregistered operations, which are never isolated from above:
///
/// * one counter for the whole module, `%argN` for entry block arguments and
///   `%N` for op results (one number per op, `%N#i` for its i-th result);
/// * regions are visited from a stack: a region numbers all its blocks, then
///   pushes the regions of its ops in order, so the last nested region is
///   numbered first.
fn number_values(ctx: &Context, top: Ptr<Operation>) -> HashMap<Value, String> {
    let mut names = HashMap::new();
    let mut next_arg = 0usize;
    let mut next_value = 0usize;
    let mut stack: Vec<Ptr<Region>> = top.deref(ctx).regions().collect();
    while let Some(region) = stack.pop() {
        let blocks: Vec<Ptr<BasicBlock>> = region.deref(ctx).iter(ctx).collect();
        for (index, block) in blocks.iter().enumerate() {
            for argument in block.deref(ctx).arguments() {
                let name = if index == 0 {
                    next_arg += 1;
                    format!("%arg{}", next_arg - 1)
                } else {
                    next_value += 1;
                    format!("%{}", next_value - 1)
                };
                names.insert(argument, name);
            }
            for op in block.deref(ctx).iter(ctx) {
                let results: Vec<Value> = op.deref(ctx).results().collect();
                match results.as_slice() {
                    [] => continue,
                    [single] => {
                        names.insert(*single, format!("%{next_value}"));
                    }
                    many => {
                        for (i, result) in many.iter().enumerate() {
                            names.insert(*result, format!("%{next_value}#{i}"));
                        }
                    }
                }
                next_value += 1;
            }
        }
        for block in blocks {
            for op in block.deref(ctx).iter(ctx) {
                stack.extend(op.deref(ctx).regions());
            }
        }
    }
    names
}

struct Printer<'a> {
    ctx: &'a Context,
    out: String,
    names: HashMap<Value, String>,
}

impl Printer<'_> {
    fn indent(&mut self, level: usize) {
        for _ in 0..level {
            self.out.push_str("  ");
        }
    }

    fn name(&self, value: &Value, op_name: &str) -> Result<String, ExportError> {
        self.names
            .get(value)
            .cloned()
            .ok_or_else(|| ExportError::UndefinedValue(op_name.to_owned()))
    }

    fn print_op(&mut self, op: Ptr<Operation>, level: usize) -> Result<(), ExportError> {
        let ctx = self.ctx;
        // Spliced StableHLO ops carry their name (`stablehlo.add`).
        let name = mlir_op_name(op, ctx);

        let operation = op.deref(ctx);
        let operands: Vec<Value> = operation.operands().collect();
        let results: Vec<Value> = operation.results().collect();
        let regions: Vec<Ptr<Region>> = operation.regions().collect();
        let mut attributes: Vec<(String, String)> = Vec::new();
        for (key, attr) in operation.attributes.0.iter() {
            let key = key.to_string();
            // pliron bookkeeping (symbol names, given names...) is not MLIR,
            // nor is the name a spliced op carries.
            if key.starts_with("builtin_") || key == HLO_OP_NAME_KEY {
                continue;
            }
            attributes.push((mlir_attr_name(&key), attr_syntax(&**attr, ctx)?));
        }
        drop(operation);
        // MLIR keeps attribute dictionaries sorted by name.
        attributes.sort();

        let operand_names =
            operands.iter().map(|v| self.name(v, &name)).collect::<Result<Vec<_>, _>>()?;

        self.indent(level);
        match results.as_slice() {
            [] => {}
            [single] => {
                let result = self.name(single, &name)?;
                let _ = write!(self.out, "{result} = ");
            }
            [first, ..] => {
                let first = self.name(first, &name)?;
                let group = first.split('#').next().unwrap_or(&first).to_owned();
                let _ = write!(self.out, "{group}:{} = ", results.len());
            }
        }
        let _ = write!(self.out, "\"{MANGLING_PREFIX}{name}\"({})", operand_names.join(", "));

        if !regions.is_empty() {
            self.out.push_str(" (");
            for (i, region) in regions.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.print_region(*region, level)?;
            }
            self.out.push(')');
        }

        if !attributes.is_empty() {
            let entries: Vec<String> =
                attributes.iter().map(|(k, v)| format!("{k} = {v}")).collect();
            let _ = write!(self.out, " {{{}}}", entries.join(", "));
        }

        let operand_types = type_list_syntax(operands.iter().map(|v| v.get_type(ctx)), ctx)?;
        let result_types: Result<Vec<String>, SyntaxError> =
            results.iter().map(|v| type_syntax(v.get_type(ctx), ctx)).collect();
        let result_types = match result_types?.as_slice() {
            [single] if !single.starts_with('(') => single.clone(),
            many => format!("({})", many.join(", ")),
        };
        let _ = writeln!(self.out, " : ({operand_types}) -> {result_types}");
        Ok(())
    }

    fn print_region(&mut self, region: Ptr<Region>, level: usize) -> Result<(), ExportError> {
        let ctx = self.ctx;
        self.out.push_str("{\n");
        let blocks: Vec<Ptr<BasicBlock>> = region.deref(ctx).iter(ctx).collect();
        for (index, block) in blocks.iter().enumerate() {
            self.print_block(*block, index, level)?;
        }
        self.indent(level);
        self.out.push('}');
        Ok(())
    }

    fn print_block(
        &mut self,
        block: Ptr<BasicBlock>,
        index: usize,
        level: usize,
    ) -> Result<(), ExportError> {
        let ctx = self.ctx;
        let arguments: Vec<Value> = block.deref(ctx).arguments().collect();
        // MLIR omits the label of an entry block without arguments.
        if index > 0 || !arguments.is_empty() {
            let mut declared = Vec::with_capacity(arguments.len());
            for argument in &arguments {
                let name = self.name(argument, "block argument")?;
                declared.push(format!("{name}: {}", type_syntax(argument.get_type(ctx), ctx)?));
            }
            self.indent(level);
            if arguments.is_empty() {
                let _ = writeln!(self.out, "^bb{index}:");
            } else {
                let _ = writeln!(self.out, "^bb{index}({}):", declared.join(", "));
            }
        }
        let ops: Vec<Ptr<Operation>> = block.deref(ctx).iter(ctx).collect();
        for op in ops {
            self.print_op(op, level + 1)?;
        }
        Ok(())
    }
}
