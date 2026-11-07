//! Candidate Lean certificates for actual emitted Mosaic, not just builder IR.
//!
//! Restricted to one straight-line entry over same-shaped f32 VMEM arrays,
//! with pure nonrecursive helpers selected through `module::entry`,
//! whole loads/stores and binary + - * /. Source extraction uses a separate syn
//! traversal, not the macro's lowering. This parser is still trusted. The Lean
//! certificate must be checked before calling the artifact validated.
use std::collections::HashMap;

use syn::{Expr, FnArg, GenericArgument, Item, Pat, PathArguments, Stmt, Type};

mod lean;
pub use lean::{CheckError, LeanChecker};

/// An unsupported source or target artifact.
#[derive(Debug, thiserror::Error)]
#[error("translation certificate: {0}")]
pub struct Error(String);
type Result<T> = std::result::Result<T, Error>;
fn error(message: impl Into<String>) -> Error {
    Error(message.into())
}

#[derive(Clone)]
enum Expression {
    Input(usize),
    Binary(&'static str, Box<Self>, Box<Self>),
    Call(usize, Vec<Self>),
}
impl Expression {
    fn lean(&self) -> String {
        match self {
            Self::Input(i) => format!("(.input {i})"),
            Self::Binary(op, a, b) => format!("(.binary .{op} {} {})", a.lean(), b.lean()),
            Self::Call(i, args) => format!(
                "(.call {i} [{}])",
                args.iter().map(Self::lean).collect::<Vec<_>>().join(", ")
            ),
        }
    }
}
struct Signature {
    name: String,
    rows: i64,
    cols: i64,
    inputs: usize,
    outputs: usize,
}
struct Source {
    signature: Signature,
    trace: Vec<(usize, Expression)>,
    functions: Vec<(usize, Expression)>,
}

fn ident(expr: &Expr) -> Result<String> {
    if let Expr::Path(p) = expr
        && p.qself.is_none()
        && let Some(id) = p.path.get_ident()
    {
        return Ok(id.to_string());
    }
    Err(error("expected a simple identifier"))
}
fn expression(
    expr: &Expr,
    inputs: &HashMap<String, usize>,
    locals: &HashMap<String, Expression>,
    helpers: &HashMap<String, (usize, usize)>,
) -> Result<Expression> {
    match expr {
        Expr::Paren(p) if p.attrs.is_empty() => expression(&p.expr, inputs, locals, helpers),
        Expr::Path(p) if p.attrs.is_empty() => {
            locals.get(&ident(expr)?).cloned().ok_or_else(|| error("unknown tile"))
        }
        Expr::Call(c) if c.attrs.is_empty() && ident(&c.func)? == "load" && c.args.len() == 1 => {
            let name = ident(&c.args[0])?;
            inputs
                .get(&name)
                .copied()
                .map(Expression::Input)
                .ok_or_else(|| error("load must name an input"))
        }
        Expr::Binary(b) if b.attrs.is_empty() => {
            let op = match b.op {
                syn::BinOp::Add(_) => "add",
                syn::BinOp::Sub(_) => "sub",
                syn::BinOp::Mul(_) => "mul",
                syn::BinOp::Div(_) => "div",
                _ => return Err(error("unsupported arithmetic")),
            };
            Ok(Expression::Binary(
                op,
                Box::new(expression(&b.left, inputs, locals, helpers)?),
                Box::new(expression(&b.right, inputs, locals, helpers)?),
            ))
        }
        Expr::Call(call) if call.attrs.is_empty() => {
            let name = ident(&call.func)?;
            let &(index, arity) = helpers
                .get(&name)
                .ok_or_else(|| error("unknown helper or unsupported operation"))?;
            if call.args.len() != arity {
                return Err(error("helper arity mismatch"));
            }
            Ok(Expression::Call(
                index,
                call.args
                    .iter()
                    .map(|a| expression(a, inputs, locals, helpers))
                    .collect::<Result<_>>()?,
            ))
        }
        _ => Err(error("source outside certificate subset (only load, + - * / and tile bindings)")),
    }
}
fn source(text: &str, name: &str) -> Result<Source> {
    let file = syn::parse_file(text).map_err(|e| error(e.to_string()))?;
    let path: Vec<_> = name.split("::").collect();
    let mut items = &file.items;
    for module in &path[..path.len() - 1] {
        let mut matching = items.iter().filter_map(|i| match i {
            Item::Mod(m) if m.ident == module => Some(m),
            _ => None,
        });
        let module = matching.next().ok_or_else(|| error("source module not found"))?;
        if matching.next().is_some() {
            return Err(error("ambiguous source module"));
        }
        items = &module.content.as_ref().ok_or_else(|| error("module must be inline"))?.1;
    }
    let entry_name = path[path.len() - 1];
    let helper_functions: Vec<_> = if path.len() > 1 {
        items
            .iter()
            .filter_map(|i| match i {
                Item::Fn(f) if f.attrs.is_empty() => Some(f),
                _ => None,
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut helpers = HashMap::new();
    for (index, f) in helper_functions.iter().enumerate() {
        if helpers.insert(f.sig.ident.to_string(), (index, f.sig.inputs.len())).is_some() {
            return Err(error("duplicate helper"));
        }
    }
    let mut matches = items.iter().filter_map(|i| match i {
        Item::Fn(f) if f.sig.ident == entry_name => Some(f),
        _ => None,
    });
    let function = matches.next().ok_or_else(|| error("source function not found"))?;
    if matches.next().is_some() {
        return Err(error("ambiguous source function"));
    }
    let sig = &function.sig;
    if sig.asyncness.is_some()
        || sig.constness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || !matches!(sig.output, syn::ReturnType::Default)
    {
        return Err(error("unsupported function signature"));
    }
    for attr in &function.attrs {
        if !attr.path().is_ident("kernel")
            && !attr.path().is_ident("doc")
            && !attr.path().is_ident("entry")
        {
            return Err(error("unsupported function attribute"));
        }
    }
    let (mut inputs, mut outputs) = (HashMap::new(), HashMap::new());
    let mut dimensions = None;
    for arg in &sig.inputs {
        let FnArg::Typed(arg) = arg else {
            return Err(error("unsupported parameter"));
        };
        if !arg.attrs.is_empty() {
            return Err(error("parameter attributes unsupported"));
        }
        let Pat::Ident(pat) = &*arg.pat else {
            return Err(error("parameter must be a name"));
        };
        if pat.by_ref.is_some() || pat.mutability.is_some() || pat.subpat.is_some() {
            return Err(error("unsupported parameter pattern"));
        }
        let Type::Path(ty) = &*arg.ty else {
            return Err(error("parameter must be Input or Output"));
        };
        if ty.qself.is_some() || ty.path.segments.len() != 1 {
            return Err(error("unsupported parameter type"));
        }
        let seg = &ty.path.segments[0];
        let PathArguments::AngleBracketed(args) = &seg.arguments else {
            return Err(error("missing dimensions"));
        };
        if args.args.len() != 2 {
            return Err(error("expected two dimensions"));
        }
        let mut dims = Vec::new();
        for d in &args.args {
            let GenericArgument::Const(Expr::Lit(lit)) = d else {
                return Err(error("dimensions must be literals"));
            };
            let syn::Lit::Int(n) = &lit.lit else {
                return Err(error("dimensions must be integers"));
            };
            let n: i64 = n.base10_parse().map_err(|e| error(e.to_string()))?;
            if n <= 0 {
                return Err(error("nonpositive dimension"));
            }
            dims.push(n);
        }
        let dims = (dims[0], dims[1]);
        if dimensions.is_some_and(|d| d != dims) {
            return Err(error("certificate requires same-shaped arrays"));
        }
        dimensions = Some(dims);
        let name = pat.ident.to_string();
        if inputs.contains_key(&name) || outputs.contains_key(&name) {
            return Err(error("duplicate parameter"));
        }
        match seg.ident.to_string().as_str() {
            "Input" => {
                inputs.insert(name, inputs.len());
            }
            "Output" => {
                outputs.insert(name, outputs.len());
            }
            _ => return Err(error("parameter must be Input or Output")),
        }
    }
    let (rows, cols) = dimensions.ok_or_else(|| error("no parameters"))?;
    let mut locals = HashMap::new();
    let mut trace = Vec::new();
    for statement in &function.block.stmts {
        match statement {
            Stmt::Local(local) if local.attrs.is_empty() => {
                let Pat::Ident(pat) = &local.pat else {
                    return Err(error("unsupported binding"));
                };
                if pat.mutability.is_some() || pat.by_ref.is_some() || pat.subpat.is_some() {
                    return Err(error("unsupported binding"));
                }
                let init = local.init.as_ref().ok_or_else(|| error("missing initializer"))?;
                if init.diverge.is_some() {
                    return Err(error("let else unsupported"));
                }
                let value = expression(&init.expr, &inputs, &locals, &helpers)?;
                let name = pat.ident.to_string();
                if inputs.contains_key(&name)
                    || outputs.contains_key(&name)
                    || locals.contains_key(&name)
                {
                    return Err(error("rebinding unsupported"));
                }
                locals.insert(name, value);
            }
            Stmt::Expr(Expr::Call(call), Some(_))
                if call.attrs.is_empty()
                    && ident(&call.func)? == "store"
                    && call.args.len() == 2 =>
            {
                let name = ident(&call.args[0])?;
                let out = outputs
                    .get(&name)
                    .copied()
                    .ok_or_else(|| error("store must name an output"))?;
                trace.push((out, expression(&call.args[1], &inputs, &locals, &helpers)?));
            }
            _ => return Err(error("unsupported source statement")),
        }
    }
    if inputs.is_empty()
        || outputs.is_empty()
        || (0..outputs.len()).any(|i| !trace.iter().any(|(j, _)| *j == i))
    {
        return Err(error("inputs and initialized outputs required"));
    }
    let functions = helper_functions
        .iter()
        .map(|f| helper(f, (rows, cols), &helpers))
        .collect::<Result<Vec<_>>>()?;
    Ok(Source {
        signature: Signature {
            name: entry_name.into(),
            rows,
            cols,
            inputs: inputs.len(),
            outputs: outputs.len(),
        },
        trace,
        functions,
    })
}

fn helper(
    f: &syn::ItemFn,
    dims: (i64, i64),
    helpers: &HashMap<String, (usize, usize)>,
) -> Result<(usize, Expression)> {
    let sig = &f.sig;
    if !matches!(f.vis, syn::Visibility::Inherited)
        || sig.asyncness.is_some()
        || sig.constness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
    {
        return Err(error("unsupported helper signature"));
    }
    let check_type = |ty: &Type| -> Result<()> {
        let Type::Path(path) = ty else {
            return Err(error("helper requires Tile<R,C>"));
        };
        if path.qself.is_some()
            || path.path.segments.len() != 1
            || path.path.segments[0].ident != "Tile"
        {
            return Err(error("helper requires Tile<R,C>"));
        }
        let PathArguments::AngleBracketed(args) = &path.path.segments[0].arguments else {
            return Err(error("helper requires dimensions"));
        };
        let mut values = Vec::new();
        for arg in &args.args {
            let GenericArgument::Const(Expr::Lit(lit)) = arg else {
                return Err(error("helper dimensions must be literals"));
            };
            let syn::Lit::Int(value) = &lit.lit else {
                return Err(error("helper dimensions must be integers"));
            };
            values.push(value.base10_parse::<i64>().map_err(|e| error(e.to_string()))?);
        }
        if values != [dims.0, dims.1] {
            return Err(error("certificate requires homogeneous helper shapes"));
        }
        Ok(())
    };
    let syn::ReturnType::Type(_, ty) = &sig.output else {
        return Err(error("helper requires a tile return"));
    };
    check_type(ty)?;
    let mut locals = HashMap::new();
    for (i, arg) in sig.inputs.iter().enumerate() {
        let FnArg::Typed(arg) = arg else {
            return Err(error("helper parameter unsupported"));
        };
        if !arg.attrs.is_empty() {
            return Err(error("helper attributes unsupported"));
        }
        check_type(&arg.ty)?;
        let Pat::Ident(pat) = &*arg.pat else {
            return Err(error("helper parameter must be a name"));
        };
        if pat.mutability.is_some()
            || pat.by_ref.is_some()
            || pat.subpat.is_some()
            || locals.insert(pat.ident.to_string(), Expression::Input(i)).is_some()
        {
            return Err(error("invalid helper binding"));
        }
    }
    let inputs = HashMap::new();
    for (i, statement) in f.block.stmts.iter().enumerate() {
        match statement {
            Stmt::Local(local) if local.attrs.is_empty() => {
                let Pat::Ident(pat) = &local.pat else {
                    return Err(error("unsupported helper binding"));
                };
                if pat.mutability.is_some() || pat.by_ref.is_some() || pat.subpat.is_some() {
                    return Err(error("unsupported helper binding"));
                }
                let init =
                    local.init.as_ref().ok_or_else(|| error("missing helper initializer"))?;
                if init.diverge.is_some() {
                    return Err(error("helper let else unsupported"));
                }
                let value = expression(&init.expr, &inputs, &locals, helpers)?;
                if locals.insert(pat.ident.to_string(), value).is_some() {
                    return Err(error("helper rebinding unsupported"));
                }
            }
            Stmt::Expr(expr, None) if i + 1 == f.block.stmts.len() => {
                return Ok((sig.inputs.len(), expression(expr, &inputs, &locals, helpers)?));
            }
            _ => return Err(error("helper requires immutable bindings and a tail return")),
        }
    }
    Err(error("helper return missing"))
}

fn reg(name: &str, registers: &HashMap<String, usize>) -> Result<usize> {
    registers.get(name).copied().ok_or_else(|| error(format!("undefined SSA register {name}")))
}
fn arg(name: &str) -> Result<usize> {
    name.strip_prefix("%arg")
        .ok_or_else(|| error("expected function argument"))?
        .parse()
        .map_err(|_| error("bad argument index"))
}
// Decode only dataflow here. Lean independently checks the COMPLETE text against
// its canonical renderer, including types, offsets, attributes and signatures.
fn target(text: &str, signature: &Signature) -> Result<Vec<String>> {
    let lines: Vec<_> = text.lines().collect();
    if lines.len() < 7 {
        return Err(error("truncated Mosaic"));
    }
    let mut registers = HashMap::new();
    let mut code = Vec::new();
    for line in &lines[3..lines.len() - 3] {
        let line = line.trim();
        if line == "%0 = \"stable_mosaic.arith.constant\"() {value = 0 : index} : () -> index"
            || line == "\"stable_mosaic.func.return\"() : () -> ()"
        {
            continue;
        }
        let (result, operation) = match line.split_once(" = ") {
            Some((lhs, rhs)) if lhs.starts_with('%') => (Some(lhs), rhs),
            _ => (None, line),
        };
        let operation = operation
            .strip_prefix("\"stable_mosaic.")
            .ok_or_else(|| error("unknown operation syntax"))?;
        let (name, tail) =
            operation.split_once('"').ok_or_else(|| error("unterminated operation"))?;
        let (args, _) = tail
            .strip_prefix('(')
            .and_then(|s| s.split_once(')'))
            .ok_or_else(|| error("bad operand syntax"))?;
        let args: Vec<_> = args.split(',').map(str::trim).collect();
        let instruction = match name {
            "vector.load" if args.len() == 3 && args[1..] == ["%0", "%0"] => {
                let i = arg(args[0])?;
                if i >= signature.inputs {
                    return Err(error("load does not name an input"));
                }
                format!(".load {i}")
            }
            "arith.addf" | "arith.subf" | "arith.mulf" | "arith.divf" if args.len() == 2 => {
                let op = match name {
                    "arith.addf" => "add",
                    "arith.subf" => "sub",
                    "arith.mulf" => "mul",
                    _ => "div",
                };
                format!(".binary .{op} {} {}", reg(args[0], &registers)?, reg(args[1], &registers)?)
            }
            "tpu.vector_store"
                if args.len() == 4 && args[2..] == ["%0", "%0"] && result.is_none() =>
            {
                let i = arg(args[1])?;
                if i < signature.inputs || i >= signature.inputs + signature.outputs {
                    return Err(error("store does not name an output"));
                }
                format!(".store {} {}", i - signature.inputs, reg(args[0], &registers)?)
            }
            _ => return Err(error(format!("operation {name} outside certificate subset"))),
        };
        if name != "tpu.vector_store" {
            let result = result.ok_or_else(|| error("missing SSA result"))?;
            if result == "%0" || registers.contains_key(result) {
                return Err(error("SSA result reused"));
            }
            registers.insert(result.into(), registers.len());
        }
        code.push(instruction);
    }
    Ok(code)
}

/// Generate proof obligations for one function and the actual Mosaic body.
///
/// This is a *candidate*, not an accepted proof. Compile it with Lean 4.35.0
/// and `formal/CompilerProof.lean` on LEAN_PATH. Success establishes the
/// parametric trace theorem and exact canonical text correspondence. Original
/// Rust extraction and the primitive MLIR semantics remain trusted boundaries.
/// Helpers are preserved as call nodes in the Lean source model; the extractor
/// does not perform their inlining. Certificates use fuel 128. Unsupported
/// operations fail closed; harmless formatting/SSA changes may
/// also cause Lean to reject. No libtpu or hardware proof is implied.
pub fn generate_certificate(rust_source: &str, function: &str, mosaic: &str) -> Result<String> {
    let source = source(rust_source, function)?;
    let code = target(mosaic, &source.signature)?;
    let s = source.signature;
    let quote = |s: &str| serde_json::to_string(s).map_err(|e| error(e.to_string()));
    let events: Vec<_> = source.trace.iter().map(|(i, e)| format!("({i}, {})", e.lean())).collect();
    let functions: Vec<_> = source
        .functions
        .iter()
        .map(|(arity, body)| format!("⟨{arity}, {}⟩", body.lean()))
        .collect();
    let lines = mosaic.split_inclusive('\n').map(quote).collect::<Result<Vec<_>>>()?;
    Ok(format!(
        "import CompilerProof\nopen CompilerProof\nset_option maxRecDepth 4096\nset_option maxHeartbeats 2000000\ndef originalRust : String := {}\ndef signature : Signature := ⟨{}, {}, {}, {}, {}⟩\ndef functions : List Function := [{}]\ndef source : Trace SourceExpr := [{}]\ndef code : List Instr := [{}]\ndef actualLines : List String := [{}]\ndef actualMosaic : String := String.join actualLines\ntheorem accepted : validateFunctions signature 128 functions source code actualLines = true := by decide\ntheorem semantics (input : Nat → α) (op : Bin → α → α → α) :\n    actualMosaic = render signature code ∧ run input op code [] = runSource 128 functions op ((List.range signature.inputs).map input) source :=\nby\n  have h := function_artifact_sound signature 128 functions source code actualLines accepted input op\n  exact ⟨congrArg String.join h.1, h.2⟩\n#print axioms semantics\n",
        quote(rust_source)?,
        quote(&s.name)?,
        s.rows,
        s.cols,
        s.inputs,
        s.outputs,
        functions.join(", "),
        events.join(", "),
        code.join(", "),
        lines.join(", ")
    ))
}
