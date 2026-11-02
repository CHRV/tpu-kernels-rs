//! StableHLO and CHLO spliced into a kernel body (Kiln's `SpliceStablehlo`,
//! `kiln/mlir/stablehlo_splice.cc`).
//!
//! The function `@main` of a StableHLO module is copied, op by op, into the
//! kernel at the current point. Its arguments are tiles, turned into tensors
//! by `vector.transfer_write` into a `tensor.empty`; its result is read back
//! into a tile with `vector.transfer_read`. libtpu legalizes the StableHLO
//! when the custom call says `"needs_hlo_passes": true`, which every kernel
//! holding spliced ops does ([`crate::Kernel::needs_hlo_passes`]).
//!
//! There is no MLIR parser in Rust, so the text is read here, one operation
//! per line, in generic form (`%2 = "stablehlo.add"(%0, %1) : (...) -> ...`)
//! or in the pretty forms of the ops that print without custom syntax beyond
//! a list of operands and types (elementwise ops, `convert`, `select`,
//! `chlo.broadcast_*`), plus `stablehlo.constant`, `compare`,
//! `broadcast_in_dim`, `transpose` and `iota`. As Kiln does before splicing:
//!
//! * `chlo.broadcast_*` elementwise ops are legalized to StableHLO, with an
//!   explicit `stablehlo.broadcast_in_dim` of the operands that need one, or
//!   a constant of the result's shape for a splat constant (the fold MLIR's
//!   canonicalizer does);
//! * `f64` is demoted to `f32` (the TPU has no `f64`), and conversions that
//!   become identities are dropped;
//! * ops whose result is unused are dropped.

use std::collections::HashMap;

use mosaic_ir::dialects::arith::ConstantOp;
use mosaic_ir::dialects::stablehlo::HloOp;
use mosaic_ir::dialects::tensor::{EmptyOp, TensorType};
use mosaic_ir::dialects::vector::{TransferReadOp, TransferWriteOp};
use mosaic_ir::pliron::builtin::types::{IntegerType, Signedness};
use mosaic_ir::pliron::context::Context;
use mosaic_ir::pliron::identifier::Identifier;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{VectorType, scalar_type};
use tpu_types::DType;

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::Tile;

/// The CHLO ops legalized into the StableHLO op of the same name, after
/// `chlo.broadcast_`.
const BROADCASTING: &[&str] = &[
    "add",
    "and",
    "atan2",
    "compare",
    "divide",
    "maximum",
    "minimum",
    "multiply",
    "or",
    "power",
    "remainder",
    "select",
    "shift_left",
    "shift_right_arithmetic",
    "shift_right_logical",
    "subtract",
    "xor",
];

impl KernelBuilder<'_> {
    /// Inlines the StableHLO / CHLO function `@main` of `module` (MLIR text)
    /// here, with `args` as its arguments, and returns its result (Kiln's
    /// `SpliceStablehlo`).
    ///
    /// `@main` takes one ranked tensor per tile of `args`, of the same shape
    /// and element type (`i32` for `s32` and `u32` tiles), and returns one
    /// float or signless integer tensor of rank at least 1. Nothing is
    /// recorded when the text is rejected. See the module documentation for
    /// the syntax accepted and what is legalized before splicing.
    pub fn splice_stablehlo(&mut self, module: &str, args: &[Tile]) -> Result<Tile, KernelError> {
        let function = parse_main(module)?;
        if function.args.len() != args.len() {
            return Err(invalid(format!(
                "@main takes {} arguments, got {} tiles",
                function.args.len(),
                args.len()
            )));
        }
        for (i, (declared, tile)) in function.args.iter().zip(args).enumerate() {
            let tile_ty = TensorTy { shape: self.dims(*tile), elem: tile.dtype.mlir_name().into() };
            if *declared != tile_ty {
                return Err(invalid(format!(
                    "@main argument {i} is {}, but the tile is {}",
                    declared.spelled(),
                    tile_ty.spelled()
                )));
            }
        }
        let function = legalize(function)?;
        if function.ops.is_empty() {
            return Err(invalid("@main computes nothing; skip the splice instead".into()));
        }
        let result = function.type_of(function.result).clone();
        let dtype = tile_dtype(&result)?;

        // Everything is checked before the first op is recorded.
        let ctx: &Context = &*self.ctx;
        let arg_types =
            function.args.iter().map(|ty| tensor_type(ctx, ty)).collect::<Result<Vec<_>, _>>()?;
        let mut ops = Vec::with_capacity(function.ops.len());
        for instr in &function.ops {
            let ty = tensor_type(ctx, &instr.ty)?;
            let attributes = instr
                .attributes
                .iter()
                .map(|(key, value)| Ok((attribute_key(key)?, value.clone())))
                .collect::<Result<Vec<_>, KernelError>>()?;
            ops.push((ty, attributes));
        }

        let zero = self.zero_index();
        let mut values: Vec<Value> = Vec::with_capacity(args.len() + function.ops.len());
        for (tile, (declared, &tensor_ty)) in args.iter().zip(function.args.iter().zip(&arg_types))
        {
            let empty = EmptyOp::new(self.ctx, tensor_ty);
            let empty = self.push(empty).result(self.ctx);
            let indices = vec![zero; declared.shape.len()];
            let op = TransferWriteOp::new(self.ctx, tile.value, empty, indices, tensor_ty);
            values.push(self.push(op).result(self.ctx));
        }
        for (instr, (ty, attributes)) in function.ops.iter().zip(ops) {
            let operands = instr.operands.iter().map(|&v| values[v]).collect();
            let op = HloOp::new(self.ctx, &instr.name, operands, ty, attributes);
            values.push(self.push(op).result(self.ctx));
        }
        let elem = scalar_type(self.ctx, dtype);
        let padding = if dtype.is_float() {
            ConstantOp::float(self.ctx, 0.0, elem)
        } else {
            ConstantOp::int(self.ctx, 0, elem)
        };
        let padding = self.push(padding).result(self.ctx);
        let ty: TypeHandle = VectorType::get(self.ctx, result.shape.clone(), elem).into();
        let indices = vec![zero; result.shape.len()];
        let op = TransferReadOp::new(self.ctx, values[function.result], indices, padding, ty);
        let value = self.push(op).result(self.ctx);
        Ok(Tile { value, dtype, ty })
    }
}

fn invalid(message: String) -> KernelError {
    KernelError::Stablehlo(message)
}

/// A ranked tensor type: its static shape and element type (`f32`, `i1`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct TensorTy {
    shape: Vec<i64>,
    elem: String,
}

impl TensorTy {
    /// Reads `tensor<8x128xf32>`.
    fn parse(text: &str) -> Result<Self, KernelError> {
        let text = text.trim();
        let inner = text
            .strip_prefix("tensor<")
            .and_then(|t| t.strip_suffix('>'))
            .filter(|inner| !inner.contains(','))
            .ok_or_else(|| invalid(format!("`{text}` is not a ranked tensor type")))?;
        let mut parts: Vec<&str> = inner.split('x').collect();
        let elem = parts.pop().unwrap_or_default().to_owned();
        let shape = parts
            .iter()
            .map(|d| d.parse::<i64>().ok().filter(|&d| d >= 0))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| invalid(format!("`{text}` needs a static shape")))?;
        Ok(Self { shape, elem })
    }

    fn spelled(&self) -> String {
        let dims: String = self.shape.iter().map(|d| format!("{d}x")).collect();
        format!("tensor<{dims}{}>", self.elem)
    }

    /// The type with `f64` elements demoted to `f32`.
    fn demoted(mut self) -> Self {
        if self.elem == "f64" {
            self.elem = "f32".into();
        }
        self
    }
}

/// `f64` demoted to `f32` in the types an attribute spells
/// (`dense<1.0> : tensor<4xf64>`).
fn demote_text(text: &str) -> String {
    text.replace("xf64>", "xf32>").replace("<f64>", "<f32>")
}

/// One op of the spliced function. Values are numbered: the arguments
/// first, then the result of each op.
#[derive(Clone, Debug)]
struct Instr {
    name: String,
    operands: Vec<usize>,
    attributes: Vec<(String, String)>,
    ty: TensorTy,
}

#[derive(Clone, Debug)]
struct Function {
    args: Vec<TensorTy>,
    ops: Vec<Instr>,
    result: usize,
}

impl Function {
    fn type_of(&self, value: usize) -> &TensorTy {
        match value.checked_sub(self.args.len()) {
            Some(op) => &self.ops[op].ty,
            None => &self.args[value],
        }
    }

    /// Appends `instr`; returns its value.
    fn push(&mut self, instr: Instr) -> usize {
        self.ops.push(instr);
        self.args.len() + self.ops.len() - 1
    }

    /// `chlo.<op>` as the StableHLO op it stands for, with its operands
    /// broadcast to the result's shape.
    fn push_chlo(
        &mut self,
        op: &str,
        operands: Vec<usize>,
        attributes: Vec<(String, String)>,
        ty: TensorTy,
    ) -> Result<usize, KernelError> {
        let Some(base) = op.strip_prefix("broadcast_").filter(|base| BROADCASTING.contains(base))
        else {
            return Err(invalid(format!(
                "chlo.{op} is not legalized here; only the chlo.broadcast_* elementwise ops are"
            )));
        };
        let dims = match attributes.iter().find(|(key, _)| key == "broadcast_dimensions") {
            Some((_, value)) => Some(parse_i64_array(value)?),
            None => None,
        };
        let mut broadcast = Vec::with_capacity(operands.len());
        for operand in operands {
            let from = self.type_of(operand).clone();
            if from.shape == ty.shape {
                broadcast.push(operand);
                continue;
            }
            let to = TensorTy { shape: ty.shape.clone(), elem: from.elem.clone() };
            broadcast.push(self.broadcast(operand, &from, to, dims.as_deref())?);
        }
        let attributes = attributes
            .into_iter()
            .filter(|(key, _)| key != "broadcast_dimensions")
            .map(|(key, value)| (key, value.replace("#chlo<", "#stablehlo<")))
            .collect();
        let name = format!("stablehlo.{base}");
        Ok(self.push(Instr { name, operands: broadcast, attributes, ty }))
    }

    /// `operand` (of type `from`) broadcast to `to`, along `dims` (the
    /// result dimension of each operand dimension; the trailing ones by
    /// default, as NumPy aligns shapes).
    fn broadcast(
        &mut self,
        operand: usize,
        from: &TensorTy,
        to: TensorTy,
        dims: Option<&[i64]>,
    ) -> Result<usize, KernelError> {
        if let Some(splat) = self.splat_constant(operand) {
            let value = format!("{splat} : {}", to.spelled());
            let attributes = vec![("value".to_owned(), value)];
            let name = "stablehlo.constant".to_owned();
            return Ok(self.push(Instr { name, operands: Vec::new(), attributes, ty: to }));
        }
        let (rank, out_rank) = (from.shape.len(), to.shape.len());
        let dims: Vec<i64> = match dims {
            Some(dims) => dims.to_vec(),
            None if rank <= out_rank => (out_rank - rank..out_rank).map(|d| d as i64).collect(),
            None => Vec::new(),
        };
        let fits = dims.len() == rank
            && from.shape.iter().zip(&dims).all(|(&size, &d)| {
                usize::try_from(d)
                    .ok()
                    .and_then(|d| to.shape.get(d))
                    .is_some_and(|&target| size == 1 || size == target)
            });
        if !fits {
            return Err(invalid(format!(
                "cannot broadcast {} to {} along {dims:?}",
                from.spelled(),
                to.spelled()
            )));
        }
        let attributes = vec![("broadcast_dimensions".to_owned(), i64_array(&dims))];
        let name = "stablehlo.broadcast_in_dim".to_owned();
        Ok(self.push(Instr { name, operands: vec![operand], attributes, ty: to }))
    }

    /// `dense<V>` when `value` is a `stablehlo.constant` whose elements all
    /// equal `V`.
    fn splat_constant(&self, value: usize) -> Option<String> {
        let def = self.ops.get(value.checked_sub(self.args.len())?)?;
        if def.name != "stablehlo.constant" {
            return None;
        }
        let (_, text) = def.attributes.iter().find(|(key, _)| key == "value")?;
        let dense = match top_level(text, b':').first() {
            Some(&colon) => text[..colon].trim(),
            None => text.trim(),
        };
        let inner = dense.strip_prefix("dense<")?.strip_suffix('>')?;
        (!inner.trim_start().starts_with('[') && !inner.contains('"')).then(|| dense.to_owned())
    }

    /// The function without the ops its result does not depend on.
    fn without_dead_ops(self) -> Function {
        let n = self.args.len();
        let mut live = vec![false; n + self.ops.len()];
        live[self.result] = true;
        for (i, instr) in self.ops.iter().enumerate().rev() {
            if live[n + i] {
                for &operand in &instr.operands {
                    live[operand] = true;
                }
            }
        }
        let mut renamed: Vec<usize> = (0..live.len()).collect();
        let mut out = Function { args: self.args, ops: Vec::new(), result: 0 };
        for (i, mut instr) in self.ops.into_iter().enumerate() {
            if !live[n + i] {
                continue;
            }
            for operand in &mut instr.operands {
                *operand = renamed[*operand];
            }
            renamed[n + i] = out.push(instr);
        }
        out.result = renamed[self.result];
        out
    }
}

/// Demotes `f64`, drops identity conversions, legalizes CHLO and drops dead
/// ops.
fn legalize(function: Function) -> Result<Function, KernelError> {
    let mut out = Function { args: function.args.clone(), ops: Vec::new(), result: 0 };
    let mut renamed: Vec<usize> = (0..function.args.len()).collect();
    for instr in function.ops {
        let operands: Vec<usize> = instr.operands.iter().map(|&v| renamed[v]).collect();
        let ty = instr.ty.demoted();
        let attributes: Vec<(String, String)> =
            instr.attributes.into_iter().map(|(key, value)| (key, demote_text(&value))).collect();
        if instr.name == "stablehlo.convert"
            && let [source] = operands.as_slice()
            && *out.type_of(*source) == ty
        {
            renamed.push(*source);
            continue;
        }
        let chlo = instr.name.strip_prefix("chlo.").map(str::to_owned);
        let value = match chlo {
            Some(op) => out.push_chlo(&op, operands, attributes, ty)?,
            None => out.push(Instr { name: instr.name, operands, attributes, ty }),
        };
        renamed.push(value);
    }
    out.result = renamed[function.result];
    Ok(out.without_dead_ops())
}

/// Reads the function `@main` of `module`.
fn parse_main(module: &str) -> Result<Function, KernelError> {
    let text = strip_comments(module);
    let start =
        text.find("@main(").ok_or_else(|| invalid("the module has no `func.func @main`".into()))?;
    let open = start + "@main".len();
    let close = closing(&text, open)?;
    let mut names: HashMap<String, usize> = HashMap::new();
    let mut function = Function { args: Vec::new(), ops: Vec::new(), result: 0 };
    for param in split_top(&text[open + 1..close], b',') {
        let (name, ty) = param
            .split_once(':')
            .ok_or_else(|| invalid(format!("cannot read the argument `{param}` of @main")))?;
        // Argument attributes (`{mhlo.sharding = ...}`) do not matter here.
        let ty = match top_level(ty, b'{').first() {
            Some(&brace) => &ty[..brace],
            None => ty,
        };
        names.insert(name.trim().to_owned(), function.args.len());
        function.args.push(TensorTy::parse(ty)?);
    }
    let header = &text[close + 1..];
    let body_open = top_level(header, b'{')
        .first()
        .map(|&brace| close + 1 + brace)
        .ok_or_else(|| invalid("@main has no body".into()))?;
    let body_close = closing(&text, body_open)?;
    let mut result = None;
    for line in text[body_open + 1..body_close].lines().map(str::trim).filter(|l| !l.is_empty()) {
        if result.is_some() {
            return Err(invalid("`return` must be the last operation of @main".into()));
        }
        if let Some(returned) = returned_value(line)? {
            result = Some(lookup(&names, returned)?);
            continue;
        }
        let (defined, op) = line
            .split_once('=')
            .filter(|(defined, _)| defined.trim().starts_with('%'))
            .ok_or_else(|| invalid(format!("cannot read `{line}`")))?;
        let defined = defined.trim();
        if defined.contains(':') || defined.contains(',') {
            return Err(invalid(format!("`{line}`: only ops with one result can be spliced")));
        }
        let instr = parse_op(op.trim(), &names, &function, line)?;
        let value = function.push(instr);
        names.insert(defined.to_owned(), value);
    }
    function.result = result.ok_or_else(|| invalid("@main does not return".into()))?;
    Ok(function)
}

/// The value `line` returns, when it is a `return`.
fn returned_value(line: &str) -> Result<Option<&str>, KernelError> {
    let rest = ["\"func.return\"", "func.return", "return"]
        .iter()
        .find_map(|keyword| line.strip_prefix(*keyword));
    let Some(rest) = rest else {
        return Ok(None);
    };
    let rest = rest.trim_start();
    let rest = rest.strip_prefix('(').unwrap_or(rest);
    let values = match top_level(rest, b':').first() {
        Some(&colon) => &rest[..colon],
        None => rest,
    };
    let values = values.trim().trim_end_matches(')');
    match split_top(values, b',').as_slice() {
        [single] => Ok(Some(single.trim())),
        _ => Err(invalid(format!("`{line}`: @main must return one tensor"))),
    }
}

fn lookup(names: &HashMap<String, usize>, name: &str) -> Result<usize, KernelError> {
    names.get(name.trim()).copied().ok_or_else(|| invalid(format!("`{name}` is not defined")))
}

/// Reads one op (what follows `%x = `), in generic or pretty form.
fn parse_op(
    text: &str,
    names: &HashMap<String, usize>,
    function: &Function,
    line: &str,
) -> Result<Instr, KernelError> {
    let text = without_location(text);
    let (mut instr, (declared, result)) = match text.strip_prefix('"') {
        Some(quoted) => parse_generic(quoted, names, line)?,
        None => parse_pretty(text, names, line)?,
    };
    // The types the op declares for its operands must be theirs.
    if declared.len() != instr.operands.len() {
        return Err(invalid(format!(
            "`{line}`: {} operands but {} operand types",
            instr.operands.len(),
            declared.len()
        )));
    }
    for (&operand, ty) in instr.operands.iter().zip(&declared) {
        if function.type_of(operand) != ty {
            return Err(invalid(format!(
                "`{line}`: an operand is {}, declared {}",
                function.type_of(operand).spelled(),
                ty.spelled()
            )));
        }
    }
    instr.ty = result.ok_or_else(|| invalid(format!("`{line}` has no result type")))?;
    Ok(instr)
}

/// An op being read, and its declared operand types and result type.
type Parsed = (Instr, (Vec<TensorTy>, Option<TensorTy>));

fn new_instr(name: &str) -> Instr {
    Instr {
        name: name.to_owned(),
        operands: Vec::new(),
        attributes: Vec::new(),
        ty: TensorTy { shape: Vec::new(), elem: String::new() },
    }
}

/// `"name"(%a, %b) <{props}> {attrs} : (types) -> type`, the opening quote
/// already read.
fn parse_generic(
    text: &str,
    names: &HashMap<String, usize>,
    line: &str,
) -> Result<Parsed, KernelError> {
    let (name, rest) =
        text.split_once('"').ok_or_else(|| invalid(format!("`{line}`: unterminated op name")))?;
    let mut instr = new_instr(name);
    let rest = rest.trim_start();
    if !rest.starts_with('(') {
        return Err(invalid(format!("`{line}`: expected the operands of {name}")));
    }
    let close = closing(rest, 0)?;
    for operand in split_top(&rest[1..close], b',') {
        instr.operands.push(lookup(names, operand)?);
    }
    let mut rest = rest[close + 1..].trim_start();
    if rest.starts_with("<{") {
        let close = closing(rest, 0)?;
        instr.attributes.extend(parse_dict(&rest[1..close])?);
        rest = rest[close + 1..].trim_start();
    }
    if rest.starts_with('{') {
        let close = closing(rest, 0)?;
        instr.attributes.extend(parse_dict(&rest[..=close])?);
        rest = rest[close + 1..].trim_start();
    }
    let types = rest.strip_prefix(':').ok_or_else(|| {
        invalid(format!("`{line}`: ops with regions or successors cannot be spliced"))
    })?;
    let types = parse_function_type(types, line)?;
    Ok((instr, (types.0, Some(types.1))))
}

/// The pretty forms of the ops listed in the module documentation.
fn parse_pretty(
    text: &str,
    names: &HashMap<String, usize>,
    line: &str,
) -> Result<Parsed, KernelError> {
    let (name, rest) = match text.find(char::is_whitespace) {
        Some(space) => (&text[..space], text[space..].trim()),
        None => (text, ""),
    };
    let mut instr = new_instr(name);
    let colon = top_level(rest, b':')
        .first()
        .copied()
        .ok_or_else(|| invalid(format!("`{line}` has no type")))?;
    let (operand_text, type_text) = (rest[..colon].trim(), rest[colon + 1..].trim());
    if name == "stablehlo.constant" {
        let ty = TensorTy::parse(type_text)?;
        instr.attributes.push(("value".to_owned(), rest.to_owned()));
        return Ok((instr, (Vec::new(), Some(ty))));
    }
    let (operand_text, dict) = match top_level(operand_text, b'{').first() {
        Some(&brace) => (operand_text[..brace].trim(), Some(&operand_text[brace..])),
        None => (operand_text, None),
    };
    if let Some(dict) = dict {
        instr.attributes.extend(parse_dict(dict)?);
    }
    for (position, token) in split_top(operand_text, b',').into_iter().enumerate() {
        if token.starts_with('%') {
            instr.operands.push(lookup(names, token)?);
            continue;
        }
        let attribute = match (name, position, token.split_once('=')) {
            ("stablehlo.compare", 0, None) => {
                ("comparison_direction", format!("#stablehlo<comparison_direction {token}>"))
            }
            ("stablehlo.compare", _, None) => {
                ("compare_type", format!("#stablehlo<comparison_type {token}>"))
            }
            ("stablehlo.broadcast_in_dim", _, Some((key, dims))) if key.trim() == "dims" => {
                ("broadcast_dimensions", i64_array(&parse_list(dims)?))
            }
            ("stablehlo.transpose", _, Some((key, dims))) if key.trim() == "dims" => {
                ("permutation", i64_array(&parse_list(dims)?))
            }
            ("stablehlo.iota", _, Some((key, dim))) if key.trim() == "dim" => {
                ("iota_dimension", format!("{} : i64", dim.trim()))
            }
            _ => {
                return Err(invalid(format!(
                    "`{line}`: the pretty syntax of {name} is not read here; write it in \
                     generic form"
                )));
            }
        };
        instr.attributes.push((attribute.0.to_owned(), attribute.1));
    }
    let (operand_types, result) = if type_text.starts_with('(') && type_text.contains("->") {
        let (operands, result) = parse_function_type(type_text, line)?;
        (operands, Some(result))
    } else {
        // `T` for all operands and the result, or `T1, T2` with the last
        // type repeated (`select`: predicate, then values).
        let mut types = split_top(type_text, b',')
            .into_iter()
            .map(TensorTy::parse)
            .collect::<Result<Vec<_>, _>>()?;
        let result = types.last().cloned();
        if let Some(last) = &result {
            while types.len() < instr.operands.len() {
                types.push(last.clone());
            }
        }
        if instr.operands.is_empty() {
            types.clear();
        }
        (types, result)
    };
    Ok((instr, (operand_types, result)))
}

/// `(T1, T2) -> R`.
fn parse_function_type(text: &str, line: &str) -> Result<(Vec<TensorTy>, TensorTy), KernelError> {
    let text = text.trim();
    if !text.starts_with('(') {
        return Err(invalid(format!("`{line}`: expected a function type")));
    }
    let close = closing(text, 0)?;
    let operands = split_top(&text[1..close], b',')
        .into_iter()
        .map(TensorTy::parse)
        .collect::<Result<Vec<_>, _>>()?;
    let result = text[close + 1..]
        .trim()
        .strip_prefix("->")
        .ok_or_else(|| invalid(format!("`{line}`: expected `->` and a result type")))?
        .trim();
    let result = match result.strip_prefix('(').and_then(|r| r.strip_suffix(')')) {
        Some(inner) if split_top(inner, b',').len() == 1 => inner,
        Some(_) => {
            return Err(invalid(format!("`{line}`: only ops with one result can be spliced")));
        }
        None => result,
    };
    Ok((operands, TensorTy::parse(result)?))
}

/// The entries of an attribute dictionary `{key = value, ...}`.
fn parse_dict(text: &str) -> Result<Vec<(String, String)>, KernelError> {
    let inner = text
        .trim()
        .strip_prefix('{')
        .and_then(|t| t.strip_suffix('}'))
        .ok_or_else(|| invalid(format!("`{text}` is not an attribute dictionary")))?;
    Ok(split_top(inner, b',')
        .into_iter()
        .map(|entry| match entry.split_once('=') {
            Some((key, value)) => {
                (key.trim().trim_matches('"').to_owned(), value.trim().to_owned())
            }
            None => (entry.trim_matches('"').to_owned(), "unit".to_owned()),
        })
        .collect())
}

/// `[0, 1]` or `array<i64: 0, 1>`.
fn parse_i64_array(text: &str) -> Result<Vec<i64>, KernelError> {
    let text = text.trim();
    match text.strip_prefix("array<i64").and_then(|t| t.strip_suffix('>')) {
        Some(inner) => parse_numbers(inner.trim_start_matches(':'), text),
        None => parse_list(text),
    }
}

/// `[0, 1]`.
fn parse_list(text: &str) -> Result<Vec<i64>, KernelError> {
    let text = text.trim();
    let inner = text
        .strip_prefix('[')
        .and_then(|t| t.strip_suffix(']'))
        .ok_or_else(|| invalid(format!("`{text}` is not a list of integers")))?;
    parse_numbers(inner, text)
}

fn parse_numbers(inner: &str, text: &str) -> Result<Vec<i64>, KernelError> {
    inner
        .split(',')
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .map(|n| {
            n.parse::<i64>().map_err(|_| invalid(format!("`{text}` is not a list of integers")))
        })
        .collect()
}

/// `array<i64: 0, 1>`.
fn i64_array(values: &[i64]) -> String {
    if values.is_empty() {
        return "array<i64>".to_owned();
    }
    let values: Vec<String> = values.iter().map(i64::to_string).collect();
    format!("array<i64: {}>", values.join(", "))
}

/// The pliron attribute key of an MLIR attribute name (a dot is spelled
/// `__`, see `mosaic_ir::attr_names::mlir_attr_name`).
fn attribute_key(name: &str) -> Result<Identifier, KernelError> {
    let key = name.replace('.', "__");
    if !Identifier::is_valid(&key) {
        return Err(invalid(format!("attribute name `{name}` is not supported")));
    }
    Identifier::try_new(key)
        .map_err(|_| invalid(format!("attribute name `{name}` is not supported")))
}

/// The pliron type of `ty`.
fn tensor_type(ctx: &Context, ty: &TensorTy) -> Result<TypeHandle, KernelError> {
    let elem = match ty.elem.as_str() {
        "f32" => scalar_type(ctx, DType::F32),
        "bf16" => scalar_type(ctx, DType::BF16),
        "f16" => scalar_type(ctx, DType::F16),
        "i1" => scalar_type(ctx, DType::Pred),
        "i8" => scalar_type(ctx, DType::S8),
        "i16" => scalar_type(ctx, DType::S16),
        "i32" => scalar_type(ctx, DType::S32),
        "i64" => scalar_type(ctx, DType::S64),
        other => {
            let (signedness, width) = match (other.strip_prefix("ui"), other.strip_prefix("si")) {
                (Some(width), _) => (Signedness::Unsigned, width),
                (None, Some(width)) => (Signedness::Signed, width),
                (None, None) => {
                    return Err(invalid(format!("element type {other} is not supported")));
                }
            };
            let width = width
                .parse::<u32>()
                .ok()
                .filter(|w| matches!(w, 8 | 16 | 32 | 64))
                .ok_or_else(|| invalid(format!("element type {other} is not supported")))?;
            IntegerType::get(ctx, width, signedness).into()
        }
    };
    Ok(TensorType::get(ctx, ty.shape.clone(), elem).into())
}

/// The tile type a result of type `ty` is read back as.
fn tile_dtype(ty: &TensorTy) -> Result<DType, KernelError> {
    let dtype = match ty.elem.as_str() {
        "f32" => DType::F32,
        "bf16" => DType::BF16,
        "f16" => DType::F16,
        "i32" => DType::S32,
        "i16" => DType::S16,
        "i8" => DType::S8,
        other => {
            return Err(invalid(format!(
                "@main returns {other} elements; a tile holds floats or signless integers of up \
                 to 32 bits"
            )));
        }
    };
    if ty.shape.is_empty() {
        let message = "@main returns a 0-d tensor; a tile has at least one dimension";
        return Err(invalid(message.into()));
    }
    Ok(dtype)
}

/// `text` without `//` comments.
fn strip_comments(text: &str) -> String {
    text.lines()
        .map(|line| match line.find("//") {
            Some(start) if !line[..start].contains('"') => &line[..start],
            _ => line,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// `text` without a trailing source location (`loc(#loc3)`).
fn without_location(text: &str) -> &str {
    match text.rfind(" loc(") {
        Some(start) if text.trim_end().ends_with(')') => text[..start].trim_end(),
        _ => text,
    }
}

/// Whether byte `i` of `bytes` closes a bracket: `)`, `]`, `}`, or a `>` that
/// is not the end of `->`.
fn closes(bytes: &[u8], i: usize) -> bool {
    match bytes[i] {
        b')' | b']' | b'}' => true,
        b'>' => i == 0 || bytes[i - 1] != b'-',
        _ => false,
    }
}

/// Byte offsets of the occurrences of `sep` in `text` outside brackets and
/// string literals.
fn top_level(text: &str, sep: u8) -> Vec<usize> {
    let bytes = text.as_bytes();
    let mut found = Vec::new();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            if c == b'\\' {
                i += 1;
            } else if c == b'"' {
                in_string = false;
            }
        } else if c == b'"' {
            in_string = true;
        } else {
            if c == sep && depth == 0 {
                found.push(i);
            }
            if matches!(c, b'(' | b'[' | b'{' | b'<') {
                depth += 1;
            } else if closes(bytes, i) {
                depth = depth.saturating_sub(1);
            }
        }
        i += 1;
    }
    found
}

/// `text` cut at its top-level occurrences of `sep`, each part trimmed;
/// nothing for blank text.
fn split_top(text: &str, sep: u8) -> Vec<&str> {
    if text.trim().is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut start = 0;
    for at in top_level(text, sep) {
        parts.push(text[start..at].trim());
        start = at + 1;
    }
    parts.push(text[start..].trim());
    parts
}

/// The offset of the bracket closing the one at `open`.
fn closing(text: &str, open: usize) -> Result<usize, KernelError> {
    let bytes = text.as_bytes();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut i = open;
    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            if c == b'\\' {
                i += 1;
            } else if c == b'"' {
                in_string = false;
            }
        } else if c == b'"' {
            in_string = true;
        } else if matches!(c, b'(' | b'[' | b'{' | b'<') {
            depth += 1;
        } else if closes(bytes, i) {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Ok(i);
            }
        }
        i += 1;
    }
    Err(invalid(format!("unbalanced brackets in `{}`", &text[open..])))
}

#[cfg(test)]
mod tests {
    use super::*;

    const KILN_F64: &str = r#"
        module {
          func.func @main(%a: tensor<8x128xf32>, %b: tensor<8x128xf32>) -> tensor<8x128xf32> {
            %a64 = stablehlo.convert %a : (tensor<8x128xf32>) -> tensor<8x128xf64>
            %b64 = stablehlo.convert %b : (tensor<8x128xf32>) -> tensor<8x128xf64>
            %sum64 = stablehlo.add %a64, %b64 : tensor<8x128xf64>
            %sum = stablehlo.convert %sum64 : (tensor<8x128xf64>) -> tensor<8x128xf32>
            %out = stablehlo.multiply %sum, %a : tensor<8x128xf32>
            return %out : tensor<8x128xf32>
          }
        }"#;

    const KILN_CHLO: &str = r#"
        module {
          func.func @main(%a: tensor<8x128xf32>) -> tensor<8x128xf32> {
            %two = stablehlo.constant dense<2.0> : tensor<f32>
            %out = chlo.broadcast_multiply %a, %two : (tensor<8x128xf32>, tensor<f32>) -> tensor<8x128xf32>
            return %out : tensor<8x128xf32>
          }
        }"#;

    fn names(function: &Function) -> Vec<&str> {
        function.ops.iter().map(|op| op.name.as_str()).collect()
    }

    #[test]
    fn f64_is_demoted_and_identity_converts_dropped() {
        let function = legalize(parse_main(KILN_F64).unwrap()).unwrap();
        assert_eq!(names(&function), ["stablehlo.add", "stablehlo.multiply"]);
        assert_eq!(function.ops[0].operands, [0, 1]);
        assert_eq!(function.ops[0].ty.spelled(), "tensor<8x128xf32>");
        assert_eq!(function.ops[1].operands, [2, 0]);
        assert_eq!(function.result, 3);
    }

    #[test]
    fn chlo_broadcast_of_a_splat_constant_folds() {
        let function = legalize(parse_main(KILN_CHLO).unwrap()).unwrap();
        assert_eq!(names(&function), ["stablehlo.constant", "stablehlo.multiply"]);
        assert_eq!(
            function.ops[0].attributes,
            [("value".to_owned(), "dense<2.0> : tensor<8x128xf32>".to_owned())]
        );
        assert_eq!(function.ops[1].operands, [0, 1]);
    }

    #[test]
    fn chlo_broadcast_of_a_value_adds_broadcast_in_dim() {
        let module = r#"
            func.func public @main(%a: tensor<8x128xf32>, %row: tensor<128xf32>) -> (tensor<8x128xf32>) {
              %0 = "chlo.broadcast_add"(%a, %row) : (tensor<8x128xf32>, tensor<128xf32>) -> tensor<8x128xf32>
              "func.return"(%0) : (tensor<8x128xf32>) -> ()
            }"#;
        let function = legalize(parse_main(module).unwrap()).unwrap();
        assert_eq!(names(&function), ["stablehlo.broadcast_in_dim", "stablehlo.add"]);
        assert_eq!(function.ops[0].attributes[0].1, "array<i64: 1>");
        assert_eq!(function.ops[0].ty.spelled(), "tensor<8x128xf32>");
    }

    #[test]
    fn pretty_forms_are_read() {
        let module = r#"
            func.func @main(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
              %zero = stablehlo.constant dense<0.000000e+00> : tensor<8x128xf32>
              %p = stablehlo.compare  GT, %x, %zero,  FLOAT : (tensor<8x128xf32>, tensor<8x128xf32>) -> tensor<8x128xi1>
              %r = stablehlo.select %p, %x, %zero : tensor<8x128xi1>, tensor<8x128xf32> // relu
              return %r : tensor<8x128xf32>
            }"#;
        let function = legalize(parse_main(module).unwrap()).unwrap();
        let expected = ["stablehlo.constant", "stablehlo.compare", "stablehlo.select"];
        assert_eq!(names(&function), expected);
        assert_eq!(
            function.ops[1].attributes,
            [
                (
                    "comparison_direction".to_owned(),
                    "#stablehlo<comparison_direction GT>".to_owned()
                ),
                ("compare_type".to_owned(), "#stablehlo<comparison_type FLOAT>".to_owned()),
            ]
        );
        assert_eq!(function.ops[1].ty.spelled(), "tensor<8x128xi1>");
        assert_eq!(function.ops[2].operands, [2, 0, 1]);
    }

    #[test]
    fn dead_ops_are_dropped() {
        let module = r#"
            func.func @main(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
              %unused = stablehlo.exponential %x : tensor<8x128xf32>
              %y = stablehlo.negate %x : tensor<8x128xf32>
              return %y : tensor<8x128xf32>
            }"#;
        let function = legalize(parse_main(module).unwrap()).unwrap();
        assert_eq!(names(&function), ["stablehlo.negate"]);
        assert_eq!(function.result, 1);
    }

    #[test]
    fn mismatched_operand_types_are_rejected() {
        let module = r#"
            func.func @main(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
              %y = stablehlo.negate %x : tensor<16x128xf32>
              return %y : tensor<16x128xf32>
            }"#;
        assert!(matches!(parse_main(module), Err(KernelError::Stablehlo(_))));
    }

    #[test]
    fn other_chlo_ops_are_rejected() {
        let module = r#"
            func.func @main(%x: tensor<8x128xf32>) -> tensor<8x128xf32> {
              %y = chlo.erf %x : tensor<8x128xf32> -> tensor<8x128xf32>
              return %y : tensor<8x128xf32>
            }"#;
        let parsed = parse_main(module).and_then(legalize);
        assert!(matches!(parsed, Err(KernelError::Stablehlo(_))));
    }

    #[test]
    fn brackets_skip_arrows() {
        let text = "(tensor<4xf32>) -> tensor<4xf32>";
        assert_eq!(closing(text, 0).unwrap(), 14);
        assert_eq!(top_level("a, dense<[1, 2]> : tensor<2xi32>, b", b','), [1, 32]);
        let parts = split_top("affine_map<(d0) -> (d0)>, x", b',');
        assert_eq!(parts, ["affine_map<(d0) -> (d0)>", "x"]);
    }
}
