//! Typed Rust-facing TPU syntax. The preserved Rust functions and the Mosaic
//! lowering are independent consumers of the same parsed device module.
//!
//! Expressions are lowered in A-normal form: every operation binds a fresh
//! local, so operations are recorded in source order and no two uses of the
//! builder overlap. `for`, `if` and `match` become `scf.for` and `scf.if`
//! regions (a Rust `if` when the condition is known when the kernel is
//! built), carrying the outer mutable locals their bodies assign.
use std::collections::{BTreeSet, HashMap, HashSet};

use proc_macro2::{Ident, Span, TokenStream};
use quote::{ToTokens, format_ident, quote};
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::{
    Expr, FnArg, GenericArgument, GenericParam, Item, ItemFn, ItemMod, Pat, PathArguments,
    ReturnType, Type,
};

use crate::{AttributeCheck, MAX_HELPER_DEPTH, MODULE_EXPANSION_BUDGET};

mod expr;
mod flow;

pub(super) fn recognizes(module: &ItemMod) -> bool {
    module.content.as_ref().is_some_and(|(_, items)| {
        items.iter().any(|item| match item {
            Item::Use(_) => true,
            Item::Fn(f) => {
                f.sig.inputs.iter().any(
                    |arg| matches!(arg, FnArg::Typed(a) if matches!(&*a.ty, Type::Reference(_))),
                )
            }
            _ => false,
        })
    })
}

fn fail(span: impl Spanned, message: impl std::fmt::Display) -> syn::Error {
    syn::Error::new(span.span(), message)
}

#[derive(Clone)]
struct TileType {
    element: Type,
    rows: Expr,
    cols: Expr,
}
impl TileType {
    fn spec(&self) -> TokenStream {
        let Self { element, rows, cols } = self;
        quote!(::tpu_dsl::__private::tensor_spec::<#element>(#rows, #cols)?)
    }
}

/// What a helper parameter or result is.
enum Param {
    Tile(Box<TileType>),
    Mask,
    Int,
    Float,
    Bool,
}
impl Param {
    fn accepts(&self, ty: Ty) -> bool {
        matches!(
            (self, ty),
            (Param::Tile(_), Ty::Tile)
                | (Param::Mask, Ty::Mask)
                | (Param::Int, Ty::Int | Ty::ConstInt)
                | (Param::Float, Ty::Float | Ty::ConstFloat)
                | (Param::Bool, Ty::Bool | Ty::ConstBool)
        )
    }
    fn device(&self) -> Ty {
        match self {
            Param::Tile(_) => Ty::Tile,
            Param::Mask => Ty::Mask,
            Param::Int => Ty::Int,
            Param::Float => Ty::Float,
            Param::Bool => Ty::Bool,
        }
    }
}

#[derive(Default)]
struct Parameters {
    types: HashSet<String>,
    dimensions: Vec<String>,
}
impl Parameters {
    fn parse(f: &ItemFn) -> syn::Result<Self> {
        let mut p = Self::default();
        for param in &f.sig.generics.params {
            match param {
                GenericParam::Const(c)
                    if c.attrs.is_empty()
                        && c.default.is_none()
                        && matches!(&c.ty, Type::Path(t) if t.path.is_ident("usize")) =>
                {
                    p.dimensions.push(c.ident.to_string());
                }
                GenericParam::Type(t)
                    if t.attrs.is_empty() && t.default.is_none() && !t.bounds.is_empty() =>
                {
                    for bound in &t.bounds {
                        if !matches!(bound, syn::TypeParamBound::Trait(b) if b.lifetimes.is_none()
                            && matches!(b.modifier, syn::TraitBoundModifier::None) && b.path.get_ident().is_some_and(|i|
                                ["Element", "Arithmetic", "Float", "DotElement"].contains(&i.to_string().as_str())))
                        {
                            return Err(fail(
                                bound,
                                "type bounds must be Element, Arithmetic, Float or DotElement",
                            ));
                        }
                    }
                    p.types.insert(t.ident.to_string());
                }
                _ => {
                    return Err(fail(
                        param,
                        "device generics support bounded element types and const NAME: usize",
                    ));
                }
            }
        }
        if f.sig.generics.where_clause.is_some() {
            return Err(fail(&f.sig.generics, "where clauses are not supported yet"));
        }
        Ok(p)
    }
    fn element(&self, arg: &GenericArgument) -> syn::Result<Type> {
        if let GenericArgument::Type(Type::Path(path)) = arg
            && path.qself.is_none()
            && let Some(name) = path.path.get_ident()
            && (["f32", "Bf16", "i32", "i8", "u8"].contains(&name.to_string().as_str())
                || self.types.contains(&name.to_string()))
        {
            return Ok(Type::Path(path.clone()));
        }
        Err(fail(arg, "expected a supported element type or bounded type parameter"))
    }
    fn dimension(&self, arg: &GenericArgument) -> syn::Result<Expr> {
        let expr: Expr = match arg {
            GenericArgument::Const(e) => e.clone(),
            GenericArgument::Type(Type::Path(p)) if p.qself.is_none() => syn::parse_quote!(#p),
            _ => return Err(fail(arg, "dimension must be a literal or const usize parameter")),
        };
        match &expr {
            Expr::Lit(l) if matches!(&l.lit, syn::Lit::Int(n) if n.base10_parse::<usize>().is_ok_and(|n| n > 0 && n <= i32::MAX as usize)) => {
                Ok(expr)
            }
            Expr::Path(p)
                if p.path
                    .get_ident()
                    .is_some_and(|id| self.dimensions.contains(&id.to_string())) =>
            {
                Ok(expr)
            }
            _ => Err(fail(arg, "dimension must be a positive literal or const usize parameter")),
        }
    }
    fn tile_args(&self, args: &syn::AngleBracketedGenericArguments) -> syn::Result<TileType> {
        if args.args.len() != 3 {
            return Err(fail(args, "expected ELEMENT, ROWS, COLS"));
        }
        Ok(TileType {
            element: self.element(&args.args[0])?,
            rows: self.dimension(&args.args[1])?,
            cols: self.dimension(&args.args[2])?,
        })
    }
    fn tile(&self, ty: &Type, allowed: &[&str]) -> syn::Result<(String, TileType)> {
        let Type::Path(p) = ty else {
            return Err(fail(ty, "expected a typed TPU tile or memory space"));
        };
        if p.qself.is_some() || p.path.segments.len() != 1 {
            return Err(fail(ty, "use an unqualified TPU type"));
        }
        let seg = &p.path.segments[0];
        if !allowed.contains(&seg.ident.to_string().as_str()) {
            return Err(fail(ty, "unexpected TPU memory/value type"));
        }
        let PathArguments::AngleBracketed(args) = &seg.arguments else {
            return Err(fail(ty, "expected ELEMENT, ROWS, COLS"));
        };
        Ok((seg.ident.to_string(), self.tile_args(args)?))
    }
    /// The type of a helper parameter or result.
    fn param(&self, ty: &Type) -> syn::Result<Param> {
        if let Type::Path(p) = ty
            && p.qself.is_none()
            && p.path.segments.len() == 1
        {
            let seg = &p.path.segments[0];
            match (seg.ident.to_string().as_str(), &seg.arguments) {
                ("i32", PathArguments::None) => return Ok(Param::Int),
                ("f32", PathArguments::None) => return Ok(Param::Float),
                ("bool", PathArguments::None) => return Ok(Param::Bool),
                ("Mask", PathArguments::AngleBracketed(args)) if args.args.len() == 2 => {
                    for arg in &args.args {
                        self.dimension(arg)?;
                    }
                    return Ok(Param::Mask);
                }
                _ => {}
            }
        }
        let (_, tile) = self.tile(ty, &["Tile"]).map_err(|_| {
            fail(ty, "expected Tile<ELEMENT, ROWS, COLS>, Mask<ROWS, COLS>, i32, f32 or bool")
        })?;
        Ok(Param::Tile(Box::new(tile)))
    }
}

/// What a device value is: a tile, a mask, or an `i32`, `f32` or `bool`
/// scalar, either a device value or one known when the kernel is built.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ty {
    Tile,
    Mask,
    Int,
    Float,
    Bool,
    ConstInt,
    ConstFloat,
    ConstBool,
}
impl Ty {
    fn name(self) -> &'static str {
        match self {
            Ty::Tile => "a tile",
            Ty::Mask => "a mask",
            Ty::Int | Ty::ConstInt => "an i32",
            Ty::Float | Ty::ConstFloat => "an f32",
            Ty::Bool | Ty::ConstBool => "a bool",
        }
    }
    /// The device type of a value of this type.
    fn device(self) -> Ty {
        match self {
            Ty::ConstInt => Ty::Int,
            Ty::ConstFloat => Ty::Float,
            Ty::ConstBool => Ty::Bool,
            ty => ty,
        }
    }
    fn is_const(self) -> bool {
        matches!(self, Ty::ConstInt | Ty::ConstFloat | Ty::ConstBool)
    }
}

/// A lowered value: the local holding it, and for integers known at
/// expansion time, that integer.
#[derive(Clone)]
struct Val {
    ty: Ty,
    id: Ident,
    literal: Option<i64>,
}

#[derive(Clone, PartialEq, Eq)]
enum Kind {
    Value(Ty),
    Vmem {
        writable: bool,
    },
    Hbm {
        writable: bool,
    },
    Buffer,
    Semaphore,
    /// A DMA in flight; an outgoing one names the output it writes.
    Dma {
        writes: Option<usize>,
    },
    Moved,
}

/// A device local. Assignments give it a new SSA value (`id`); `region` is
/// the nesting depth of the loops and branches it was declared in.
#[derive(Clone)]
struct Var {
    id: Ident,
    kind: Kind,
    mutable: bool,
    region: usize,
    literal: Option<i64>,
}

/// The lowering state a branch starts from (the state before the
/// conditional, or after the previous branch's test), restored after it.
#[derive(Clone)]
struct Snapshot {
    names: HashMap<String, usize>,
    vars: Vec<Var>,
    init: HashSet<usize>,
    pending: BTreeSet<usize>,
}

struct Lower<'a> {
    names: HashMap<String, usize>,
    vars: Vec<Var>,
    helpers: &'a HashMap<String, ItemFn>,
    parameters: Parameters,
    element_values: HashMap<String, TokenStream>,
    dim_values: HashMap<String, TokenStream>,
    builder: Ident,
    args: Ident,
    next: usize,
    /// Statements of the block being lowered.
    out: Vec<TokenStream>,
    scratch: Vec<TokenStream>,
    /// Scratch taken from the kernel's arguments, before the body: closures
    /// of regions then only capture what they use.
    allocations: Vec<TokenStream>,
    /// Outputs and scratch buffers written in full.
    init: HashSet<usize>,
    outputs: Vec<usize>,
    pending: BTreeSet<usize>,
    region: usize,
    stack: Vec<String>,
    budget: &'a mut usize,
}
impl<'a> Lower<'a> {
    fn new(
        helpers: &'a HashMap<String, ItemFn>,
        parameters: Parameters,
        budget: &'a mut usize,
    ) -> Self {
        Self {
            names: HashMap::new(),
            vars: Vec::new(),
            helpers,
            parameters,
            element_values: HashMap::new(),
            dim_values: HashMap::new(),
            builder: Ident::new("__tpu_builder", Span::mixed_site()),
            args: Ident::new("__tpu_args", Span::mixed_site()),
            next: 0,
            out: Vec::new(),
            scratch: Vec::new(),
            allocations: Vec::new(),
            init: HashSet::new(),
            outputs: Vec::new(),
            pending: BTreeSet::new(),
            region: 0,
            stack: Vec::new(),
            budget,
        }
    }
}
impl Lower<'_> {
    fn fresh(&mut self) -> Ident {
        let id = format_ident!("__tpu_typed_{}", self.next, span = Span::mixed_site());
        self.next += 1;
        id
    }
    fn spend(&mut self, span: impl Spanned) -> syn::Result<()> {
        if *self.budget == 0 {
            return Err(fail(span, "typed module expansion budget exceeded"));
        }
        *self.budget -= 1;
        Ok(())
    }
    fn declare(
        &mut self,
        name: String,
        kind: Kind,
        id: Ident,
        mutable: bool,
        literal: Option<i64>,
    ) -> usize {
        let var = self.vars.len();
        self.vars.push(Var { id, kind, mutable, region: self.region, literal });
        self.names.insert(name, var);
        var
    }
    fn snapshot(&self) -> Snapshot {
        Snapshot {
            names: self.names.clone(),
            vars: self.vars.clone(),
            init: self.init.clone(),
            pending: self.pending.clone(),
        }
    }
    fn restore(&mut self, snapshot: Snapshot) {
        let Snapshot { names, vars, init, pending } = snapshot;
        self.names = names;
        self.vars = vars;
        self.init = init;
        self.pending = pending;
    }
    fn name(expr: &Expr) -> syn::Result<String> {
        match expr {
            Expr::Path(p) if p.qself.is_none() => p
                .path
                .get_ident()
                .map(ToString::to_string)
                .ok_or_else(|| fail(expr, "expected a local name")),
            Expr::Reference(r) => Self::name(&r.expr),
            Expr::Paren(p) => Self::name(&p.expr),
            _ => Err(fail(expr, "expected a named memory operand or scratch allocation")),
        }
    }
    fn var(&self, expr: &Expr) -> syn::Result<usize> {
        let name = Self::name(expr)?;
        self.names.get(&name).copied().ok_or_else(|| fail(expr, "unknown device value"))
    }
    fn memory(&self, expr: &Expr, write: bool, hbm: bool) -> syn::Result<usize> {
        let var = self.var(expr)?;
        let v = &self.vars[var];
        let valid = match &v.kind {
            Kind::Vmem { writable } if !hbm => {
                if write {
                    *writable
                } else {
                    !*writable || self.init.contains(&var)
                }
            }
            Kind::Hbm { writable } if hbm => {
                if write {
                    *writable
                } else {
                    !*writable || self.init.contains(&var)
                }
            }
            Kind::Buffer if !hbm => {
                if write {
                    v.mutable
                } else {
                    self.init.contains(&var)
                }
            }
            Kind::Moved => return Err(fail(expr, "this value was moved into a DMA")),
            _ => false,
        };
        if !valid {
            return Err(fail(
                expr,
                "wrong memory space, immutable destination, or uninitialized VMEM scratch",
            ));
        }
        Ok(var)
    }
    /// Marks `var`, moved into a DMA or out of one by `wait`, as used up.
    fn consume(&mut self, var: usize, span: impl Spanned) -> syn::Result<()> {
        if self.vars[var].region < self.region {
            return Err(fail(
                span,
                "a buffer, semaphore or DMA from outside a loop or branch cannot be moved inside it; \
                 declare it inside",
            ));
        }
        self.vars[var].kind = Kind::Moved;
        Ok(())
    }
    fn call_name(call: &syn::ExprCall) -> syn::Result<&syn::PathSegment> {
        if let Expr::Path(p) = &*call.func
            && p.qself.is_none()
            && p.path.segments.len() == 1
        {
            return Ok(&p.path.segments[0]);
        }
        Err(fail(call, "device calls must use an unqualified intrinsic or helper name"))
    }

    /// Inlines a call of a helper: its parameters name the argument values.
    fn helper(&mut self, call: &syn::ExprCall) -> syn::Result<Val> {
        let name = Self::call_name(call)?.ident.to_string();
        let helper = self
            .helpers
            .get(&name)
            .ok_or_else(|| fail(call, "unknown device helper or intrinsic"))?
            .clone();
        if self.stack.contains(&name) {
            return Err(fail(call, "recursive device helpers are unsupported"));
        }
        if self.stack.len() >= MAX_HELPER_DEPTH {
            return Err(fail(call, "device helper expansion depth exceeds 64"));
        }
        if helper.sig.inputs.len() != call.args.len() {
            return Err(fail(call, "helper argument count mismatch"));
        }
        let values =
            call.args.iter().map(|arg| self.value(arg)).collect::<syn::Result<Vec<_>>>()?;
        let saved_names = std::mem::take(&mut self.names);
        let saved_parameters = std::mem::replace(&mut self.parameters, Parameters::parse(&helper)?);
        let saved_elements = std::mem::take(&mut self.element_values);
        let saved_dims = std::mem::take(&mut self.dim_values);
        self.stack.push(name);
        let result = self.helper_body(&helper, call, values);
        self.stack.pop();
        self.names = saved_names;
        self.parameters = saved_parameters;
        self.element_values = saved_elements;
        self.dim_values = saved_dims;
        result
    }
    fn helper_body(
        &mut self,
        helper: &ItemFn,
        call: &syn::ExprCall,
        values: Vec<Val>,
    ) -> syn::Result<Val> {
        let k = self.builder.clone();
        for ((arg, value), source) in helper.sig.inputs.iter().zip(values).zip(&call.args) {
            let FnArg::Typed(arg) = arg else {
                return Err(fail(arg, "expected a helper parameter"));
            };
            let p = plain_binding(&arg.pat)?;
            let param = self.parameters.param(&arg.ty)?;
            if !param.accepts(value.ty) {
                return Err(fail(
                    source,
                    format!("expected {}, found {}", param.device().name(), value.ty.name()),
                ));
            }
            if let Param::Tile(ty) = &param {
                let id = &value.id;
                let element = ty.element.to_token_stream().to_string();
                if self.parameters.types.contains(&element) {
                    self.element_values.entry(element).or_insert_with(|| quote!(#id.dtype()));
                }
                for (axis, dim) in [&ty.rows, &ty.cols].into_iter().enumerate() {
                    if let Expr::Path(path) = dim
                        && let Some(name) = path.path.get_ident()
                    {
                        self.dim_values.entry(name.to_string()).or_insert_with(
                            || quote!(::tpu_dsl::__private::tile_dim(#k, #id, #axis)?),
                        );
                    }
                }
            }
            self.declare(
                p.ident.to_string(),
                Kind::Value(value.ty),
                value.id,
                false,
                value.literal,
            );
        }
        self.helper_result(helper)
    }
    /// Lowers the body of a helper whose parameters are bound.
    fn helper_result(&mut self, helper: &ItemFn) -> syn::Result<Val> {
        let result = self
            .block(&helper.block, true)?
            .ok_or_else(|| fail(&helper.block, "a helper ends with the value it returns"))?;
        if let ReturnType::Type(_, ty) = &helper.sig.output
            && !self.parameters.param(ty)?.accepts(result.ty)
        {
            return Err(fail(ty, format!("the helper returns {}", result.ty.name())));
        }
        Ok(result)
    }
}

fn nested_tuple(values: impl IntoIterator<Item = TokenStream>) -> TokenStream {
    let values: Vec<_> = values.into_iter().collect();
    values.into_iter().rev().fold(quote!(()), |tail, value| quote!((#value, #tail)))
}

fn plain_binding(pattern: &Pat) -> syn::Result<&syn::PatIdent> {
    if let Pat::Ident(p) = pattern
        && p.by_ref.is_none()
        && p.subpat.is_none()
    {
        return Ok(p);
    }
    Err(fail(pattern, "expected a plain local name"))
}

/// The name a `let` binds and whether it is mutable; `None` for `_`. A type
/// ascription is left to rustc, which checks the preserved function.
fn local_name(pattern: &Pat) -> syn::Result<Option<(String, bool)>> {
    match pattern {
        Pat::Wild(_) => Ok(None),
        Pat::Type(t) => local_name(&t.pat),
        _ => {
            let p = plain_binding(pattern)?;
            Ok(Some((p.ident.to_string(), p.mutability.is_some())))
        }
    }
}

fn initializer(local: &syn::Local) -> syn::Result<&Expr> {
    let init = local.init.as_ref().ok_or_else(|| fail(local, "local needs an initializer"))?;
    if init.diverge.is_some() {
        return Err(fail(local, "let-else is unsupported"));
    }
    Ok(&init.expr)
}

fn validate(f: &ItemFn, entry: bool) -> syn::Result<Parameters> {
    if f.sig.asyncness.is_some()
        || f.sig.constness.is_some()
        || f.sig.unsafety.is_some()
        || f.sig.abi.is_some()
        || f.sig.variadic.is_some()
    {
        return Err(fail(&f.sig, "device qualifiers and variadics are unsupported"));
    }
    if !entry && !matches!(f.vis, syn::Visibility::Inherited) {
        return Err(fail(&f.vis, "device helpers must be private"));
    }
    let parameters = Parameters::parse(f)?;
    let mut attributes = AttributeCheck(None);
    attributes.visit_signature(&f.sig);
    attributes.visit_block(&f.block);
    if let Some(e) = attributes.0 {
        return Err(e);
    }
    let mut names = HashSet::new();
    let mut inferred_elements = HashSet::new();
    for arg in &f.sig.inputs {
        let FnArg::Typed(arg) = arg else {
            return Err(fail(arg, "expected a device parameter"));
        };
        let p = plain_binding(&arg.pat)?;
        if p.mutability.is_some() || !names.insert(p.ident.to_string()) {
            return Err(fail(p, "parameters must have distinct plain names"));
        }
        if entry {
            let Type::Reference(r) = &*arg.ty else {
                return Err(fail(
                    &arg.ty,
                    "entry operands must be &Vmem, &mut Vmem, &Hbm or &mut Hbm",
                ));
            };
            if r.lifetime.is_some() {
                return Err(fail(r, "entry borrow lifetimes are inferred"));
            }
            parameters.tile(&r.elem, &["Vmem", "Hbm"])?;
        } else if let Param::Tile(ty) = parameters.param(&arg.ty)? {
            inferred_elements.insert(ty.element.to_token_stream().to_string());
        }
    }
    if !entry && !parameters.types.is_subset(&inferred_elements) {
        return Err(fail(
            &f.sig,
            "helper element parameters must occur in tile arguments, not only the return type",
        ));
    }
    match &f.sig.output {
        ReturnType::Default if entry => {}
        ReturnType::Type(_, ty) if !entry => {
            parameters.param(ty)?;
        }
        _ => return Err(fail(&f.sig, "entry writes outputs; helpers return a value")),
    }
    Ok(parameters)
}

fn entry(
    f: &ItemFn,
    helpers: &HashMap<String, ItemFn>,
    budget: &mut usize,
) -> syn::Result<TokenStream> {
    let parameters = validate(f, true)?;
    let mut lower = Lower::new(helpers, parameters, budget);
    for name in lower.parameters.dimensions.clone() {
        let ident = Ident::new(&name, Span::call_site());
        lower.dim_values.insert(name, quote!(::tpu_dsl::__private::host_int(#ident)?));
    }
    let args = lower.args.clone();
    let mut inputs = 0usize;
    let mut outputs = 0usize;
    let mut specs = Vec::new();
    let mut refs = Vec::new();
    for arg in &f.sig.inputs {
        let FnArg::Typed(arg) = arg else {
            return Err(fail(arg, "expected entry operand"));
        };
        let p = plain_binding(&arg.pat)?;
        let Type::Reference(r) = &*arg.ty else {
            return Err(fail(arg, "expected entry borrow"));
        };
        let (space, ty) = lower.parameters.tile(&r.elem, &["Vmem", "Hbm"])?;
        let writable = r.mutability.is_some();
        let kind = if space == "Vmem" { Kind::Vmem { writable } } else { Kind::Hbm { writable } };
        let id = lower.fresh();
        let (method, index) = if writable {
            let i = outputs;
            outputs += 1;
            (format_ident!("output"), i)
        } else {
            let i = inputs;
            inputs += 1;
            (format_ident!("input"), i)
        };
        let getter = if space == "Hbm" { format_ident!("hbm_{}", method) } else { method.clone() };
        let placement = if space == "Hbm" { format_ident!("hbm") } else { format_ident!("vmem") };
        let spec = ty.spec();
        specs.push(quote!(.#method(::tpu_dsl::__private::OperandSpec::#placement(#spec))));
        refs.push(quote!(let #id = #args.#getter(#index)?;));
        let var = lower.declare(p.ident.to_string(), kind, id, false, None);
        if writable {
            lower.outputs.push(var);
        }
    }
    if outputs == 0 {
        return Err(fail(&f.sig, "entry needs an output"));
    }
    lower.block(&f.block, false)?;
    if lower.outputs.iter().any(|var| !lower.init.contains(var)) {
        return Err(fail(&f.sig, "every output needs a complete store or an outgoing DMA"));
    }
    if !lower.pending.is_empty() {
        return Err(fail(&f.sig, "all started DMA transfers must be waited for"));
    }
    let Lower { scratch, allocations, out: body, builder: k, .. } = lower;
    let (name, vis, generics, docs) = (&f.sig.ident, &f.vis, &f.sig.generics, &f.attrs);
    let kernel_name = name.to_string();
    Ok(quote! {
        #(#docs)*
        #vis fn #name #generics () -> ::std::result::Result<::tpu_dsl::__private::Kernel, ::tpu_dsl::__private::KernelError> {
            ::tpu_dsl::__private::Kernel::builder(#kernel_name).checked_memory() #(#specs)* #(#scratch)*
                .build(|#k, #args| { #(#refs)* #(#allocations)* #(#body)* Ok(()) })
        }
    })
}

/// Lowers a helper on its own, with device values for its parameters, so
/// that an unused helper is checked too.
fn check_helper(
    helper: &ItemFn,
    helpers: &HashMap<String, ItemFn>,
    budget: &mut usize,
) -> syn::Result<()> {
    let mut lower = Lower::new(helpers, Parameters::parse(helper)?, budget);
    lower.stack.push(helper.sig.ident.to_string());
    for arg in &helper.sig.inputs {
        if let FnArg::Typed(arg) = arg {
            let p = plain_binding(&arg.pat)?;
            let param = lower.parameters.param(&arg.ty)?;
            if let Param::Tile(ty) = &param {
                // As when inlined, only tile dimensions give const parameters a value.
                for dim in [&ty.rows, &ty.cols] {
                    if let Expr::Path(path) = dim
                        && let Some(name) = path.path.get_ident()
                    {
                        lower.dim_values.insert(name.to_string(), quote!(0i32));
                    }
                }
            }
            let id = lower.fresh();
            lower.declare(p.ident.to_string(), Kind::Value(param.device()), id, false, None);
        }
    }
    lower.helper_result(helper)?;
    Ok(())
}

fn is_doc(attr: &syn::Attribute) -> bool {
    attr.path().is_ident("doc")
}

pub(super) fn lower_module(module: ItemMod) -> syn::Result<TokenStream> {
    if let Some(attr) = module.attrs.iter().find(|a| !is_doc(a)) {
        return Err(fail(attr, "module attributes other than documentation are unsupported"));
    }
    let docs: Vec<_> = module.attrs.iter().filter(|a| is_doc(a)).cloned().collect();
    let captured = module.to_token_stream().to_string();
    let Some((_, items)) = &module.content else {
        return Err(fail(&module, "expected an inline module"));
    };
    let mut helpers = HashMap::new();
    let mut entries = Vec::new();
    let mut typed = Vec::new();
    let mut names = HashSet::new();
    for item in items {
        if let Item::Use(u) = item {
            if u.to_token_stream().to_string() != "use tpu_dsl :: device :: * ;" {
                return Err(fail(
                    u,
                    "only use tpu_dsl::device::* is supported in this device module",
                ));
            }
            continue;
        }
        let Item::Fn(f) = item else {
            return Err(fail(
                item,
                "typed modules contain device functions and an optional device import",
            ));
        };
        let mut f = f.clone();
        let name = f.sig.ident.to_string();
        if !names.insert(name.clone()) {
            return Err(fail(&f.sig.ident, "duplicate device function"));
        }
        if [
            "Tile",
            "Vmem",
            "Hbm",
            "Mask",
            "Operand",
            "Semaphore",
            "Dma",
            "Element",
            "Arithmetic",
            "Float",
            "DotElement",
            "Bf16",
            "load",
            "store",
            "dot",
            "select",
            "vmem",
            "semaphore",
            "copy_in",
            "copy_out",
            "wait",
            "exp",
            "sqrt",
            "tanh",
            "__tpu_typecheck",
            "__TPU_SOURCE",
        ]
        .contains(&name.as_str())
        {
            return Err(fail(&f.sig.ident, "reserved device name"));
        }
        let (docs, others): (Vec<_>, Vec<_>) = f.attrs.iter().cloned().partition(is_doc);
        let is_entry = others.len() == 1
            && others[0].path().is_ident("entry")
            && matches!(others[0].meta, syn::Meta::Path(_));
        if !others.is_empty() && !is_entry {
            return Err(fail(
                &others[0],
                "only #[entry] and documentation are supported on a device function",
            ));
        }
        f.attrs = docs;
        validate(&f, is_entry)?;
        let mut witness = f.clone();
        witness.vis = syn::Visibility::Inherited;
        witness.attrs.clear();
        typed.push(witness);
        if is_entry {
            entries.push(f);
        } else {
            helpers.insert(name, f);
        }
    }
    if entries.is_empty() {
        return Err(fail(&module.ident, "module needs an #[entry]"));
    }
    let mut budget = MODULE_EXPANSION_BUDGET;
    for helper in helpers.values() {
        check_helper(helper, &helpers, &mut budget)?;
    }
    let lowered =
        entries.iter().map(|f| entry(f, &helpers, &mut budget)).collect::<syn::Result<Vec<_>>>()?;
    let (vis, name) = (&module.vis, &module.ident);
    Ok(quote! {
        #(#docs)*
        #vis mod #name {
            #[allow(unused_imports)] use ::tpu_dsl::device::*;
            /// Captured pre-expansion Rust tokens; comments/formatting are not retained.
            pub const __TPU_SOURCE: &str = #captured;
            #[allow(dead_code, unused_variables, unused_mut, unreachable_code, unreachable_patterns)]
            mod __tpu_typecheck {
                use ::tpu_dsl::device::*;
                #(#typed)*
            }
            #(#lowered)*
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lowers `body` as the body of an entry taking `x` and writing `out`
    /// (16x128 `f32` in VMEM), with `helpers` beside it.
    fn lower_entry(helpers: &str, params: &str, body: &str) -> syn::Result<TokenStream> {
        let source = format!(
            "mod m {{ use tpu_dsl::device::*; {helpers} #[entry] pub fn e{params} {{ {body} }} }}"
        );
        lower_module(syn::parse_str(&source).unwrap())
    }

    fn rejected(body: &str, message: &str) {
        rejected_with("", "(x: &Vmem<f32,16,128>, out: &mut Vmem<f32,16,128>)", body, message);
    }

    fn rejected_with(helpers: &str, params: &str, body: &str, message: &str) {
        let error =
            lower_entry(helpers, params, body).err().unwrap_or_else(|| panic!("accepted: {body}"));
        assert!(error.to_string().contains(message), "{body}: {error}");
    }

    #[test]
    fn writes_count_only_on_every_path() {
        rejected("let x = load(x); if 1 > 0 { store(out, x); }", "every output");
        rejected("let x = load(x); for i in 0..2 { if i == 0 { store(out, x); } }", "every output");
        rejected("let x = load(x); for _ in 0..0 { store(out, x); }", "every output");
        lower_entry(
            "",
            "(x: &Vmem<f32,16,128>, out: &mut Vmem<f32,16,128>)",
            "let x = load(x); let n = 3; for _ in 0..n { store(out, x); } store(out, load(out) + x);",
        )
        .unwrap();
        rejected("let x = load(x); for i in 0..2 { store(out, load(out) + x); }", "uninitialized");
        rejected("let x = load(x); match 2 { 0 => store(out, x), _ => {} }", "every output");
    }

    #[test]
    fn dmas_and_buffers_stay_inside_their_region() {
        let params = "(x: &Hbm<f32,16,128>, out: &mut Hbm<f32,16,128>)";
        rejected_with(
            "",
            params,
            "let b = vmem::<f32,16,128>(); let s = semaphore(); \
             for _ in 0..2 { let d = copy_in(x, b, s); let (b, s) = wait(d); }",
            "declare it inside",
        );
        rejected_with(
            "",
            params,
            "let b = vmem::<f32,16,128>(); let s = semaphore(); let d = copy_in(x, b, s); \
             for _ in 0..2 { let (b, s) = wait(d); }",
            "declare it inside",
        );
        rejected_with(
            "",
            params,
            "for _ in 0..2 { let b = vmem::<f32,16,128>(); let s = semaphore(); let d = copy_in(x, b, s); }",
            "same iteration",
        );
        rejected_with(
            "",
            params,
            "let b = vmem::<f32,16,128>(); let s = semaphore(); let d = copy_in(x, b, s); \
             let (mut b, s) = wait(d); let d = copy_out(b, out, s); let c = vmem::<f32,16,128>(); \
             let t = semaphore(); let r = copy_in(out, c, t);",
            "uninitialized",
        );
    }

    #[test]
    fn unsupported_control_flow_is_named() {
        rejected("let x = load(x); match 1 { 0 => store(out, x), 1 => store(out, x) }", "`_` arm");
        rejected("let x = load(x); if let 0 = 1 { store(out, x); }", "`if let`");
        rejected("let x = load(x); while true { store(out, x); }", "`for` loops");
        rejected("let x = load(x); for _ in 0..2 { break; } store(out, x);", "`break`");
        rejected("let x = load(x); for _ in 0.. { } store(out, x);", "both bounds");
        rejected(
            "let x = load(x); for i in 0..4 { for _ in (0..8).step_by(i) {} } store(out, x);",
            "step",
        );
        rejected("let x = load(x); 'a: for _ in 0..2 {} store(out, x);", "labeled");
        rejected("let x = load(x); for (a, b) in 0..2 {} store(out, x);", "plain name");
    }

    #[test]
    fn guards_of_refutable_patterns_do_not_assign() {
        let message = "pattern can fail cannot assign";
        rejected(
            "let x = load(x); let mut a = 0; for i in 0..4 { match i { \
             3 if { a += 1; true } => {} _ => {} } } store(out, x * (a as f32));",
            message,
        );
        rejected(
            "let x = load(x); let mut a = 0; for i in 0..4 { match i { \
             0 | 2 => {} 1..=3 if { a = i; a > 1 } => {} _ => {} } } store(out, x * (a as f32));",
            message,
        );
        // On a name or `_` the guard runs whenever the arm is tested; a
        // local of the guard's own may change.
        lower_entry(
            "",
            "(x: &Vmem<f32,16,128>, out: &mut Vmem<f32,16,128>)",
            "let x = load(x); let mut a = 0; for i in 0..4 { match i { \
             0 => {} n if { a += n; a > 2 } => {} _ if { a -= 1; true } => {} _ => {} } \
             match i { 1 if { let mut t = i; t += 1; t > 1 } => {} _ => {} } } \
             store(out, x * (a as f32));",
        )
        .unwrap();
    }

    #[test]
    fn values_keep_their_types() {
        rejected("let x = load(x); let mut m = x.lt(0.0); store(out, x);", "masks or booleans");
        rejected(
            "let x = load(x); for i in 0..2 { let b = if i == 0 { true } else { false }; } store(out, x);",
            "not booleans",
        );
        rejected("let x = load(x); let y = x; y += x; store(out, x);", "mutable");
        rejected(
            "let x = load(x); store(out, x + x.lt(0.0));",
            "cannot combine a tile with a mask",
        );
        rejected("let x = load(x); store(out, if x { x } else { x });", "a condition is a bool");
        rejected("let x = load(x); store(out, x < x);", ".lt()");
        rejected("let x = load(x); store(out, select(x, x, x));", "takes a mask");
        rejected("let x = load(x); store(out, select(x.lt(0.0), 1.0, 2.0));", "a tile on one side");
        rejected("let x = load(x); let i = 1; store(out, x * (i as u8));", "`as i32` and `as f32`");
        rejected_with(
            "fn f<const R: usize>(m: Mask<R, 128>) -> i32 { R as i32 }",
            "(x: &Vmem<f32,16,128>, out: &mut Vmem<f32,16,128>)",
            "store(out, load(x));",
            "only as a tile dimension",
        );
    }

    #[test]
    fn documentation_is_kept_on_modules_and_entries() {
        let source = "/// Kernels.\nmod m { use tpu_dsl::device::*; \
            /// Twice.\nfn twice(x: Tile<f32,16,128>) -> Tile<f32,16,128> { x + x } \
            /// Doubles.\n#[entry] pub fn e(x: &Vmem<f32,16,128>, out: &mut Vmem<f32,16,128>) \
            { store(out, twice(load(x))); } }";
        let tokens = lower_module(syn::parse_str(source).unwrap()).unwrap().to_string();
        assert!(tokens.contains("Kernels.") && tokens.contains("Doubles."));
        let source = "#[allow(unused)] mod m { use tpu_dsl::device::*; \
            #[entry] pub fn e(x: &Vmem<f32,16,128>, out: &mut Vmem<f32,16,128>) { store(out, load(x)); } }";
        assert!(lower_module(syn::parse_str(source).unwrap()).is_err());
    }
}
