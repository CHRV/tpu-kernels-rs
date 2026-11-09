//! Typed Rust-facing TPU syntax. The preserved Rust functions and the Mosaic
//! lowering are independent consumers of the same parsed device module.
use std::collections::{HashMap, HashSet};

use proc_macro2::{Ident, Span, TokenStream};
use quote::{ToTokens, format_ident, quote};
use syn::spanned::Spanned;
use syn::visit::Visit;
use syn::{
    Expr, FnArg, GenericArgument, GenericParam, Item, ItemFn, ItemMod, Pat, PathArguments,
    ReturnType, Stmt, Type,
};

use crate::{AttributeCheck, MAX_HELPER_DEPTH, MODULE_EXPANSION_BUDGET};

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

fn fail(span: impl Spanned, message: &str) -> syn::Error {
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

#[derive(Default)]
struct Parameters {
    types: HashSet<String>,
    dimensions: HashSet<String>,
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
                    p.dimensions.insert(c.ident.to_string());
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
}

#[derive(Clone)]
enum Kind {
    Tile,
    Vmem { writable: bool, output: Option<String> },
    Hbm { writable: bool, output: Option<String> },
    Buffer { ty: TileType, initialized: bool },
    Semaphore,
    Dma { ty: TileType },
}
#[derive(Clone)]
struct Binding {
    id: Ident,
    kind: Kind,
    mutable: bool,
}

struct Lower<'a> {
    bindings: HashMap<String, Binding>,
    helpers: &'a HashMap<String, ItemFn>,
    parameters: Parameters,
    element_values: HashMap<String, TokenStream>,
    builder: Ident,
    args: Ident,
    next: usize,
    scratch: Vec<TokenStream>,
    written: HashSet<String>,
    pending_dmas: HashSet<String>,
    stack: Vec<String>,
    budget: &'a mut usize,
}
impl Lower<'_> {
    fn fresh(&mut self) -> Ident {
        let id = format_ident!("__tpu_typed_{}", self.next, span = Span::mixed_site());
        self.next += 1;
        id
    }
    fn spend(&mut self, expr: &Expr) -> syn::Result<()> {
        if *self.budget == 0 {
            return Err(fail(expr, "typed module expansion budget exceeded"));
        }
        *self.budget -= 1;
        Ok(())
    }
    fn name(expr: &Expr) -> syn::Result<String> {
        match expr {
            Expr::Path(p) if p.qself.is_none() => p
                .path
                .get_ident()
                .map(ToString::to_string)
                .ok_or_else(|| fail(expr, "expected a local name")),
            Expr::Reference(r) => Self::name(&r.expr),
            _ => Err(fail(expr, "expected a named memory operand or scratch allocation")),
        }
    }
    fn binding(&self, expr: &Expr) -> syn::Result<(String, Binding)> {
        let name = Self::name(expr)?;
        let value =
            self.bindings.get(&name).cloned().ok_or_else(|| fail(expr, "unknown device value"))?;
        Ok((name, value))
    }
    fn memory(&self, expr: &Expr, write: bool, hbm: bool) -> syn::Result<(String, Binding)> {
        let (name, b) = self.binding(expr)?;
        let valid = match &b.kind {
            Kind::Vmem { writable, output } if !hbm => {
                if write {
                    *writable
                } else {
                    output.as_ref().is_none_or(|name| self.written.contains(name))
                }
            }
            Kind::Hbm { writable, output } if hbm => {
                if write {
                    *writable
                } else {
                    output.as_ref().is_none_or(|name| self.written.contains(name))
                }
            }
            Kind::Buffer { initialized, .. } if !hbm => {
                if write {
                    b.mutable
                } else {
                    *initialized
                }
            }
            _ => false,
        };
        if !valid {
            return Err(fail(
                expr,
                "wrong memory space, immutable destination, or uninitialized VMEM scratch",
            ));
        }
        Ok((name, b))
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
    fn tile(&mut self, expr: &Expr) -> syn::Result<TokenStream> {
        self.spend(expr)?;
        let k = self.builder.clone();
        match expr {
            Expr::Path(_) => {
                let (_, b) = self.binding(expr)?;
                if !matches!(b.kind, Kind::Tile) {
                    return Err(fail(expr, "expected a tile value, not an allocation"));
                }
                let id = b.id;
                Ok(quote!(#id))
            }
            Expr::Paren(p) => self.tile(&p.expr),
            Expr::Binary(b) => {
                let method = match b.op {
                    syn::BinOp::Add(_) => "add",
                    syn::BinOp::Sub(_) => "sub",
                    syn::BinOp::Mul(_) => "mul",
                    syn::BinOp::Div(_) => "div",
                    _ => return Err(fail(b, "unsupported tile operator")),
                };
                let method = Ident::new(method, Span::mixed_site());
                let literal_lhs = literal(&b.left);
                let literal_rhs = literal(&b.right);
                if literal_lhs.is_some() && literal_rhs.is_some() {
                    return Err(fail(b, "a tile operation needs a tile operand"));
                }
                if let Some(value) = literal_lhs.or(literal_rhs) {
                    let left = literal(&b.left).is_some();
                    let tile = self.tile(if left { &b.right } else { &b.left })?;
                    let t = self.fresh();
                    let scalar = self.fresh();
                    let operation = if left {
                        quote!(#k.#method(#scalar, #t)?)
                    } else {
                        quote!(#k.#method(#t, #scalar)?)
                    };
                    return Ok(
                        quote!({ let #t = #tile; let #scalar = #k.splat(#value, #t)?; #operation }),
                    );
                }
                let a = self.tile(&b.left)?;
                let b = self.tile(&b.right)?;
                let x = self.fresh();
                let y = self.fresh();
                Ok(quote!({ let #x = #a; let #y = #b; #k.#method(#x, #y)? }))
            }
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Neg(_)) => {
                let x = self.tile(&u.expr)?;
                Ok(quote!({ let value = #x; #k.neg(value)? }))
            }
            Expr::MethodCall(m) if m.method == "cast" && m.args.is_empty() => {
                let args = m
                    .turbofish
                    .as_ref()
                    .ok_or_else(|| fail(m, "cast needs one explicit element type"))?;
                if args.args.len() != 1 {
                    return Err(fail(m, "cast needs one explicit element type"));
                }
                let dtype = self.parameters.element(&args.args[0])?;
                let dtype_value = self
                    .element_values
                    .get(&dtype.to_token_stream().to_string())
                    .cloned()
                    .unwrap_or_else(|| quote!(<#dtype as ::tpu_dsl::device::Element>::DTYPE));
                let x = self.tile(&m.receiver)?;
                Ok(quote!({ let value = #x; #k.cast(value, #dtype_value)? }))
            }
            Expr::MethodCall(m)
                if m.method == "transpose" && m.args.is_empty() && m.turbofish.is_none() =>
            {
                let x = self.tile(&m.receiver)?;
                Ok(quote!({ let value = #x; #k.transpose(value)? }))
            }
            Expr::Call(c) => {
                let seg = Self::call_name(c)?;
                if !matches!(seg.arguments, PathArguments::None) {
                    return Err(fail(
                        c,
                        "helper/intrinsic type arguments are inferred; only vmem and cast accept explicit types",
                    ));
                }
                match seg.ident.to_string().as_str() {
                    "load" if c.args.len() == 1 => {
                        if !self.stack.is_empty() {
                            return Err(fail(c, "tile helpers cannot access allocations"));
                        }
                        let (_, b) = self.memory(&c.args[0], false, false)?;
                        let id = b.id;
                        Ok(quote!(#k.load(&#id)?))
                    }
                    "dot" if c.args.len() == 2 => {
                        let a = self.tile(&c.args[0])?;
                        let b = self.tile(&c.args[1])?;
                        let x = self.fresh();
                        let y = self.fresh();
                        Ok(quote!({ let #x = #a; let #y = #b; #k.dot(#x, #y)? }))
                    }
                    "exp" | "sqrt" | "tanh" if c.args.len() == 1 => {
                        let method = &seg.ident;
                        let x = self.tile(&c.args[0])?;
                        Ok(quote!({ let value = #x; #k.#method(value)? }))
                    }
                    _ => self.helper(c),
                }
            }
            _ => Err(fail(expr, "unsupported device expression")),
        }
    }
    fn helper(&mut self, call: &syn::ExprCall) -> syn::Result<TokenStream> {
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
        let values = call.args.iter().map(|arg| self.tile(arg)).collect::<syn::Result<Vec<_>>>()?;
        let saved = std::mem::take(&mut self.bindings);
        let saved_parameters = std::mem::replace(&mut self.parameters, Parameters::parse(&helper)?);
        let saved_elements = std::mem::take(&mut self.element_values);
        self.stack.push(name);
        let mut emitted = Vec::new();
        for (arg, value) in helper.sig.inputs.iter().zip(values) {
            let FnArg::Typed(arg) = arg else {
                return Err(fail(arg, "expected a tile parameter"));
            };
            let Pat::Ident(p) = &*arg.pat else {
                return Err(fail(arg, "expected a tile parameter"));
            };
            let id = self.fresh();
            let (_, ty) = self.parameters.tile(&arg.ty, &["Tile"])?;
            let element_name = ty.element.to_token_stream().to_string();
            if self.parameters.types.contains(&element_name) {
                self.element_values.entry(element_name).or_insert_with(|| quote!(#id.dtype()));
            }
            self.bindings.insert(
                p.ident.to_string(),
                Binding { id: id.clone(), kind: Kind::Tile, mutable: false },
            );
            emitted.push(quote!(let #id = #value;));
        }
        let body = self.helper_body(&helper)?;
        self.stack.pop();
        self.bindings = saved;
        self.parameters = saved_parameters;
        self.element_values = saved_elements;
        Ok(quote!({ #(#emitted)* #body }))
    }
    fn helper_body(&mut self, helper: &ItemFn) -> syn::Result<TokenStream> {
        let mut emitted = Vec::new();
        for (index, stmt) in helper.block.stmts.iter().enumerate() {
            match stmt {
                Stmt::Local(l) => {
                    let p = plain_binding(&l.pat)?;
                    let value = self.tile(initializer(l)?)?;
                    let id = self.fresh();
                    self.bindings.insert(
                        p.ident.to_string(),
                        Binding {
                            id: id.clone(),
                            kind: Kind::Tile,
                            mutable: p.mutability.is_some(),
                        },
                    );
                    emitted.push(quote!(let #id = #value;));
                }
                Stmt::Expr(Expr::Assign(a), Some(_)) => emitted.push(self.assign(a)?),
                Stmt::Expr(Expr::Binary(b), Some(_)) => emitted.push(self.compound(b)?),
                Stmt::Expr(Expr::ForLoop(f), _) => emitted.push(self.for_loop(f)?),
                Stmt::Expr(expr, None) if index + 1 == helper.block.stmts.len() => {
                    let result = self.tile(expr)?;
                    return Ok(quote!({ #(#emitted)* #result }));
                }
                _ => {
                    return Err(fail(
                        stmt,
                        "helpers support immutable tile bindings and a final returned expression",
                    ));
                }
            }
        }
        Err(fail(helper, "helper needs a returned tile expression"))
    }
    fn assign(&mut self, assignment: &syn::ExprAssign) -> syn::Result<TokenStream> {
        let (name, binding) = self.binding(&assignment.left)?;
        if !binding.mutable || !matches!(binding.kind, Kind::Tile) {
            return Err(fail(assignment, "assignment requires a mutable tile local"));
        }
        let value = self.tile(&assignment.right)?;
        let id = self.fresh();
        self.bindings.insert(name, Binding { id: id.clone(), ..binding });
        Ok(quote!(let #id = #value;))
    }
    fn compound(&mut self, binary: &syn::ExprBinary) -> syn::Result<TokenStream> {
        let op = match binary.op {
            syn::BinOp::AddAssign(_) => syn::BinOp::Add(Default::default()),
            syn::BinOp::SubAssign(_) => syn::BinOp::Sub(Default::default()),
            syn::BinOp::MulAssign(_) => syn::BinOp::Mul(Default::default()),
            syn::BinOp::DivAssign(_) => syn::BinOp::Div(Default::default()),
            _ => return Err(fail(binary, "expected +=, -=, *= or /= on a mutable tile")),
        };
        self.assign(&syn::ExprAssign {
            attrs: Vec::new(),
            left: binary.left.clone(),
            eq_token: Default::default(),
            right: Box::new(Expr::Binary(syn::ExprBinary {
                attrs: Vec::new(),
                left: binary.left.clone(),
                op,
                right: binary.right.clone(),
            })),
        })
    }
    fn for_loop(&mut self, loop_: &syn::ExprForLoop) -> syn::Result<TokenStream> {
        if loop_.label.is_some() || !matches!(&*loop_.pat, Pat::Wild(_)) {
            return Err(fail(loop_, "this loop subset uses for _ in LOWER..UPPER"));
        }
        let Expr::Range(range) = &*loop_.expr else {
            return Err(fail(loop_, "expected a literal half-open range"));
        };
        if !matches!(range.limits, syn::RangeLimits::HalfOpen(_)) {
            return Err(fail(range, "expected LOWER..UPPER"));
        }
        let bound = |e: &Option<Box<Expr>>| -> syn::Result<i32> {
            if let Some(e) = e
                && let Expr::Lit(l) = &**e
                && let syn::Lit::Int(n) = &l.lit
            {
                return n.base10_parse::<i32>().map_err(|_| fail(e, "loop bound exceeds i32"));
            }
            Err(fail(range, "loop bounds must be nonnegative i32 literals"))
        };
        let (start, end) = (bound(&range.start)?, bound(&range.end)?);
        let mut carried = Vec::new();
        for stmt in &loop_.body.stmts {
            let target = match stmt {
                Stmt::Expr(Expr::Assign(a), Some(_)) => Some(&*a.left),
                Stmt::Expr(Expr::Binary(b), Some(_))
                    if matches!(
                        b.op,
                        syn::BinOp::AddAssign(_)
                            | syn::BinOp::SubAssign(_)
                            | syn::BinOp::MulAssign(_)
                            | syn::BinOp::DivAssign(_)
                    ) =>
                {
                    Some(&*b.left)
                }
                _ => None,
            };
            if let Some(target) = target {
                let (name, b) = self.binding(target)?;
                if !b.mutable || !matches!(b.kind, Kind::Tile) {
                    return Err(fail(target, "loop carries must be mutable tile locals"));
                }
                if !carried.iter().any(|(n, _)| n == &name) {
                    carried.push((name, b));
                }
            }
        }
        let saved = self.bindings.clone();
        let initial = nested_tuple(carried.iter().map(|(_, b)| b.id.to_token_stream()));
        let mut parameters = Vec::new();
        for (name, binding) in &carried {
            let id = self.fresh();
            parameters.push(id.to_token_stream());
            self.bindings.insert(name.clone(), Binding { id, ..binding.clone() });
        }
        let pattern = nested_tuple(parameters);
        let mut body = Vec::new();
        for stmt in &loop_.body.stmts {
            match stmt {
                Stmt::Local(l) => {
                    let p = plain_binding(&l.pat)?;
                    if self.bindings.contains_key(&p.ident.to_string()) {
                        return Err(fail(
                            p,
                            "locals inside a carried loop cannot shadow outer values",
                        ));
                    }
                    let value = self.tile(initializer(l)?)?;
                    let id = self.fresh();
                    self.bindings.insert(
                        p.ident.to_string(),
                        Binding {
                            id: id.clone(),
                            kind: Kind::Tile,
                            mutable: p.mutability.is_some(),
                        },
                    );
                    body.push(quote!(let #id = #value;));
                }
                Stmt::Expr(Expr::Assign(a), Some(_)) => body.push(self.assign(a)?),
                Stmt::Expr(Expr::Binary(b), Some(_)) => body.push(self.compound(b)?),
                _ => {
                    return Err(fail(
                        stmt,
                        "loop bodies support tile bindings and assignments; nested loops and memory transfers are not supported yet",
                    ));
                }
            }
        }
        let result =
            nested_tuple(carried.iter().map(|(name, _)| self.bindings[name].id.to_token_stream()));
        self.bindings = saved;
        let mut outputs = Vec::new();
        for (name, binding) in carried {
            let id = self.fresh();
            outputs.push(id.to_token_stream());
            self.bindings.insert(name, Binding { id, ..binding });
        }
        let outputs = nested_tuple(outputs);
        let k = &self.builder;
        Ok(quote!(let #outputs = #k.fori_loop(#start, #end, #initial, |#k, _, #pattern| {
            #(#body)* Ok(#result)
        })?;))
    }
    fn local(&mut self, local: &syn::Local) -> syn::Result<TokenStream> {
        let init = initializer(local)?;
        let k = self.builder.clone();
        let args = self.args.clone();
        if let Expr::Call(c) = init {
            let seg = Self::call_name(c)?;
            match seg.ident.to_string().as_str() {
                "wait" if c.args.len() == 1 && matches!(seg.arguments, PathArguments::None) => {
                    let (_, b) = self.binding(&c.args[0])?;
                    let Kind::Dma { ty } = b.kind else {
                        return Err(fail(c, "wait expects an owned DMA"));
                    };
                    let Pat::Tuple(tuple) = &local.pat else {
                        return Err(fail(
                            local,
                            "bind wait as let (buffer, semaphore) = wait(dma)",
                        ));
                    };
                    if tuple.elems.len() != 2 {
                        return Err(fail(tuple, "wait returns (buffer, semaphore)"));
                    }
                    let buffer =
                        self.bind_pattern(&tuple.elems[0], Kind::Buffer { ty, initialized: true })?;
                    let semaphore = self.bind_pattern(&tuple.elems[1], Kind::Semaphore)?;
                    let dma = b.id;
                    if !self.pending_dmas.remove(&dma.to_string()) {
                        return Err(fail(c, "DMA was already waited for"));
                    }
                    return Ok(quote!(let (#buffer, #semaphore) = #k.wait(#dma);));
                }
                "vmem" if c.args.is_empty() => {
                    let PathArguments::AngleBracketed(parameters) = &seg.arguments else {
                        return Err(fail(c, "vmem requires explicit element and dimensions"));
                    };
                    let ty = self.parameters.tile_args(parameters)?;
                    let spec = ty.spec();
                    let index = self.scratch.len();
                    self.scratch
                        .push(quote!(.scratch(::tpu_dsl::__private::ScratchSpec::Vmem(#spec))));
                    let id =
                        self.bind_pattern(&local.pat, Kind::Buffer { ty, initialized: false })?;
                    return Ok(quote!(let #id = #args.take_vmem(#index)?;));
                }
                "semaphore"
                    if c.args.is_empty() && matches!(seg.arguments, PathArguments::None) =>
                {
                    let index = self.scratch.len();
                    self.scratch
                        .push(quote!(.scratch(::tpu_dsl::__private::ScratchSpec::DmaSemaphore)));
                    let id = self.bind_pattern(&local.pat, Kind::Semaphore)?;
                    return Ok(quote!(let #id = #args.take_semaphore(#index)?;));
                }
                "copy_in" | "copy_out"
                    if c.args.len() == 3 && matches!(seg.arguments, PathArguments::None) =>
                {
                    let incoming = seg.ident == "copy_in";
                    let (buffer_arg, hbm_arg) =
                        if incoming { (&c.args[1], &c.args[0]) } else { (&c.args[0], &c.args[1]) };
                    let (_, buffer) = self.binding(buffer_arg)?;
                    let Kind::Buffer { ty, initialized } = buffer.kind else {
                        return Err(fail(buffer_arg, "DMA requires owned VMEM scratch"));
                    };
                    if !incoming && !initialized {
                        return Err(fail(buffer_arg, "cannot copy uninitialized scratch to HBM"));
                    }
                    let (_, hbm) = self.memory(hbm_arg, !incoming, true)?;
                    let (_, semaphore) = self.binding(&c.args[2])?;
                    if !matches!(semaphore.kind, Kind::Semaphore) {
                        return Err(fail(&c.args[2], "expected an owned DMA semaphore"));
                    }
                    if let Kind::Hbm { output: Some(name), .. } = &hbm.kind
                        && !incoming
                    {
                        self.written.insert(name.clone());
                    }
                    let (buffer, hbm, semaphore) = (buffer.id, hbm.id, semaphore.id);
                    let value = if incoming {
                        quote!(#k.copy_in(#hbm, #buffer, #semaphore)?)
                    } else {
                        quote!(#k.copy_out(#buffer, #hbm, #semaphore)?)
                    };
                    let id = self.bind_pattern(&local.pat, Kind::Dma { ty })?;
                    self.pending_dmas.insert(id.to_string());
                    return Ok(quote!(let #id = #value;));
                }
                _ => {}
            }
        }
        let value = self.tile(init)?;
        let id = self.bind_pattern(&local.pat, Kind::Tile)?;
        Ok(quote!(let #id = #value;))
    }
    fn bind_pattern(&mut self, pattern: &Pat, kind: Kind) -> syn::Result<TokenStream> {
        if matches!(pattern, Pat::Wild(_)) {
            return Ok(quote!(_));
        }
        let p = plain_binding(pattern)?;
        let id = self.fresh();
        self.bindings.insert(
            p.ident.to_string(),
            Binding { id: id.clone(), kind, mutable: p.mutability.is_some() },
        );
        Ok(quote!(#id))
    }
    fn store(&mut self, call: &syn::ExprCall) -> syn::Result<TokenStream> {
        let seg = Self::call_name(call)?;
        if seg.ident != "store"
            || call.args.len() != 2
            || !matches!(seg.arguments, PathArguments::None)
        {
            return Err(fail(call, "expected store(destination, tile)"));
        }
        let value = self.tile(&call.args[1])?;
        let (name, b) = self.memory(&call.args[0], true, false)?;
        if let Kind::Vmem { output: Some(name), .. } = &b.kind {
            self.written.insert(name.clone());
        }
        if let Some(Binding { kind: Kind::Buffer { initialized, .. }, .. }) =
            self.bindings.get_mut(&name)
        {
            *initialized = true;
        }
        let id = b.id;
        let k = &self.builder;
        Ok(quote!({ let value = #value; #k.store(&#id, value)?; }))
    }
}

fn nested_tuple(values: impl IntoIterator<Item = TokenStream>) -> TokenStream {
    let values: Vec<_> = values.into_iter().collect();
    values.into_iter().rev().fold(quote!(()), |tail, value| quote!((#value, #tail)))
}

// Materialize f32/i32 *before* widening for the builder's f64 splat API, so
// Rust literal rounding agrees with the preserved function's scalar type.
fn literal(expr: &Expr) -> Option<TokenStream> {
    fn element(expr: &Expr) -> Option<TokenStream> {
        match expr {
            Expr::Lit(l) => match &l.lit {
                syn::Lit::Float(n) if n.suffix().is_empty() || n.suffix() == "f32" => {
                    Some(quote!(f32))
                }
                syn::Lit::Int(n) if n.suffix().is_empty() || n.suffix() == "i32" => {
                    Some(quote!(i32))
                }
                _ => None,
            },
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Neg(_)) => element(&u.expr),
            Expr::Paren(p) => element(&p.expr),
            _ => None,
        }
    }
    let ty = element(expr)?;
    Some(quote!({ let scalar: #ty = #expr; scalar as f64 }))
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
        } else {
            let (_, ty) = parameters.tile(&arg.ty, &["Tile"])?;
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
            parameters.tile(ty, &["Tile"])?;
        }
        _ => return Err(fail(&f.sig, "entry writes outputs; helpers return a typed Tile")),
    }
    Ok(parameters)
}

fn entry(
    f: &ItemFn,
    helpers: &HashMap<String, ItemFn>,
    budget: &mut usize,
) -> syn::Result<TokenStream> {
    let parameters = validate(f, true)?;
    let k = Ident::new("__tpu_builder", Span::mixed_site());
    let args = Ident::new("__tpu_args", Span::mixed_site());
    let mut lower = Lower {
        bindings: HashMap::new(),
        helpers,
        parameters,
        element_values: HashMap::new(),
        builder: k.clone(),
        args: args.clone(),
        next: 0,
        scratch: Vec::new(),
        written: HashSet::new(),
        pending_dmas: HashSet::new(),
        stack: Vec::new(),
        budget,
    };
    let mut inputs = 0usize;
    let mut outputs = 0usize;
    let mut specs = Vec::new();
    let mut refs = Vec::new();
    let mut required = Vec::new();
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
        let name = p.ident.to_string();
        let output = writable.then(|| name.clone());
        if writable {
            required.push(name.clone());
        }
        let kind = if space == "Vmem" {
            Kind::Vmem { writable, output }
        } else {
            Kind::Hbm { writable, output }
        };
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
        lower.bindings.insert(name, Binding { id, kind, mutable: false });
    }
    let mut body = Vec::new();
    for stmt in &f.block.stmts {
        match stmt {
            Stmt::Local(l) => body.push(lower.local(l)?),
            Stmt::Expr(Expr::Call(c), Some(_)) => body.push(lower.store(c)?),
            Stmt::Expr(Expr::Assign(a), Some(_)) => body.push(lower.assign(a)?),
            Stmt::Expr(Expr::Binary(b), Some(_)) => body.push(lower.compound(b)?),
            Stmt::Expr(Expr::ForLoop(f), _) => body.push(lower.for_loop(f)?),
            _ => {
                return Err(fail(
                    stmt,
                    "entry statements support let, DMA wait destructuring, and store",
                ));
            }
        }
    }
    if required.iter().any(|name| !lower.written.contains(name)) {
        return Err(fail(&f.sig, "every output needs a complete store or an outgoing DMA"));
    }
    if outputs == 0 {
        return Err(fail(&f.sig, "entry needs an output"));
    }
    if !lower.pending_dmas.is_empty() {
        return Err(fail(&f.sig, "all started DMA transfers must be waited for"));
    }
    let scratch = lower.scratch;
    let (name, vis, generics) = (&f.sig.ident, &f.vis, &f.sig.generics);
    let kernel_name = name.to_string();
    Ok(quote! {
        #vis fn #name #generics () -> ::std::result::Result<::tpu_dsl::__private::Kernel, ::tpu_dsl::__private::KernelError> {
            ::tpu_dsl::__private::Kernel::builder(#kernel_name).checked_memory() #(#specs)* #(#scratch)*
                .build(|#k, #args| { #(#refs)* #(#body)* Ok(()) })
        }
    })
}

pub(super) fn lower_module(module: ItemMod) -> syn::Result<TokenStream> {
    if !module.attrs.is_empty() {
        return Err(fail(&module.attrs[0], "module attributes are unsupported"));
    }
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
        let is_entry = f.attrs.len() == 1
            && f.attrs[0].path().is_ident("entry")
            && matches!(f.attrs[0].meta, syn::Meta::Path(_));
        if !f.attrs.is_empty() && !is_entry {
            return Err(fail(&f.attrs[0], "only #[entry] is supported on a device function"));
        }
        f.attrs.clear();
        validate(&f, is_entry)?;
        let mut witness = f.clone();
        witness.vis = syn::Visibility::Inherited;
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
        let mut lower = Lower {
            bindings: HashMap::new(),
            helpers: &helpers,
            parameters: Parameters::parse(helper)?,
            element_values: HashMap::new(),
            builder: format_ident!("__tpu_builder"),
            args: format_ident!("__tpu_args"),
            next: 0,
            scratch: Vec::new(),
            written: HashSet::new(),
            pending_dmas: HashSet::new(),
            stack: vec![helper.sig.ident.to_string()],
            budget: &mut budget,
        };
        for arg in &helper.sig.inputs {
            if let FnArg::Typed(arg) = arg {
                let p = plain_binding(&arg.pat)?;
                let id = lower.fresh();
                lower
                    .bindings
                    .insert(p.ident.to_string(), Binding { id, kind: Kind::Tile, mutable: false });
            }
        }
        lower.helper_body(helper)?;
    }
    let lowered =
        entries.iter().map(|f| entry(f, &helpers, &mut budget)).collect::<syn::Result<Vec<_>>>()?;
    let (vis, name) = (&module.vis, &module.ident);
    Ok(quote! {
        #vis mod #name {
            #[allow(unused_imports)] use ::tpu_dsl::device::*;
            /// Captured pre-expansion Rust tokens; comments/formatting are not retained.
            pub const __TPU_SOURCE: &str = #captured;
            #[allow(dead_code, unused_variables, unused_mut, unreachable_code)]
            mod __tpu_typecheck {
                use ::tpu_dsl::device::*;
                #(#typed)*
            }
            #(#lowered)*
        }
    })
}
