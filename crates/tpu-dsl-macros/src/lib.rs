//! Procedural syntax lowering for `tpu-dsl`.
use std::collections::{HashMap, HashSet};
use syn::visit::Visit;

mod kiln;
mod typed;

use proc_macro::TokenStream;
use proc_macro2::{Ident, Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::{
    BinOp, Expr, ExprCall, FnArg, GenericArgument, Item, ItemFn, ItemMod, Pat, PathArguments,
    ReturnType, Stmt, Type, parse_macro_input, spanned::Spanned,
};

/// Lower the documented restricted DSL into a checked Mosaic kernel builder.
#[proc_macro_attribute]
pub fn kernel(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return syn::Error::new(Span::call_site(), "kernel does not accept attributes")
            .to_compile_error()
            .into();
    }
    let function = parse_macro_input!(item as ItemFn);
    let mut budget = usize::MAX;
    match lower(function, &HashMap::new(), &mut budget) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Input,
    Output,
    Tile,
}
#[derive(Clone)]
struct Binding {
    role: Role,
    ident: Ident,
}
const MODULE_EXPANSION_BUDGET: usize = 10_000;
const MAX_HELPER_DEPTH: usize = 64;

struct Lower<'a> {
    bindings: HashMap<String, Binding>,
    next: usize,
    builder: Ident,
    helpers: &'a HashMap<String, ItemFn>,
    stack: Vec<String>,
    in_helper: bool,
    budget: &'a mut usize,
}
impl Lower<'_> {
    fn fresh(&mut self) -> Ident {
        let n = self.next;
        self.next += 1;
        format_ident!("__tpu_dsl_{n}", span = Span::mixed_site())
    }
    fn lookup(&self, expr: &Expr, role: Role) -> syn::Result<Ident> {
        if let Expr::Path(path) = expr
            && path.qself.is_none()
            && let Some(name) = path.path.get_ident()
            && let Some(binding) = self.bindings.get(&name.to_string())
            && binding.role == role
        {
            return Ok(binding.ident.clone());
        }
        let expected = match role {
            Role::Input => "input parameter",
            Role::Output => "output parameter",
            Role::Tile => "tile binding",
        };
        Err(syn::Error::new(expr.span(), format!("expected a {expected}")))
    }
    fn call<'a>(&self, call: &'a ExprCall, name: &str, count: usize) -> syn::Result<Vec<&'a Expr>> {
        if !matches!(&*call.func, Expr::Path(p) if p.path.is_ident(name))
            || call.args.len() != count
        {
            return Err(syn::Error::new(
                call.span(),
                format!("expected {name} with {count} argument(s)"),
            ));
        }
        Ok(call.args.iter().collect())
    }
    fn expr(&mut self, expr: &Expr) -> syn::Result<Tokens> {
        if *self.budget == 0 {
            return Err(syn::Error::new(
                expr.span(),
                "device module expansion budget exceeded (10000 expression visits)",
            ));
        }
        *self.budget -= 1;
        let builder = self.builder.clone();
        match expr {
            Expr::Path(_) => {
                let name = self.lookup(expr, Role::Tile)?;
                Ok(quote!(#name))
            }
            Expr::Paren(p) => self.expr(&p.expr),
            Expr::Unary(u) if matches!(u.op, syn::UnOp::Neg(_)) => {
                let value = self.expr(&u.expr)?;
                let tmp = self.fresh();
                Ok(quote!({ let #tmp = #value; #builder.neg(#tmp)? }))
            }
            Expr::Binary(b) => {
                let method = match b.op {
                    BinOp::Add(_) => "add",
                    BinOp::Sub(_) => "sub",
                    BinOp::Mul(_) => "mul",
                    BinOp::Div(_) => "div",
                    _ => return Err(syn::Error::new(b.op.span(), "unsupported tile operator")),
                };
                let lhs = self.expr(&b.left)?;
                let rhs = self.expr(&b.right)?;
                let l = self.fresh();
                let r = self.fresh();
                let method = Ident::new(method, Span::mixed_site());
                Ok(quote!({ let #l = #lhs; let #r = #rhs; #builder.#method(#l, #r)? }))
            }
            Expr::Call(call)
                if !self.in_helper
                    && matches!(&*call.func, Expr::Path(p) if p.path.is_ident("load")) =>
            {
                let args = self.call(call, "load", 1)?;
                let src = self.lookup(args[0], Role::Input)?;
                Ok(quote!(#builder.load(&#src)?))
            }
            Expr::Call(call)
                if !self.in_helper
                    && matches!(&*call.func, Expr::Path(p) if p.path.is_ident("dot")) =>
            {
                let args = self.call(call, "dot", 2)?;
                let a = self.expr(args[0])?;
                let b = self.expr(args[1])?;
                let l = self.fresh();
                let r = self.fresh();
                Ok(quote!({ let #l = #a; let #r = #b; #builder.dot(#l, #r)? }))
            }
            Expr::Call(call) if !self.helpers.is_empty() => self.helper_call(call),
            _ => Err(syn::Error::new(
                expr.span(),
                "unsupported DSL expression; expected a tile, load, dot, or arithmetic",
            )),
        }
    }
    fn helper_call(&mut self, call: &ExprCall) -> syn::Result<Tokens> {
        let Expr::Path(path) = &*call.func else {
            return Err(syn::Error::new(call.span(), "expected a helper name"));
        };
        let Some(name) = path.path.get_ident() else {
            return Err(syn::Error::new(path.span(), "expected an unqualified helper name"));
        };
        let key = name.to_string();
        let Some(helper) = self.helpers.get(&key) else {
            return Err(syn::Error::new(name.span(), "unknown or unsupported DSL function"));
        };
        if self.stack.contains(&key) {
            return Err(syn::Error::new(name.span(), "recursive device helpers are unsupported"));
        }
        if self.stack.len() >= MAX_HELPER_DEPTH {
            return Err(syn::Error::new(name.span(), "device helper expansion depth exceeds 64"));
        }
        if helper.sig.inputs.len() != call.args.len() {
            return Err(syn::Error::new(call.span(), "helper argument count mismatch"));
        }
        let mut argument_values = Vec::new();
        for arg in &call.args {
            argument_values.push(self.expr(arg)?);
        }
        let saved = std::mem::take(&mut self.bindings);
        let old_helper = self.in_helper;
        self.in_helper = true;
        self.stack.push(key);
        let mut emitted = Vec::new();
        for (arg, value) in helper.sig.inputs.iter().zip(argument_values) {
            let FnArg::Typed(arg) = arg else {
                return Err(syn::Error::new(arg.span(), "expected tile parameter"));
            };
            let Pat::Ident(pat) = &*arg.pat else {
                return Err(syn::Error::new(arg.pat.span(), "expected tile parameter"));
            };
            let id = self.fresh();
            self.bindings
                .insert(pat.ident.to_string(), Binding { role: Role::Tile, ident: id.clone() });
            emitted.push(quote!(let #id = #value;));
        }
        let result = self.helper_body(helper)?;
        self.stack.pop();
        self.in_helper = old_helper;
        self.bindings = saved;
        Ok(quote!({ #(#emitted)* #result }))
    }
    fn helper_body(&mut self, helper: &ItemFn) -> syn::Result<Tokens> {
        let mut emitted = Vec::new();
        let mut stmts = helper.block.stmts.iter().peekable();
        while let Some(stmt) = stmts.next() {
            match stmt {
                Stmt::Local(local) => {
                    let Pat::Ident(pat) = &local.pat else {
                        return Err(syn::Error::new(
                            local.pat.span(),
                            "expected an immutable tile name",
                        ));
                    };
                    if pat.mutability.is_some() || pat.by_ref.is_some() || pat.subpat.is_some() {
                        return Err(syn::Error::new(pat.span(), "expected an immutable tile name"));
                    }
                    let init = local.init.as_ref().ok_or_else(|| {
                        syn::Error::new(local.span(), "tile binding needs an initializer")
                    })?;
                    if init.diverge.is_some() {
                        return Err(syn::Error::new(local.span(), "let-else is unsupported"));
                    }
                    let value = self.expr(&init.expr)?;
                    let id = self.fresh();
                    if self
                        .bindings
                        .insert(
                            pat.ident.to_string(),
                            Binding { role: Role::Tile, ident: id.clone() },
                        )
                        .is_some()
                    {
                        return Err(syn::Error::new(pat.span(), "DSL names cannot be rebound"));
                    }
                    emitted.push(quote!(let #id = #value;));
                }
                Stmt::Expr(expr, None) if stmts.peek().is_none() => {
                    let result = self.expr(expr)?;
                    return Ok(quote!({ #(#emitted)* #result }));
                }
                _ => {
                    return Err(syn::Error::new(
                        stmt.span(),
                        "helper requires immutable tile bindings followed by a return expression",
                    ));
                }
            }
        }
        Err(syn::Error::new(helper.block.span(), "helper requires a return expression"))
    }
}
struct AttributeCheck(Option<syn::Error>);
impl<'ast> Visit<'ast> for AttributeCheck {
    fn visit_attribute(&mut self, attr: &'ast syn::Attribute) {
        if self.0.is_none() {
            self.0 =
                Some(syn::Error::new(attr.span(), "attributes inside a kernel are unsupported"));
        }
    }
}
fn lower(
    function: ItemFn,
    helpers: &HashMap<String, ItemFn>,
    budget: &mut usize,
) -> syn::Result<Tokens> {
    let mut attr_check = AttributeCheck(None);
    for arg in &function.sig.inputs {
        attr_check.visit_fn_arg(arg);
    }
    attr_check.visit_block(&function.block);
    if let Some(error) = attr_check.0 {
        return Err(error);
    }

    let sig = &function.sig;
    if sig.asyncness.is_some()
        || sig.constness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
        || !matches!(sig.output, ReturnType::Default)
    {
        return Err(syn::Error::new(
            sig.span(),
            "kernel functions cannot have qualifiers, generics, or a return type",
        ));
    }
    let builder = Ident::new("__tpu_builder", Span::mixed_site());
    let args_ident = Ident::new("__tpu_args", Span::mixed_site());
    let mut lower = Lower {
        bindings: HashMap::new(),
        next: 0,
        builder: builder.clone(),
        helpers,
        stack: Vec::new(),
        in_helper: false,
        budget,
    };
    let mut specs = Vec::new();
    let mut refs = Vec::new();
    let mut inputs = 0usize;
    let mut outputs = 0usize;
    let mut unwritten = HashSet::new();
    for arg in &sig.inputs {
        let FnArg::Typed(arg) = arg else {
            return Err(syn::Error::new(
                arg.span(),
                "kernel parameters must be named inputs or outputs",
            ));
        };
        let Pat::Ident(pat) = &*arg.pat else {
            return Err(syn::Error::new(arg.pat.span(), "expected a parameter name"));
        };
        if pat.by_ref.is_some() || pat.mutability.is_some() || pat.subpat.is_some() {
            return Err(syn::Error::new(pat.span(), "parameter must be a plain name"));
        }
        let Type::Path(ty) = &*arg.ty else {
            return Err(syn::Error::new(
                arg.ty.span(),
                "expected Input<ROWS, COLS> or Output<ROWS, COLS>",
            ));
        };
        if ty.qself.is_some() || ty.path.segments.len() != 1 {
            return Err(syn::Error::new(
                ty.span(),
                "expected Input<ROWS, COLS> or Output<ROWS, COLS>",
            ));
        }
        let seg = &ty.path.segments[0];
        let (role, index, method) = if seg.ident == "Input" {
            let i = inputs;
            inputs += 1;
            (Role::Input, i, format_ident!("input"))
        } else if seg.ident == "Output" {
            let i = outputs;
            outputs += 1;
            (Role::Output, i, format_ident!("output"))
        } else {
            return Err(syn::Error::new(seg.span(), "expected Input or Output"));
        };
        let PathArguments::AngleBracketed(generic) = &seg.arguments else {
            return Err(syn::Error::new(seg.span(), "expected two positive literal dimensions"));
        };
        if generic.args.len() != 2 {
            return Err(syn::Error::new(
                generic.span(),
                "expected two positive literal dimensions",
            ));
        }
        let mut dims = Vec::new();
        for dimension in &generic.args {
            let GenericArgument::Const(Expr::Lit(lit)) = dimension else {
                return Err(syn::Error::new(
                    dimension.span(),
                    "dimension must be a positive integer literal",
                ));
            };
            let syn::Lit::Int(value) = &lit.lit else {
                return Err(syn::Error::new(
                    lit.span(),
                    "dimension must be a positive integer literal",
                ));
            };
            let size: i64 = value.base10_parse()?;
            if size <= 0 {
                return Err(syn::Error::new(value.span(), "dimension must be positive"));
            }
            dims.push(size);
        }
        let name = pat.ident.to_string();
        if role == Role::Output {
            unwritten.insert(name.clone());
        }
        let id = lower.fresh();
        if lower.bindings.insert(name, Binding { role, ident: id.clone() }).is_some() {
            return Err(syn::Error::new(pat.span(), "duplicate DSL name"));
        }
        let (m, n) = (dims[0], dims[1]);
        specs.push(quote!(.#method(::tpu_dsl::__private::OperandSpec::vmem(::tpu_dsl::__private::spec::f32([#m, #n])))));
        refs.push(quote!(let #id = #args_ident.#method(#index)?;));
    }
    let mut body = Vec::new();
    for stmt in &function.block.stmts {
        match stmt {
            Stmt::Local(local) => {
                let Pat::Ident(pat) = &local.pat else {
                    return Err(syn::Error::new(
                        local.pat.span(),
                        "expected an immutable tile name",
                    ));
                };
                if pat.mutability.is_some() || pat.by_ref.is_some() || pat.subpat.is_some() {
                    return Err(syn::Error::new(pat.span(), "expected an immutable tile name"));
                }
                let init = local.init.as_ref().ok_or_else(|| {
                    syn::Error::new(local.span(), "tile binding needs an initializer")
                })?;
                if init.diverge.is_some() {
                    return Err(syn::Error::new(local.span(), "let-else is unsupported"));
                }
                let value = lower.expr(&init.expr)?;
                let id = lower.fresh();
                if lower
                    .bindings
                    .insert(pat.ident.to_string(), Binding { role: Role::Tile, ident: id.clone() })
                    .is_some()
                {
                    return Err(syn::Error::new(pat.span(), "DSL names cannot be rebound"));
                }
                body.push(quote!(let #id = #value;));
            }
            Stmt::Expr(Expr::Call(call), Some(_)) => {
                let call_args = lower.call(call, "store", 2)?;
                let dst = lower.lookup(call_args[0], Role::Output)?;
                if let Expr::Path(path) = call_args[0]
                    && let Some(name) = path.path.get_ident()
                {
                    unwritten.remove(&name.to_string());
                }
                let value = lower.expr(call_args[1])?;
                body.push(quote!({ let value = #value; #builder.store(&#dst, value)?; }));
            }
            _ => {
                return Err(syn::Error::new(
                    stmt.span(),
                    "unsupported DSL statement; expected let or store(...);",
                ));
            }
        }
    }
    if !unwritten.is_empty() {
        let mut names: Vec<_> = unwritten.into_iter().collect();
        names.sort();
        return Err(syn::Error::new(
            sig.span(),
            format!("outputs must be stored: {}", names.join(", ")),
        ));
    }
    let vis = &function.vis;
    let name = &sig.ident;
    let attrs = &function.attrs;
    let kernel_name = name.to_string();
    Ok(
        quote! { #(#attrs)* #vis fn #name() -> ::std::result::Result<::tpu_dsl::__private::Kernel, ::tpu_dsl::__private::KernelError> {
            ::tpu_dsl::__private::Kernel::builder(#kernel_name).checked_memory() #(#specs)* .build(|#builder, #args_ident| { #(#refs)* #(#body)* Ok(()) })
        } },
    )
}

/// Turn a Rust function into a Kiln kernel builder (`tpu_dsl::kiln::kernel`).
///
/// Operand parameters (`&Input<T, R, C>`, `&mut Output<T, R, C>`,
/// `&HbmInput`, `&mut HbmOutput`, `Buffer`, `Semaphore`, `&Scope`) become the
/// kernel's operands; the other parameters stay parameters of the function,
/// which returns `kiln::Result<kiln::Kernel>`. `for` over a range and `while`
/// run on the TPU unless marked `#[unroll]`; `if` and `match` on device
/// scalars become `scf.if`. See `tpu_dsl::kiln`.
#[proc_macro_attribute]
pub fn kiln_kernel(attr: TokenStream, item: TokenStream) -> TokenStream {
    match kiln::kernel(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Rewrite a Kiln helper's body like a kernel's (`tpu_dsl::kiln::function`):
/// device `for` / `while` unless `#[unroll]`, `if` and `match` on device
/// scalars. The signature is kept; the function returns a `kiln::Result`.
#[proc_macro_attribute]
pub fn kiln_function(attr: TokenStream, item: TokenStream) -> TokenStream {
    match kiln::function(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

/// Define a module of statically inlined device helpers and kernel entries.
///
/// Expansion is limited to 10,000 expression visits per module (including
/// validation of unused helpers) and 64 nested helper calls.
#[proc_macro_attribute]
pub fn module(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        return syn::Error::new(Span::call_site(), "module does not accept arguments")
            .to_compile_error()
            .into();
    }
    let module = parse_macro_input!(item as ItemMod);
    let result =
        if typed::recognizes(&module) { typed::lower_module(module) } else { lower_module(module) };
    match result {
        Ok(tokens) => tokens.into(),
        Err(error) => error.to_compile_error().into(),
    }
}

fn tile_type(ty: &Type) -> syn::Result<()> {
    let Type::Path(path) = ty else {
        return Err(syn::Error::new(ty.span(), "expected Tile<ROWS, COLS>"));
    };
    if path.qself.is_some() || path.path.segments.len() != 1 {
        return Err(syn::Error::new(ty.span(), "expected Tile<ROWS, COLS>"));
    }
    let segment = &path.path.segments[0];
    if segment.ident != "Tile" {
        return Err(syn::Error::new(ty.span(), "expected Tile<ROWS, COLS>"));
    }
    let PathArguments::AngleBracketed(args) = &segment.arguments else {
        return Err(syn::Error::new(ty.span(), "expected two positive literal dimensions"));
    };
    if args.args.len() != 2 {
        return Err(syn::Error::new(ty.span(), "expected two positive literal dimensions"));
    }
    for arg in &args.args {
        let GenericArgument::Const(Expr::Lit(lit)) = arg else {
            return Err(syn::Error::new(
                arg.span(),
                "dimension must be a positive integer literal",
            ));
        };
        let syn::Lit::Int(value) = &lit.lit else {
            return Err(syn::Error::new(
                arg.span(),
                "dimension must be a positive integer literal",
            ));
        };
        if value.base10_parse::<i64>()? <= 0 {
            return Err(syn::Error::new(value.span(), "dimension must be positive"));
        }
    }
    Ok(())
}

fn validate_helper(helper: &ItemFn) -> syn::Result<()> {
    let sig = &helper.sig;
    if !matches!(helper.vis, syn::Visibility::Inherited) {
        return Err(syn::Error::new(helper.vis.span(), "device helpers must be private"));
    }
    if sig.constness.is_some()
        || sig.asyncness.is_some()
        || sig.unsafety.is_some()
        || sig.abi.is_some()
        || sig.variadic.is_some()
        || !sig.generics.params.is_empty()
        || sig.generics.where_clause.is_some()
    {
        return Err(syn::Error::new(sig.span(), "helper qualifiers and generics are unsupported"));
    }
    let mut check = AttributeCheck(None);
    let mut names = HashSet::new();
    for arg in &sig.inputs {
        check.visit_fn_arg(arg);
        let FnArg::Typed(arg) = arg else {
            return Err(syn::Error::new(arg.span(), "expected a tile parameter"));
        };
        let Pat::Ident(pat) = &*arg.pat else {
            return Err(syn::Error::new(arg.pat.span(), "expected a tile parameter"));
        };
        if pat.mutability.is_some() || pat.by_ref.is_some() || pat.subpat.is_some() {
            return Err(syn::Error::new(pat.span(), "expected a plain tile parameter"));
        }
        if !names.insert(pat.ident.to_string()) {
            return Err(syn::Error::new(pat.span(), "duplicate DSL name"));
        }
        tile_type(&arg.ty)?;
    }
    check.visit_block(&helper.block);
    if let Some(error) = check.0 {
        return Err(error);
    }
    let ReturnType::Type(_, ty) = &sig.output else {
        return Err(syn::Error::new(sig.span(), "helper must return Tile<ROWS, COLS>"));
    };
    tile_type(ty)
}

fn lower_module(module: ItemMod) -> syn::Result<Tokens> {
    if !module.attrs.is_empty() {
        return Err(syn::Error::new(module.attrs[0].span(), "module attributes are unsupported"));
    }
    let Some((_, items)) = module.content else {
        return Err(syn::Error::new(module.ident.span(), "expected an inline module"));
    };
    let mut helpers = HashMap::new();
    let mut entries = Vec::new();
    let mut all = HashSet::new();
    let mut typed = Vec::new();
    for item in items {
        let Item::Fn(mut function) = item else {
            return Err(syn::Error::new(
                item.span(),
                "only helper and entry functions are supported",
            ));
        };
        let name = function.sig.ident.to_string();
        if !all.insert(name.clone()) {
            return Err(syn::Error::new(function.sig.ident.span(), "duplicate function name"));
        }
        if ["Tile", "Input", "Output", "load", "store", "dot", "__tpu_typecheck"]
            .contains(&name.as_str())
        {
            return Err(syn::Error::new(function.sig.ident.span(), "reserved DSL name"));
        }
        let is_entry = function.attrs.len() == 1
            && function.attrs[0].path().is_ident("entry")
            && matches!(function.attrs[0].meta, syn::Meta::Path(_));
        if !function.attrs.is_empty() && !is_entry {
            return Err(syn::Error::new(
                function.attrs[0].span(),
                "only the #[entry] function attribute is supported",
            ));
        }
        function.attrs.clear();
        let mut checked = function.clone();
        checked.vis = syn::Visibility::Inherited;
        typed.push(checked);
        if is_entry {
            entries.push(function);
        } else {
            validate_helper(&function)?;
            helpers.insert(name, function);
        }
    }
    let mut budget = MODULE_EXPANSION_BUDGET;
    // Validate every helper, including unused ones, so recursion and unsupported
    // syntax cannot hide outside the entry points.
    for helper in helpers.values() {
        let mut checker = Lower {
            bindings: HashMap::new(),
            next: 0,
            builder: Ident::new("__tpu_builder", Span::mixed_site()),
            helpers: &helpers,
            stack: vec![helper.sig.ident.to_string()],
            in_helper: true,
            budget: &mut budget,
        };
        for arg in &helper.sig.inputs {
            if let FnArg::Typed(arg) = arg
                && let Pat::Ident(pat) = &*arg.pat
            {
                let id = checker.fresh();
                checker
                    .bindings
                    .insert(pat.ident.to_string(), Binding { role: Role::Tile, ident: id });
            }
        }
        checker.helper_body(helper)?;
    }
    if entries.is_empty() {
        return Err(syn::Error::new(module.ident.span(), "module needs at least one #[entry]"));
    }
    let lowered = entries
        .into_iter()
        .map(|entry| lower(entry, &helpers, &mut budget))
        .collect::<syn::Result<Vec<_>>>()?;
    let vis = module.vis;
    let name = module.ident;
    Ok(quote! {
        #vis mod #name {
            #[allow(dead_code, unused_variables, unreachable_code)]
            mod __tpu_typecheck {
                // Uninhabited values make the following witnesses impossible to
                // call from host code. They exist only for rustc type checking.
                #[derive(Clone, Copy)] enum Tile<const R: usize, const C: usize> {}
                #[derive(Clone, Copy)] enum Input<const R: usize, const C: usize> {}
                #[derive(Clone, Copy)] enum Output<const R: usize, const C: usize> {}
                impl<const R: usize, const C: usize> ::std::ops::Add for Tile<R,C> { type Output = Self; fn add(self, _: Self) -> Self { match self {} } }
                impl<const R: usize, const C: usize> ::std::ops::Sub for Tile<R,C> { type Output = Self; fn sub(self, _: Self) -> Self { match self {} } }
                impl<const R: usize, const C: usize> ::std::ops::Mul for Tile<R,C> { type Output = Self; fn mul(self, _: Self) -> Self { match self {} } }
                impl<const R: usize, const C: usize> ::std::ops::Div for Tile<R,C> { type Output = Self; fn div(self, _: Self) -> Self { match self {} } }
                impl<const R: usize, const C: usize> ::std::ops::Neg for Tile<R,C> { type Output = Self; fn neg(self) -> Self { match self {} } }
                fn load<const R: usize, const C: usize>(x: Input<R,C>) -> Tile<R,C> { match x {} }
                fn store<const R: usize, const C: usize>(x: Output<R,C>, _: Tile<R,C>) { match x {} }
                fn dot<const M: usize, const K: usize, const N: usize>(x: Tile<M,K>, _: Tile<K,N>) -> Tile<M,N> { match x {} }
                #(#typed)*
            }
            #(#lowered)*
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rejected(source: &str, message: &str) {
        let function: ItemFn = syn::parse_str(source).unwrap();
        let mut budget = usize::MAX;
        let error = lower(function, &HashMap::new(), &mut budget).err().unwrap();
        assert!(error.to_string().contains(message), "{error}");
    }
    fn rejected_module(source: &str, message: &str) {
        let module: ItemMod = syn::parse_str(source).unwrap();
        let error = lower_module(module).err().unwrap();
        assert!(error.to_string().contains(message), "{error}");
    }
    #[test]
    fn bounds_device_expansion() {
        let mut source = String::from("mod m { fn f0(x: Tile<16,128>) -> Tile<16,128> { x }");
        for n in 1..16 {
            let prev = n - 1;
            source.push_str(&format!(
                "fn f{n}(x: Tile<16,128>) -> Tile<16,128> {{ f{prev}(x) + f{prev}(x) }}"
            ));
        }
        source.push_str(
            "#[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, load(x)); } }",
        );
        rejected_module(&source, "expansion budget exceeded");

        let mut source = String::from("mod m { fn f0(x: Tile<16,128>) -> Tile<16,128> { x }");
        for n in 1..70 {
            let prev = n - 1;
            source.push_str(&format!("fn f{n}(x: Tile<16,128>) -> Tile<16,128> {{ f{prev}(x) }}"));
        }
        source.push_str(
            "#[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, load(x)); } }",
        );
        rejected_module(&source, "expansion depth exceeds 64");
    }
    #[test]
    fn rejects_invalid_device_functions() {
        rejected_module(
            "mod m { fn f(x: Tile<16,128>) -> Tile<16,128> { f(x) } #[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, load(x)); } }",
            "recursive",
        );
        rejected_module(
            "mod m { fn f(x: Tile<16,128>) -> Tile<16,128> { other(x) } #[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, load(x)); } }",
            "unknown",
        );
        rejected_module(
            "mod m { fn f(x: Tile<16,128>) -> Tile<16,128> { x } #[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, f(load(x), load(x))); } }",
            "argument count",
        );
        rejected_module(
            "mod m { fn f(x: Tile<16,128>) -> Tile<16,128> { #[allow(unused)] let z = x; z } #[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, load(x)); } }",
            "attributes inside",
        );
        rejected_module(
            "mod m { fn f(x: Tile<0,128>) -> Tile<16,128> { x } #[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, load(x)); } }",
            "positive",
        );
        rejected_module(
            "mod m { fn f(x: Tile<16,128>) -> Tile<16,128> { let x = x; x } #[entry] fn e(x: Input<16,128>, y: Output<16,128>) { store(y, load(x)); } }",
            "rebound",
        );
    }
    #[test]
    fn rejects_unwritten_outputs_and_attributes() {
        rejected("fn f(o: Output<16, 128>) {}", "outputs must be stored");
        rejected("fn f(#[allow(unused)] x: Input<16, 128>) {}", "attributes inside");
        rejected(
            "fn f(x: Input<16, 128>) { #[allow(unused)] let y = load(x); }",
            "attributes inside",
        );
        rejected(
            "fn f(x: Input<16, 128>, o: Output<16, 128>) { store(o, #[allow(unused)] load(x)); }",
            "attributes inside",
        );
    }
    #[test]
    fn rejects_unsupported_constructs() {
        rejected(
            "fn f(x: Input<16, 128>, o: Output<16, 128>) { store(x, load(x)); }",
            "output parameter",
        );
        rejected(
            "fn f(x: Input<16, 128>, o: Output<16, 128>) { store(o, load(o)); }",
            "input parameter",
        );
        rejected("fn f(x: Input<16, 128>) { let y = arbitrary(); }", "unsupported DSL expression");
        rejected("fn f(x: Input<16, 128>) { let x = load(x); }", "cannot be rebound");
        rejected("fn f(x: Input<{ side_effect() }, 128>) {}", "positive integer literal");
        rejected("fn f(x: Input<0, 128>) {}", "positive");
        rejected("fn f(x: Input<16, 128>) { if true {} }", "unsupported DSL statement");
    }
}
