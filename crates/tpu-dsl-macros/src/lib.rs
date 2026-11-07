//! Procedural syntax lowering for `tpu-dsl`.
use std::collections::{HashMap, HashSet};
use syn::visit::Visit;

use proc_macro::TokenStream;
use proc_macro2::{Ident, Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::{
    BinOp, Expr, ExprCall, FnArg, GenericArgument, ItemFn, Pat, PathArguments, ReturnType, Stmt,
    Type, parse_macro_input, spanned::Spanned,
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
    match lower(function) {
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
struct Binding {
    role: Role,
    ident: Ident,
}
struct Lower {
    bindings: HashMap<String, Binding>,
    next: usize,
    builder: Ident,
}
impl Lower {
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
            Expr::Call(call) if matches!(&*call.func, Expr::Path(p) if p.path.is_ident("load")) => {
                let args = self.call(call, "load", 1)?;
                let src = self.lookup(args[0], Role::Input)?;
                Ok(quote!(#builder.load(&#src)?))
            }
            Expr::Call(call) if matches!(&*call.func, Expr::Path(p) if p.path.is_ident("dot")) => {
                let args = self.call(call, "dot", 2)?;
                let a = self.expr(args[0])?;
                let b = self.expr(args[1])?;
                let l = self.fresh();
                let r = self.fresh();
                Ok(quote!({ let #l = #a; let #r = #b; #builder.dot(#l, #r)? }))
            }
            _ => Err(syn::Error::new(
                expr.span(),
                "unsupported DSL expression; expected a tile, load, dot, or arithmetic",
            )),
        }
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
fn lower(function: ItemFn) -> syn::Result<Tokens> {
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
    let mut lower = Lower { bindings: HashMap::new(), next: 0, builder: builder.clone() };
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

#[cfg(test)]
mod tests {
    use super::*;
    fn rejected(source: &str, message: &str) {
        let function: ItemFn = syn::parse_str(source).unwrap();
        let error = lower(function).err().unwrap();
        assert!(error.to_string().contains(message), "{error}");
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
