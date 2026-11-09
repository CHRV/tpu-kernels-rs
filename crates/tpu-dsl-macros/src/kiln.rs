//! `#[kiln::kernel]`: an ordinary Rust function whose operand parameters
//! become the kernel's operands and whose loops and branches run on the TPU.
//!
//! The function becomes one that returns `kiln::Result<kiln::Kernel>` and
//! keeps the other parameters, its body run once inside `kiln::build`. The
//! body is rewritten:
//! - `for` over a range is an `scf.for`, `while` an `scf.while`; with
//!   `#[unroll]` they stay Rust loops, run while the kernel is built. A
//!   device loop carries the outer locals it assigns.
//! - `if` goes through `kiln::__private::branch`: a `bool` picks the branch
//!   at build time, a `Scalar<bool>` records an `scf.if` whose arms yield the
//!   outer locals they assign, then the branch's value.
//! - `match` on literals, ranges, `|`, `_`, names and guards becomes an
//!   `if` chain; any other `match` stays Rust.
//! - comparisons, `&&` and `||` go through traits that give a `bool` for
//!   Rust values and a `Scalar<bool>` for device scalars.
use std::collections::HashSet;

use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{ToTokens, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::visit_mut::{self, VisitMut};
use syn::{
    Attribute, BinOp, Block, Expr, ExprBinary, ExprForLoop, ExprIf, ExprMatch, ExprWhile, FnArg,
    GenericArgument, Ident, ItemFn, Lit, LitStr, Pat, PathArguments, RangeLimits, ReturnType, Type,
};

/// Expands `#[kiln::kernel]` (or `#[kiln::kernel(name = "...")]`).
pub(crate) fn kernel(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let mut name: Option<LitStr> = None;
    let parser = syn::meta::parser(|meta| {
        if meta.path.is_ident("name") {
            name = Some(meta.value()?.parse()?);
            Ok(())
        } else {
            Err(meta.error("expected `name = \"...\"`"))
        }
    });
    syn::parse::Parser::parse2(parser, attr)?;
    let function: ItemFn = syn::parse2(item)?;
    let sig = &function.sig;
    if let Some(token) = sig.constness.as_ref().map(Spanned::span).or(sig.asyncness.map(|a| a.span))
    {
        return Err(syn::Error::new(token, "a kernel is not a `const` or `async` function"));
    }
    if let Some(unsafety) = &sig.unsafety {
        return Err(syn::Error::new_spanned(unsafety, "a kernel is not `unsafe`"));
    }
    if let ReturnType::Type(_, ty) = &sig.output {
        return Err(syn::Error::new_spanned(
            ty,
            "a kernel returns nothing: the function becomes one returning \
             `kiln::Result<kiln::Kernel>`",
        ));
    }
    let scope = Ident::new("__kiln_scope", Span::mixed_site());
    let mut host = Vec::new();
    let mut bindings = Vec::new();
    for (index, input) in sig.inputs.iter().enumerate() {
        let FnArg::Typed(param) = input else {
            return Err(syn::Error::new_spanned(input, "a kernel takes no `self`"));
        };
        match operand(&param.ty) {
            Some(operand) => bindings.push(binding(&scope, index, &param.pat, &operand)?),
            None => host.push(param),
        }
    }
    let mut rewrite = Rewrite { scope: quote!(::core::option::Option::Some(#scope)), errors: None };
    let mut body = (*function.block).clone();
    rewrite.visit_block_mut(&mut body);
    if let Some(errors) = rewrite.errors {
        return Err(errors);
    }
    let ident = &sig.ident;
    let name = name.unwrap_or_else(|| LitStr::new(&ident.to_string(), ident.span()));
    let attrs = &function.attrs;
    let vis = &function.vis;
    let generics = &sig.generics;
    let where_clause = &generics.where_clause;
    Ok(quote! {
        #(#attrs)*
        #vis fn #ident #generics (#(#host),*)
            -> ::tpu_dsl::kiln::Result<::tpu_dsl::kiln::Kernel> #where_clause
        {
            ::tpu_dsl::kiln::build(#name, move |#scope| {
                let _ = #scope;
                #(#bindings)*
                let () = #body;
                ::core::result::Result::Ok(())
            })
        }
    })
}

/// Expands `#[kiln::function]`: the body is rewritten as a kernel's, the
/// signature kept. Its device loops take their scope from the parameters
/// that have one (tiles, scalars, operands, `&Scope`), else from their own
/// bounds and carried values.
pub(crate) fn function(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    if !attr.is_empty() {
        return Err(syn::Error::new_spanned(attr, "`#[kiln::function]` takes no arguments"));
    }
    let mut function: ItemFn = syn::parse2(item)?;
    let returns_result = match &function.sig.output {
        ReturnType::Type(_, ty) => match &**ty {
            Type::Path(p) => {
                p.path.segments.last().is_some_and(|s| s.ident.to_string().ends_with("Result"))
            }
            _ => false,
        },
        ReturnType::Default => false,
    };
    if !returns_result {
        return Err(syn::Error::new_spanned(
            &function.sig,
            "a `#[kiln::function]` returns a `kiln::Result<..>`, since recording its loops and \
             branches can fail; callers write `f(..)?`",
        ));
    }
    let scope = Ident::new("__kiln_scope", Span::mixed_site());
    let sources: Vec<&Ident> = function
        .sig
        .inputs
        .iter()
        .filter_map(|input| match input {
            FnArg::Typed(param) if operand(&param.ty).is_some() || names_value(&param.ty) => {
                match &*param.pat {
                    Pat::Ident(p) => Some(&p.ident),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect();
    let scoped = quote!(::tpu_dsl::kiln::__private::Scoped::scope);
    let mut rewrite = Rewrite { scope: quote!(#scope), errors: None };
    let mut body = (*function.block).clone();
    rewrite.visit_block_mut(&mut body);
    if let Some(errors) = rewrite.errors {
        return Err(errors);
    }
    let block = quote! {{
        let #scope: ::core::option::Option<&::tpu_dsl::kiln::Scope<'_>> =
            ::core::option::Option::None #(.or(#scoped(&#sources)))*;
        #body
    }};
    function.block = Box::new(syn::parse2(block)?);
    Ok(function.into_token_stream())
}

/// Whether `ty` is a tile or a scalar, which may know the build scope.
fn names_value(ty: &Type) -> bool {
    let inner = match ty {
        Type::Reference(r) => &*r.elem,
        other => other,
    };
    matches!(inner, Type::Path(p) if p.qself.is_none()
        && p.path.segments.last().is_some_and(|s| s.ident == "Tile" || s.ident == "Scalar"))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Input,
    Output,
    HbmInput,
    HbmOutput,
    Buffer,
    Semaphore,
    Scope,
}

struct Operand {
    kind: Kind,
    /// The type and shape arguments, lifetimes left out.
    args: Vec<GenericArgument>,
    /// `Some(mutable)` for a parameter taken by reference.
    reference: Option<bool>,
}

/// The operand a parameter type names, or `None` for a host parameter.
fn operand(ty: &Type) -> Option<Operand> {
    let (reference, inner) = match ty {
        Type::Reference(r) => (Some(r.mutability.is_some()), &*r.elem),
        other => (None, other),
    };
    let Type::Path(path) = inner else { return None };
    if path.qself.is_some() {
        return None;
    }
    let last = path.path.segments.last()?;
    let kind = match last.ident.to_string().as_str() {
        "Input" => Kind::Input,
        "Output" => Kind::Output,
        "HbmInput" => Kind::HbmInput,
        "HbmOutput" => Kind::HbmOutput,
        "Buffer" => Kind::Buffer,
        "Semaphore" => Kind::Semaphore,
        "Scope" => Kind::Scope,
        _ => return None,
    };
    let args = match &last.arguments {
        PathArguments::None => Vec::new(),
        PathArguments::AngleBracketed(a) => a
            .args
            .iter()
            .filter(|arg| !matches!(arg, GenericArgument::Lifetime(_)))
            .cloned()
            .collect(),
        PathArguments::Parenthesized(_) => return None,
    };
    Some(Operand { kind, args, reference })
}

/// The statements that declare an operand parameter in the build scope.
fn binding(scope: &Ident, index: usize, pat: &Pat, operand: &Operand) -> syn::Result<TokenStream> {
    let args = &operand.args;
    let method = match operand.kind {
        Kind::Input => "input",
        Kind::Output => "output",
        Kind::HbmInput => "hbm_input",
        Kind::HbmOutput => "hbm_output",
        Kind::Buffer => "vmem",
        Kind::Semaphore | Kind::Scope => "",
    };
    let value = match operand.kind {
        Kind::Semaphore | Kind::Scope if !args.is_empty() => {
            return Err(syn::Error::new_spanned(pat, "this operand takes no type arguments"));
        }
        Kind::Semaphore => quote!(#scope.semaphore()),
        Kind::Scope => {
            if operand.reference != Some(false) {
                return Err(syn::Error::new_spanned(pat, "take the build scope as `&Scope`"));
            }
            return Ok(quote!(let #pat = #scope;));
        }
        _ if args.len() != 3 => {
            return Err(syn::Error::new_spanned(
                pat,
                "an operand type takes an element type and two dimensions, as in \
                 `Input<f32, 16, 128>`",
            ));
        }
        _ => {
            let method = Ident::new(method, Span::call_site());
            quote!(#scope.#method::<#(#args),*>()?)
        }
    };
    let storage = Ident::new(&format!("__kiln_operand_{index}"), Span::mixed_site());
    Ok(match operand.reference {
        Some(false) => quote!(let #storage = #value; let #pat = &#storage;),
        Some(true) => quote!(let mut #storage = #value; let #pat = &mut #storage;),
        None => match pat {
            Pat::Ident(p) if p.mutability.is_none() && p.by_ref.is_none() => {
                let ident = &p.ident;
                quote!(#[allow(unused_mut)] let mut #ident = #value;)
            }
            _ => quote!(let #pat = #value;),
        },
    })
}

/// Removes `#[unroll]` from `attrs`, telling whether it was there.
fn take_unroll(attrs: &mut Vec<Attribute>) -> bool {
    let before = attrs.len();
    attrs.retain(|attr| !attr.path().is_ident("unroll"));
    attrs.len() != before
}

fn strip_parens(expr: &Expr) -> &Expr {
    match expr {
        Expr::Paren(p) => strip_parens(&p.expr),
        other => other,
    }
}

/// The bounds, step and inclusiveness of `a..b`, `a..=b` or
/// `(a..b).step_by(s)`.
fn range(expr: &Expr) -> Option<(Expr, Expr, Option<Expr>, bool)> {
    match strip_parens(expr) {
        Expr::Range(r) => {
            let (Some(start), Some(end)) = (&r.start, &r.end) else { return None };
            Some((*start.clone(), *end.clone(), None, matches!(r.limits, RangeLimits::Closed(_))))
        }
        Expr::MethodCall(m) if m.method == "step_by" && m.args.len() == 1 => {
            let (start, end, None, inclusive) = range(&m.receiver)? else { return None };
            Some((start, end, m.args.first().cloned(), inclusive))
        }
        _ => None,
    }
}

/// What a loop body or branch does with the variables around it.
#[derive(Default)]
struct Analysis {
    scopes: Vec<HashSet<String>>,
    /// The outer locals it assigns, in order of first assignment.
    carried: Vec<Ident>,
    /// Assignments to fields, elements or dereferences of outer values.
    places: Vec<Span>,
    /// `break`, `continue` and `return` that leave it.
    escapes: Vec<Span>,
    loops: usize,
    labels: Vec<String>,
    closures: usize,
}
impl Analysis {
    fn of(declared: Option<&Pat>, visit: impl FnOnce(&mut Self)) -> Self {
        let mut analysis = Analysis { scopes: vec![HashSet::new()], ..Default::default() };
        if let Some(pat) = declared {
            analysis.declare(pat);
        }
        visit(&mut analysis);
        analysis
    }
    fn declared(&self, name: &str) -> bool {
        self.scopes.iter().any(|scope| scope.contains(name))
    }
    fn declare(&mut self, pat: &Pat) {
        struct Names<'s>(&'s mut HashSet<String>);
        impl<'ast> Visit<'ast> for Names<'_> {
            fn visit_pat_ident(&mut self, p: &'ast syn::PatIdent) {
                self.0.insert(p.ident.to_string());
                visit::visit_pat_ident(self, p);
            }
        }
        if let Some(scope) = self.scopes.last_mut() {
            Names(scope).visit_pat(pat);
        }
    }
    fn scoped(&mut self, visit: impl FnOnce(&mut Self)) {
        self.scopes.push(HashSet::new());
        visit(self);
        self.scopes.pop();
    }
    fn target(&mut self, expr: &Expr) {
        match expr {
            Expr::Path(p) if p.qself.is_none() => {
                if let Some(ident) = p.path.get_ident()
                    && !self.declared(&ident.to_string())
                    && !self.carried.contains(ident)
                {
                    self.carried.push(ident.clone());
                }
            }
            Expr::Tuple(t) => t.elems.iter().for_each(|e| self.target(e)),
            Expr::Paren(p) => self.target(&p.expr),
            Expr::Infer(_) => {}
            other => {
                if !root(other).is_some_and(|name| self.declared(&name)) {
                    self.places.push(other.span());
                }
                self.visit_expr(other);
            }
        }
    }
    fn leaves(&self, label: Option<&syn::Lifetime>) -> bool {
        self.closures == 0
            && match label {
                None => self.loops == 0,
                Some(label) => !self.labels.contains(&label.ident.to_string()),
            }
    }
    fn in_loop(&mut self, label: Option<&syn::Label>, visit: impl FnOnce(&mut Self)) {
        self.loops += 1;
        if let Some(label) = label {
            self.labels.push(label.name.ident.to_string());
        }
        visit(self);
        if label.is_some() {
            self.labels.pop();
        }
        self.loops -= 1;
    }
}
/// The local whose field, element or pointee `expr` is.
fn root(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Field(f) => root(&f.base),
        Expr::Index(i) => root(&i.expr),
        Expr::Paren(p) => root(&p.expr),
        Expr::Unary(u) if matches!(u.op, syn::UnOp::Deref(_)) => root(&u.expr),
        Expr::Path(p) => p.path.get_ident().map(ToString::to_string),
        _ => None,
    }
}
impl<'ast> Visit<'ast> for Analysis {
    fn visit_item(&mut self, _: &'ast syn::Item) {}
    fn visit_block(&mut self, b: &'ast Block) {
        self.scoped(|this| visit::visit_block(this, b));
    }
    fn visit_local(&mut self, l: &'ast syn::Local) {
        if let Some(init) = &l.init {
            self.visit_expr(&init.expr);
            if let Some((_, diverge)) = &init.diverge {
                self.visit_expr(diverge);
            }
        }
        self.declare(&l.pat);
    }
    fn visit_expr_let(&mut self, l: &'ast syn::ExprLet) {
        self.visit_expr(&l.expr);
        self.declare(&l.pat);
    }
    fn visit_expr_if(&mut self, i: &'ast ExprIf) {
        // `if let` bindings live in the condition and the first block.
        self.scoped(|this| {
            this.visit_expr(&i.cond);
            this.visit_block(&i.then_branch);
        });
        if let Some((_, otherwise)) = &i.else_branch {
            self.visit_expr(otherwise);
        }
    }
    fn visit_expr_while(&mut self, w: &'ast ExprWhile) {
        self.in_loop(w.label.as_ref(), |this| {
            this.scoped(|this| {
                this.visit_expr(&w.cond);
                this.visit_block(&w.body);
            });
        });
    }
    fn visit_expr_for_loop(&mut self, f: &'ast ExprForLoop) {
        self.visit_expr(&f.expr);
        self.in_loop(f.label.as_ref(), |this| {
            this.scoped(|this| {
                this.declare(&f.pat);
                this.visit_block(&f.body);
            });
        });
    }
    fn visit_expr_loop(&mut self, l: &'ast syn::ExprLoop) {
        self.in_loop(l.label.as_ref(), |this| this.visit_block(&l.body));
    }
    fn visit_expr_closure(&mut self, c: &'ast syn::ExprClosure) {
        self.closures += 1;
        self.scoped(|this| {
            c.inputs.iter().for_each(|pat| this.declare(pat));
            this.visit_expr(&c.body);
        });
        self.closures -= 1;
    }
    fn visit_arm(&mut self, arm: &'ast syn::Arm) {
        self.scoped(|this| {
            this.declare(&arm.pat);
            if let Some((_, guard)) = &arm.guard {
                this.visit_expr(guard);
            }
            this.visit_expr(&arm.body);
        });
    }
    fn visit_expr_assign(&mut self, a: &'ast syn::ExprAssign) {
        self.target(&a.left);
        self.visit_expr(&a.right);
    }
    fn visit_expr_binary(&mut self, b: &'ast ExprBinary) {
        if compound(b.op) {
            self.target(&b.left);
            self.visit_expr(&b.right);
        } else {
            visit::visit_expr_binary(self, b);
        }
    }
    fn visit_expr_break(&mut self, b: &'ast syn::ExprBreak) {
        if self.leaves(b.label.as_ref()) {
            self.escapes.push(b.break_token.span);
        }
        visit::visit_expr_break(self, b);
    }
    fn visit_expr_continue(&mut self, c: &'ast syn::ExprContinue) {
        if self.leaves(c.label.as_ref()) {
            self.escapes.push(c.continue_token.span);
        }
    }
    fn visit_expr_return(&mut self, r: &'ast syn::ExprReturn) {
        if self.closures == 0 {
            self.escapes.push(r.return_token.span);
        }
        visit::visit_expr_return(self, r);
    }
}

fn compound(op: BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}

/// Whether `expr` contains a `let` (an `if let` or a let chain) or a `?`
/// outside closures: neither can move into the closure of `&&` or `||`.
fn has_let_or_try(expr: &Expr) -> bool {
    struct Find(bool);
    impl<'ast> Visit<'ast> for Find {
        fn visit_expr_let(&mut self, _: &'ast syn::ExprLet) {
            self.0 = true;
        }
        fn visit_expr_try(&mut self, _: &'ast syn::ExprTry) {
            self.0 = true;
        }
        fn visit_expr_closure(&mut self, _: &'ast syn::ExprClosure) {}
        fn visit_item(&mut self, _: &'ast syn::Item) {}
    }
    let mut find = Find(false);
    find.visit_expr(expr);
    find.0
}

/// Whether `tokens` mention `name`.
fn mentions(tokens: TokenStream, name: &Ident) -> bool {
    tokens.into_iter().any(|token| match token {
        TokenTree::Ident(ident) => ident == *name,
        TokenTree::Group(group) => mentions(group.stream(), name),
        _ => false,
    })
}

/// `(a, b,) = value;`, the new values of the variables a region carries.
/// Rust loops read the values a body assigns in the next iteration, so they
/// are never unused assignments; the borrow marks the write-back as read too.
fn write_back(names: &[Ident], value: TokenStream) -> TokenStream {
    if names.is_empty() {
        quote!(#value;)
    } else {
        quote!((#(#names,)*) = #value; let _ = (#(&#names,)*);)
    }
}

const PRIVATE: &str = "::tpu_dsl::kiln::__private";

fn private(span: Span, name: &str) -> TokenStream {
    let path: TokenStream = format!("{PRIVATE}::{name}").parse().unwrap_or_default();
    path.into_iter()
        .map(|mut token| {
            token.set_span(span);
            token
        })
        .collect()
}

struct Rewrite {
    /// The `Option<&Scope>` the device regions are recorded in.
    scope: TokenStream,
    errors: Option<syn::Error>,
}
impl Rewrite {
    fn fail(&mut self, error: syn::Error) {
        match &mut self.errors {
            Some(errors) => errors.combine(error),
            None => self.errors = Some(error),
        }
    }

    fn for_loop(&mut self, f: &mut ExprForLoop) -> syn::Result<Option<Expr>> {
        if take_unroll(&mut f.attrs) {
            visit_mut::visit_expr_for_loop_mut(self, f);
            return Ok(None);
        }
        if let Some(label) = &f.label {
            return Err(syn::Error::new_spanned(label, "a device loop has no label"));
        }
        let Some((mut lower, mut upper, step, inclusive)) = range(&f.expr) else {
            return Err(syn::Error::new_spanned(
                &f.expr,
                "a device `for` loop runs over `a..b`, `a..=b` or `(a..b).step_by(s)`; put \
                 `#[unroll]` on the loop to repeat its body for each element while the kernel \
                 is built",
            ));
        };
        let analysis = Analysis::of(Some(&f.pat), |a| a.visit_block(&f.body));
        device_region(&analysis, "loop")?;
        let mut step = step.unwrap_or_else(|| syn::parse_quote!(1));
        self.visit_expr_mut(&mut lower);
        self.visit_expr_mut(&mut upper);
        self.visit_expr_mut(&mut step);
        let mut body = f.body.clone();
        self.visit_block_mut(&mut body);
        let names = &analysis.carried;
        let pat = &f.pat;
        let call = private(f.for_token.span, "for_loop");
        let scope = &self.scope;
        let call = quote_spanned! {f.for_token.span=>
            #call(#scope, #lower, #upper, #step, #inclusive, (#(#names,)*), |#pat, (#(mut #names,)*)| {
                #body
                ::core::result::Result::Ok((#(#names,)*))
            })?
        };
        let statements = write_back(names, call);
        syn::parse2(quote!({ #statements })).map(Some)
    }

    fn while_loop(&mut self, w: &mut ExprWhile) -> syn::Result<Option<Expr>> {
        if take_unroll(&mut w.attrs) || matches!(&*w.cond, Expr::Let(_)) {
            visit_mut::visit_expr_while_mut(self, w);
            return Ok(None);
        }
        if let Some(label) = &w.label {
            return Err(syn::Error::new_spanned(label, "a device loop has no label"));
        }
        let analysis = Analysis::of(None, |a| {
            a.visit_expr(&w.cond);
            a.visit_block(&w.body);
        });
        device_region(&analysis, "loop")?;
        let names = &analysis.carried;
        let tested: Vec<TokenStream> =
            names
                .iter()
                .map(|name| {
                    if mentions(w.cond.to_token_stream(), name) { quote!(#name) } else { quote!(_) }
                })
                .collect();
        let mut cond = (*w.cond).clone();
        self.visit_expr_mut(&mut cond);
        let mut body = w.body.clone();
        self.visit_block_mut(&mut body);
        let call = private(w.while_token.span, "while_loop");
        let scope = &self.scope;
        let call = quote_spanned! {w.while_token.span=>
            #call(
                #scope,
                (#(#names,)*),
                |(#(#tested,)*)| ::core::result::Result::Ok(#cond),
                |(#(mut #names,)*)| {
                    #body
                    ::core::result::Result::Ok((#(#names,)*))
                },
            )?
        };
        let statements = write_back(names, call);
        syn::parse2(quote!({ #statements })).map(Some)
    }

    fn branch(&mut self, i: &mut ExprIf) -> syn::Result<Option<Expr>> {
        let analysis = Analysis::of(None, |a| {
            a.visit_block(&i.then_branch);
            if let Some((_, otherwise)) = &i.else_branch {
                a.visit_expr(otherwise);
            }
        });
        // `if let`, and branches that leave an enclosing loop or the kernel,
        // only exist in Rust: they stay as written.
        if matches_let(&i.cond) || !analysis.escapes.is_empty() {
            visit_mut::visit_expr_if_mut(self, i);
            return Ok(None);
        }
        let mut cond = (*i.cond).clone();
        self.visit_expr_mut(&mut cond);
        let mut then = i.then_branch.clone();
        self.visit_block_mut(&mut then);
        let otherwise = match &i.else_branch {
            Some((_, otherwise)) => {
                let mut otherwise = (**otherwise).clone();
                self.visit_expr_mut(&mut otherwise);
                match otherwise {
                    Expr::Block(_) => otherwise.into_token_stream(),
                    other => quote!({ #other }),
                }
            }
            None => quote!({}),
        };
        let names = &analysis.carried;
        let mixed = Span::mixed_site();
        let (value, state, taken) = (
            Ident::new("__kiln_value", mixed),
            Ident::new("__kiln_state", mixed),
            Ident::new("__kiln_then", mixed),
        );
        let call = private(i.if_token.span, "branch");
        let scope = &self.scope;
        let call = quote_spanned! {i.if_token.span=>
            #call(#scope, #cond, (#(#names,)*), |#taken: bool, (#(mut #names,)*)| {
                let #value = if #taken #then else #otherwise;
                ::core::result::Result::Ok((#value, (#(#names,)*)))
            })?
        };
        let statements = (!names.is_empty()).then(|| write_back(names, quote!(#state)));
        let expr = quote!({ let (#value, #state) = #call; #statements #value });
        syn::parse2(expr).map(Some)
    }

    fn matching(&mut self, m: &mut ExprMatch) -> syn::Result<Option<Expr>> {
        match desugar(m) {
            Some(mut chain) => {
                self.visit_expr_mut(&mut chain);
                Ok(Some(chain))
            }
            None => {
                visit_mut::visit_expr_match_mut(self, m);
                Ok(None)
            }
        }
    }

    fn operator(&mut self, b: &mut ExprBinary) -> syn::Result<Option<Expr>> {
        visit_mut::visit_expr_binary_mut(self, b);
        let (lhs, rhs) = (&b.left, &b.right);
        let span = b.op.span();
        let compare = |name: &str| {
            let call = private(span, name);
            quote_spanned!(span=> #call(&(#lhs), &(#rhs)))
        };
        let logic = |name: &str| {
            let call = private(span, name);
            quote_spanned!(span=> #call(#lhs, || #rhs))
        };
        let call = match b.op {
            BinOp::Eq(_) => compare("eq"),
            BinOp::Ne(_) => compare("ne"),
            BinOp::Lt(_) => compare("lt"),
            BinOp::Le(_) => compare("le"),
            BinOp::Gt(_) => compare("gt"),
            BinOp::Ge(_) => compare("ge"),
            BinOp::And(_) | BinOp::Or(_) if has_let_or_try(lhs) || has_let_or_try(rhs) => {
                return Ok(None);
            }
            BinOp::And(_) => logic("and"),
            BinOp::Or(_) => logic("or"),
            _ => return Ok(None),
        };
        syn::parse2(call).map(Some)
    }
}

/// Whether `cond` is an `if let` or a let chain.
fn matches_let(cond: &Expr) -> bool {
    match strip_parens(cond) {
        Expr::Let(_) => true,
        Expr::Binary(b) if matches!(b.op, BinOp::And(_)) => {
            matches_let(&b.left) || matches_let(&b.right)
        }
        _ => false,
    }
}

/// Rejects what a device loop cannot do: leave it, or change a value that
/// is not a local (that change would happen once, while the kernel is
/// built, not once per iteration).
fn device_region(analysis: &Analysis, what: &str) -> syn::Result<()> {
    if let Some(span) = analysis.escapes.first() {
        return Err(syn::Error::new(
            *span,
            format!(
                "`break`, `continue` and `return` cannot leave a device {what}; put `#[unroll]` \
                 on the loop to run it while the kernel is built"
            ),
        ));
    }
    if let Some(span) = analysis.places.first() {
        return Err(syn::Error::new(
            *span,
            format!(
                "only local variables can change in a device {what}: this assignment would run \
                 once, while the kernel is built"
            ),
        ));
    }
    Ok(())
}

impl VisitMut for Rewrite {
    fn visit_item_mut(&mut self, _: &mut syn::Item) {}
    fn visit_expr_closure_mut(&mut self, _: &mut syn::ExprClosure) {}
    fn visit_expr_mut(&mut self, expr: &mut Expr) {
        let rewritten = match expr {
            Expr::ForLoop(f) => self.for_loop(f),
            Expr::While(w) => self.while_loop(w),
            Expr::Loop(l) => {
                let unrolled = take_unroll(&mut l.attrs);
                visit_mut::visit_expr_loop_mut(self, l);
                if unrolled {
                    Ok(None)
                } else {
                    Err(syn::Error::new(
                        l.loop_token.span,
                        "`loop` cannot run on the TPU, which has no `break`; put `#[unroll]` on \
                         it to run it while the kernel is built",
                    ))
                }
            }
            Expr::If(i) => self.branch(i),
            Expr::Match(m) => self.matching(m),
            Expr::Binary(b) => self.operator(b),
            _ => {
                visit_mut::visit_expr_mut(self, expr);
                Ok(None)
            }
        };
        match rewritten {
            Ok(Some(new)) => *expr = new,
            Ok(None) => {}
            Err(error) => self.fail(error),
        }
    }
}

/// A `match` on literals as an `if` chain, or `None` when it must stay a
/// Rust `match`: other patterns, no literal at all, no final catch-all arm,
/// or an arm that leaves an enclosing loop.
fn desugar(m: &ExprMatch) -> Option<Expr> {
    let scrutinee = Ident::new("__kiln_match", Span::mixed_site());
    let has_literal = m.arms.iter().any(|arm| literal(&arm.pat));
    let leaves = m.arms.iter().any(|arm| {
        let analysis = Analysis::of(Some(&arm.pat), |a| {
            if let Some((_, guard)) = &arm.guard {
                a.visit_expr(guard);
            }
            a.visit_expr(&arm.body);
        });
        !analysis.escapes.is_empty()
    });
    if !has_literal || leaves {
        return None;
    }
    let tests: Vec<Option<TokenStream>> =
        m.arms.iter().map(|arm| test(&arm.pat, &scrutinee)).collect::<Option<_>>()?;
    let unguarded_bool = |index: usize| -> Option<bool> {
        let arm = m.arms.get(index)?;
        match (&arm.pat, &arm.guard) {
            (Pat::Lit(syn::ExprLit { lit: Lit::Bool(b), .. }), None) => Some(b.value),
            _ => None,
        }
    };
    let end = m
        .arms
        .iter()
        .zip(&tests)
        .position(|(arm, test)| test.is_none() && arm.guard.is_none())
        .or_else(|| {
            // `true => .., false => ..` needs no `_`.
            let last = m.arms.len().checked_sub(1)?;
            let value = unguarded_bool(last)?;
            (0..last).any(|i| unguarded_bool(i) == Some(!value)).then_some(last)
        })?;
    let body = |index: usize| -> Option<TokenStream> {
        let arm = m.arms.get(index)?;
        let bind = bound_name(&arm.pat).map(|name| quote!(let #name = #scrutinee;));
        let body = &arm.body;
        Some(quote!({ #bind #body }))
    };
    let mut chain = body(end)?;
    for index in (0..end).rev() {
        let arm = m.arms.get(index)?;
        let guard = arm.guard.as_ref().map(|(_, guard)| {
            let bind = bound_name(&arm.pat).map(|name| quote!(let #name = #scrutinee;));
            quote!({ #bind #guard })
        });
        let condition = match (tests.get(index)?.clone(), guard) {
            (Some(test), Some(guard)) => quote!((#test) && #guard),
            (Some(test), None) => test,
            (None, Some(guard)) => guard,
            (None, None) => return None,
        };
        let arm_body = body(index)?;
        chain = quote!(if #condition #arm_body else { #chain });
    }
    let expr = &m.expr;
    syn::parse2(quote!({ let #scrutinee = #expr; #chain })).ok()
}

/// Whether `pat` tests a literal or a range somewhere.
fn literal(pat: &Pat) -> bool {
    match pat {
        Pat::Lit(_) | Pat::Range(_) => true,
        Pat::Verbatim(_) => true,
        Pat::Or(o) => o.cases.iter().any(literal),
        Pat::Paren(p) => literal(&p.pat),
        Pat::Ident(p) => p.subpat.as_ref().is_some_and(|(_, sub)| literal(sub)),
        _ => false,
    }
}

/// The name an arm's pattern binds (`n` or `n @ ..`), with its `mut`.
fn bound_name(pat: &Pat) -> Option<TokenStream> {
    match pat {
        Pat::Ident(p) => {
            let (mutability, ident) = (&p.mutability, &p.ident);
            Some(quote!(#mutability #ident))
        }
        Pat::Paren(p) => bound_name(&p.pat),
        _ => None,
    }
}

/// The test of `pat` on `scrutinee`: `Some(None)` when it always matches,
/// `None` when it is not a literal-like pattern.
fn test(pat: &Pat, scrutinee: &Ident) -> Option<Option<TokenStream>> {
    match pat {
        Pat::Wild(_) => Some(None),
        Pat::Ident(p) => {
            // An upper-case name is a constant or a unit variant, which an
            // `if` chain cannot test.
            let constant = p.ident.to_string().starts_with(|c: char| c.is_uppercase());
            if p.by_ref.is_some() || constant {
                return None;
            }
            match &p.subpat {
                Some((_, sub)) => test(sub, scrutinee),
                None => Some(None),
            }
        }
        Pat::Paren(p) => test(&p.pat, scrutinee),
        Pat::Lit(l) => Some(Some(quote!((#scrutinee == #l)))),
        // A negative literal.
        Pat::Verbatim(v) => {
            let expr: Expr = syn::parse2(v.clone()).ok()?;
            match expr {
                Expr::Unary(u) if matches!(u.op, syn::UnOp::Neg(_)) => {
                    Some(Some(quote!((#scrutinee == #v))))
                }
                _ => None,
            }
        }
        Pat::Range(r) => {
            let lower = r.start.as_ref().map(|start| quote!((#scrutinee >= #start)));
            let upper = r.end.as_ref().map(|end| match r.limits {
                RangeLimits::Closed(_) => quote!((#scrutinee <= #end)),
                RangeLimits::HalfOpen(_) => quote!((#scrutinee < #end)),
            });
            Some(match (lower, upper) {
                (Some(lower), Some(upper)) => Some(quote!((#lower && #upper))),
                (one, other) => one.or(other),
            })
        }
        Pat::Or(o) => {
            if o.cases.iter().any(|case| bound_name(case).is_some()) {
                return None;
            }
            let mut tests = Vec::new();
            for case in &o.cases {
                match test(case, scrutinee)? {
                    Some(test) => tests.push(test),
                    None => return Some(None),
                }
            }
            Some(Some(quote!((#(#tests)||*))))
        }
        _ => None,
    }
}
