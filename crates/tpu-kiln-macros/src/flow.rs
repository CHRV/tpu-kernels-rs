//! `#[tpu_kiln::flow]`: Rust loops and branches that run on the TPU.
//!
//! The body of the function is rewritten so that the control flow follows the types of its
//! operands, in the context `tpu_kiln::Kx` found in the first parameter that has one (a `Kx`,
//! a tile, a scalar, an operand):
//! - `#[device] for` over a range is an `scf.for`, `#[device] while` an `scf.while`; without
//!   `#[device]` a loop stays a Rust loop, run while the kernel is built. A device loop carries
//!   the outer locals it assigns.
//! - `if` goes through `__private::branch` / `__private::when`: a `bool` picks the branch at
//!   build time, a `Scalar<Mask>` records an `scf.if` whose arms yield the outer locals they
//!   assign, then the branch's value. The arms of a `bool` `if` may move values, as in Rust;
//!   those of a mask `if` with an `else` or an assignment, both recorded, may only borrow what
//!   they capture.
//! - `match` on literals, ranges, `|`, `_`, names and guards becomes an `if` chain; any other
//!   `match` stays Rust.
//! - comparisons, `&&` and `||` go through traits that give a `bool` for Rust values and a
//!   `Scalar<Mask>` (or a tile of booleans) for device ones.
//!
//! A device region cannot leave with `break`, `continue`, `return` or `?`, and changes only
//! local variables.
use std::collections::HashSet;

use proc_macro2::{Span, TokenStream, TokenTree};
use quote::{ToTokens, quote, quote_spanned};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::visit_mut::{self, VisitMut};
use syn::{
    Attribute, BinOp, Block, Expr, ExprBinary, ExprForLoop, ExprIf, ExprMatch, ExprWhile, FnArg,
    Ident, ItemFn, Lit, Pat, RangeLimits, Type,
};

/// Expands `#[tpu_kiln::flow]`.
pub(crate) fn flow(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    if !attr.is_empty() {
        return Err(syn::Error::new_spanned(attr, "`#[tpu_kiln::flow]` takes no arguments"));
    }
    let mut function: ItemFn = syn::parse2(item)?;
    let kx = Ident::new("__kiln_kx", Span::mixed_site());
    let source = function.sig.inputs.iter().find_map(|input| match input {
        FnArg::Typed(param) if names_value(&param.ty) => match &*param.pat {
            Pat::Ident(p) => Some(p.ident.clone()),
            _ => None,
        },
        _ => None,
    });
    let Some(source) = source else {
        return Err(syn::Error::new_spanned(
            &function.sig,
            "a `#[tpu_kiln::flow]` function records its device loops and branches in the context \
             of a parameter: give it a `Kx`, a tile, a scalar or an operand (named, not a \
             pattern)",
        ));
    };
    let mut rewrite = Rewrite { kx: quote!(#kx), errors: None };
    let mut body = (*function.block).clone();
    rewrite.visit_block_mut(&mut body);
    if let Some(errors) = rewrite.errors {
        return Err(errors);
    }
    let block = quote! {{
        let #kx = ::tpu_kiln::__private::Scoped::kx(&#source);
        #body
    }};
    function.block = Box::new(syn::parse2(block)?);
    Ok(function.into_token_stream())
}

/// Whether `ty` is a context, a tile, a scalar or an operand, which know their `Kx`.
fn names_value(ty: &Type) -> bool {
    let inner = match ty {
        Type::Reference(r) => &*r.elem,
        other => other,
    };
    matches!(inner, Type::Path(p) if p.qself.is_none()
    && p.path.segments.last().is_some_and(|s| {
        matches!(s.ident.to_string().as_str(), "Kx" | "Tile" | "Scalar" | "Vmem" | "Smem")
    }))
}

/// Removes `#[device]` from `attrs`, telling whether it was there.
fn take_device(attrs: &mut Vec<Attribute>) -> bool {
    let before = attrs.len();
    attrs.retain(|attr| !attr.path().is_ident("device"));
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
    fn visit_expr_try(&mut self, t: &'ast syn::ExprTry) {
        if self.closures == 0 {
            self.escapes.push(t.question_token.span);
        }
        visit::visit_expr_try(self, t);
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

const PRIVATE: &str = "::tpu_kiln::__private";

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
    /// The `Kx` the device regions are recorded in.
    kx: TokenStream,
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
        if !take_device(&mut f.attrs) {
            visit_mut::visit_expr_for_loop_mut(self, f);
            return Ok(None);
        }
        if let Some(label) = &f.label {
            return Err(syn::Error::new_spanned(label, "a device loop has no label"));
        }
        let Some((mut lower, mut upper, step, inclusive)) = range(&f.expr) else {
            return Err(syn::Error::new_spanned(
                &f.expr,
                "a device `for` loop runs over `a..b`, `a..=b` or `(a..b).step_by(s)`; without \
                 `#[device]` the loop repeats its body for each element while the kernel is built",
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
        let kx = &self.kx;
        // A loop that assigns nothing carries `()`, which its body already is.
        let result = (!names.is_empty()).then(|| quote!((#(#names,)*)));
        let call = quote_spanned! {f.for_token.span=>
            #call(#kx, #lower, #upper, #step, #inclusive, (#(#names,)*), |#pat, (#(mut #names,)*)| {
                #body
                #result
            })
        };
        let statements = write_back(names, call);
        syn::parse2(quote!({ #statements })).map(Some)
    }

    fn while_loop(&mut self, w: &mut ExprWhile) -> syn::Result<Option<Expr>> {
        let device = take_device(&mut w.attrs);
        if device && matches!(&*w.cond, Expr::Let(_)) {
            return Err(syn::Error::new_spanned(
                &w.cond,
                "`while let` cannot run on the TPU, which tests a computed condition",
            ));
        }
        if !device {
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
        let kx = &self.kx;
        let result = (!names.is_empty()).then(|| quote!((#(#names,)*)));
        let call = quote_spanned! {w.while_token.span=>
            #call(
                #kx,
                (#(#names,)*),
                |(#(#tested,)*)| #cond,
                |(#(mut #names,)*)| {
                    #body
                    #result
                },
            )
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
        let kx = &self.kx;
        // Nothing assigned and no `else`: a plain `scf.if`.
        if names.is_empty() && i.else_branch.is_none() {
            let call = private(i.if_token.span, "when");
            let expr = quote_spanned!(i.if_token.span=> #call(#kx, #cond, || #then));
            return syn::parse2(quote!({ #expr })).map(Some);
        }
        let mixed = Span::mixed_site();
        let (value, state, taken) = (
            Ident::new("__kiln_value", mixed),
            Ident::new("__kiln_state", mixed),
            Ident::new("__kiln_then", mixed),
        );
        let call = private(i.if_token.span, "branch");
        // One closure holds both arms, as one `if`, so that they may move or mutably borrow the
        // same value. It copies the assigned variables in rather than taking them as a
        // parameter: with every parameter typed, the closure needs no expected signature, and
        // `Branch` makes it an `FnOnce` for a `bool` (one arm runs, and may move) or an `FnMut`
        // for a mask (both arms are recorded, each from the variables as they were).
        let copy = (!names.is_empty()).then(|| quote!(let (#(mut #names,)*) = (#(#names,)*);));
        let call = quote_spanned! {i.if_token.span=>
            #call(#kx, #cond, |#taken: bool| {
                #copy
                let #value = if #taken #then else #otherwise;
                (#value, (#(#names,)*))
            })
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
        let kx = &self.kx;
        let logic = |name: &str| {
            let call = private(span, name);
            quote_spanned!(span=> #call(#kx, #lhs, || #rhs))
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
                "`break`, `continue`, `return` and `?` cannot leave a device {what}; without \
                 `#[device]` the loop runs while the kernel is built"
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
                let device = take_device(&mut l.attrs);
                visit_mut::visit_expr_loop_mut(self, l);
                if device {
                    Err(syn::Error::new(
                        l.loop_token.span,
                        "`loop` cannot run on the TPU, which has no `break`; use a Rust `loop` \
                         (without `#[device]`) to run it while the kernel is built",
                    ))
                } else {
                    Ok(None)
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

#[cfg(test)]
mod tests {
    use proc_macro2::TokenStream;
    use quote::quote;

    use super::flow;

    /// The message of the error `#[tpu_kiln::flow]` gives for `item`.
    fn refusal(item: TokenStream) -> String {
        match flow(TokenStream::new(), item) {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        }
    }

    fn body(statements: TokenStream) -> TokenStream {
        quote! {
            fn kernel<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
                #statements
                x
            }
        }
    }

    #[test]
    fn a_device_loop_cannot_be_left() {
        for escape in [quote!(break;), quote!(continue;), quote!(return x;)] {
            let message = refusal(body(quote! {
                #[device]
                for i in 0..4 { #escape }
            }));
            assert!(message.contains("cannot leave a device loop"), "{message}");
        }
        let message = refusal(body(quote! {
            #[device]
            while true { break; }
        }));
        assert!(message.contains("cannot leave a device loop"), "{message}");
    }

    #[test]
    fn a_device_for_runs_over_a_range() {
        let message = refusal(body(quote! {
            #[device]
            for item in items { drop(item); }
        }));
        assert!(message.contains("runs over `a..b`"), "{message}");
    }

    #[test]
    fn only_local_variables_change_in_a_device_loop() {
        let message = refusal(body(quote! {
            #[device]
            for i in 0..4 { counter.value += 1; }
        }));
        assert!(message.contains("only local variables"), "{message}");
    }

    #[test]
    fn labels_while_let_and_loop_have_no_device_form() {
        let labelled = refusal(body(quote! {
            #[device]
            'outer: for i in 0..4 { let _ = i; }
        }));
        assert!(labelled.contains("has no label"), "{labelled}");
        let pattern = refusal(body(quote! {
            #[device]
            while let Some(i) = next() { let _ = i; }
        }));
        assert!(pattern.contains("`while let`"), "{pattern}");
        let endless = refusal(body(quote! {
            #[device]
            loop { let _ = 1; }
        }));
        assert!(endless.contains("`loop` cannot run on the TPU"), "{endless}");
    }

    #[test]
    fn the_function_needs_a_parameter_that_names_its_context() {
        let message = refusal(quote! { fn kernel(n: i32) -> i32 { n } });
        assert!(message.contains("records its device loops"), "{message}");
        let message = match flow(quote!(fast), quote! { fn kernel(kx: Kx<'_>) {} }) {
            Ok(_) => String::new(),
            Err(error) => error.to_string(),
        };
        assert!(message.contains("takes no arguments"), "{message}");
    }

    #[test]
    fn a_plain_loop_is_left_to_rust() {
        let message = refusal(body(quote! {
            for i in 0..4 { if i == 2 { break; } }
        }));
        assert!(message.is_empty(), "{message}");
    }
}
