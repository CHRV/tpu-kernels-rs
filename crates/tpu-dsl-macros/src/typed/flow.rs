//! Statements and control flow: `let`, assignments, `store`, DMAs, blocks,
//! `for` loops over ranges, `if` / `else if` / `else`, and `match` on
//! integers.
//!
//! A region (a loop body or a branch) carries the outer mutable locals it
//! assigns: an `scf.for` takes and yields them, every arm of an `scf.if`
//! yields them, followed by the branch's value when the conditional is an
//! expression. A conditional on a value known when the kernel is built is a
//! Rust `if` that picks the branch to record. Writes count only when every
//! path makes them: in all branches, or in a loop with literal bounds that
//! runs at least once. The conditions of a chain (and the guards of a
//! `match`) are tested one after the other until one holds, so each branch
//! starts from the state the previous condition left: an assignment in a
//! condition counts on every path that tests it, as in Rust (but both
//! sides of `&&` / `||` are evaluated, and a guard of a pattern that can
//! fail may not assign).
use std::collections::{HashMap, HashSet};

use proc_macro2::{Ident, TokenStream};
use quote::{ToTokens, quote};
use syn::spanned::Spanned;
use syn::visit::{self, Visit};
use syn::{BinOp, Block, Expr, Pat, PathArguments, RangeLimits, Stmt};

use super::expr::compound;
use super::{Kind, Lower, Snapshot, Ty, Val, fail, initializer, local_name, nested_tuple};

/// Collects the outer locals that the assignments of a region change.
struct Assigned<'a> {
    names: &'a HashMap<String, usize>,
    scopes: Vec<HashSet<String>>,
    found: Vec<usize>,
    /// The first assignment to an outer local, for errors.
    first: Option<proc_macro2::Span>,
}
impl Assigned<'_> {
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
    fn target(&mut self, expr: &Expr, assignment: proc_macro2::Span) {
        if let Expr::Path(p) = expr
            && let Some(id) = p.path.get_ident()
        {
            let name = id.to_string();
            if self.scopes.iter().any(|scope| scope.contains(&name)) {
                return;
            }
            if let Some(&var) = self.names.get(&name) {
                self.first.get_or_insert(assignment);
                if !self.found.contains(&var) {
                    self.found.push(var);
                }
            }
        }
    }
}
impl<'ast> Visit<'ast> for Assigned<'_> {
    fn visit_block(&mut self, b: &'ast Block) {
        self.scopes.push(HashSet::new());
        visit::visit_block(self, b);
        self.scopes.pop();
    }
    fn visit_local(&mut self, l: &'ast syn::Local) {
        if let Some(init) = &l.init {
            self.visit_expr(&init.expr);
        }
        self.declare(&l.pat);
    }
    fn visit_expr_for_loop(&mut self, f: &'ast syn::ExprForLoop) {
        self.visit_expr(&f.expr);
        self.scopes.push(HashSet::new());
        self.declare(&f.pat);
        self.visit_block(&f.body);
        self.scopes.pop();
    }
    fn visit_arm(&mut self, arm: &'ast syn::Arm) {
        self.scopes.push(HashSet::new());
        self.declare(&arm.pat);
        if let Some((_, guard)) = &arm.guard {
            self.visit_expr(guard);
        }
        self.visit_expr(&arm.body);
        self.scopes.pop();
    }
    fn visit_expr_assign(&mut self, a: &'ast syn::ExprAssign) {
        self.target(&a.left, a.span());
        self.visit_expr(&a.right);
    }
    fn visit_expr_binary(&mut self, b: &'ast syn::ExprBinary) {
        if compound(b.op).is_some() {
            self.target(&b.left, b.span());
            self.visit_expr(&b.right);
        } else {
            visit::visit_expr_binary(self, b);
        }
    }
}

/// The body of one branch of a conditional.
#[derive(Clone, Copy)]
enum Body<'a> {
    Block(&'a Block),
    Expr(&'a Expr),
    Empty,
}

/// One branch: its condition (none for the last one, which runs when no
/// other does), the name a `match` arm gives the scrutinee, and its body.
struct Link<'a> {
    condition: Option<&'a Expr>,
    pattern: Option<&'a Pat>,
    body: Body<'a>,
}

/// A branch, lowered: its condition, statements, value and the final
/// values of the carried locals.
struct Lowered {
    test: Option<(Vec<TokenStream>, Val)>,
    body: Vec<TokenStream>,
    result: Option<Val>,
    finals: Vec<Ident>,
}

impl Lower<'_> {
    /// Lowers `block` in a scope of its own; with `value`, returns the value
    /// of its trailing expression.
    pub(super) fn block(&mut self, block: &Block, value: bool) -> syn::Result<Option<Val>> {
        let saved = self.names.clone();
        let result = self.stmts(&block.stmts, value);
        self.names = saved;
        result
    }

    fn stmts(&mut self, stmts: &[Stmt], value: bool) -> syn::Result<Option<Val>> {
        for (index, stmt) in stmts.iter().enumerate() {
            match stmt {
                Stmt::Local(local) => self.local(local)?,
                Stmt::Expr(expr, None) if value && index + 1 == stmts.len() => {
                    return self.value(expr).map(Some);
                }
                Stmt::Expr(expr, _) => self.statement(expr)?,
                _ => {
                    return Err(fail(
                        stmt,
                        "device functions contain statements, not items or macros",
                    ));
                }
            }
        }
        Ok(None)
    }

    fn statement(&mut self, expr: &Expr) -> syn::Result<()> {
        self.spend(expr)?;
        match expr {
            Expr::Assign(a) => self.assign(&a.left, &a.right, None, a),
            Expr::Binary(b) if compound(b.op).is_some() => {
                self.assign(&b.left, &b.right, compound(b.op), b)
            }
            Expr::Call(c) if Self::call_name(c).is_ok_and(|s| s.ident == "store") => self.store(c),
            Expr::ForLoop(f) => self.for_loop(f),
            Expr::If(_) | Expr::Match(_) => self.conditional(expr, false).map(drop),
            Expr::Block(b) if b.label.is_none() => self.block(&b.block, false).map(drop),
            Expr::Paren(p) => self.statement(&p.expr),
            Expr::While(_) | Expr::Loop(_) => {
                Err(fail(expr, "device loops are `for` loops over ranges"))
            }
            Expr::Break(_) | Expr::Continue(_) | Expr::Return(_) => Err(fail(
                expr,
                "`break`, `continue` and `return` are not supported in device functions",
            )),
            _ => Err(fail(
                expr,
                "unsupported device statement; expected let, an assignment, store, for, if or match",
            )),
        }
    }

    fn assign(
        &mut self,
        target: &Expr,
        value: &Expr,
        op: Option<BinOp>,
        span: impl Spanned + Copy,
    ) -> syn::Result<()> {
        let Expr::Path(_) = target else {
            return Err(fail(target, "assignments change a local"));
        };
        let var = self.var(target)?;
        let rhs = self.value(value)?;
        let v = &self.vars[var];
        let (Kind::Value(ty), true) = (v.kind.clone(), v.mutable) else {
            return Err(fail(span, "assignment requires a mutable tile or scalar local"));
        };
        let new = match op {
            Some(op) => {
                let current = Val { ty, id: v.id.clone(), literal: None };
                self.combine(span, op, current, rhs)?
            }
            None => rhs,
        };
        let id = self.promote(new, ty, span)?;
        self.vars[var].id = id;
        Ok(())
    }

    fn store(&mut self, call: &syn::ExprCall) -> syn::Result<()> {
        let seg = Self::call_name(call)?;
        if call.args.len() != 2 || !matches!(seg.arguments, PathArguments::None) {
            return Err(fail(call, "expected store(destination, tile)"));
        }
        let value = self.tile_value(&call.args[1])?;
        let var = self.memory(&call.args[0], true, false)?;
        self.init.insert(var);
        let (k, id) = (&self.builder, &self.vars[var].id);
        self.out.push(quote!(#k.store(&#id, #value)?;));
        Ok(())
    }

    fn local(&mut self, local: &syn::Local) -> syn::Result<()> {
        let init = initializer(local)?;
        if let Expr::Call(c) = init
            && let Ok(seg) = Self::call_name(c)
            && ["vmem", "semaphore", "copy_in", "copy_out", "wait"]
                .contains(&seg.ident.to_string().as_str())
        {
            return self.memory_local(local, c);
        }
        let value = self.value(init)?;
        let Some((name, mutable)) = local_name(&local.pat)? else {
            return Ok(());
        };
        if mutable {
            let ty = value.ty.device();
            if !matches!(ty, Ty::Tile | Ty::Int | Ty::Float) {
                return Err(fail(
                    &local.pat,
                    "mutable locals hold tiles or i32 / f32 scalars, not masks or booleans",
                ));
            }
            let id = self.promote(value, ty, &local.pat)?;
            self.declare(name, Kind::Value(ty), id, true, None);
        } else {
            self.declare(name, Kind::Value(value.ty), value.id, false, value.literal);
        }
        Ok(())
    }

    /// `let` of scratch, a semaphore, a DMA, or the buffer and semaphore a
    /// wait gives back.
    fn memory_local(&mut self, local: &syn::Local, c: &syn::ExprCall) -> syn::Result<()> {
        let seg = Self::call_name(c)?;
        let k = self.builder.clone();
        let args = self.args.clone();
        if !self.stack.is_empty() {
            return Err(fail(c, "tile helpers cannot allocate or move memory"));
        }
        let explicit = !matches!(seg.arguments, PathArguments::None);
        match (seg.ident.to_string().as_str(), c.args.len(), explicit) {
            ("vmem", 0, true) => {
                let PathArguments::AngleBracketed(parameters) = &seg.arguments else {
                    return Err(fail(c, "vmem requires explicit element and dimensions"));
                };
                let spec = self.parameters.tile_args(parameters)?.spec();
                let index = self.scratch.len();
                self.scratch.push(quote!(.scratch(::tpu_dsl::__private::ScratchSpec::Vmem(#spec))));
                let id = self.fresh();
                self.allocations.push(quote!(let #id = #args.take_vmem(#index)?;));
                self.bind_resource(&local.pat, Kind::Buffer, id);
                Ok(())
            }
            ("semaphore", 0, false) => {
                let index = self.scratch.len();
                self.scratch
                    .push(quote!(.scratch(::tpu_dsl::__private::ScratchSpec::DmaSemaphore)));
                let id = self.fresh();
                self.allocations.push(quote!(let #id = #args.take_semaphore(#index)?;));
                self.bind_resource(&local.pat, Kind::Semaphore, id);
                Ok(())
            }
            ("copy_in" | "copy_out", 3, false) => {
                let incoming = seg.ident == "copy_in";
                let (buffer_arg, hbm_arg) =
                    if incoming { (&c.args[1], &c.args[0]) } else { (&c.args[0], &c.args[1]) };
                let buffer = self.var(buffer_arg)?;
                if self.vars[buffer].kind != Kind::Buffer {
                    return Err(fail(buffer_arg, "DMA requires owned VMEM scratch"));
                }
                if !incoming && !self.init.contains(&buffer) {
                    return Err(fail(buffer_arg, "cannot copy uninitialized scratch to HBM"));
                }
                let hbm = self.memory(hbm_arg, !incoming, true)?;
                let semaphore = self.var(&c.args[2])?;
                if self.vars[semaphore].kind != Kind::Semaphore {
                    return Err(fail(&c.args[2], "expected an owned DMA semaphore"));
                }
                let (buffer_id, hbm_id, semaphore_id) = (
                    self.vars[buffer].id.clone(),
                    self.vars[hbm].id.clone(),
                    self.vars[semaphore].id.clone(),
                );
                self.consume(buffer, buffer_arg)?;
                self.consume(semaphore, &c.args[2])?;
                let value = if incoming {
                    quote!(#k.copy_in(#hbm_id, #buffer_id, #semaphore_id)?)
                } else {
                    quote!(#k.copy_out(#buffer_id, #hbm_id, #semaphore_id)?)
                };
                let id = self.fresh();
                self.out.push(quote!(let #id = #value;));
                // An output counts as written once its DMA has been waited for.
                let writes = (!incoming).then_some(hbm);
                let Some((name, _)) = local_name(&local.pat)? else {
                    return Err(fail(&local.pat, "name the DMA: it must be waited for"));
                };
                let var = self.declare(name, Kind::Dma { writes }, id, false, None);
                self.pending.insert(var);
                Ok(())
            }
            ("wait", 1, false) => {
                let dma = self.var(&c.args[0])?;
                let Kind::Dma { writes } = self.vars[dma].kind else {
                    return Err(fail(c, "wait expects an owned DMA"));
                };
                let Pat::Tuple(tuple) = &local.pat else {
                    return Err(fail(local, "bind wait as let (buffer, semaphore) = wait(dma)"));
                };
                if tuple.elems.len() != 2 {
                    return Err(fail(tuple, "wait returns (buffer, semaphore)"));
                }
                let dma_id = self.vars[dma].id.clone();
                self.consume(dma, &c.args[0])?;
                self.pending.remove(&dma);
                if let Some(output) = writes {
                    self.init.insert(output);
                }
                let buffer = self.fresh();
                let semaphore = self.fresh();
                self.out.push(quote!(let (#buffer, #semaphore) = #k.wait(#dma_id);));
                if let Some(var) = self.bind_resource(&tuple.elems[0], Kind::Buffer, buffer) {
                    self.init.insert(var);
                }
                self.bind_resource(&tuple.elems[1], Kind::Semaphore, semaphore);
                Ok(())
            }
            _ => Err(fail(
                c,
                "expected vmem::<ELEMENT, ROWS, COLS>(), semaphore(), copy_in(hbm, buffer, semaphore), copy_out(buffer, hbm, semaphore) or wait(dma)",
            )),
        }
    }

    fn bind_resource(&mut self, pattern: &Pat, kind: Kind, id: Ident) -> Option<usize> {
        match local_name(pattern) {
            Ok(Some((name, mutable))) => Some(self.declare(name, kind, id, mutable, None)),
            _ => None,
        }
    }

    /// The outer locals the assignments of `visit` change that a region
    /// carries: mutable tiles and scalars.
    fn carried(&self, visit: impl FnOnce(&mut Assigned<'_>)) -> Vec<usize> {
        let mut scan =
            Assigned { names: &self.names, scopes: Vec::new(), found: Vec::new(), first: None };
        visit(&mut scan);
        scan.found
            .into_iter()
            .filter(|&var| {
                let v = &self.vars[var];
                v.mutable && matches!(v.kind, Kind::Value(Ty::Tile | Ty::Int | Ty::Float))
            })
            .collect()
    }

    /// An integer bound of a range.
    fn integer(&mut self, expr: &Expr) -> syn::Result<Val> {
        let value = self.value(expr)?;
        if !matches!(value.ty, Ty::Int | Ty::ConstInt) {
            return Err(fail(expr, format!("loop bounds are i32 values, not {}", value.ty.name())));
        }
        Ok(value)
    }

    /// The start, end and step of `a..b`, `a..=b` or `(a..b).step_by(s)`.
    fn range(&mut self, expr: &Expr) -> syn::Result<(Val, Val, Val)> {
        fn strip(expr: &Expr) -> &Expr {
            match expr {
                Expr::Paren(p) => strip(&p.expr),
                Expr::Group(g) => strip(&g.expr),
                _ => expr,
            }
        }
        let (range, step) = match strip(expr) {
            Expr::MethodCall(m)
                if m.method == "step_by" && m.args.len() == 1 && m.turbofish.is_none() =>
            {
                (strip(&m.receiver), Some(&m.args[0]))
            }
            other => (other, None),
        };
        let Expr::Range(r) = range else {
            return Err(fail(expr, "device loops run over `a..b`, `a..=b` or `(a..b).step_by(s)`"));
        };
        let (Some(start), Some(end)) = (&r.start, &r.end) else {
            return Err(fail(r, "a device loop needs both bounds"));
        };
        let lower = self.integer(start)?;
        let mut upper = self.integer(end)?;
        if let RangeLimits::Closed(_) = r.limits {
            let (k, id) = (self.builder.clone(), upper.id.clone());
            upper = if upper.ty == Ty::ConstInt {
                let literal = upper.literal.map(|n| n + 1);
                let mut v = self.bind(Ty::ConstInt, quote!(::tpu_dsl::__private::host_after(#id)?));
                v.literal = literal;
                v
            } else {
                self.bind(Ty::Int, quote!(#k.iadd(#id, 1)))
            };
        }
        let step = match step {
            Some(step) => {
                let value = self.integer(step)?;
                if value.ty != Ty::ConstInt {
                    return Err(fail(step, "a loop step must be known when the kernel is built"));
                }
                value
            }
            None => self.constant(1, r)?,
        };
        Ok((lower, upper, step))
    }

    fn for_loop(&mut self, f: &syn::ExprForLoop) -> syn::Result<()> {
        if f.label.is_some() {
            return Err(fail(f, "device loops cannot be labeled"));
        }
        let index = match &*f.pat {
            Pat::Wild(_) => None,
            Pat::Ident(p) if p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none() => {
                Some(p.ident.to_string())
            }
            pat => return Err(fail(pat, "a loop variable is a plain name or `_`")),
        };
        let (lower, upper, step) = self.range(&f.expr)?;
        let runs = matches!((lower.literal, upper.literal), (Some(a), Some(b)) if a < b);
        let carried = self.carried(|scan| scan.visit_block(&f.body));
        let init = nested_tuple(carried.iter().map(|&v| self.vars[v].id.to_token_stream()));
        let before = self.snapshot();
        let params: Vec<Ident> = carried.iter().map(|_| self.fresh()).collect();
        for (&var, param) in carried.iter().zip(&params) {
            self.vars[var].id = param.clone();
        }
        let index_id = self.fresh();
        self.region += 1;
        let saved_out = std::mem::take(&mut self.out);
        if let Some(name) = &index {
            self.declare(name.clone(), Kind::Value(Ty::Int), index_id.clone(), false, None);
        }
        let result = self.block(&f.body, false);
        let body = std::mem::replace(&mut self.out, saved_out);
        self.region -= 1;
        result?;
        if self.pending != before.pending {
            return Err(fail(
                f,
                "a DMA started in a loop must be waited for in the same iteration",
            ));
        }
        let finals = nested_tuple(carried.iter().map(|&v| self.vars[v].id.to_token_stream()));
        let written = self.init.clone();
        let known = before.vars.len();
        self.restore(before);
        if runs {
            self.init.extend(written.into_iter().filter(|&var| var < known));
        }
        let outputs: Vec<Ident> = carried.iter().map(|_| self.fresh()).collect();
        for (&var, output) in carried.iter().zip(&outputs) {
            self.vars[var].id = output.clone();
        }
        let k = &self.builder;
        let index = if index.is_some() { quote!(#index_id) } else { quote!(_) };
        let (outputs, params) = (
            nested_tuple(outputs.iter().map(ToTokens::to_token_stream)),
            nested_tuple(params.iter().map(ToTokens::to_token_stream)),
        );
        let (lower, upper, step) = (&lower.id, &upper.id, &step.id);
        let call = quote!(#k.fori_loop_dynamic(#lower, #upper, #step, #init, |#k, #index, #params| {
            #(#body)*
            Ok(#finals)
        })?);
        self.out.push(if carried.is_empty() {
            quote!(#call;)
        } else {
            quote!(let #outputs = #call;)
        });
        Ok(())
    }

    /// Lowers an `if`, `match` or block used as a value.
    pub(super) fn control_value(&mut self, expr: &Expr) -> syn::Result<Val> {
        let value = match expr {
            Expr::Block(b) if b.label.is_none() => self.block(&b.block, true)?,
            _ => self.conditional(expr, true)?,
        };
        value.ok_or_else(|| fail(expr, "this block or branch must end with a value"))
    }

    fn if_links(e: &syn::ExprIf) -> syn::Result<Vec<Link<'_>>> {
        let mut links = Vec::new();
        let mut current = e;
        loop {
            if let Expr::Let(l) = &*current.cond {
                return Err(fail(l, "`if let` is not supported in device functions"));
            }
            links.push(Link {
                condition: Some(&current.cond),
                pattern: None,
                body: Body::Block(&current.then_branch),
            });
            match &current.else_branch {
                None => {
                    links.push(Link { condition: None, pattern: None, body: Body::Empty });
                    return Ok(links);
                }
                Some((_, otherwise)) => match &**otherwise {
                    Expr::If(next) => current = next,
                    Expr::Block(b) => {
                        links.push(Link {
                            condition: None,
                            pattern: None,
                            body: Body::Block(&b.block),
                        });
                        return Ok(links);
                    }
                    other => return Err(fail(other, "expected an else block")),
                },
            }
        }
    }

    fn match_links(m: &syn::ExprMatch) -> syn::Result<Vec<Link<'_>>> {
        let mut links = Vec::new();
        for arm in &m.arms {
            let catch_all = arm.guard.is_none()
                && matches!(
                    &arm.pat,
                    Pat::Wild(_) | Pat::Ident(syn::PatIdent { subpat: None, .. })
                );
            links.push(Link {
                condition: arm.guard.as_ref().map(|(_, guard)| &**guard),
                pattern: Some(&arm.pat),
                body: Body::Expr(&arm.body),
            });
            if catch_all {
                // Later arms are unreachable; rustc warns about them.
                if let Some(last) = links.last_mut() {
                    last.condition = None;
                }
                return Ok(links);
            }
        }
        Err(fail(
            m,
            "a device `match` ends with a `_` arm (or a name), after which no arm is tested",
        ))
    }

    /// The condition of a `match` arm: its pattern tested on `scrutinee`,
    /// and its guard. `None` when the pattern always matches.
    fn pattern_test(&mut self, scrutinee: &Val, pat: &Pat) -> syn::Result<Option<Val>> {
        let int = |this: &mut Self, expr: &Expr| -> syn::Result<Val> {
            match expr {
                Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(n), .. }) => {
                    this.constant(n.base10_parse::<i64>()?, n)
                }
                Expr::Unary(syn::ExprUnary { op: syn::UnOp::Neg(_), expr: inner, .. }) => {
                    let Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(n), .. }) = &**inner else {
                        return Err(fail(expr, "match patterns are integer literals"));
                    };
                    this.constant(-n.base10_parse::<i64>()?, n)
                }
                _ => Err(fail(expr, "match patterns are integer literals")),
            }
        };
        let compare = |this: &mut Self, op: BinOp, bound: Val| {
            this.combine(pat, op, scrutinee.clone(), bound)
        };
        match pat {
            Pat::Wild(_) => Ok(None),
            Pat::Ident(p) => match &p.subpat {
                Some((_, sub)) => self.pattern_test(scrutinee, sub),
                None => Ok(None),
            },
            Pat::Paren(p) => self.pattern_test(scrutinee, &p.pat),
            Pat::Lit(l) => {
                let value = int(self, &Expr::Lit(l.clone()))?;
                compare(self, BinOp::Eq(Default::default()), value).map(Some)
            }
            Pat::Range(r) => {
                let mut test: Option<Val> = None;
                if let Some(start) = &r.start {
                    let start = int(self, start)?;
                    test = Some(compare(self, BinOp::Ge(Default::default()), start)?);
                }
                if let Some(end) = &r.end {
                    let end = int(self, end)?;
                    let op = match r.limits {
                        RangeLimits::Closed(_) => BinOp::Le(Default::default()),
                        RangeLimits::HalfOpen(_) => BinOp::Lt(Default::default()),
                    };
                    let upper = compare(self, op, end)?;
                    test = Some(match test {
                        Some(lower) => {
                            self.combine(pat, BinOp::And(Default::default()), lower, upper)?
                        }
                        None => upper,
                    });
                }
                Ok(test)
            }
            Pat::Or(o) => {
                let mut test: Option<Val> = None;
                for case in &o.cases {
                    let Some(case) = self.pattern_test(scrutinee, case)? else {
                        return Ok(None);
                    };
                    test = Some(match test {
                        Some(previous) => {
                            self.combine(pat, BinOp::Or(Default::default()), previous, case)?
                        }
                        None => case,
                    });
                }
                Ok(test)
            }
            _ => Err(fail(pat, "match arms take integer literals, ranges, `|`, `_` or a name")),
        }
    }

    /// Lowers an `if` or `match`; with `want`, returns the value of the
    /// branch that runs.
    fn conditional(&mut self, expr: &Expr, want: bool) -> syn::Result<Option<Val>> {
        let (scrutinee, links) = match expr {
            Expr::If(e) => (None, Self::if_links(e)?),
            Expr::Match(m) => {
                let scrutinee = self.value(&m.expr)?;
                if !matches!(scrutinee.ty, Ty::Int | Ty::ConstInt) {
                    return Err(fail(
                        &m.expr,
                        format!("a device `match` is on an i32, not {}", scrutinee.ty.name()),
                    ));
                }
                (Some(scrutinee), Self::match_links(m)?)
            }
            _ => return Err(fail(expr, "expected if or match")),
        };
        let carried = self.carried(|scan| match expr {
            Expr::If(e) => scan.visit_expr_if(e),
            Expr::Match(m) => {
                for arm in &m.arms {
                    scan.visit_arm(arm);
                }
            }
            _ => {}
        });
        let before = self.snapshot();
        let mut lowered = Vec::with_capacity(links.len());
        let mut written: Option<HashSet<usize>> = None;
        // A link's test is emitted where the previous one failed (the first
        // before the `scf.if`), so its assignments hold for every later link.
        let mut start = before.clone();
        for link in &links {
            self.restore(start.clone());
            let saved_out = std::mem::take(&mut self.out);
            let branch = self.branch(link, scrutinee.as_ref(), want, &carried, &before);
            let rest = std::mem::replace(&mut self.out, saved_out);
            let (mut branch, tested) = branch?;
            start = tested;
            branch.body.splice(0..0, rest);
            let init = self.init.iter().copied().filter(|&var| var < before.vars.len()).collect();
            written = Some(match written {
                Some(all) => all.intersection(&init).copied().collect(),
                None => init,
            });
            lowered.push(branch);
        }
        self.restore(before);
        self.init.extend(written.unwrap_or_default());
        let ty = if want { Some(self.unify(expr, &mut lowered)?) } else { None };
        let k = self.builder.clone();
        // With no value and nothing carried, branches yield nothing rather
        // than `()`, which clippy flags in the expansion.
        let unit = ty.is_none() && carried.is_empty();
        let values = |branch: &Lowered| {
            (!unit).then(|| {
                nested_tuple(
                    branch
                        .result
                        .iter()
                        .map(|v| v.id.to_token_stream())
                        .chain(branch.finals.iter().map(ToTokens::to_token_stream)),
                )
            })
        };
        let ok = |value: &Option<TokenStream>| match value {
            Some(value) => quote!(Ok(#value)),
            None => quote!(Ok(())),
        };
        let Some(last) = lowered.pop() else {
            return Err(fail(expr, "a conditional needs a branch"));
        };
        let mut value = values(&last);
        let mut stmts = last.body;
        let mut host_if = false;
        for branch in lowered.into_iter().rev() {
            let then_value = values(&branch);
            let Some((test_body, test)) = branch.test else {
                return Err(fail(expr, "only the last branch runs unconditionally"));
            };
            let (body, id) = (&branch.body, &test.id);
            host_if = test.ty == Ty::ConstBool;
            let level = if host_if {
                quote!(if #id { #(#body)* #then_value } else { #(#stmts)* #value })
            } else {
                let (then_ok, else_ok) = (ok(&then_value), ok(&value));
                quote!(#k.cond_inferred(#id, |#k| { #(#body)* #then_ok }, |#k| { #(#stmts)* #else_ok })?)
            };
            stmts = test_body;
            value = Some(level);
        }
        self.out.extend(stmts);
        let result = ty.map(|ty| Val { ty, id: self.fresh(), literal: None });
        let outputs: Vec<Ident> = carried.iter().map(|_| self.fresh()).collect();
        for (&var, output) in carried.iter().zip(&outputs) {
            self.vars[var].id = output.clone();
        }
        let pattern = nested_tuple(
            result
                .iter()
                .map(|v| v.id.to_token_stream())
                .chain(outputs.iter().map(ToTokens::to_token_stream)),
        );
        match value {
            Some(value) if !unit => self.out.push(quote!(let #pattern = #value;)),
            Some(value) if host_if => self.out.push(value),
            Some(value) => self.out.push(quote!(#value;)),
            None => {}
        }
        Ok(result)
    }

    /// Lowers one branch; its condition's statements go to `self.out`.
    /// Also returns the state after its test, which the next link starts
    /// from, with the names of `before` (an arm's binding is its own).
    fn branch(
        &mut self,
        link: &Link<'_>,
        scrutinee: Option<&Val>,
        want: bool,
        carried: &[usize],
        before: &Snapshot,
    ) -> syn::Result<(Lowered, Snapshot)> {
        let mut test = None;
        if let (Some(scrutinee), Some(pat)) = (scrutinee, link.pattern) {
            if let Pat::Ident(p) = pat {
                let name = p.ident.to_string();
                self.declare(
                    name,
                    Kind::Value(scrutinee.ty),
                    scrutinee.id.clone(),
                    false,
                    scrutinee.literal,
                );
            }
            if link.condition.is_some()
                || !matches!(pat, Pat::Wild(_) | Pat::Ident(syn::PatIdent { subpat: None, .. }))
            {
                test = self.pattern_test(scrutinee, pat)?;
            }
        }
        if let Some(condition) = link.condition {
            // The guard is lowered unconditionally and combined with the
            // pattern's test, whereas Rust evaluates it only when the
            // pattern matches: its assignments would also hold when it
            // does not.
            if test.is_some() {
                let mut scan = Assigned {
                    names: &self.names,
                    scopes: Vec::new(),
                    found: Vec::new(),
                    first: None,
                };
                scan.visit_expr(condition);
                if let Some(span) = scan.first {
                    return Err(syn::Error::new(
                        span,
                        "the guard of an arm whose pattern can fail cannot assign outer locals; \
                         assign in the arm, or match on `_` or a name",
                    ));
                }
            }
            let guard = self.value(condition)?;
            if !matches!(guard.ty, Ty::Bool | Ty::ConstBool) {
                return Err(fail(
                    condition,
                    format!("a condition is a bool, not {}", guard.ty.name()),
                ));
            }
            test = Some(match test {
                Some(pattern) => {
                    self.combine(condition, BinOp::And(Default::default()), pattern, guard)?
                }
                None => guard,
            });
        }
        let test_body = std::mem::take(&mut self.out);
        let mut tested = self.snapshot();
        tested.names = before.names.clone();
        self.region += 1;
        let result = match link.body {
            Body::Block(b) => self.block(b, want),
            Body::Expr(e) if want => self.value(e).map(Some),
            Body::Expr(e) => self.statement(e).map(|()| None),
            Body::Empty => Ok(None),
        };
        self.region -= 1;
        let result = result?;
        if want && result.is_none() {
            let span = match link.body {
                Body::Block(b) => b.span(),
                Body::Expr(e) => e.span(),
                Body::Empty => proc_macro2::Span::call_site(),
            };
            return Err(syn::Error::new(
                span,
                "every branch of a conditional used as a value ends with a value (and needs an else)",
            ));
        }
        if self.pending != before.pending {
            return Err(fail(
                link.condition.map_or_else(proc_macro2::Span::call_site, Spanned::span),
                "a DMA started in a branch must be waited for in it",
            ));
        }
        let finals = carried.iter().map(|&var| self.vars[var].id.clone()).collect();
        let body = std::mem::take(&mut self.out);
        Ok((Lowered { test: test.map(|t| (test_body, t)), body, result, finals }, tested))
    }

    /// The type of a conditional's value; converts every branch's value to
    /// it. Device branches yield tiles and device scalars only.
    fn unify(&mut self, expr: &Expr, lowered: &mut [Lowered]) -> syn::Result<Ty> {
        let device = lowered.iter().any(|b| b.test.as_ref().is_some_and(|(_, t)| t.ty == Ty::Bool));
        let mut tys = lowered.iter().filter_map(|b| b.result.as_ref().map(|v| v.ty));
        let first =
            tys.next().ok_or_else(|| fail(expr, "a conditional used as a value needs branches"))?;
        let same = lowered.iter().all(|b| b.result.as_ref().is_some_and(|v| v.ty == first));
        let ty = if same && !(device && first.is_const()) { first } else { first.device() };
        if device && matches!(ty, Ty::Bool | Ty::Mask) {
            return Err(fail(
                expr,
                "a device branch yields tiles and i32 / f32 scalars, not booleans or masks",
            ));
        }
        for branch in lowered.iter_mut() {
            let Some(value) = branch.result.take() else {
                return Err(fail(expr, "every branch must end with a value"));
            };
            let saved_out = std::mem::replace(&mut self.out, std::mem::take(&mut branch.body));
            let promoted = self.promote(value, ty, expr);
            branch.body = std::mem::replace(&mut self.out, saved_out);
            branch.result = Some(Val { ty, id: promoted?, literal: None });
        }
        Ok(ty)
    }
}
