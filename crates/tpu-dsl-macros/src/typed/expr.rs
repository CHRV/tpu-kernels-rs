//! Expressions: tiles, masks, and `i32`, `f32` and `bool` scalars, each
//! either a device value or a value known when the kernel is built. Known
//! values stay host Rust (`if R > 64` picks a branch while building), and
//! become device constants only where they meet device values.
use proc_macro2::{Ident, TokenStream};
use quote::{ToTokens, quote};
use syn::spanned::Spanned;
use syn::{BinOp, Expr, PathArguments, Type, UnOp};

use super::{Kind, Lower, Ty, Val, fail};

/// `op=` as the `op` it applies, for compound assignments.
pub(super) fn compound(op: BinOp) -> Option<BinOp> {
    Some(match op {
        BinOp::AddAssign(t) => BinOp::Add(syn::Token![+](t.spans[0])),
        BinOp::SubAssign(t) => BinOp::Sub(syn::Token![-](t.spans[0])),
        BinOp::MulAssign(t) => BinOp::Mul(syn::Token![*](t.spans[0])),
        BinOp::DivAssign(t) => BinOp::Div(syn::Token![/](t.spans[0])),
        BinOp::RemAssign(t) => BinOp::Rem(syn::Token![%](t.spans[0])),
        BinOp::BitAndAssign(t) => BinOp::BitAnd(syn::Token![&](t.spans[0])),
        BinOp::BitOrAssign(t) => BinOp::BitOr(syn::Token![|](t.spans[0])),
        BinOp::BitXorAssign(t) => BinOp::BitXor(syn::Token![^](t.spans[0])),
        BinOp::ShlAssign(t) => BinOp::Shl(syn::Token![<<](t.spans[0])),
        BinOp::ShrAssign(t) => BinOp::Shr(syn::Token![>>](t.spans[0])),
        _ => return None,
    })
}

/// The `Comparison` variant of a comparison operator.
fn comparison(op: BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::Eq(_) => "Eq",
        BinOp::Ne(_) => "Ne",
        BinOp::Lt(_) => "Lt",
        BinOp::Le(_) => "Le",
        BinOp::Gt(_) => "Gt",
        BinOp::Ge(_) => "Ge",
        _ => return None,
    })
}

impl Lower<'_> {
    /// Binds `value`, of type `ty`, to a fresh local.
    pub(super) fn bind(&mut self, ty: Ty, value: TokenStream) -> Val {
        let id = self.fresh();
        let annotation = match ty {
            Ty::ConstInt => quote!(: i32),
            Ty::ConstFloat => quote!(: f32),
            Ty::ConstBool => quote!(: bool),
            _ => quote!(),
        };
        self.out.push(quote!(let #id #annotation = #value;));
        Val { ty, id, literal: None }
    }

    pub(super) fn constant(&mut self, value: i64, span: impl Spanned) -> syn::Result<Val> {
        let value = i32::try_from(value).map_err(|_| fail(span, "integers must fit an i32"))?;
        let mut v = self.bind(Ty::ConstInt, quote!(#value));
        v.literal = Some(value.into());
        Ok(v)
    }

    /// `value` as a device value of type `ty`, `value`'s type or its device
    /// version.
    pub(super) fn promote(&mut self, value: Val, ty: Ty, span: impl Spanned) -> syn::Result<Ident> {
        let (k, id) = (&self.builder, &value.id);
        let promoted = match (value.ty, ty) {
            (from, to) if from == to => return Ok(value.id),
            (Ty::ConstInt, Ty::Int) => quote!(#k.constant(#id)),
            (Ty::ConstFloat, Ty::Float) => quote!(#k.float_constant(#id)),
            (Ty::ConstBool, Ty::Bool) => quote!(::tpu_dsl::__private::pred(#k, #id)),
            (from, to) => {
                return Err(fail(span, format!("expected {}, found {}", to.name(), from.name())));
            }
        };
        Ok(self.bind(ty, promoted).id)
    }

    /// Lowers an expression to a value.
    pub(super) fn value(&mut self, expr: &Expr) -> syn::Result<Val> {
        self.spend(expr)?;
        match expr {
            Expr::Lit(lit) => self.literal(lit),
            Expr::Path(_) => self.path(expr),
            Expr::Paren(p) => self.value(&p.expr),
            Expr::Group(g) => self.value(&g.expr),
            Expr::Unary(u) => self.unary(u),
            Expr::Binary(b) if compound(b.op).is_none() => {
                let lhs = self.value(&b.left)?;
                let rhs = self.value(&b.right)?;
                self.combine(b, b.op, lhs, rhs)
            }
            Expr::Cast(c) => self.cast(c),
            Expr::MethodCall(m) => self.method(m),
            Expr::Call(c) => self.call(c),
            Expr::If(_) | Expr::Match(_) | Expr::Block(_) => self.control_value(expr),
            Expr::ForLoop(_) | Expr::While(_) | Expr::Loop(_) => {
                Err(fail(expr, "a loop is a statement, not a value"))
            }
            _ => Err(fail(expr, "unsupported device expression")),
        }
    }

    fn literal(&mut self, lit: &syn::ExprLit) -> syn::Result<Val> {
        match &lit.lit {
            syn::Lit::Int(n) => self.constant(n.base10_parse::<i64>()?, n),
            syn::Lit::Float(n) => {
                let value: f32 = n.base10_parse()?;
                if !value.is_finite() {
                    return Err(fail(n, "float literals must be finite f32 values"));
                }
                Ok(self.bind(Ty::ConstFloat, quote!(#value)))
            }
            syn::Lit::Bool(b) => {
                let value = b.value;
                Ok(self.bind(Ty::ConstBool, quote!(#value)))
            }
            _ => Err(fail(lit, "unsupported literal")),
        }
    }

    fn path(&mut self, expr: &Expr) -> syn::Result<Val> {
        let name = Self::name(expr)?;
        if let Some(&var) = self.names.get(&name) {
            let v = &self.vars[var];
            return match v.kind {
                Kind::Value(ty) => Ok(Val { ty, id: v.id.clone(), literal: v.literal }),
                Kind::Moved => Err(fail(expr, "this value was moved into a DMA")),
                _ => Err(fail(expr, "expected a value, not memory: use load")),
            };
        }
        if let Some(value) = self.dim_values.get(&name).cloned() {
            return Ok(self.bind(Ty::ConstInt, value));
        }
        if self.parameters.dimensions.contains(&name) {
            return Err(fail(
                expr,
                "a helper's const parameter has a value only as a tile dimension",
            ));
        }
        Err(fail(expr, "unknown device value"))
    }

    fn unary(&mut self, u: &syn::ExprUnary) -> syn::Result<Val> {
        let k = self.builder.clone();
        if let UnOp::Neg(_) = u.op
            && let Expr::Lit(syn::ExprLit { lit: syn::Lit::Int(n), .. }) = &*u.expr
        {
            // Folded, so that `-2147483648` is an i32.
            return self.constant(-n.base10_parse::<i64>()?, u);
        }
        let x = self.value(&u.expr)?;
        let id = &x.id;
        let (ty, value) = match (u.op, x.ty) {
            (UnOp::Neg(_), Ty::Tile) => (Ty::Tile, quote!(#k.neg(#id)?)),
            (UnOp::Neg(_), Ty::Int) => (Ty::Int, quote!(#k.isub(0, #id))),
            (UnOp::Neg(_), Ty::Float) => (Ty::Float, quote!(#k.fneg(#id))),
            (UnOp::Neg(_), Ty::ConstInt) => {
                let mut v = self.bind(Ty::ConstInt, quote!(#id.wrapping_neg()));
                v.literal =
                    x.literal.and_then(i64::checked_neg).filter(|n| i32::try_from(*n).is_ok());
                return Ok(v);
            }
            (UnOp::Neg(_), Ty::ConstFloat) => (Ty::ConstFloat, quote!(-#id)),
            (UnOp::Not(_), Ty::Mask) => (Ty::Mask, quote!(#k.mask_not(#id))),
            (UnOp::Not(_), Ty::Bool) => (Ty::Bool, quote!(::tpu_dsl::__private::not(#k, #id))),
            (UnOp::Not(_), Ty::ConstBool) => (Ty::ConstBool, quote!(!#id)),
            (UnOp::Not(_), Ty::Int) => (Ty::Int, quote!(#k.ixor(#id, -1))),
            (UnOp::Not(_), Ty::ConstInt) => (Ty::ConstInt, quote!(!#id)),
            (UnOp::Neg(_), ty) => {
                return Err(fail(u, format!("`-` does not apply to {}", ty.name())));
            }
            (UnOp::Not(_), ty) => {
                return Err(fail(u, format!("`!` does not apply to {}", ty.name())));
            }
            _ => return Err(fail(u, "unsupported unary operator")),
        };
        Ok(self.bind(ty, value))
    }

    /// `lhs op rhs`, for an operator of an expression or of a compound
    /// assignment.
    pub(super) fn combine(
        &mut self,
        span: impl Spanned + Copy,
        op: BinOp,
        lhs: Val,
        rhs: Val,
    ) -> syn::Result<Val> {
        let mismatch = |lhs: Val, rhs: Val| {
            fail(span, format!("cannot combine {} with {}", lhs.ty.name(), rhs.ty.name()))
        };
        match (lhs.ty, rhs.ty) {
            (Ty::Tile, _) | (_, Ty::Tile) => self.tile_binary(span, op, lhs, rhs),
            (Ty::Mask, Ty::Mask) => {
                let k = &self.builder;
                let (l, r) = (&lhs.id, &rhs.id);
                let value = match op {
                    BinOp::BitAnd(_) => quote!(#k.mask_and(#l, #r)?),
                    BinOp::BitOr(_) => quote!(#k.mask_or(#l, #r)?),
                    _ => return Err(fail(span, "masks combine with `&` and `|`")),
                };
                Ok(self.bind(Ty::Mask, value))
            }
            (Ty::Int | Ty::ConstInt, Ty::Int | Ty::ConstInt) => self.int_binary(span, op, lhs, rhs),
            (Ty::Float | Ty::ConstFloat, Ty::Float | Ty::ConstFloat) => {
                self.float_binary(span, op, lhs, rhs)
            }
            (Ty::Bool | Ty::ConstBool, Ty::Bool | Ty::ConstBool) => {
                self.bool_binary(span, op, lhs, rhs)
            }
            _ => Err(mismatch(lhs, rhs)),
        }
    }

    /// `value` as a tile of the shape and element type of `like`.
    fn as_tile(&mut self, value: Val, like: &Ident, span: impl Spanned) -> syn::Result<Ident> {
        let (k, id) = (&self.builder, &value.id);
        let tile = match value.ty {
            Ty::Tile => return Ok(value.id),
            Ty::ConstFloat | Ty::ConstInt => quote!(#k.splat(f64::from(#id), #like)?),
            Ty::Int => quote!(#k.broadcast(#id, #like)?),
            Ty::Float => quote!(::tpu_dsl::__private::broadcast_float(#k, #id, #like)?),
            ty => return Err(fail(span, format!("cannot combine a tile with {}", ty.name()))),
        };
        Ok(self.bind(Ty::Tile, tile).id)
    }

    fn tile_binary(
        &mut self,
        span: impl Spanned + Copy,
        op: BinOp,
        lhs: Val,
        rhs: Val,
    ) -> syn::Result<Val> {
        let method = match op {
            BinOp::Add(_) => "add",
            BinOp::Sub(_) => "sub",
            BinOp::Mul(_) => "mul",
            BinOp::Div(_) => "div",
            _ if comparison(op).is_some() => {
                return Err(fail(
                    span,
                    "compare tiles elementwise with .lt(), .le(), .gt(), .ge(), .eq() or .ne()",
                ));
            }
            _ => return Err(fail(span, "unsupported tile operator")),
        };
        let method = Ident::new(method, proc_macro2::Span::mixed_site());
        // The scalar side, splatted, keeps its place: `10.0 - x` is not `x - 10.0`.
        let (l, r) = if lhs.ty == Ty::Tile {
            let like = lhs.id.clone();
            (lhs.id, self.as_tile(rhs, &like, span)?)
        } else {
            let like = rhs.id.clone();
            (self.as_tile(lhs, &like, span)?, rhs.id)
        };
        let k = &self.builder;
        Ok(self.bind(Ty::Tile, quote!(#k.#method(#l, #r)?)))
    }

    fn int_binary(
        &mut self,
        span: impl Spanned + Copy,
        op: BinOp,
        lhs: Val,
        rhs: Val,
    ) -> syn::Result<Val> {
        let k = self.builder.clone();
        let (l, r) = (&lhs.id, &rhs.id);
        if let Some(variant) = comparison(op) {
            if lhs.ty.is_const() && rhs.ty.is_const() {
                let op = op.to_token_stream();
                return Ok(self.bind(Ty::ConstBool, quote!(#l #op #r)));
            }
            let predicate = Ident::new(
                match variant {
                    "Lt" => "Slt",
                    "Le" => "Sle",
                    "Gt" => "Sgt",
                    "Ge" => "Sge",
                    other => other,
                },
                proc_macro2::Span::mixed_site(),
            );
            return Ok(self.bind(
                Ty::Bool,
                quote!(#k.compare(#l, ::tpu_dsl::__private::CmpIPredicate::#predicate, #r)),
            ));
        }
        if lhs.ty.is_const() && rhs.ty.is_const() {
            let (value, literal) = match op {
                BinOp::Add(_) => {
                    (quote!(#l.wrapping_add(#r)), lhs.literal.zip(rhs.literal).map(|(a, b)| a + b))
                }
                BinOp::Sub(_) => {
                    (quote!(#l.wrapping_sub(#r)), lhs.literal.zip(rhs.literal).map(|(a, b)| a - b))
                }
                BinOp::Mul(_) => {
                    (quote!(#l.wrapping_mul(#r)), lhs.literal.zip(rhs.literal).map(|(a, b)| a * b))
                }
                BinOp::Div(_) => (quote!(::tpu_dsl::__private::host_div(#l, #r)?), None),
                BinOp::Rem(_) => (quote!(::tpu_dsl::__private::host_rem(#l, #r)?), None),
                BinOp::BitAnd(_) => (quote!(#l & #r), None),
                BinOp::BitOr(_) => (quote!(#l | #r), None),
                BinOp::BitXor(_) => (quote!(#l ^ #r), None),
                BinOp::Shl(_) => (quote!(#l.wrapping_shl(#r as u32)), None),
                BinOp::Shr(_) => (quote!(#l.wrapping_shr(#r as u32)), None),
                _ => return Err(fail(span, "unsupported i32 operator")),
            };
            let mut v = self.bind(Ty::ConstInt, value);
            v.literal = literal.filter(|n| i32::try_from(*n).is_ok());
            return Ok(v);
        }
        let method = match op {
            BinOp::Add(_) => "iadd",
            BinOp::Sub(_) => "isub",
            BinOp::Mul(_) => "imul",
            BinOp::Div(_) => "idiv",
            BinOp::Rem(_) => "irem",
            BinOp::BitAnd(_) => "iand",
            BinOp::BitOr(_) => "ior",
            BinOp::BitXor(_) => "ixor",
            BinOp::Shl(_) => "ishl",
            BinOp::Shr(_) => "ishr",
            _ => return Err(fail(span, "unsupported i32 operator")),
        };
        let method = Ident::new(method, proc_macro2::Span::mixed_site());
        Ok(self.bind(Ty::Int, quote!(#k.#method(#l, #r))))
    }

    fn float_binary(
        &mut self,
        span: impl Spanned + Copy,
        op: BinOp,
        lhs: Val,
        rhs: Val,
    ) -> syn::Result<Val> {
        if lhs.ty.is_const() && rhs.ty.is_const() {
            let (l, r) = (&lhs.id, &rhs.id);
            let ty = if comparison(op).is_some() { Ty::ConstBool } else { Ty::ConstFloat };
            if !matches!(op, BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_))
                && ty == Ty::ConstFloat
            {
                return Err(fail(span, "unsupported f32 operator"));
            }
            let op = op.to_token_stream();
            return Ok(self.bind(ty, quote!(#l #op #r)));
        }
        let l = self.promote(lhs, Ty::Float, span)?;
        let r = self.promote(rhs, Ty::Float, span)?;
        let k = self.builder.clone();
        if let Some(variant) = comparison(op) {
            let variant = Ident::new(variant, proc_macro2::Span::mixed_site());
            return Ok(self.bind(
                Ty::Bool,
                quote!(#k.fcompare(#l, ::tpu_dsl::__private::Comparison::#variant, #r)),
            ));
        }
        let method = match op {
            BinOp::Add(_) => "fadd",
            BinOp::Sub(_) => "fsub",
            BinOp::Mul(_) => "fmul",
            BinOp::Div(_) => "fdiv",
            _ => return Err(fail(span, "unsupported f32 operator")),
        };
        let method = Ident::new(method, proc_macro2::Span::mixed_site());
        Ok(self.bind(Ty::Float, quote!(#k.#method(#l, #r))))
    }

    /// Logical operators. Both sides are evaluated: device conditions have
    /// no side effects, so `&&` and `||` need not short-circuit.
    fn bool_binary(
        &mut self,
        span: impl Spanned + Copy,
        op: BinOp,
        lhs: Val,
        rhs: Val,
    ) -> syn::Result<Val> {
        if lhs.ty.is_const() && rhs.ty.is_const() {
            let (l, r) = (&lhs.id, &rhs.id);
            let value = match op {
                BinOp::And(_) | BinOp::BitAnd(_) => quote!(#l & #r),
                BinOp::Or(_) | BinOp::BitOr(_) => quote!(#l | #r),
                BinOp::BitXor(_) | BinOp::Ne(_) => quote!(#l ^ #r),
                BinOp::Eq(_) => quote!(#l == #r),
                _ => return Err(fail(span, "unsupported bool operator")),
            };
            return Ok(self.bind(Ty::ConstBool, value));
        }
        let l = self.promote(lhs, Ty::Bool, span)?;
        let r = self.promote(rhs, Ty::Bool, span)?;
        let k = self.builder.clone();
        let value = match op {
            BinOp::And(_) | BinOp::BitAnd(_) => quote!(#k.and(#l, #r)),
            BinOp::Or(_) | BinOp::BitOr(_) => quote!(#k.or(#l, #r)),
            BinOp::BitXor(_) | BinOp::Ne(_) => quote!(#k.xor(#l, #r)),
            BinOp::Eq(_) => {
                let differ = self.bind(Ty::Bool, quote!(#k.xor(#l, #r))).id;
                quote!(::tpu_dsl::__private::not(#k, #differ))
            }
            _ => return Err(fail(span, "unsupported bool operator")),
        };
        Ok(self.bind(Ty::Bool, value))
    }

    fn cast(&mut self, c: &syn::ExprCast) -> syn::Result<Val> {
        let to_float = match &*c.ty {
            Type::Path(p) if p.path.is_ident("i32") => false,
            Type::Path(p) if p.path.is_ident("f32") => true,
            _ => return Err(fail(&c.ty, "device scalars convert with `as i32` and `as f32`")),
        };
        let x = self.value(&c.expr)?;
        let (k, id) = (&self.builder, &x.id);
        let (ty, value) = match (x.ty, to_float) {
            (Ty::Int | Ty::ConstInt, false) | (Ty::Float | Ty::ConstFloat, true) => return Ok(x),
            (Ty::Int, true) => (Ty::Float, quote!(#k.to_float(#id))),
            (Ty::ConstInt, true) => (Ty::ConstFloat, quote!(#id as f32)),
            (Ty::Float, false) => (Ty::Int, quote!(#k.to_int(#id))),
            (Ty::ConstFloat, false) => (Ty::ConstInt, quote!(#id as i32)),
            (ty, _) => {
                return Err(fail(
                    c,
                    format!("`as` converts i32 and f32 scalars, not {}", ty.name()),
                ));
            }
        };
        Ok(self.bind(ty, value))
    }

    fn method(&mut self, m: &syn::ExprMethodCall) -> syn::Result<Val> {
        let k = self.builder.clone();
        let method = m.method.to_string();
        if m.turbofish.is_some() && method != "cast" {
            return Err(fail(m, "only cast takes explicit type arguments"));
        }
        match (method.as_str(), m.args.len()) {
            ("cast", 0) => {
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
                let x = self.tile_value(&m.receiver)?;
                Ok(self.bind(Ty::Tile, quote!(#k.cast(#x, #dtype_value)?)))
            }
            ("transpose", 0) => {
                let x = self.tile_value(&m.receiver)?;
                Ok(self.bind(Ty::Tile, quote!(#k.transpose(#x)?)))
            }
            ("max" | "min", 1) => {
                let x = self.value(&m.receiver)?;
                let y = self.value(&m.args[0])?;
                self.extremum(m, &method, x, y)
            }
            ("lt" | "le" | "gt" | "ge" | "eq" | "ne", 1) => {
                let x = self.tile_value(&m.receiver)?;
                let y = self.value(&m.args[0])?;
                let y = self.as_tile(y, &x, &m.args[0])?;
                let mut variant = method.clone();
                variant[..1].make_ascii_uppercase();
                let variant = Ident::new(&variant, proc_macro2::Span::mixed_site());
                Ok(self.bind(
                    Ty::Mask,
                    quote!(#k.compare_tiles(#x, ::tpu_dsl::__private::Comparison::#variant, #y)?),
                ))
            }
            _ => Err(fail(&m.method, "unsupported device method")),
        }
    }

    fn extremum(
        &mut self,
        m: &syn::ExprMethodCall,
        method: &str,
        x: Val,
        y: Val,
    ) -> syn::Result<Val> {
        let k = self.builder.clone();
        let max = method == "max";
        match (x.ty, y.ty) {
            (Ty::Tile, _) => {
                let y = self.as_tile(y, &x.id, &m.args[0])?;
                let method = Ident::new(method, proc_macro2::Span::mixed_site());
                let x = x.id;
                Ok(self.bind(Ty::Tile, quote!(#k.#method(#x, #y)?)))
            }
            (Ty::ConstInt, Ty::ConstInt) | (Ty::ConstFloat, Ty::ConstFloat) => {
                let method = Ident::new(method, proc_macro2::Span::mixed_site());
                let (a, b) = (&x.id, &y.id);
                Ok(self.bind(x.ty, quote!(#a.#method(#b))))
            }
            (Ty::Int | Ty::ConstInt, Ty::Int | Ty::ConstInt) => {
                let (a, b) = (&x.id, &y.id);
                let value = if max { quote!(#k.imax(#a, #b)) } else { quote!(#k.imin(#a, #b)) };
                Ok(self.bind(Ty::Int, value))
            }
            (Ty::Float | Ty::ConstFloat, Ty::Float | Ty::ConstFloat) => {
                let a = self.promote(x, Ty::Float, m)?;
                let b = self.promote(y, Ty::Float, m)?;
                let value = if max { quote!(#k.fmax(#a, #b)) } else { quote!(#k.fmin(#a, #b)) };
                Ok(self.bind(Ty::Float, value))
            }
            (a, b) => Err(fail(m, format!("{method} of {} and {}", a.name(), b.name()))),
        }
    }

    /// Lowers an expression that must be a tile.
    pub(super) fn tile_value(&mut self, expr: &Expr) -> syn::Result<Ident> {
        let value = self.value(expr)?;
        if value.ty != Ty::Tile {
            return Err(fail(expr, format!("expected a tile, found {}", value.ty.name())));
        }
        Ok(value.id)
    }

    fn call(&mut self, c: &syn::ExprCall) -> syn::Result<Val> {
        let seg = Self::call_name(c)?;
        if !matches!(seg.arguments, PathArguments::None) {
            return Err(fail(
                c,
                "helper/intrinsic type arguments are inferred; only vmem and cast accept explicit types",
            ));
        }
        let k = self.builder.clone();
        let name = seg.ident.to_string();
        match (name.as_str(), c.args.len()) {
            ("load", 1) => {
                if !self.stack.is_empty() {
                    return Err(fail(c, "tile helpers cannot access allocations"));
                }
                let var = self.memory(&c.args[0], false, false)?;
                let id = self.vars[var].id.clone();
                Ok(self.bind(Ty::Tile, quote!(#k.load(&#id)?)))
            }
            ("dot", 2) => {
                let a = self.tile_value(&c.args[0])?;
                let b = self.tile_value(&c.args[1])?;
                Ok(self.bind(Ty::Tile, quote!(#k.dot(#a, #b)?)))
            }
            ("exp" | "sqrt" | "tanh", 1) => {
                let method = &seg.ident;
                let x = self.tile_value(&c.args[0])?;
                Ok(self.bind(Ty::Tile, quote!(#k.#method(#x)?)))
            }
            ("select", 3) => {
                let mask = self.value(&c.args[0])?;
                if mask.ty != Ty::Mask {
                    return Err(fail(
                        &c.args[0],
                        "select takes a mask: compare tiles with .lt() and the like",
                    ));
                }
                let on_true = self.value(&c.args[1])?;
                let on_false = self.value(&c.args[2])?;
                let (t, f) = if on_true.ty == Ty::Tile {
                    let like = on_true.id.clone();
                    (on_true.id, self.as_tile(on_false, &like, &c.args[2])?)
                } else if on_false.ty == Ty::Tile {
                    let like = on_false.id.clone();
                    (self.as_tile(on_true, &like, &c.args[1])?, on_false.id)
                } else {
                    return Err(fail(c, "select needs a tile on one side"));
                };
                let m = mask.id;
                Ok(self.bind(Ty::Tile, quote!(#k.select_tiles(#m, #t, #f)?)))
            }
            ("store", _) => Err(fail(c, "store is a statement, not a value")),
            ("vmem" | "semaphore" | "copy_in" | "copy_out" | "wait", _) => {
                Err(fail(c, format!("bind the result of {name} with let")))
            }
            _ => self.helper(c),
        }
    }
}
