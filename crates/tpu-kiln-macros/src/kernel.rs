//! `#[tpu_kiln::kernel]`: a kernel declared by its signature.
//!
//! Only the signature is rewritten. Each operand parameter becomes the `Signature` call a
//! hand-written kernel makes, in parameter order, and is opened at the start of the body with
//! the type the parameter declares; a `#[scratch]` parameter is declared and opened by the
//! `ScratchParam` implementation of its type; every other parameter is a parameter of the
//! function that builds the kernel. The body is pasted untouched, so rustc checks it and the operations in it
//! keep their lines.
use proc_macro2::{Span, TokenStream};
use quote::{ToTokens, format_ident, quote, quote_spanned};
use syn::punctuated::Punctuated;
use syn::spanned::Spanned;
use syn::{
    Attribute, Expr, FnArg, GenericArgument, Ident, ItemFn, Pat, PathArguments, ReturnType, Token,
    Type,
};

/// Where an operand lives, from its attribute.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Vmem,
    Blocked,
    Hbm,
    Smem,
    Prefetch,
}

impl Place {
    fn of(attr: &Attribute) -> Option<Place> {
        let ident = attr.path().get_ident()?.to_string();
        Some(match ident.as_str() {
            "vmem" => Place::Vmem,
            "blocked" => Place::Blocked,
            "hbm" => Place::Hbm,
            "smem" => Place::Smem,
            "prefetch" => Place::Prefetch,
            _ => return None,
        })
    }

    /// The arguments the attribute takes, for errors.
    fn form(self) -> &'static str {
        match self {
            Place::Vmem => "#[vmem(dtype, [dims..])]",
            Place::Blocked => "#[blocked(dtype, [dims..], [block..], index_map)]",
            Place::Hbm => "#[hbm(dtype, [dims..])]",
            Place::Smem => "#[smem(dtype, [dims..])]",
            Place::Prefetch => "#[prefetch([dims..])]",
        }
    }

    fn arity(self) -> usize {
        match self {
            Place::Blocked => 4,
            Place::Prefetch => 1,
            _ => 2,
        }
    }

    /// The `Signature` method that declares the operand and the `Kx` method that opens it.
    fn methods(self, output: bool) -> (&'static str, &'static str) {
        match (self, output) {
            (Place::Vmem, false) => ("input", "open_in"),
            (Place::Vmem, true) => ("output", "open_out"),
            (Place::Blocked, false) => ("input_blocked", "open_in"),
            (Place::Blocked, true) => ("output_blocked", "open_out"),
            (Place::Hbm, false) => ("input_hbm", "open_hbm_in"),
            (Place::Hbm, true) => ("output_hbm", "open_hbm_out"),
            (Place::Smem, false) => ("input_smem", "open_smem"),
            (Place::Smem, true) => ("output_smem", "open_smem_out"),
            (Place::Prefetch, _) => ("scalar_prefetch", "open_prefetch"),
        }
    }
}

/// An operand parameter.
struct Operand {
    name: Ident,
    ty: Type,
    place: Place,
    output: bool,
    args: Vec<Expr>,
    /// The span of the spec attribute: declaring and opening errors point there.
    span: Span,
    /// `#[alias(input)]`: the input whose buffer this output shares.
    alias: Option<Ident>,
}

/// A `#[scratch]` parameter: a value the body owns, declared by its type.
struct Scratch {
    pat: Pat,
    ty: Type,
    /// The spec, `()`, one expression or `Spec::new(dtype, dims)`.
    spec: TokenStream,
    /// The span of the attribute: declaring and opening errors point there.
    span: Span,
}

/// The arguments of `#[kernel(..)]`.
#[derive(Default)]
struct Settings {
    name: Option<Expr>,
    grid: Option<Expr>,
    parallel: bool,
    configure: Option<Expr>,
}

fn parse_settings(attr: TokenStream) -> syn::Result<Settings> {
    let mut settings = Settings::default();
    let parser = Punctuated::<Expr, Token![,]>::parse_terminated;
    for arg in syn::parse::Parser::parse2(parser, attr)? {
        match &arg {
            Expr::Path(p) if p.path.is_ident("parallel") => settings.parallel = true,
            Expr::Assign(a) => {
                let key = match &*a.left {
                    Expr::Path(p) => p.path.get_ident().map(Ident::to_string),
                    _ => None,
                };
                let slot = match key.as_deref() {
                    Some("name") => &mut settings.name,
                    Some("grid") => &mut settings.grid,
                    Some("configure") => &mut settings.configure,
                    _ => return Err(unknown_setting(&arg)),
                };
                if slot.replace((*a.right).clone()).is_some() {
                    return Err(syn::Error::new_spanned(&a.left, "given twice"));
                }
            }
            _ => return Err(unknown_setting(&arg)),
        }
    }
    if settings.parallel && settings.grid.is_none() {
        return Err(syn::Error::new(Span::call_site(), "`parallel` needs a `grid = [..]`"));
    }
    Ok(settings)
}

fn unknown_setting(arg: &Expr) -> syn::Error {
    syn::Error::new_spanned(
        arg,
        "`#[tpu_kiln::kernel]` takes `name = \"..\"`, `grid = [..]`, `parallel` and \
         `configure = <FnOnce(&mut Signature)>`",
    )
}

/// What a parameter of the kernel function is.
enum Param {
    Context(Box<FnArg>),
    Operand(Box<Operand>),
    Scratch(Box<Scratch>),
    Plain(FnArg),
}

fn classify(mut arg: FnArg) -> syn::Result<Param> {
    let FnArg::Typed(param) = &mut arg else {
        return Err(syn::Error::new_spanned(arg, "a kernel is a free function, not a method"));
    };
    let mut spec = None;
    let mut alias = None;
    let mut scratch = None;
    let mut kept = Vec::new();
    for attr in std::mem::take(&mut param.attrs) {
        if let Some(place) = Place::of(&attr) {
            if spec.is_some() {
                return Err(syn::Error::new_spanned(attr, "an operand takes one spec"));
            }
            spec = Some((place, attr));
        } else if attr.path().is_ident("scratch") {
            if scratch.is_some() {
                return Err(syn::Error::new_spanned(attr, "a scratch takes one spec"));
            }
            scratch = Some(attr);
        } else if attr.path().is_ident("alias") {
            alias = Some(attr.parse_args::<Ident>()?);
        } else {
            kept.push(attr);
        }
    }
    param.attrs = kept;
    let reference = match &*param.ty {
        Type::Reference(r) => Some(r.mutability.is_some()),
        _ => None,
    };
    if let Some(attr) = scratch {
        if let Some((_, spec)) = spec {
            return Err(syn::Error::new_spanned(spec, "a scratch is not an operand"));
        }
        if alias.is_some() {
            return Err(syn::Error::new_spanned(&param.pat, "`#[alias]` is for operands"));
        }
        if reference.is_some() {
            return Err(syn::Error::new_spanned(
                &param.ty,
                "a scratch is owned by the body: take it by value (`mut` to borrow it mutably)",
            ));
        }
        return Ok(Param::Scratch(Box::new(scratch_param(&attr, param)?)));
    }
    let Some((place, attr)) = spec else {
        if reference.is_some() {
            return Err(syn::Error::new_spanned(
                &param.ty,
                "a reference parameter is an operand: give it a spec, `#[vmem(..)]`, \
                 `#[blocked(..)]`, `#[hbm(..)]`, `#[smem(..)]` or `#[prefetch(..)]`",
            ));
        }
        if alias.is_some() {
            return Err(syn::Error::new_spanned(&param.pat, "`#[alias]` is for operands"));
        }
        if is_context(&param.ty) {
            return Ok(Param::Context(Box::new(arg)));
        }
        return Ok(Param::Plain(arg));
    };
    let Some(output) = reference else {
        return Err(syn::Error::new_spanned(
            &param.ty,
            "an operand is a reference: `&` for an input, `&mut` for an output",
        ));
    };
    if place == Place::Prefetch && output {
        return Err(syn::Error::new_spanned(&param.ty, "a scalar-prefetch array is an input: `&`"));
    }
    if alias.is_some() && !output {
        return Err(syn::Error::new_spanned(&param.ty, "`#[alias(input)]` goes on an output"));
    }
    let Pat::Ident(pat) = &*param.pat else {
        return Err(syn::Error::new_spanned(&param.pat, "an operand is named, not a pattern"));
    };
    let args: Vec<Expr> = attr
        .parse_args_with(Punctuated::<Expr, Token![,]>::parse_terminated)?
        .into_iter()
        .collect();
    if args.len() != place.arity() {
        return Err(syn::Error::new_spanned(&attr, format!("expected {}", place.form())));
    }
    Ok(Param::Operand(Box::new(Operand {
        name: pat.ident.clone(),
        ty: (*param.ty).clone(),
        place,
        output,
        args,
        span: attr.span(),
        alias,
    })))
}

/// The `#[scratch]` parameter `param`, whose attribute is `attr`.
fn scratch_param(attr: &Attribute, param: &syn::PatType) -> syn::Result<Scratch> {
    let args: Vec<Expr> = match &attr.meta {
        syn::Meta::Path(_) => Vec::new(),
        _ => attr
            .parse_args_with(Punctuated::<Expr, Token![,]>::parse_terminated)?
            .into_iter()
            .collect(),
    };
    let span = attr.span();
    // The spec is the `Spec` associated type of the parameter's type, which the macro does not
    // know: none (`()`), one expression of that type, or the dtype and the dims of a buffer.
    // `Spec::new` is written out, so that a dtype of another kind or dims of another rank are
    // a type mismatch at the attribute.
    let spec = match args.as_slice() {
        [] => quote_spanned!(span=> ()),
        [spec] => spec.to_token_stream(),
        [dtype, dims] => quote_spanned!(span=> ::tpu_kiln::Spec::new(#dtype, #dims)),
        _ => {
            return Err(syn::Error::new_spanned(
                attr,
                "expected `#[scratch]`, `#[scratch(spec)]` or `#[scratch(dtype, [dims..])]`",
            ));
        }
    };
    Ok(Scratch { pat: (*param.pat).clone(), ty: (*param.ty).clone(), spec, span })
}

/// The `D` and `K` of an operand type `&Vmem<D, K>` (or `Hbm`, `Smem`), if it is written so.
fn rank_and_kind(ty: &Type) -> Option<(&GenericArgument, &GenericArgument)> {
    let Type::Reference(r) = ty else { return None };
    let Type::Path(p) = &*r.elem else { return None };
    let PathArguments::AngleBracketed(a) = &p.path.segments.last()?.arguments else {
        return None;
    };
    let mut args = a.args.iter().filter(|a| !matches!(a, GenericArgument::Lifetime(_)));
    match (args.next(), args.next(), args.next()) {
        (Some(d), Some(k), None) => Some((d, k)),
        _ => None,
    }
}

/// A hygienic span (`Span::mixed_site`) that points at `at` in errors.
fn mixed_at(at: Span) -> Span {
    Span::mixed_site().located_at(at)
}

/// Whether `ty` names the context, `Kx`.
fn is_context(ty: &Type) -> bool {
    matches!(ty, Type::Path(p) if p.qself.is_none()
        && p.path.segments.last().is_some_and(|s| s.ident == "Kx"))
}

/// Expands `#[tpu_kiln::kernel]`.
pub(crate) fn kernel(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let settings = parse_settings(attr)?;
    let function: ItemFn = syn::parse2(item)?;
    let sig = &function.sig;
    if let Some(token) = sig.constness.map(|t| t.span()).or(sig.asyncness.map(|t| t.span())) {
        return Err(syn::Error::new(token, "a kernel is built by a plain function"));
    }
    let mut context = None;
    let mut operands = Vec::new();
    let mut scratches = Vec::new();
    let mut plain = Vec::new();
    for arg in sig.inputs.iter().cloned() {
        match classify(arg)? {
            Param::Context(arg) if context.is_none() => context = Some(arg),
            Param::Context(arg) => {
                return Err(syn::Error::new_spanned(arg, "the kernel has one context"));
            }
            Param::Operand(operand) => operands.push(*operand),
            Param::Scratch(scratch) => scratches.push(*scratch),
            Param::Plain(arg) => plain.push(arg),
        }
    }
    if settings.grid.is_none()
        && let Some(blocked) = operands.iter().find(|o| o.place == Place::Blocked)
    {
        return Err(syn::Error::new(
            blocked.span,
            "a blocked operand needs a grid: `#[tpu_kiln::kernel(grid = [..])]`",
        ));
    }

    let builder = Ident::new("__kiln_kernel", Span::mixed_site());
    let kx = Ident::new("__kiln_kx", Span::mixed_site());
    let args = Ident::new("__kiln_args", Span::mixed_site());
    // Hygienic, so that neither the body nor the specs see them, but located at the operand's
    // attribute, where rustc then reports a type that does not match.
    let at = |name: &Ident, o: &Operand| Ident::new(&name.to_string(), mixed_at(o.span));

    let mut declare = Vec::new();
    if let Some(grid) = &settings.grid {
        let bounds = Ident::new("__kiln_bounds", mixed_at(grid.span()));
        let semantics = settings.parallel.then(|| {
            quote! {
                .semantics(::std::vec![
                    ::tpu_kiln::__kernel::DimensionSemantics::Parallel; #bounds.len()
                ])
            }
        });
        declare.push(quote_spanned! {grid.span()=>
            let #bounds: ::std::vec::Vec<i64> = ::std::convert::Into::into(#grid);
            #builder.grid(::tpu_kiln::__kernel::Grid::new(#bounds.clone()) #semantics);
        });
    }
    let mut open = Vec::new();
    // Indices of inputs and outputs, separate lists in the kernel declaration, for aliases.
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    for o in &operands {
        let (declare_method, open_method) = o.place.methods(o.output);
        let (declare_method, open_method) =
            (Ident::new(declare_method, o.span), Ident::new(open_method, o.span));
        let h = at(&format_ident!("__kiln_op_{}", o.name), o);
        let builder = at(&builder, o);
        // `::<D, K>` from the parameter's type, so that a dtype of another kind or dims of
        // another rank are refused at the spec.
        let kind = rank_and_kind(&o.ty).map(|(d, k)| quote!(::<#d, #k>));
        let call = match (o.place, o.args.as_slice()) {
            (Place::Prefetch, [dims]) => quote_spanned! {o.span=>
                #builder.#declare_method #kind(::tpu_kiln::Spec::new(
                    ::tpu_kiln::IntDType::S32, #dims))
            },
            (Place::Blocked, [dtype, dims, block, map]) => quote_spanned! {o.span=>
                #builder.#declare_method #kind(::tpu_kiln::Spec::new(#dtype, #dims), #block, #map)
            },
            (_, [dtype, dims]) => quote_spanned! {o.span=>
                #builder.#declare_method #kind(::tpu_kiln::Spec::new(#dtype, #dims))
            },
            _ => return Err(syn::Error::new(o.span, o.place.form())),
        };
        declare.push(quote! { let #h = #call; });
        if o.place != Place::Prefetch {
            if o.output { &mut outputs } else { &mut inputs }.push(o.name.clone());
        }
        let (name, ty) = (&o.name, &o.ty);
        let borrow = if o.output { quote!(&mut) } else { quote!(&) };
        let (kx, args) = (at(&kx, o), at(&args, o));
        open.push(quote_spanned! {o.span=>
            let #name: #ty = #borrow #kx.#open_method(#args, #h)?;
        });
    }
    // Scratch is a list of its own in the kernel declaration: in parameter order, wherever the
    // operands are.
    for (n, s) in scratches.iter().enumerate() {
        let at = |name: &Ident| Ident::new(&name.to_string(), mixed_at(s.span));
        let h = at(&format_ident!("__kiln_scratch_{n}"));
        let (builder, kx, args) = (at(&builder), at(&kx), at(&args));
        let (pat, ty, spec) = (&s.pat, &s.ty, &s.spec);
        declare.push(quote_spanned! {s.span=>
            let #h = <#ty as ::tpu_kiln::ScratchParam>::declare(&mut #builder, #spec);
        });
        open.push(quote_spanned! {s.span=>
            let #pat: #ty = <#ty as ::tpu_kiln::ScratchParam>::open(#kx, #args, #h)?;
        });
    }
    for o in operands.iter().filter(|o| o.alias.is_some()) {
        let Some(alias) = &o.alias else { continue };
        let Some(input) = inputs.iter().position(|i| i == alias) else {
            return Err(syn::Error::new_spanned(alias, "not an input operand of this kernel"));
        };
        let output = outputs.iter().position(|i| *i == o.name).unwrap_or_default();
        declare.push(quote_spanned! {alias.span()=>
            #builder.configure(|def| def.alias(#input, #output));
        });
    }
    if let Some(configure) = &settings.configure {
        declare.push(quote_spanned! {configure.span()=>
            ::tpu_kiln::__kernel::configure(&mut #builder, #configure);
        });
    }

    let context = context.map(|arg| match *arg {
        FnArg::Typed(param) => {
            let (pat, ty) = (&param.pat, &param.ty);
            quote! { #[allow(unused_variables)] let #pat: #ty = #kx; }
        }
        FnArg::Receiver(_) => TokenStream::new(),
    });
    let body = &function.block;
    let body = match &sig.output {
        ReturnType::Default => quote! { #body ::std::result::Result::Ok(()) },
        // The body gives the result itself, so that it can end with its own error.
        ReturnType::Type(..) => quote! { #body },
    };
    let name = match &settings.name {
        Some(name) => name.to_token_stream(),
        None => sig.ident.to_string().into_token_stream(),
    };
    let (attrs, vis, ident) = (&function.attrs, &function.vis, &sig.ident);
    let (generics, where_clause) = (&sig.generics, &sig.generics.where_clause);
    Ok(quote! {
        #(#attrs)*
        #vis fn #ident #generics (#(#plain),*) -> ::std::result::Result<
            ::tpu_kiln::__kernel::Kernel, ::tpu_kiln::KilnError,
        > #where_clause {
            #[allow(unused_mut)]
            let mut #builder = ::tpu_kiln::Signature::new(#name);
            #(#declare)*
            #builder.build(move |#kx, #args| {
                #context
                #(#open)*
                #body
            })
        }
    })
}
