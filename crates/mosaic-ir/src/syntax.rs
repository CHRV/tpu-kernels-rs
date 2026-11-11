//! MLIR spelling of types and attributes.
//!
//! pliron prints IR in its own syntax, which MLIR cannot parse. Mosaic needs
//! real MLIR, so every type and attribute that can appear in a kernel
//! implements [`MlirType`] or [`MlirAttr`], next to its definition. The
//! exporter (`mosaic-export`) only walks operations and asks these interfaces
//! how to spell the rest. Adding a type therefore never touches the exporter.

use std::fmt::Write as _;

use pliron::attribute::{Attribute, attr_cast};
use pliron::builtin::attr_interfaces::TypedAttrInterface;
use pliron::builtin::attributes::{BoolAttr, DictAttr, StringAttr, TypeAttr, VecAttr};
use pliron::builtin::type_interfaces::FunctionTypeInterface;
use pliron::builtin::types::{
    BF16Type, FP16Type, FP32Type, FP64Type, FunctionType, IntegerType, Signedness,
};
use pliron::context::Context;
use pliron::derive::{attr_interface, attr_interface_impl, type_interface, type_interface_impl};
use pliron::result::Result;
use pliron::r#type::{Type, TypeHandle, type_cast};

use crate::attr_names::mlir_attr_name;

/// Error returned when a type or attribute has no MLIR spelling.
#[derive(Debug, thiserror::Error)]
pub enum SyntaxError {
    /// The type does not implement [`MlirType`].
    #[error("type `{0}` has no MLIR syntax (implement MlirType for it)")]
    UnsupportedType(String),
    /// The attribute does not implement [`MlirAttr`].
    #[error("attribute `{0}` has no MLIR syntax (implement MlirAttr for it)")]
    UnsupportedAttr(String),
}

/// A type that can be printed in MLIR syntax.
#[type_interface]
pub trait MlirType {
    /// MLIR spelling, e.g. `vector<8x128xf32>`.
    fn mlir_syntax(&self, ctx: &Context) -> std::result::Result<String, SyntaxError>;

    /// No extra verification.
    fn verify(_ty: &dyn Type, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// An attribute that can be printed in MLIR syntax.
#[attr_interface]
pub trait MlirAttr {
    /// MLIR spelling, e.g. `0 : index` or `#tpu.core_type<tc>`.
    fn mlir_syntax(&self, ctx: &Context) -> std::result::Result<String, SyntaxError>;

    /// No extra verification.
    fn verify(_attr: &dyn Attribute, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

/// MLIR spelling of `ty`.
pub fn type_syntax(ty: TypeHandle, ctx: &Context) -> std::result::Result<String, SyntaxError> {
    let ty_ref = ty.deref(ctx);
    match type_cast::<dyn MlirType>(&*ty_ref) {
        Some(t) => t.mlir_syntax(ctx),
        None => Err(SyntaxError::UnsupportedType(ty_ref.get_type_id().to_string())),
    }
}

/// MLIR spelling of `attr`.
pub fn attr_syntax(
    attr: &dyn Attribute,
    ctx: &Context,
) -> std::result::Result<String, SyntaxError> {
    match attr_cast::<dyn MlirAttr>(attr) {
        Some(a) => a.mlir_syntax(ctx),
        None => Err(SyntaxError::UnsupportedAttr(attr.get_attr_id().to_string())),
    }
}

/// Joins the MLIR spelling of several types with `, `.
pub fn type_list_syntax(
    types: impl IntoIterator<Item = TypeHandle>,
    ctx: &Context,
) -> std::result::Result<String, SyntaxError> {
    let parts: std::result::Result<Vec<String>, SyntaxError> =
        types.into_iter().map(|t| type_syntax(t, ctx)).collect();
    Ok(parts?.join(", "))
}

/// Quotes `s` as an MLIR string literal.
pub fn quote_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for byte in s.bytes() {
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(char::from(byte)),
            _ => {
                let _ = write!(out, "\\{byte:02X}");
            }
        }
    }
    out.push('"');
    out
}

// MLIR spelling of the pliron builtin types and attributes we reuse.

macro_rules! fixed_type_syntax {
    ($ty:ty, $spelling:literal) => {
        #[type_interface_impl]
        impl MlirType for $ty {
            fn mlir_syntax(&self, _ctx: &Context) -> std::result::Result<String, SyntaxError> {
                Ok($spelling.to_owned())
            }
        }
    };
}

fixed_type_syntax!(FP16Type, "f16");
fixed_type_syntax!(BF16Type, "bf16");
fixed_type_syntax!(FP32Type, "f32");
fixed_type_syntax!(FP64Type, "f64");

#[type_interface_impl]
impl MlirType for IntegerType {
    fn mlir_syntax(&self, _ctx: &Context) -> std::result::Result<String, SyntaxError> {
        let prefix = match self.signedness() {
            Signedness::Signless => "i",
            Signedness::Signed => "si",
            Signedness::Unsigned => "ui",
        };
        Ok(format!("{prefix}{}", self.width()))
    }
}

#[type_interface_impl]
impl MlirType for FunctionType {
    fn mlir_syntax(&self, ctx: &Context) -> std::result::Result<String, SyntaxError> {
        let args = type_list_syntax(self.arg_types(), ctx)?;
        let results = self.res_types();
        let results = match results.as_slice() {
            [single] => {
                let single = type_syntax(*single, ctx)?;
                if single.starts_with('(') { format!("({single})") } else { single }
            }
            _ => format!("({})", type_list_syntax(results, ctx)?),
        };
        Ok(format!("({args}) -> {results}"))
    }
}

#[attr_interface_impl]
impl MlirAttr for StringAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> std::result::Result<String, SyntaxError> {
        Ok(quote_string(&String::from(self.clone())))
    }
}

#[attr_interface_impl]
impl MlirAttr for BoolAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> std::result::Result<String, SyntaxError> {
        Ok(bool::from(self.clone()).to_string())
    }
}

#[attr_interface_impl]
impl MlirAttr for TypeAttr {
    fn mlir_syntax(&self, ctx: &Context) -> std::result::Result<String, SyntaxError> {
        type_syntax(self.get_type(ctx), ctx)
    }
}

#[attr_interface_impl]
impl MlirAttr for DictAttr {
    fn mlir_syntax(&self, ctx: &Context) -> std::result::Result<String, SyntaxError> {
        let mut entries = Vec::new();
        for (key, attr) in self.0.0.iter() {
            entries.push((mlir_attr_name(key.as_ref()), attr_syntax(&**attr, ctx)?));
        }
        // MLIR keeps dictionaries sorted by key.
        entries.sort();
        let entries: Vec<String> = entries.into_iter().map(|(k, v)| format!("{k} = {v}")).collect();
        Ok(format!("{{{}}}", entries.join(", ")))
    }
}

#[attr_interface_impl]
impl MlirAttr for VecAttr {
    fn mlir_syntax(&self, ctx: &Context) -> std::result::Result<String, SyntaxError> {
        let parts: std::result::Result<Vec<String>, SyntaxError> =
            self.0.iter().map(|a| attr_syntax(&**a, ctx)).collect();
        Ok(format!("[{}]", parts?.join(", ")))
    }
}
