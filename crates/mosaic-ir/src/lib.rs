//! pliron model of the MLIR accepted by Mosaic TPU.
//!
//! Operations are named exactly as in MLIR (`arith.addf`, `tpu.vector_store`),
//! so the exporter can print `stable_mosaic.<name>` without a mapping table.
//! Types and attributes that pliron lacks are defined in [`types`] and
//! [`attributes`]; each knows its MLIR spelling through [`syntax`].
//!
//! Attribute keys must be pliron identifiers, which cannot contain `.`. A
//! double underscore stands for the dot: the key `tpu__core_type` is printed
//! as `tpu.core_type` (see [`attr_names::mlir_attr_name`]).

pub mod attr_names;
pub mod attributes;
pub mod dialects;
mod float_text;
pub mod syntax;
pub mod types;

pub use pliron;
