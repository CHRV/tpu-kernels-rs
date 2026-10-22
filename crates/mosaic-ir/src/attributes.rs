//! MLIR builtin, `arith` and `tpu` attributes missing from pliron.
//!
//! Strings, booleans, types and arrays reuse pliron's `StringAttr`,
//! `BoolAttr`, `TypeAttr` and `VecAttr`, whose MLIR spelling is defined in
//! [`crate::syntax`].

use pliron::builtin::types::{BF16Type, FP32Type, FP64Type, IntegerType};
use pliron::context::Context;
use pliron::derive::{attr_interface_impl, format, pliron_attr};
use pliron::r#type::TypeHandle;

use crate::float_text::{IeeeFormat, mlir_spelling};
use crate::syntax::{MlirAttr, SyntaxError, quote_string, type_syntax};
use crate::types::VectorType;

/// An integer constant of an integer or `index` type, e.g. `0 : index`.
#[pliron_attr(name = "mosaic.typed_int", format = "$value `:` $ty", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct TypedIntAttr {
    value: i64,
    ty: TypeHandle,
}

impl TypedIntAttr {
    /// Creates `value : ty`.
    pub fn new(value: i64, ty: TypeHandle) -> Self {
        Self { value, ty }
    }

    /// The constant.
    pub fn value(&self) -> i64 {
        self.value
    }

    /// Its type.
    pub fn ty(&self) -> TypeHandle {
        self.ty
    }
}

#[attr_interface_impl]
impl MlirAttr for TypedIntAttr {
    fn mlir_syntax(&self, ctx: &Context) -> Result<String, SyntaxError> {
        Ok(format!("{} : {}", self.value, type_syntax(self.ty, ctx)?))
    }
}

/// A float constant of a float type, e.g. `2.000000e+00 : f32`.
///
/// The value is kept as the bits of an `f64` so that the attribute can be
/// hashed and compared exactly.
#[pliron_attr(name = "mosaic.typed_float", format = "$bits `:` $ty", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct TypedFloatAttr {
    bits: u64,
    ty: TypeHandle,
}

impl TypedFloatAttr {
    /// Creates `value : ty`. The value must be representable in `ty`.
    pub fn new(value: f64, ty: TypeHandle) -> Self {
        Self { bits: value.to_bits(), ty }
    }

    /// The constant.
    pub fn value(&self) -> f64 {
        f64::from_bits(self.bits)
    }

    /// Its type.
    pub fn ty(&self) -> TypeHandle {
        self.ty
    }
}

#[attr_interface_impl]
impl MlirAttr for TypedFloatAttr {
    fn mlir_syntax(&self, ctx: &Context) -> Result<String, SyntaxError> {
        let format = FloatFormat::of(self.ty, ctx)?;
        Ok(format!("{} : {}", mlir_float(self.value(), format), type_syntax(self.ty, ctx)?))
    }
}

/// Precision a float constant is printed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatFormat {
    /// IEEE single precision.
    F32,
    /// IEEE double precision.
    F64,
    /// bfloat16.
    BF16,
}

impl FloatFormat {
    /// Format of the float type `ty`.
    pub fn of(ty: TypeHandle, ctx: &Context) -> Result<Self, SyntaxError> {
        let ty_ref = ty.deref(ctx);
        if ty_ref.is::<FP32Type>() {
            Ok(FloatFormat::F32)
        } else if ty_ref.is::<FP64Type>() {
            Ok(FloatFormat::F64)
        } else if ty_ref.is::<BF16Type>() {
            Ok(FloatFormat::BF16)
        } else {
            drop(ty_ref);
            Err(SyntaxError::UnsupportedAttr(format!(
                "float constant of type {}",
                type_syntax(ty, ctx)?
            )))
        }
    }
}

/// Spells `value`, rounded to `format`, exactly like MLIR's printer:
/// `2.000000e+00`, `9.99999974E-6` or `0xFF800000` (see
/// `float_text.rs`).
pub fn mlir_float(value: f64, format: FloatFormat) -> String {
    let format = match format {
        FloatFormat::F32 => IeeeFormat::F32,
        FloatFormat::F64 => IeeeFormat::F64,
        FloatFormat::BF16 => IeeeFormat::BF16,
    };
    mlir_spelling(format.round_from_f64(value), format)
}

/// `arith` fast-math flags (`#arith.fastmath<...>`).
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum FastMath {
    /// No relaxation: IEEE semantics.
    None,
    /// All relaxations allowed.
    Fast,
}

/// Fast-math flags attribute of float arithmetic.
#[pliron_attr(name = "mosaic.fastmath", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct FastMathAttr(pub FastMath);

#[attr_interface_impl]
impl MlirAttr for FastMathAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let flags = match self.0 {
            FastMath::None => "none",
            FastMath::Fast => "fast",
        };
        Ok(format!("#arith.fastmath<{flags}>"))
    }
}

/// `arith` integer overflow flags (`#arith.overflow<...>`).
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum OverflowFlags {
    /// Wrapping arithmetic, no poison on overflow.
    None,
}

/// Overflow flags attribute of integer arithmetic.
#[pliron_attr(name = "mosaic.overflow_flags", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct OverflowFlagsAttr(pub OverflowFlags);

#[attr_interface_impl]
impl MlirAttr for OverflowFlagsAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let flags = match self.0 {
            OverflowFlags::None => "none",
        };
        Ok(format!("#arith.overflow<{flags}>"))
    }
}

/// Element type of a dense array attribute.
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum DenseElem {
    /// `i32` elements.
    I32,
    /// `i64` elements.
    I64,
}

/// MLIR dense array, e.g. `array<i32: 1, 1, 2, 0>`.
#[pliron_attr(
    name = "mosaic.dense_array",
    format = "$elem `[` vec($values, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct DenseArrayAttr {
    elem: DenseElem,
    values: Vec<i64>,
}

impl DenseArrayAttr {
    /// `array<i32: ...>`.
    pub fn i32(values: Vec<i64>) -> Self {
        Self { elem: DenseElem::I32, values }
    }

    /// `array<i64: ...>`.
    pub fn i64(values: Vec<i64>) -> Self {
        Self { elem: DenseElem::I64, values }
    }

    /// The elements.
    pub fn values(&self) -> &[i64] {
        &self.values
    }
}

#[attr_interface_impl]
impl MlirAttr for DenseArrayAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let elem = match self.elem {
            DenseElem::I32 => "i32",
            DenseElem::I64 => "i64",
        };
        if self.values.is_empty() {
            return Ok(format!("array<{elem}>"));
        }
        let values: Vec<String> = self.values.iter().map(i64::to_string).collect();
        Ok(format!("array<{elem}: {}>", values.join(", ")))
    }
}

/// MLIR array of 64-bit integers, e.g. `[0, 128]` (`ArrayAttr` of
/// `IntegerAttr`s, as `vector.extract_strided_slice` takes its bounds).
#[pliron_attr(
    name = "mosaic.int_array",
    format = "`[` vec($values, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct IntArrayAttr {
    values: Vec<i64>,
}

impl IntArrayAttr {
    /// `[v0, v1, ...]`.
    pub fn new(values: Vec<i64>) -> Self {
        Self { values }
    }

    /// The elements.
    pub fn values(&self) -> &[i64] {
        &self.values
    }
}

#[attr_interface_impl]
impl MlirAttr for IntArrayAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let values: Vec<String> = self.values.iter().map(i64::to_string).collect();
        Ok(format!("[{}]", values.join(", ")))
    }
}

/// Semantics of a grid axis (`#tpu.dimension_semantics<...>`).
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum DimensionSemantics {
    /// Iterations are independent and may run on different cores.
    Parallel,
    /// Iterations run in order (reductions, carried state).
    Arbitrary,
}

/// Grid axis semantics attribute.
#[pliron_attr(name = "mosaic.dimension_semantics", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct DimensionSemanticsAttr(pub DimensionSemantics);

#[attr_interface_impl]
impl MlirAttr for DimensionSemanticsAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let keyword = match self.0 {
            DimensionSemantics::Parallel => "parallel",
            DimensionSemantics::Arbitrary => "arbitrary",
        };
        Ok(format!("#tpu.dimension_semantics<{keyword}>"))
    }
}

/// How a pipelined window is buffered (`#tpu.pipeline_mode<...>`).
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum PipelineMode {
    /// One buffer: Pallas uses it for windows that never move.
    Synchronous,
    /// Two buffers, the default.
    DoubleBuffered,
}

/// Pipeline mode attribute of a window in `window_params`.
#[pliron_attr(name = "mosaic.pipeline_mode", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct PipelineModeAttr(pub PipelineMode);

#[attr_interface_impl]
impl MlirAttr for PipelineModeAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let keyword = match self.0 {
            PipelineMode::Synchronous => "synchronous",
            PipelineMode::DoubleBuffered => "double_buffered",
        };
        Ok(format!("#tpu.pipeline_mode<{keyword}>"))
    }
}

/// How `vector.multi_reduction` combines elements (`#vector.kind<...>`).
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CombiningKind {
    /// Sum, integer or float.
    Add,
    /// Float maximum, propagating NaNs.
    MaximumF,
    /// Float minimum, propagating NaNs.
    MinimumF,
    /// Signed integer maximum.
    MaxSI,
    /// Signed integer minimum.
    MinSI,
}

/// Combining kind attribute of reductions.
#[pliron_attr(name = "mosaic.combining_kind", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct CombiningKindAttr(pub CombiningKind);

#[attr_interface_impl]
impl MlirAttr for CombiningKindAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let keyword = match self.0 {
            CombiningKind::Add => "add",
            CombiningKind::MaximumF => "maximumf",
            CombiningKind::MinimumF => "minimumf",
            CombiningKind::MaxSI => "maxsi",
            CombiningKind::MinSI => "minsi",
        };
        Ok(format!("#vector.kind<{keyword}>"))
    }
}

/// TPU core a kernel runs on (`#tpu.core_type<...>`).
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum CoreType {
    /// TensorCore.
    Tc,
}

/// Core type attribute of a kernel function.
#[pliron_attr(name = "mosaic.core_type", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct CoreTypeAttr(pub CoreType);

#[attr_interface_impl]
impl MlirAttr for CoreTypeAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let keyword = match self.0 {
            CoreType::Tc => "tc",
        };
        Ok(format!("#tpu.core_type<{keyword}>"))
    }
}

/// Reference to a symbol of the enclosing module, e.g. `@transform_0`.
#[pliron_attr(name = "mosaic.symbol_ref", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct SymbolRefAttr(pub String);

#[attr_interface_impl]
impl MlirAttr for SymbolRefAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let bare = self.0.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && self.0.chars().all(|c| c.is_ascii_alphanumeric() || "_$.".contains(c));
        if bare { Ok(format!("@{}", self.0)) } else { Ok(format!("@{}", quote_string(&self.0))) }
    }
}

/// A vector constant whose elements are all equal, e.g.
/// `dense<0.000000e+00> : vector<128x128xf32>`.
#[pliron_attr(name = "mosaic.dense_splat", format = "$is_float $bits `:` $ty", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct DenseSplatAttr {
    // Float elements: bits of an f64. Integer elements: the i64 value.
    bits: u64,
    is_float: bool,
    ty: TypeHandle,
}

impl DenseSplatAttr {
    /// Splat of a float `value` over the vector type `ty`.
    pub fn float(value: f64, ty: TypeHandle) -> Self {
        Self { bits: value.to_bits(), is_float: true, ty }
    }

    /// Splat of an integer `value` over the vector type `ty`.
    pub fn int(value: i64, ty: TypeHandle) -> Self {
        Self { bits: value as u64, is_float: false, ty }
    }

    /// The vector type.
    pub fn ty(&self) -> TypeHandle {
        self.ty
    }

    /// Whether the elements are `i1`, which MLIR spells `true` / `false`.
    fn is_bool(&self, ctx: &Context) -> bool {
        let elem = self.ty.deref(ctx).downcast_ref::<VectorType>().map(VectorType::elem);
        elem.is_some_and(|elem| {
            elem.deref(ctx).downcast_ref::<IntegerType>().is_some_and(|i| i.width() == 1)
        })
    }
}

#[attr_interface_impl]
impl MlirAttr for DenseSplatAttr {
    fn mlir_syntax(&self, ctx: &Context) -> Result<String, SyntaxError> {
        let element = if self.is_float {
            let elem_ty = self.ty.deref(ctx).downcast_ref::<VectorType>().map(VectorType::elem);
            let elem_ty = elem_ty.ok_or_else(|| {
                SyntaxError::UnsupportedAttr("dense splat of a non-vector type".to_owned())
            })?;
            mlir_float(f64::from_bits(self.bits), FloatFormat::of(elem_ty, ctx)?)
        } else if self.is_bool(ctx) {
            (self.bits != 0).to_string()
        } else {
            (self.bits as i64).to_string()
        };
        Ok(format!("dense<{element}> : {}", type_syntax(self.ty, ctx)?))
    }
}

/// Dimension numbers of `tpu.matmul`
/// (`#tpu.dot_dimension_numbers<...>`), in MLIR's field order.
#[pliron_attr(
    name = "mosaic.dot_dimension_numbers",
    format = "`[` vec($lhs_contracting, CharSpace(`,`)) `]` `[` vec($rhs_contracting, CharSpace(`,`)) `]` `[` vec($lhs_non_contracting, CharSpace(`,`)) `]` `[` vec($rhs_non_contracting, CharSpace(`,`)) `]` `[` vec($output_dim_order, CharSpace(`,`)) `]` `[` vec($lhs_batch, CharSpace(`,`)) `]` `[` vec($rhs_batch, CharSpace(`,`)) `]`",
    verifier = "succ"
)]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct DotDimensionNumbersAttr {
    /// Contracting dimensions of the left operand.
    pub lhs_contracting: Vec<i64>,
    /// Contracting dimensions of the right operand.
    pub rhs_contracting: Vec<i64>,
    /// Non-contracting dimensions of the left operand.
    pub lhs_non_contracting: Vec<i64>,
    /// Non-contracting dimensions of the right operand.
    pub rhs_non_contracting: Vec<i64>,
    /// Pairs `(operand, dim)` giving each output dimension; operand 0 is the
    /// left operand.
    pub output_dim_order: Vec<i64>,
    /// Batch dimensions of the left operand.
    pub lhs_batch: Vec<i64>,
    /// Batch dimensions of the right operand.
    pub rhs_batch: Vec<i64>,
}

impl DotDimensionNumbersAttr {
    /// Plain 2-D matrix product `[m, k] x [k, n] -> [m, n]`.
    pub fn matmul_2d() -> Self {
        Self::matmul_2d_transposed(false, false)
    }

    /// 2-D matrix product reading `lhs` as `[k, m]` when `transpose_lhs` and
    /// `rhs` as `[n, k]` when `transpose_rhs` (`lax.dot_general` with
    /// contracting dimensions moved), giving `[m, n]`.
    ///
    /// Pallas expresses the transposition here and leaves the op's
    /// `transpose_*` flags false.
    pub fn matmul_2d_transposed(transpose_lhs: bool, transpose_rhs: bool) -> Self {
        let (lhs_k, lhs_m) = if transpose_lhs { (0, 1) } else { (1, 0) };
        let (rhs_k, rhs_n) = if transpose_rhs { (1, 0) } else { (0, 1) };
        Self {
            lhs_contracting: vec![lhs_k],
            rhs_contracting: vec![rhs_k],
            lhs_non_contracting: vec![lhs_m],
            rhs_non_contracting: vec![rhs_n],
            output_dim_order: vec![0, lhs_m, 1, rhs_n],
            lhs_batch: vec![],
            rhs_batch: vec![],
        }
    }
}

/// Precision of `f32` products on the MXU (`#tpu.contract_precision<...>`).
#[format]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ContractPrecision {
    /// One pass in `bf16`.
    Bf16,
    /// Three `bf16` passes (`lax.Precision.HIGH`).
    Bf16x3,
    /// Full `f32` precision (`lax.Precision.HIGHEST`), in several passes.
    Fp32,
}

/// Precision attribute of `tpu.matmul`.
#[pliron_attr(name = "mosaic.contract_precision", format = "$0", verifier = "succ")]
#[derive(PartialEq, Eq, Clone, Debug, Hash)]
pub struct ContractPrecisionAttr(pub ContractPrecision);

#[attr_interface_impl]
impl MlirAttr for ContractPrecisionAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let keyword = match self.0 {
            ContractPrecision::Bf16 => "bf16",
            ContractPrecision::Bf16x3 => "bf16x3",
            ContractPrecision::Fp32 => "fp32",
        };
        Ok(format!("#tpu.contract_precision<{keyword}>"))
    }
}

#[attr_interface_impl]
impl MlirAttr for DotDimensionNumbersAttr {
    fn mlir_syntax(&self, _ctx: &Context) -> Result<String, SyntaxError> {
        let list = |v: &[i64]| {
            format!("[{}]", v.iter().map(i64::to_string).collect::<Vec<_>>().join(", "))
        };
        Ok(format!(
            "#tpu.dot_dimension_numbers<{}, {}, {}, {}, {}, {}, {}>",
            list(&self.lhs_contracting),
            list(&self.rhs_contracting),
            list(&self.lhs_non_contracting),
            list(&self.rhs_non_contracting),
            list(&self.output_dim_order),
            list(&self.lhs_batch),
            list(&self.rhs_batch),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_refs() {
        let ctx = Context::new();
        assert_eq!(SymbolRefAttr("transform_0".into()).mlir_syntax(&ctx).unwrap(), "@transform_0");
        assert_eq!(SymbolRefAttr("a-b".into()).mlir_syntax(&ctx).unwrap(), "@\"a-b\"");
    }

    #[test]
    fn dot_dimension_numbers_2d() {
        let ctx = Context::new();
        assert_eq!(
            DotDimensionNumbersAttr::matmul_2d().mlir_syntax(&ctx).unwrap(),
            "#tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>"
        );
        assert_eq!(
            DotDimensionNumbersAttr::matmul_2d_transposed(false, true).mlir_syntax(&ctx).unwrap(),
            "#tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>"
        );
        assert_eq!(
            DotDimensionNumbersAttr::matmul_2d_transposed(true, false).mlir_syntax(&ctx).unwrap(),
            "#tpu.dot_dimension_numbers<[0], [0], [1], [1], [0, 1, 1, 1], [], []>"
        );
    }

    #[test]
    fn floats_round_trip_like_mlir() {
        assert_eq!(mlir_float(2.0, FloatFormat::F32), "2.000000e+00");
        assert_eq!(mlir_float(0.5, FloatFormat::F64), "5.000000e-01");
        assert_eq!(mlir_float(-1.25e-12, FloatFormat::F64), "-1.250000e-12");
        // 0.1 rounded to f32 is still the nearest f32 to "1.000000e-01".
        assert_eq!(mlir_float(f64::from(0.1f32), FloatFormat::F32), "1.000000e-01");
    }

    #[test]
    fn floats_without_short_spelling() {
        assert_eq!(mlir_float(1e-5, FloatFormat::F32), "9.99999974E-6");
        assert_eq!(mlir_float(f64::INFINITY, FloatFormat::F32), "0x7F800000");
    }

    #[test]
    fn bf16_prints_the_rounded_value() {
        // 1/3 rounds to 0x3EAB = 0.333984375 in bfloat16; MLIR truncates the
        // digits before rounding them.
        assert_eq!(mlir_float(1.0 / 3.0, FloatFormat::BF16), "3.339840e-01");
    }
}
