//! Burn's operations as a program: each [`OperationIr`] adds the kernel
//! calls and moves of elements that compute its outputs to a
//! [`tpu_hlo::Graph`].
//!
//! One file per family of Burn's IR (`base`, `numeric`, `float`, `int`,
//! `bool`, `activation`, `module`, `conv`); each has a `lower` that matches the
//! operations it knows and refuses the others with [`unsupported`]. They
//! work through [`Lowering`]: [`Lowering::input`] and [`Lowering::output`]
//! for the tensors, [`Lowering::elementwise`], [`Lowering::reduce`] and
//! [`Lowering::matmul`] for the kernels, and `cx.g` (the graph) for the
//! moves of elements (reshape, transpose, slice, pad, broadcast,
//! concatenate, reverse, iota, convert, constant).

mod activation;
mod base;
mod bool;
mod conv;
mod float;
mod indexing;
mod int;
mod module;
mod numeric;
mod pool;
mod random;

use std::collections::HashMap;

use burn_backend::DType as BurnDType;
use burn_ir::{OperationIr, TensorId, TensorIr};
use tpu_hlo::{Graph, Value};
use tpu_kiln::{Float, Kx, Tile};
use tpu_types::{DType, TensorSpec};

use crate::kernels::{self, Combine, Compute, Reducible};
use crate::{Error, dtype};

/// What a tensor's elements are, for choosing the kernel's kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    /// `f32`, `f16`, `bf16`: computed in `f32` ([`tpu_kiln::Float`]).
    Float,
    /// Signed integers: computed in `s32` ([`tpu_kiln::Int`]).
    Int,
    /// Unsigned integers: computed in `u32` ([`tpu_kiln::UInt`]).
    UInt,
    /// Booleans, stored as `i1`; kernels see them as `s32` 0 or 1.
    Bool,
}

/// The class of Burn's `dtype`.
pub(crate) fn class(dtype: BurnDType) -> Class {
    if dtype.is_float() {
        Class::Float
    } else if dtype.is_bool() {
        Class::Bool
    } else if dtype.is_uint() {
        Class::UInt
    } else {
        Class::Int
    }
}

/// The error of an operation this backend does not lower yet.
pub(crate) fn unsupported(op: &impl std::fmt::Debug) -> Error {
    Error::Unsupported(name(op))
}

/// The name of `op`'s variant (`Gather`, `NumericFloat`).
pub(crate) fn name(op: &impl std::fmt::Debug) -> String {
    let text = format!("{op:?}");
    text.split(['(', ' ', '{']).next().unwrap_or("operation").to_owned()
}

/// The axes of `tensor`, all of them.
pub(crate) fn all_axes(tensor: &TensorIr) -> Vec<usize> {
    (0..tensor.shape.rank()).collect()
}

/// The dimensions of `tensor`, as the graph writes them.
pub(crate) fn dims(tensor: &TensorIr) -> Vec<i64> {
    tensor.shape.iter().map(|&d| d as i64).collect()
}

/// A program being built from a run of operations.
#[derive(Debug, Default)]
pub(crate) struct Lowering {
    /// The program.
    pub(crate) g: Graph,
    /// The value of each tensor the program has: an argument or a result.
    values: HashMap<TensorId, Value>,
    /// Tensors that are arguments of the program, in order.
    pub(crate) arguments: Vec<TensorIr>,
    /// Tensors the operations computed, in order.
    pub(crate) defined: Vec<TensorIr>,
    /// The program's scalar operands ([`crate::operands`]), its first
    /// argument, if it has any.
    operands: Option<Value>,
    /// The position of the scalar operand of the operation being lowered,
    /// until [`Lowering::take_operand`] takes it.
    pub(crate) slot: Option<usize>,
}

impl Lowering {
    /// A program taking `count` scalar operands, as an `f32[count]` first
    /// argument when `count` is not zero.
    pub(crate) fn with_operands(count: usize) -> Self {
        let mut cx = Self::default();
        if count > 0 {
            cx.operands = Some(cx.g.argument(TensorSpec::new(DType::F32, vec![count as i64])));
        }
        cx
    }

    /// The scalar operand of the operation being lowered, as an `f32[1]`
    /// part of the program's operands; `None` if its scalar is not one
    /// ([`crate::operands::operand_mut`]), and is then baked in.
    pub(crate) fn take_operand(&mut self) -> Result<Option<Value>, Error> {
        let Some(slot) = self.slot.take() else {
            return Ok(None);
        };
        let operands = self
            .operands
            .ok_or_else(|| Error::Lowering(format!("scalar operand {slot} of no operands")))?;
        let at = slot as i64;
        Ok(Some(self.g.slice(operands, &[at], &[at + 1], &[1])?))
    }

    /// `out` = `body(x, s)` elementwise, in `f32`, `x` from `input` and `s`
    /// the scalar `value`: a scalar operand of the program when the
    /// operation has one, else baked into the kernel. `name` names `body`.
    pub(crate) fn scalar_elementwise(
        &mut self,
        name: &str,
        input: &TensorIr,
        value: f64,
        out: &TensorIr,
        body: impl for<'c> Fn(Tile<'c, 2, Float>, Tile<'c, 2, Float>) -> Tile<'c, 2, Float>,
    ) -> Result<(), Error> {
        let Some(scalar) = self.take_operand()? else {
            let key = key(name, &[value]);
            return self.elementwise::<Float, Float>(&key, &[input], out, |_, t| {
                body(t[0], t[0].splat(value))
            });
        };
        let x = self.input(input)?;
        let x = self.kernel_operand::<Float>(x)?;
        let x = self.broadcast(x, &dims(out))?;
        let out_dtype = dtype::element(out.dtype)?;
        let result = kernels::map_with::<Float, Float>(
            &mut self.g,
            name,
            &[x],
            &[scalar],
            out_dtype,
            |_, t, s| body(t[0], s[0]),
        )?;
        self.output(out, result)
    }

    /// The value of the operand `tensor`: computed by an earlier operation of
    /// the program, or else a new argument, in its storage type (`bf16`,
    /// `i1`...).
    pub(crate) fn input(&mut self, tensor: &TensorIr) -> Result<Value, Error> {
        if let Some(&value) = self.values.get(&tensor.id) {
            return Ok(value);
        }
        let value = self.g.argument(dtype::spec(&tensor.shape, tensor.dtype)?);
        self.values.insert(tensor.id, value);
        self.arguments.push(tensor.clone());
        Ok(value)
    }

    /// The operand `tensor` converted to `to` (`stablehlo.convert`; a
    /// predicate becomes 0 or 1).
    pub(crate) fn input_as(&mut self, tensor: &TensorIr, to: DType) -> Result<Value, Error> {
        let value = self.input(tensor)?;
        self.convert(value, to)
    }

    /// `value` converted to `to`, if it is of another type.
    pub(crate) fn convert(&mut self, value: Value, to: DType) -> Result<Value, Error> {
        if self.g.spec(value)?.dtype == to {
            return Ok(value);
        }
        Ok(self.g.convert(value, to)?)
    }

    /// `value` broadcast to `dims` as NumPy (and Burn) do: its dimensions
    /// line up with the last ones of `dims`, and those of size 1 repeat.
    pub(crate) fn broadcast(&mut self, value: Value, dims: &[i64]) -> Result<Value, Error> {
        let from = self.g.spec(value)?.dims.clone();
        if from == dims {
            return Ok(value);
        }
        if from.len() > dims.len() {
            return Err(Error::Lowering(format!("cannot broadcast {from:?} to {dims:?}")));
        }
        let map: Vec<usize> = (dims.len() - from.len()..dims.len()).collect();
        Ok(self.g.broadcast_in_dim(value, &map, dims)?)
    }

    /// Records `value` as the tensor `out`. It is converted to `out`'s
    /// storage type and reshaped to its dimensions (as many elements).
    pub(crate) fn output(&mut self, out: &TensorIr, value: Value) -> Result<(), Error> {
        let spec = dtype::spec(&out.shape, out.dtype)?;
        let value = self.convert(value, spec.dtype)?;
        let value = if self.g.spec(value)?.dims == spec.dims {
            value
        } else {
            self.g.reshape(value, &spec.dims)?
        };
        if self.values.insert(out.id, value).is_some() {
            return Err(Error::Lowering(format!("tensor {} is computed twice", out.id)));
        }
        self.defined.push(out.clone());
        Ok(())
    }

    /// `out` = `body` applied elementwise to `inputs`, which are computed in
    /// the kind of `K` (`f32`, `s32` or `u32`) and broadcast to `out`'s
    /// dimensions. The kernel stores each input and the result as their own
    /// dtypes when it takes them ([`Lowering::map_as`]); `out`'s dtype is
    /// kept then, and otherwise converted here.
    ///
    /// ```ignore
    /// cx.elementwise::<Float, Float>("add", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] + t[1])
    /// ```
    ///
    /// `key` names what `body` computes, constants included: two bodies
    /// with one key are taken for one kernel.
    pub(crate) fn elementwise<K: Compute, O: Compute>(
        &mut self,
        key: &str,
        inputs: &[&TensorIr],
        out: &TensorIr,
        body: impl for<'c> Fn(Kx<'c>, &[Tile<'c, 2, K>]) -> Tile<'c, 2, O>,
    ) -> Result<(), Error> {
        let values = inputs.iter().map(|t| self.input(t)).collect::<Result<Vec<_>, _>>()?;
        let out_dtype = dtype::element(out.dtype)?;
        let result = self.map_as::<K, O>(key, &values, &dims(out), out_dtype, body)?;
        self.output(out, result)
    }

    /// [`Lowering::elementwise`] on values of the program rather than
    /// tensors, for an operation made of several kernels: `values` are
    /// broadcast to `dims`; the result has the dtype of `O`.
    pub(crate) fn map<K: Compute, O: Compute>(
        &mut self,
        key: &str,
        values: &[Value],
        dims: &[i64],
        body: impl for<'c> Fn(Kx<'c>, &[Tile<'c, 2, K>]) -> Tile<'c, 2, O>,
    ) -> Result<Value, Error> {
        self.map_as::<K, O>(key, values, dims, O::DTYPE, body)
    }

    /// [`Lowering::map`] with the result stored as `out` when `O` takes that
    /// dtype (otherwise as `O`'s 32-bit type, which [`Lowering::output`]
    /// converts, widening to 64-bit integers). Each value is a storage type
    /// of `K`, or else converted to `K`'s 32-bit type (`f16`, booleans);
    /// 64-bit integers are refused ([`Lowering::kernel_operand`]).
    pub(crate) fn map_as<K: Compute, O: Compute>(
        &mut self,
        key: &str,
        values: &[Value],
        dims: &[i64],
        out: DType,
        body: impl for<'c> Fn(Kx<'c>, &[Tile<'c, 2, K>]) -> Tile<'c, 2, O>,
    ) -> Result<Value, Error> {
        let mut laid = Vec::with_capacity(values.len());
        for &value in values {
            let value = self.kernel_operand::<K>(value)?;
            laid.push(self.broadcast(value, dims)?);
        }
        kernels::map::<K, O>(&mut self.g, key, &laid, out, body)
    }

    /// `value` as a kernel of kind `K` takes it: in its own dtype when `K`
    /// stores that dtype, else converted to `K`'s 32-bit type. A 64-bit
    /// integer is refused: narrowed to 32 bits, values out of that range
    /// would wrap without a word (Burn's default integers are `I32` here,
    /// and casts and moves of elements keep 64 bits).
    fn kernel_operand<K: Compute>(&mut self, value: Value) -> Result<Value, Error> {
        let dtype = self.g.spec(value)?.dtype;
        if dtype::is_wide_integer(dtype) {
            return Err(Error::Unsupported(format!(
                "64-bit integer arithmetic ({dtype:?}, which the 32-bit kernels would wrap: cast to I32)"
            )));
        }
        let to = if K::storage(dtype).is_some() { dtype } else { K::DTYPE };
        self.convert(value, to)
    }

    /// `out` = `input` combined along `axes` by `combine`, computed in the
    /// dtype of `K`; `out` has the dimensions of `input` with `axes` made 1
    /// (or as many elements).
    pub(crate) fn reduce<K: Reducible>(
        &mut self,
        input: &TensorIr,
        out: &TensorIr,
        axes: &[usize],
        combine: Combine,
    ) -> Result<(), Error> {
        let value = self.input(input)?;
        let result = self.reduce_value::<K>(value, axes, combine)?;
        self.output(out, result)
    }

    /// [`Lowering::reduce`] on a value of the program: combined along `axes`,
    /// which keep size 1, the value as a kernel of kind `K` takes it. The
    /// result is of `K`'s 32-bit type.
    pub(crate) fn reduce_value<K: Reducible>(
        &mut self,
        value: Value,
        axes: &[usize],
        combine: Combine,
    ) -> Result<Value, Error> {
        let value = self.kernel_operand::<K>(value)?;
        kernels::reduce::<K>(&mut self.g, value, axes, combine)
    }

    /// `out` = `lhs @ rhs` in `f32` (or `bf16` operands, multiplied as they
    /// are), Burn's matrix product: the last two dimensions are the matrices,
    /// the others are batches, broadcast.
    pub(crate) fn matmul(
        &mut self,
        lhs: &TensorIr,
        rhs: &TensorIr,
        out: &TensorIr,
    ) -> Result<(), Error> {
        let l = self.input(lhs)?;
        let r = self.input(rhs)?;
        let product = self.matmul_values(l, r)?;
        self.output(out, product)
    }

    /// [`Lowering::matmul`] on values of the program: both operands `bf16`
    /// are multiplied as they are, others are converted to `f32`; of one rank
    /// of at least 2, the leading dimensions broadcast. The result is `f32`.
    pub(crate) fn matmul_values(&mut self, lhs: Value, rhs: Value) -> Result<Value, Error> {
        let (l, r) = (self.g.spec(lhs)?.dims.clone(), self.g.spec(rhs)?.dims.clone());
        let rank = l.len();
        if rank < 2 || r.len() != rank || l[rank - 1] != r[rank - 2] {
            return Err(Error::Lowering(format!("matmul of {l:?} and {r:?}")));
        }
        let both_bf16 =
            self.g.spec(lhs)?.dtype == DType::BF16 && self.g.spec(rhs)?.dtype == DType::BF16;
        let to = if both_bf16 { DType::BF16 } else { DType::F32 };
        let batch_dims: Vec<i64> = (0..rank - 2).map(|d| l[d].max(r[d])).collect();
        let batch: i64 = batch_dims.iter().product();
        let (m, k, n) = (l[rank - 2], l[rank - 1], r[rank - 1]);
        let mut as_batches = |value: Value, rows: i64, columns: i64| -> Result<Value, Error> {
            let value = self.convert(value, to)?;
            let mut dims = batch_dims.clone();
            dims.extend([rows, columns]);
            let value = self.broadcast(value, &dims)?;
            Ok(self.g.reshape(value, &[batch, rows, columns])?)
        };
        let l = as_batches(lhs, m, k)?;
        let r = as_batches(rhs, k, n)?;
        let product = kernels::matmul(&mut self.g, l, r)?;
        let mut dims = batch_dims;
        dims.extend([m, n]);
        Ok(self.g.reshape(product, &dims)?)
    }

    /// The value the program computed for `tensor`.
    pub(crate) fn values_of(&self, tensor: &TensorIr) -> Result<Value, Error> {
        self.values
            .get(&tensor.id)
            .copied()
            .ok_or_else(|| Error::Lowering(format!("tensor {} has no value", tensor.id)))
    }

    /// `out` = the value of `input`, unchanged but for its shape and dtype
    /// (a reshape, a cast).
    pub(crate) fn same(&mut self, input: &TensorIr, out: &TensorIr) -> Result<(), Error> {
        let value = self.input(input)?;
        self.output(out, value)
    }

    /// Zeros for each result of `op` that has no value yet: what a check
    /// device's stand-in for an operation it cannot lower computes.
    pub(crate) fn zeros_for(&mut self, op: &OperationIr) -> Result<(), Error> {
        for out in op.outputs() {
            if !self.values.contains_key(&out.id) {
                let zeros = self.g.constant(dtype::spec(&out.shape, out.dtype)?, 0.0)?;
                self.output(out, zeros)?;
            }
        }
        Ok(())
    }
}

/// Adds `op` to the program. `Init` and `Drop` are the tracer's business
/// (`crate::trace`) and add nothing.
pub(crate) fn lower(cx: &mut Lowering, op: &OperationIr) -> Result<(), Error> {
    match op {
        OperationIr::BaseFloat(op) | OperationIr::BaseInt(op) | OperationIr::BaseBool(op) => {
            base::lower(cx, op)
        }
        OperationIr::NumericFloat(dtype, op) | OperationIr::NumericInt(dtype, op) => {
            numeric::lower(cx, *dtype, op)
        }
        OperationIr::Float(dtype, op) => float::lower(cx, *dtype, op),
        OperationIr::Int(op) => int::lower(cx, op),
        OperationIr::Bool(op) => bool::lower(cx, op),
        OperationIr::Activation(op) => activation::lower(cx, op),
        OperationIr::Module(op) => module::lower(cx, op),
        OperationIr::Init(_) | OperationIr::Drop(_) => Ok(()),
        OperationIr::Custom(op) => Err(Error::Unsupported(format!("custom operation {}", op.id))),
        OperationIr::Distributed(op) => Err(unsupported(op)),
    }
}

/// The key of a kernel computing `name` with `constants` (their bits in
/// hexadecimal): every constant a body uses must be in its key, since two
/// bodies with one key are taken for one kernel.
pub(crate) fn key(name: &str, constants: &[f64]) -> String {
    let bits: String = constants.iter().map(|c| format!("_{:x}", c.to_bits())).collect();
    format!("{name}{bits}")
}

/// A scalar of Burn's IR as the `f64` Kiln's `splat` and the graph's
/// constants take (exact for integers up to 2^53).
pub(crate) fn scalar(value: burn_ir::ScalarIr) -> f64 {
    match value {
        burn_ir::ScalarIr::Float(x) => x,
        burn_ir::ScalarIr::Int(x) => x as f64,
        burn_ir::ScalarIr::UInt(x) => x as f64,
        burn_ir::ScalarIr::Bool(x) => f64::from(u8::from(x)),
    }
}

/// [`Lowering::elementwise`] in the kind of `dtype` (Burn's), the result
/// of the same kind: the body is written once and compiled for `Float`,
/// `Int` and `UInt`; booleans are refused.
///
/// ```ignore
/// arith!(cx, dtype, "add", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] + t[1])
/// ```
macro_rules! arith {
    ($cx:expr, $dtype:expr, $key:expr, $inputs:expr, $out:expr, |$kx:pat_param, $t:ident| $body:expr) => {
        match $crate::lower::class($dtype) {
            $crate::lower::Class::Float => $cx.elementwise::<tpu_kiln::Float, tpu_kiln::Float>(
                $key,
                $inputs,
                $out,
                |$kx, $t| $body,
            ),
            $crate::lower::Class::Int => {
                $cx.elementwise::<tpu_kiln::Int, tpu_kiln::Int>($key, $inputs, $out, |$kx, $t| {
                    $body
                })
            }
            $crate::lower::Class::UInt => {
                $cx.elementwise::<tpu_kiln::UInt, tpu_kiln::UInt>($key, $inputs, $out, |$kx, $t| {
                    $body
                })
            }
            $crate::lower::Class::Bool => {
                Err($crate::Error::Unsupported(format!("`{}` of booleans", $key)))
            }
        }
    };
}
pub(crate) use arith;

/// [`Lowering::elementwise`] for a comparison: the inputs in the kind of
/// `dtype` (Burn's; booleans as `Int`), the body giving a mask, stored as a
/// boolean tensor.
///
/// ```ignore
/// compare!(cx, dtype, "lower", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0].lt(t[1]))
/// ```
macro_rules! compare {
    ($cx:expr, $dtype:expr, $key:expr, $inputs:expr, $out:expr, |$kx:pat_param, $t:ident| $body:expr) => {
        match $crate::lower::class($dtype) {
            $crate::lower::Class::Float => {
                $cx.elementwise::<tpu_kiln::Float, tpu_kiln::Int>($key, $inputs, $out, |$kx, $t| {
                    ($body).cast(tpu_kiln::IntDType::S32)
                })
            }
            $crate::lower::Class::Int | $crate::lower::Class::Bool => $cx
                .elementwise::<tpu_kiln::Int, tpu_kiln::Int>($key, $inputs, $out, |$kx, $t| {
                    ($body).cast(tpu_kiln::IntDType::S32)
                }),
            $crate::lower::Class::UInt => {
                $cx.elementwise::<tpu_kiln::UInt, tpu_kiln::Int>($key, $inputs, $out, |$kx, $t| {
                    ($body).cast(tpu_kiln::IntDType::S32)
                })
            }
        }
    };
}
pub(crate) use compare;
