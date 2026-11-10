//! Operations of integer tensors only (`IntOperationIr`): bitwise
//! operations and conversion to floats. Integer matrix products are not
//! lowered: `tpu-kernel`'s `dot` multiplies `s8` tiles only.

use burn_backend::DType as BurnDType;
use burn_ir::IntOperationIr as Op;
use tpu_kiln::{Int, UInt};

use super::{Class, Lowering, class, scalar, unsupported};
use crate::Error;

/// [`Lowering::elementwise`] in the kind of `dtype` (Burn's), for integers:
/// `s32` for signed, `u32` for unsigned; floats and booleans are refused.
///
/// The key gets the kind's name too: kernels are named after their key, so
/// the `s32` and `u32` versions of one body must not share a name.
macro_rules! bitwise {
    ($cx:expr, $dtype:expr, $key:expr, $inputs:expr, $out:expr, |$kx:pat_param, $t:ident| $body:expr) => {
        match class($dtype) {
            Class::Int => {
                let key = format!("{}_s32", $key);
                $cx.elementwise::<Int, Int>(&key, $inputs, $out, |$kx, $t| $body)
            }
            Class::UInt => {
                let key = format!("{}_u32", $key);
                $cx.elementwise::<UInt, UInt>(&key, $inputs, $out, |$kx, $t| $body)
            }
            Class::Float | Class::Bool => {
                Err(Error::Unsupported(format!("`{}` of {:?}", $key, $dtype)))
            }
        }
    };
}

pub(crate) fn lower(cx: &mut Lowering, op: &Op) -> Result<(), Error> {
    match op {
        Op::IntoFloat(op) => cx.same(&op.input, &op.out),
        Op::BitwiseAnd(op) => {
            bitwise!(cx, op.out.dtype, "bit_and", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] & t[1])
        }
        Op::BitwiseAndScalar(op) => {
            let value = scalar(op.rhs);
            let key = format!("bit_and_scalar_{:x}", value.to_bits());
            bitwise!(cx, op.out.dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] & t[0].splat(value))
        }
        Op::BitwiseOr(op) => {
            bitwise!(cx, op.out.dtype, "bit_or", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] | t[1])
        }
        Op::BitwiseOrScalar(op) => {
            let value = scalar(op.rhs);
            let key = format!("bit_or_scalar_{:x}", value.to_bits());
            bitwise!(cx, op.out.dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] | t[0].splat(value))
        }
        Op::BitwiseXor(op) => {
            bitwise!(cx, op.out.dtype, "bit_xor", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0] ^ t[1])
        }
        Op::BitwiseXorScalar(op) => {
            let value = scalar(op.rhs);
            let key = format!("bit_xor_scalar_{:x}", value.to_bits());
            bitwise!(cx, op.out.dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] ^ t[0].splat(value))
        }
        // `x ^ -1` and `x ^ u32::MAX`: the complement, truncated to the
        // width of the result on the way out.
        Op::BitwiseNot(op) => match class(op.out.dtype) {
            Class::UInt => {
                cx.elementwise::<UInt, UInt>("bit_not_u32", &[&op.input], &op.out, |_, t| {
                    t[0] ^ u32::MAX
                })
            }
            _ => cx.elementwise::<Int, Int>("bit_not_s32", &[&op.input], &op.out, |_, t| t[0] ^ -1),
        },
        Op::BitwiseLeftShift(op) => {
            let mask = shift_mask(op.out.dtype);
            bitwise!(cx, op.out.dtype, "shl", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0]
                << (t[1] & t[1].splat(mask)))
        }
        Op::BitwiseLeftShiftScalar(op) => {
            let amount = scalar_amount(op.out.dtype, op.rhs);
            let key = format!("shl_scalar_{:x}", amount.to_bits());
            bitwise!(cx, op.out.dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] << t[0].splat(amount))
        }
        // `>>` is arithmetic on `Int` and logical on `UInt`, as Burn's.
        Op::BitwiseRightShift(op) => {
            let mask = shift_mask(op.out.dtype);
            bitwise!(cx, op.out.dtype, "shr", &[&op.lhs, &op.rhs], &op.out, |_, t| t[0]
                >> (t[1] & t[1].splat(mask)))
        }
        Op::BitwiseRightShiftScalar(op) => {
            let amount = scalar_amount(op.out.dtype, op.rhs);
            let key = format!("shr_scalar_{:x}", amount.to_bits());
            bitwise!(cx, op.out.dtype, &key, &[&op.lhs], &op.out, |_, t| t[0] >> t[0].splat(amount))
        }
        _ => Err(unsupported(op)),
    }
}

/// The bits a shift of a `dtype` tensor counts: Burn takes the amount
/// modulo the width of the operand (`wrapping_shl`), and the kernels shift
/// 32-bit tiles, where a shift by 32 or more is not defined. So an amount
/// is masked to 7, 15 or 31; 64-bit values are computed in 32 bits.
fn shift_mask(dtype: BurnDType) -> f64 {
    match dtype {
        BurnDType::I8 | BurnDType::U8 => 7.0,
        BurnDType::I16 | BurnDType::U16 => 15.0,
        _ => 31.0,
    }
}

/// The amount of a shift by a constant, masked as [`shift_mask`] does.
fn scalar_amount(dtype: BurnDType, amount: burn_ir::ScalarIr) -> f64 {
    ((scalar(amount) as i64) & (shift_mask(dtype) as i64)) as f64
}
