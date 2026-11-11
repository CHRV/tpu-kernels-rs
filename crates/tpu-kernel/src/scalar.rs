//! `i32` scalar arithmetic, shared by kernel bodies and index maps.

/// Implements scalar arithmetic on a builder that has a `ctx: &mut Context`
/// field and a `push` method inserting an op at the current position.
macro_rules! scalar_methods {
    ($builder:ty) => {
        impl $builder {
            /// An `i32` constant.
            pub fn constant(&mut self, value: i32) -> $crate::Scalar {
                let ty = mosaic_ir::pliron::builtin::types::IntegerType::get(
                    self.ctx,
                    32,
                    mosaic_ir::pliron::builtin::types::Signedness::Signless,
                )
                .into();
                let op =
                    mosaic_ir::dialects::arith::ConstantOp::int(self.ctx, i64::from(value), ty);
                $crate::Scalar { value: self.push(op).result(self.ctx) }
            }

            pub(crate) fn scalar(&mut self, arg: impl Into<$crate::ScalarArg>) -> $crate::Scalar {
                match arg.into() {
                    $crate::ScalarArg::Value(scalar) => scalar,
                    $crate::ScalarArg::Const(value) => self.constant(value),
                }
            }

            pub(crate) fn scalar_binary<T: mosaic_ir::pliron::op::Op>(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
                make: fn(
                    &mut mosaic_ir::pliron::context::Context,
                    mosaic_ir::pliron::value::Value,
                    mosaic_ir::pliron::value::Value,
                ) -> T,
            ) -> mosaic_ir::pliron::value::Value {
                let (lhs, rhs) = (self.scalar(lhs), self.scalar(rhs));
                let op = make(self.ctx, lhs.value, rhs.value);
                let op = self.push(op);
                op.get_operation().deref(self.ctx).get_result(0)
            }

            /// Element `indices` of the `s32` SMEM array `src` (`s_ref[i]`).
            pub fn smem_load(
                &mut self,
                src: &$crate::SmemRef,
                indices: &[$crate::ScalarArg],
            ) -> Result<$crate::Scalar, $crate::KernelError> {
                if src.dtype != tpu_types::DType::S32 {
                    return Err($crate::KernelError::UnsupportedDType {
                        op: "smem_load",
                        dtype: src.dtype,
                    });
                }
                let rank = src
                    .memref_ty
                    .deref(self.ctx)
                    .downcast_ref::<mosaic_ir::types::MemRefType>()
                    .map_or(0, |memref| memref.shape().len());
                if indices.len() != rank {
                    return Err($crate::KernelError::Index(format!(
                        "{} indices for a rank {rank} SMEM array",
                        indices.len()
                    )));
                }
                let index_ty: mosaic_ir::pliron::r#type::TypeHandle =
                    mosaic_ir::types::IndexType::get(self.ctx).into();
                let mut positions = Vec::with_capacity(rank);
                for &index in indices {
                    let index = self.scalar(index);
                    let op = mosaic_ir::dialects::arith::IndexCastOp::new(
                        self.ctx,
                        index.value,
                        index_ty,
                    );
                    positions.push(self.push(op).result(self.ctx));
                }
                let ty = mosaic_ir::pliron::builtin::types::IntegerType::get(
                    self.ctx,
                    32,
                    mosaic_ir::pliron::builtin::types::Signedness::Signless,
                )
                .into();
                let op =
                    mosaic_ir::dialects::memref::LoadOp::new(self.ctx, src.value, positions, ty);
                Ok($crate::Scalar { value: self.push(op).result(self.ctx) })
            }

            /// `lhs + rhs`, wrapping.
            pub fn iadd(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::AddIOp;
                $crate::Scalar { value: self.scalar_binary(lhs, rhs, AddIOp::new) }
            }

            /// `lhs - rhs`, wrapping.
            pub fn isub(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::SubIOp;
                $crate::Scalar { value: self.scalar_binary(lhs, rhs, SubIOp::new) }
            }

            /// `lhs * rhs`, wrapping.
            pub fn imul(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::MulIOp;
                $crate::Scalar { value: self.scalar_binary(lhs, rhs, MulIOp::new) }
            }

            /// `lhs / rhs`, rounding toward zero (C semantics).
            pub fn idiv(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::DivSIOp;
                $crate::Scalar { value: self.scalar_binary(lhs, rhs, DivSIOp::new) }
            }

            /// Remainder with the sign of `lhs` (C `%`).
            pub fn irem(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::RemSIOp;
                $crate::Scalar { value: self.scalar_binary(lhs, rhs, RemSIOp::new) }
            }

            /// Remainder with the sign of `rhs` (Python `%`, as in Pallas
            /// index maps).
            pub fn imod(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::CmpIPredicate::{Ne, Slt};
                let rhs = self.scalar(rhs);
                let rem = self.irem(lhs, rhs);
                // Fix up when the remainder is non-zero and its sign differs
                // from the divisor's.
                let nonzero = self.compare(rem, Ne, 0);
                let rem_negative = self.compare(rem, Slt, 0);
                let rhs_negative = self.compare(rhs, Slt, 0);
                let signs_differ = self.xor(rem_negative, rhs_negative);
                let fix = self.and(signs_differ, nonzero);
                let fixed = self.iadd(rem, rhs);
                self.select(fix, fixed, rem)
            }

            /// Signed minimum.
            pub fn imin(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::MinSIOp;
                $crate::Scalar { value: self.scalar_binary(lhs, rhs, MinSIOp::new) }
            }

            /// Signed maximum.
            pub fn imax(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                use mosaic_ir::dialects::arith::MaxSIOp;
                $crate::Scalar { value: self.scalar_binary(lhs, rhs, MaxSIOp::new) }
            }

            /// Compares two scalars.
            pub fn compare(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                predicate: mosaic_ir::dialects::arith::CmpIPredicate,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Pred {
                let (lhs, rhs) = (self.scalar(lhs), self.scalar(rhs));
                let op = mosaic_ir::dialects::arith::CmpIOp::new(
                    self.ctx, predicate, lhs.value, rhs.value,
                );
                $crate::Pred { value: self.push(op).result(self.ctx) }
            }

            /// `lhs == rhs`.
            pub fn eq(
                &mut self,
                lhs: impl Into<$crate::ScalarArg>,
                rhs: impl Into<$crate::ScalarArg>,
            ) -> $crate::Pred {
                self.compare(lhs, mosaic_ir::dialects::arith::CmpIPredicate::Eq, rhs)
            }

            /// Logical and.
            pub fn and(&mut self, lhs: $crate::Pred, rhs: $crate::Pred) -> $crate::Pred {
                let op = mosaic_ir::dialects::arith::AndIOp::new(self.ctx, lhs.value, rhs.value);
                $crate::Pred { value: self.push(op).result(self.ctx) }
            }

            /// Logical or.
            pub fn or(&mut self, lhs: $crate::Pred, rhs: $crate::Pred) -> $crate::Pred {
                let op = mosaic_ir::dialects::arith::OrIOp::new(self.ctx, lhs.value, rhs.value);
                $crate::Pred { value: self.push(op).result(self.ctx) }
            }

            /// Logical exclusive or.
            pub fn xor(&mut self, lhs: $crate::Pred, rhs: $crate::Pred) -> $crate::Pred {
                let op = mosaic_ir::dialects::arith::XOrIOp::new(self.ctx, lhs.value, rhs.value);
                $crate::Pred { value: self.push(op).result(self.ctx) }
            }

            /// `condition ? on_true : on_false`.
            pub fn select(
                &mut self,
                condition: $crate::Pred,
                on_true: impl Into<$crate::ScalarArg>,
                on_false: impl Into<$crate::ScalarArg>,
            ) -> $crate::Scalar {
                let (on_true, on_false) = (self.scalar(on_true), self.scalar(on_false));
                let op = mosaic_ir::dialects::arith::SelectOp::new(
                    self.ctx,
                    condition.value,
                    on_true.value,
                    on_false.value,
                );
                $crate::Scalar { value: self.push(op).result(self.ctx) }
            }
        }
    };
}

pub(crate) use scalar_methods;
