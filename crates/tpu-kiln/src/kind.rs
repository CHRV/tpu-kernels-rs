//! Kinds of tiles, the dtypes that belong to each, and the conversions between them.

use std::fmt::Debug;

use tpu_kernel::{DType, Mask as RawMask, Tile as RawTile};

mod sealed {
    /// Keeps the kinds a closed set: the typing rules are proved for exactly these four.
    pub trait Sealed {}
}

/// What a tile holds: floats, signed or unsigned integers, or booleans.
///
/// A tile's kind is part of its Rust type, so that `exp` on an integer tile or
/// `float + int` is a compile error. The dtype within the kind (`f32` or `bf16`) and
/// the dimensions stay run-time values of the builder (`formal/KilnTypes.lean`).
pub trait Kind: sealed::Sealed + Copy + Debug + 'static {
    /// The `tpu-kernel` value a tile of this kind holds.
    type Raw: Copy;
    /// Name used in diagnostics.
    const NAME: &'static str;
    /// Whether `dtype` is one of the dtypes of this kind.
    fn admits(dtype: DType) -> bool;
}

macro_rules! kind {
    ($(#[$doc:meta])* $name:ident, $raw:ty, $($dtype:ident)|+) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name;
        impl sealed::Sealed for $name {}
        impl Kind for $name {
            type Raw = $raw;
            const NAME: &'static str = stringify!($name);
            fn admits(dtype: DType) -> bool {
                matches!(dtype, $(DType::$dtype)|+)
            }
        }
    };
}

kind!(
    /// `f32`, `bf16` and `f16` tiles.
    Float, RawTile, F32 | BF16 | F16
);
kind!(
    /// `s8`, `s16` and `s32` tiles.
    Int, RawTile, S8 | S16 | S32
);
kind!(
    /// `u8`, `u16` and `u32` tiles.
    UInt, RawTile, U8 | U16 | U32
);
kind!(
    /// Boolean tiles (`pred`): the result of a comparison, the condition of a `select`.
    Mask, RawMask, Pred
);

/// A kind with a `tpu-kernel` tile of data (not a mask).
pub trait Data: Kind<Raw = RawTile> {}
impl Data for Float {}
impl Data for Int {}
impl Data for UInt {}

/// Kinds with arithmetic and ordering: `+ - * /`, `max`, `min`, comparisons.
pub trait Arith: Data {
    /// The Rust literal that stands for one element.
    type Lit: Copy + Into<f64>;
}
impl Arith for Float {
    type Lit = f32;
}
impl Arith for Int {
    type Lit = i32;
}
impl Arith for UInt {
    type Lit = u32;
}

/// Kinds with a sign: negation.
pub trait Signed: Data {}
impl Signed for Float {}
impl Signed for Int {}

/// Kinds with a sum along an axis.
pub trait Summable: Data {}
impl Summable for Float {}
impl Summable for Int {}

/// Kinds the MXU multiplies (`bf16` / `f32` into `f32`, `s8` into `s32`).
pub trait Dotted: Data {}
impl Dotted for Float {}
impl Dotted for Int {}

/// A dtype of one kind: the target of a cast decides the kind of the result.
pub trait Target: Copy {
    /// The kind of the tile a cast to this dtype gives.
    type Kind: Data;
    /// The dtype.
    fn dtype(self) -> DType;
}

macro_rules! target {
    ($(#[$doc:meta])* $name:ident, $kind:ident, $($const:ident = $dtype:ident),+) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name(DType);
        impl $name {
            $(
                #[doc = concat!("The `", stringify!($dtype), "` dtype.")]
                pub const $const: Self = Self(DType::$dtype);
            )+

            /// The dtype `dtype`, when it is of this kind.
            pub fn new(dtype: DType) -> Option<Self> {
                $kind::admits(dtype).then_some(Self(dtype))
            }
        }
        impl Target for $name {
            type Kind = $kind;
            fn dtype(self) -> DType {
                self.0
            }
        }
    };
}

target!(
    /// A float dtype: casting to it gives a [`Float`] tile.
    FloatDType, Float, F32 = F32, BF16 = BF16, F16 = F16
);
target!(
    /// A signed integer dtype: casting to it gives an [`Int`] tile.
    IntDType, Int, S8 = S8, S16 = S16, S32 = S32
);
target!(
    /// An unsigned integer dtype: casting to it gives a [`UInt`] tile.
    UIntDType, UInt, U8 = U8, U16 = U16, U32 = U32
);

/// The casts that exist: every kind converts to every other except [`Mask`] to [`Float`]
/// (compare, or go through an integer with `to_int`), and nothing converts to a mask
/// (compare with 0). `T` is the dtype newtype the cast names: it decides the result's kind.
#[diagnostic::on_unimplemented(
    message = "a {Self} tile cannot be cast to `{T}`",
    label = "no such cast",
    note = "a mask becomes an integer (`to_int`, `to_uint`), then a float if need be"
)]
pub trait CastTo<T: Target>: Kind {
    /// Lowers the conversion to `dtype` with the operation the source kind calls for.
    #[doc(hidden)]
    fn lower(
        builder: &mut tpu_kernel::KernelBuilder<'_>,
        raw: Self::Raw,
        dtype: DType,
    ) -> Result<RawTile, tpu_kernel::KernelError>;
}

macro_rules! cast_from {
    ($from:ident, $raw:ty, $lower:ident, $($to:ident),+) => {$(
        impl CastTo<$to> for $from {
            fn lower(b: &mut tpu_kernel::KernelBuilder<'_>, raw: $raw, d: DType)
                -> Result<RawTile, tpu_kernel::KernelError> { b.$lower(raw, d) }
        }
    )+};
}
// `cast` between data kinds; a mask widens to a 32-bit integer only (`mask_to_tile`), the
// width being checked when the kernel is built.
cast_from!(Float, RawTile, cast, FloatDType, IntDType, UIntDType);
cast_from!(Int, RawTile, cast, FloatDType, IntDType, UIntDType);
cast_from!(UInt, RawTile, cast, FloatDType, IntDType, UIntDType);
cast_from!(Mask, RawMask, mask_to_tile, IntDType, UIntDType);
