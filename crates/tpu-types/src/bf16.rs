//! The bfloat16 element type on the host.

use std::fmt;

/// A bfloat16 value: the upper 16 bits of an `f32`.
///
/// `#[repr(transparent)]` over `u16`, so a `&[Bf16]` has the exact memory
/// layout PJRT expects for `BF16` buffers.
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Bf16(pub u16);

impl Bf16 {
    /// Rounds `value` to the nearest bfloat16, ties to even. NaNs stay
    /// (quiet) NaNs.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        if value.is_nan() {
            return Self(((bits >> 16) | 0x0040) as u16);
        }
        let rounding = 0x7fff + ((bits >> 16) & 1);
        Self((bits.wrapping_add(rounding) >> 16) as u16)
    }

    /// The exact `f32` value of this bfloat16.
    pub fn to_f32(self) -> f32 {
        f32::from_bits(u32::from(self.0) << 16)
    }
}

impl From<f32> for Bf16 {
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}

impl From<Bf16> for f32 {
    fn from(value: Bf16) -> Self {
        value.to_f32()
    }
}

impl fmt::Debug for Bf16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}bf16", self.to_f32())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_nearest_even() {
        assert_eq!(Bf16::from_f32(1.0).0, 0x3f80);
        // 1/3 is 0x3EAAAAAB in f32 and rounds up to 0x3EAB.
        assert_eq!(Bf16::from_f32(1.0 / 3.0).0, 0x3eab);
        // Exactly halfway between 0x3F80 and 0x3F81: ties to the even 0x3F80.
        assert_eq!(Bf16::from_f32(f32::from_bits(0x3f80_8000)).0, 0x3f80);
        assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());
    }

    #[test]
    fn small_integers_are_exact() {
        for v in -256..=256 {
            assert_eq!(Bf16::from_f32(v as f32).to_f32(), v as f32);
        }
    }
}
