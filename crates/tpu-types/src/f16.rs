//! The IEEE 754 half-precision element type on the host.

use std::fmt;

/// A half-precision float: 1 sign bit, 5 exponent bits, 10 fraction bits.
///
/// `#[repr(transparent)]` over `u16`, so a `&[F16]` has the exact memory
/// layout PJRT expects for `F16` buffers.
#[repr(transparent)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct F16(pub u16);

impl F16 {
    /// Rounds `value` to the nearest half, ties to even. Values too large
    /// become infinities, too small become subnormals or zero; NaNs stay
    /// (quiet) NaNs.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exponent = ((bits >> 23) & 0xff) as i32;
        let fraction = bits & 0x007f_ffff;
        if exponent == 0xff {
            // Infinity or NaN.
            let payload = if fraction == 0 { 0 } else { 0x0200 | (fraction >> 13) as u16 };
            return Self(sign | 0x7c00 | payload);
        }
        // Unbiased exponent of the value; half normals span -14..=15.
        let unbiased = exponent - 127;
        if unbiased > 15 {
            return Self(sign | 0x7c00);
        }
        if unbiased >= -14 {
            // Normal half: keep 10 fraction bits, round on the dropped 13.
            let half_exponent = (unbiased + 15) as u32;
            let mut mantissa = (half_exponent << 10) | (fraction >> 13);
            let dropped = fraction & 0x1fff;
            if dropped > 0x1000 || (dropped == 0x1000 && mantissa & 1 == 1) {
                // A carry out of the fraction bumps the exponent, which is
                // right, including up to infinity.
                mantissa += 1;
            }
            return Self(sign | mantissa as u16);
        }
        if unbiased < -25 {
            return Self(sign);
        }
        // Subnormal half: the value is `significand * 2^(unbiased - 23)`,
        // and a half subnormal counts units of `2^-24`.
        let significand = fraction | 0x0080_0000;
        let shift = (-unbiased - 14 + 13) as u32;
        let mut mantissa = significand >> shift;
        let dropped = significand & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        if dropped > halfway || (dropped == halfway && mantissa & 1 == 1) {
            mantissa += 1;
        }
        Self(sign | mantissa as u16)
    }

    /// The exact `f32` value of this half.
    pub fn to_f32(self) -> f32 {
        let bits = u32::from(self.0);
        let sign = (bits & 0x8000) << 16;
        let exponent = (bits >> 10) & 0x1f;
        let fraction = bits & 0x03ff;
        let magnitude = match exponent {
            0 if fraction == 0 => 0,
            0 => {
                // Subnormal: `fraction * 2^-24`, normalized for `f32`.
                let top = 31 - fraction.leading_zeros();
                ((top + 103) << 23) | ((fraction << (23 - top)) & 0x007f_ffff)
            }
            0x1f => 0x7f80_0000 | (fraction << 13),
            _ => ((exponent + 127 - 15) << 23) | (fraction << 13),
        };
        f32::from_bits(sign | magnitude)
    }
}

impl From<f32> for F16 {
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}

impl From<F16> for f32 {
    fn from(value: F16) -> Self {
        value.to_f32()
    }
}

impl fmt::Debug for F16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}f16", self.to_f32())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_encodings() {
        assert_eq!(F16::from_f32(1.0).0, 0x3c00);
        assert_eq!(F16::from_f32(-2.0).0, 0xc000);
        assert_eq!(F16::from_f32(65504.0).0, 0x7bff);
        assert_eq!(F16::from_f32(65520.0).0, 0x7c00);
        assert_eq!(F16::from_f32(f32::INFINITY).0, 0x7c00);
        assert_eq!(F16::from_f32(0.0).0, 0);
        assert_eq!(F16::from_f32(-0.0).0, 0x8000);
        assert_eq!(F16::from_f32(2f32.powi(-24)).0, 0x0001);
        assert_eq!(F16::from_f32(2f32.powi(-14)).0, 0x0400);
        assert_eq!(F16::from_f32(2f32.powi(-26)).0, 0);
        assert!(F16::from_f32(f32::NAN).to_f32().is_nan());
    }

    #[test]
    fn every_half_round_trips() {
        for bits in 0..=u16::MAX {
            let half = F16(bits);
            let value = half.to_f32();
            if value.is_nan() {
                assert!(F16::from_f32(value).to_f32().is_nan());
            } else {
                assert_eq!(F16::from_f32(value), half, "{bits:#06x}");
            }
        }
    }

    #[test]
    fn rounds_to_nearest_even() {
        // 1 + 2^-11 is halfway between 1 and 1 + 2^-10: ties to even (1).
        assert_eq!(F16::from_f32(1.0 + 2f32.powi(-11)).0, 0x3c00);
        // 1 + 3 * 2^-11 is halfway between 1 + 2^-10 and 1 + 2^-9: even.
        assert_eq!(F16::from_f32(1.0 + 3.0 * 2f32.powi(-11)).0, 0x3c02);
    }
}
