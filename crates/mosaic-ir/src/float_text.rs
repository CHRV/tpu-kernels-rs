//! MLIR's spelling of float constants.
//!
//! MLIR prints a float attribute with `printFloatValue`, built on LLVM's
//! `APFloat::toString`. That algorithm truncates before it rounds, so its
//! digits differ from a correctly rounded `printf` (`f32` `1e-5` prints as
//! `9.99999974E-6`, `bf16` `1/3` as `3.339840e-01`). Golden files compare
//! bytes, so this module reproduces it exactly.

/// An IEEE binary interchange format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IeeeFormat {
    /// Significand bits, including the implicit one.
    precision: u32,
    exponent_bits: u32,
}

impl IeeeFormat {
    pub(crate) const F32: Self = Self { precision: 24, exponent_bits: 8 };
    pub(crate) const F64: Self = Self { precision: 53, exponent_bits: 11 };
    pub(crate) const BF16: Self = Self { precision: 8, exponent_bits: 8 };

    fn width(self) -> u32 {
        self.precision + self.exponent_bits
    }

    fn bias(self) -> i64 {
        (1 << (self.exponent_bits - 1)) - 1
    }

    fn decode(self, bits: u64) -> Decoded {
        let fraction_bits = self.precision - 1;
        let negative = (bits >> (self.width() - 1)) & 1 == 1;
        let exponent_field = (bits >> fraction_bits) & ((1 << self.exponent_bits) - 1);
        let fraction = bits & ((1 << fraction_bits) - 1);
        let class = if exponent_field == (1 << self.exponent_bits) - 1 {
            Class::NonFinite
        } else if exponent_field == 0 && fraction == 0 {
            Class::Zero
        } else if exponent_field == 0 {
            Class::Finite {
                significand: fraction,
                exponent: 1 - self.bias() - i64::from(fraction_bits),
            }
        } else {
            Class::Finite {
                significand: fraction | (1 << fraction_bits),
                exponent: exponent_field as i64 - self.bias() - i64::from(fraction_bits),
            }
        };
        Decoded { negative, class }
    }

    /// Bits of `value` rounded to this format, to nearest, ties to even.
    pub(crate) fn round_from_f64(self, value: f64) -> u64 {
        let sign = u64::from(value.is_sign_negative()) << (self.width() - 1);
        let fraction_bits = self.precision - 1;
        let exponent_mask = (1u64 << self.exponent_bits) - 1;
        if value.is_nan() {
            // Quiet NaN.
            return (exponent_mask << fraction_bits) | (1 << (fraction_bits - 1));
        }
        if value.is_infinite() {
            return sign | (exponent_mask << fraction_bits);
        }
        let Class::Finite { significand, exponent } = IeeeFormat::F64.decode(value.to_bits()).class
        else {
            return sign;
        };
        // value = significand * 2^exponent; the leading bit sets the binade.
        let top = i64::from(63 - significand.leading_zeros()) + exponent;
        let min_exponent = 1 - self.bias();
        let quantum = top.max(min_exponent) - i64::from(fraction_bits);
        let shift = quantum - exponent;
        let mut rounded = if shift <= 0 {
            significand << (-shift)
        } else if shift >= 64 {
            0
        } else {
            let kept = significand >> shift;
            let rest = significand & ((1 << shift) - 1);
            let half = 1 << (shift - 1);
            if rest > half || (rest == half && kept & 1 == 1) { kept + 1 } else { kept }
        };
        let mut quantum = quantum;
        if rounded == 1 << self.precision {
            rounded >>= 1;
            quantum += 1;
        }
        if quantum + i64::from(fraction_bits) > self.bias() {
            return sign | (exponent_mask << fraction_bits);
        }
        if rounded < 1 << fraction_bits {
            return sign | rounded;
        }
        let exponent_field = (quantum + i64::from(fraction_bits) + self.bias()) as u64;
        sign | (exponent_field << fraction_bits) | (rounded - (1 << fraction_bits))
    }

    fn parse_bits(self, text: &str) -> Option<u64> {
        if self == IeeeFormat::F32 {
            return text.parse::<f32>().ok().map(|v| u64::from(v.to_bits()));
        }
        text.parse::<f64>().ok().map(|v| self.round_from_f64(v))
    }
}

struct Decoded {
    negative: bool,
    class: Class,
}

enum Class {
    Zero,
    NonFinite,
    /// `significand * 2^exponent`, with `significand > 0`.
    Finite {
        significand: u64,
        exponent: i64,
    },
}

/// Spells the float with bit pattern `bits` like MLIR's `printFloatValue`:
/// six-digit scientific notation if it parses back to the same bits, else
/// `APFloat`'s default spelling if it has a decimal point, else hexadecimal.
pub(crate) fn mlir_spelling(bits: u64, format: IeeeFormat) -> String {
    let decoded = format.decode(bits);
    if !matches!(decoded.class, Class::NonFinite) {
        let scientific = to_string(&decoded, format, 6, 0, false);
        if format.parse_bits(&scientific) == Some(bits) {
            return scientific;
        }
        let default = to_string(&decoded, format, 0, 3, true);
        if default.contains('.') {
            return default;
        }
    }
    let digits = (format.width() / 4) as usize;
    format!("0x{bits:0digits$X}")
}

/// `APFloat::toString(Str, FormatPrecision, FormatMaxPadding, TruncateZero)`
/// for finite values.
fn to_string(
    decoded: &Decoded,
    format: IeeeFormat,
    format_precision: u32,
    max_padding: u32,
    truncate_zero: bool,
) -> String {
    let mut out = String::new();
    if decoded.negative {
        out.push('-');
    }
    let (significand, mut exp) = match decoded.class {
        Class::Finite { significand, exponent } => (significand, exponent),
        Class::Zero | Class::NonFinite => {
            if max_padding != 0 {
                out.push('0');
            } else if truncate_zero {
                out.push_str("0.0E+0");
            } else {
                out.push_str("0.0");
                out.extend(std::iter::repeat_n('0', format_precision.saturating_sub(1) as usize));
                out.push_str("e+00");
            }
            return out;
        }
    };
    // Enough digits to round-trip (Steele and White).
    let precision =
        if format_precision == 0 { 2 + format.precision * 59 / 196 } else { format_precision };

    // Exact decimal: significand * 2^exp = n * 10^exp.
    let trailing = significand.trailing_zeros();
    let mut n = BigUint::from_u64(significand >> trailing);
    exp += i64::from(trailing);
    if exp > 0 {
        n.shl(exp as u32);
        exp = 0;
    } else {
        for _ in 0..-exp {
            n.mul_small(5);
        }
    }

    // First cut, by truncation, to roughly the digits needed.
    let bits = n.active_bits();
    // LLVM: (FormatPrecision * 196 + 58) / 59.
    let bits_required = (precision * 196).div_ceil(59);
    if bits > bits_required {
        let tens = (bits - bits_required) * 59 / 196;
        exp += i64::from(tens);
        for _ in 0..tens {
            n.div_small(10);
        }
    }

    // Digits, least significant first, without trailing zeros.
    let mut digits: Vec<u8> = Vec::new();
    while !n.is_zero() {
        let d = n.div_small(10) as u8;
        if digits.is_empty() && d == 0 {
            exp += 1;
        } else {
            digits.push(b'0' + d);
        }
    }
    round_digits(&mut digits, &mut exp, precision as usize);

    let count = digits.len() as i64;
    let scientific = if max_padding == 0 {
        true
    } else if exp >= 0 {
        exp > i64::from(max_padding) || count + exp > i64::from(precision)
    } else {
        let most_significant = exp + count - 1;
        most_significant < 0 && -most_significant > i64::from(max_padding)
    };
    let digit = |i: i64| char::from(digits[(count - 1 - i) as usize]);

    if scientific {
        exp += count - 1;
        out.push(digit(0));
        out.push('.');
        if count == 1 && truncate_zero {
            out.push('0');
        } else {
            (1..count).for_each(|i| out.push(digit(i)));
        }
        if !truncate_zero && i64::from(precision) > count - 1 {
            out.extend(std::iter::repeat_n('0', (i64::from(precision) - count + 1) as usize));
        }
        out.push(if truncate_zero { 'E' } else { 'e' });
        out.push(if exp >= 0 { '+' } else { '-' });
        let magnitude = exp.unsigned_abs().to_string();
        if !truncate_zero && magnitude.len() < 2 {
            out.push('0');
        }
        out.push_str(&magnitude);
        return out;
    }
    if exp >= 0 {
        (0..count).for_each(|i| out.push(digit(i)));
        out.extend(std::iter::repeat_n('0', exp as usize));
        return out;
    }
    let whole = exp + count;
    let mut i = 0;
    if whole > 0 {
        while i < whole {
            out.push(digit(i));
            i += 1;
        }
        out.push('.');
    } else {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-whole) as usize));
    }
    (i..count).for_each(|i| out.push(digit(i)));
    out
}

/// Keeps the `precision` most significant digits of `digits` (least
/// significant first), rounding half up, like `AdjustToPrecision`.
fn round_digits(digits: &mut Vec<u8>, exp: &mut i64, precision: usize) {
    let n = digits.len();
    if n <= precision {
        return;
    }
    let mut first = n - precision;
    if digits[first - 1] < b'5' {
        while first < n && digits[first] == b'0' {
            first += 1;
        }
    } else {
        // Decimal add with carry; carried nines become dropped zeros.
        while first < n && digits[first] == b'9' {
            first += 1;
        }
        if first == n {
            *exp += n as i64;
            digits.clear();
            digits.push(b'1');
            return;
        }
        digits[first] += 1;
    }
    *exp += first as i64;
    digits.drain(..first);
}

/// Just enough arbitrary precision for exact float-to-decimal conversion.
struct BigUint {
    // Little-endian limbs.
    limbs: Vec<u32>,
}

impl BigUint {
    fn from_u64(value: u64) -> Self {
        Self { limbs: vec![value as u32, (value >> 32) as u32] }
    }

    fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&l| l == 0)
    }

    fn active_bits(&self) -> u32 {
        match self.limbs.iter().rposition(|&l| l != 0) {
            Some(i) => i as u32 * 32 + (32 - self.limbs[i].leading_zeros()),
            None => 0,
        }
    }

    fn shl(&mut self, bits: u32) {
        let (words, bits) = ((bits / 32) as usize, bits % 32);
        let mut limbs = vec![0u32; words];
        let mut carry = 0u32;
        for &limb in &self.limbs {
            if bits == 0 {
                limbs.push(limb);
            } else {
                limbs.push((limb << bits) | carry);
                carry = limb >> (32 - bits);
            }
        }
        limbs.push(carry);
        self.limbs = limbs;
    }

    fn mul_small(&mut self, factor: u32) {
        let mut carry = 0u64;
        for limb in &mut self.limbs {
            let product = u64::from(*limb) * u64::from(factor) + carry;
            *limb = product as u32;
            carry = product >> 32;
        }
        if carry != 0 {
            self.limbs.push(carry as u32);
        }
    }

    /// Divides in place and returns the remainder.
    fn div_small(&mut self, divisor: u32) -> u32 {
        let mut remainder = 0u64;
        for limb in self.limbs.iter_mut().rev() {
            let current = (remainder << 32) | u64::from(*limb);
            *limb = (current / u64::from(divisor)) as u32;
            remainder = current % u64::from(divisor);
        }
        remainder as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spell(value: f64, format: IeeeFormat) -> String {
        mlir_spelling(format.round_from_f64(value), format)
    }

    /// Expected spellings come from jaxlib's MLIR (`str(ir.FloatAttr.get(...))`).
    #[test]
    #[allow(clippy::approx_constant, reason = "inputs of the MLIR table, not uses of pi")]
    fn matches_mlir_for_f32() {
        let cases = [
            (1e-5, "9.99999974E-6"),
            (0.1, "1.000000e-01"),
            (1.0 / 3.0, "0.333333343"),
            (1.2345678, "1.23456776"),
            (256.0, "2.560000e+02"),
            (123456792.0, "0x4CEB79A3"),
            (1e-40, "9.999940e-41"),
            (-0.0, "-0.000000e+00"),
            (1e-45, "1.401300e-45"),
            (3.14159265, "3.14159274"),
            (2f64.powi(-20), "9.53674316E-7"),
            (0.001953125, "0.001953125"),
            (16777216.0, "0x4B800000"),
            (99999.99, "99999.9921"),
            (1.17549435e-38, "1.17549435E-38"),
            (1e-6, "9.99999997E-7"),
            (f64::NEG_INFINITY, "0xFF800000"),
        ];
        for (value, expected) in cases {
            assert_eq!(spell(value, IeeeFormat::F32), expected, "{value}");
        }
    }

    #[test]
    fn matches_mlir_for_bf16() {
        let cases = [
            (1e-5, "1.001360e-05"),
            (1.0 / 3.0, "3.339840e-01"),
            (1e10, "9.999220e+09"),
            (3.4e38, "0x7F80"),
            (1e-40, "9.183550e-41"),
            (1e-45, "0.000000e+00"),
            (65504.0, "6.553600e+04"),
            (0.001953125, "1.953130e-03"),
            (4.2, "4.187500e+00"),
        ];
        for (value, expected) in cases {
            assert_eq!(spell(value, IeeeFormat::BF16), expected, "{value}");
        }
    }

    #[test]
    #[allow(clippy::approx_constant, reason = "inputs of the MLIR table, not uses of pi")]
    fn matches_mlir_for_f64() {
        let cases = [
            (1e-5, "1.000000e-05"),
            (1.0 / 3.0, "0.33333333333333331"),
            (1.2345678, "1.2345678"),
            (123456792.0, "0x419D6F3460000000"),
            (1e-40, "9.9999999999999992E-41"),
            (3.14159265, "3.1415926500000002"),
            (2f64.powi(-20), "9.5367431640625E-7"),
            (99999.99, "99999.990000000005"),
            (1e-6, "9.9999999999999995E-7"),
        ];
        for (value, expected) in cases {
            assert_eq!(spell(value, IeeeFormat::F64), expected, "{value}");
        }
    }
}
