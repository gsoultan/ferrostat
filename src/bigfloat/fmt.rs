//! Decimal parsing and printing for [`BigFloat`].

use std::fmt;
use std::str::FromStr;

use super::{BigFloat, Class, MAX_LIMBS};

type Wide = BigFloat<MAX_LIMBS>;

/// The error returned when a string is not a valid decimal number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseBigFloatError;

impl fmt::Display for ParseBigFloatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("invalid decimal number")
    }
}

impl std::error::Error for ParseBigFloatError {}

/// `10^k` at 2048 bits.
fn pow10(k: u64) -> Wide {
    Wide::from(10u64).powi(k as i64)
}

impl<const L: usize> BigFloat<L> {
    /// Parses a decimal number such as `"-1.25e-7"`, `"inf"` or `"nan"`.
    ///
    /// The value is formed at 2048 bits and then rounded, so it is
    /// correctly rounded except in vanishingly rare near-halfway cases.
    pub fn parse(s: &str) -> Result<Self, ParseBigFloatError> {
        let s = s.trim();
        let (neg, body) = match s.as_bytes().first() {
            Some(b'-') => (true, &s[1..]),
            Some(b'+') => (false, &s[1..]),
            _ => (false, s),
        };
        let lower = body.to_ascii_lowercase();
        match lower.as_str() {
            "inf" | "infinity" => return Ok(Self::INFINITY.with_sign(neg)),
            "nan" => return Ok(Self::NAN),
            _ => {}
        }
        let (mant, exp_part) = match lower.find('e') {
            Some(i) => (&lower[..i], Some(&lower[i + 1..])),
            None => (lower.as_str(), None),
        };
        let mut e10: i64 = match exp_part {
            Some(e) => e.parse().map_err(|_| ParseBigFloatError)?,
            None => 0,
        };
        let mut acc = Wide::ZERO;
        let mut digits = 0usize;
        let mut seen_dot = false;
        for c in mant.chars() {
            match c {
                '0'..='9' => {
                    acc = acc.mul_u64(10) + Wide::from(u64::from(c as u8 - b'0'));
                    digits += 1;
                    if seen_dot {
                        e10 -= 1;
                    }
                }
                '.' if !seen_dot => seen_dot = true,
                '_' => {}
                _ => return Err(ParseBigFloatError),
            }
        }
        if digits == 0 {
            return Err(ParseBigFloatError);
        }
        if acc.is_zero() {
            return Ok(Self::ZERO.with_sign(neg));
        }
        // Far outside the exponent range: saturate instead of looping.
        if e10 > 1 << 40 {
            return Ok(Self::INFINITY.with_sign(neg));
        }
        if e10 < -(1 << 40) {
            return Ok(Self::ZERO.with_sign(neg));
        }
        let v = if e10 >= 0 {
            acc * pow10(e10.unsigned_abs())
        } else {
            acc / pow10(e10.unsigned_abs())
        };
        Ok(v.convert::<L>().with_sign(neg))
    }

    /// The decimal digits of `|self|` in scientific form: `(digits, exp10)`
    /// with `digits.len() == n` and value ≈ `0.d1d2… × 10^(exp10 + 1)`,
    /// i.e. `d1.d2d3… × 10^exp10`. Rounded half-up in the last digit.
    fn decimal_digits(&self, n: usize, out: &mut [u8]) -> i64 {
        let x: Wide = self.abs().convert();
        let e2 = x.exponent().unwrap_or(0);
        // log10(2) ≈ 0.30103: a guess of the decimal exponent, fixed below.
        let mut k = ((e2 - 1) as f64 * std::f64::consts::LOG10_2).floor() as i64;
        let scale = |k: i64| {
            if k >= 0 {
                x / pow10(k.unsigned_abs())
            } else {
                x * pow10(k.unsigned_abs())
            }
        };
        let mut y = scale(k);
        let ten = Wide::from(10u64);
        while y >= ten {
            k += 1;
            y = scale(k);
        }
        while y < Wide::ONE {
            k -= 1;
            y = scale(k);
        }
        // Extract n + 1 digits, then round.
        let mut buf = [0u8; 1024];
        let n = n.min(buf.len() - 1).max(1);
        for d in buf.iter_mut().take(n + 1) {
            let f = y.floor();
            *d = f.to_f64() as u8;
            y = (y - f) * ten;
        }
        if buf[n] >= 5 {
            let mut i = n;
            loop {
                if i == 0 {
                    // 9.99… rounded up to 10.
                    buf[0] = 1;
                    for d in buf.iter_mut().take(n).skip(1) {
                        *d = 0;
                    }
                    k += 1;
                    break;
                }
                i -= 1;
                if buf[i] == 9 {
                    buf[i] = 0;
                } else {
                    buf[i] += 1;
                    break;
                }
            }
        }
        for (o, d) in out.iter_mut().zip(buf.iter().take(n)) {
            *o = b'0' + d;
        }
        k
    }

    /// Significant decimal digits that the precision supports.
    pub fn decimal_precision() -> usize {
        (f64::from(Self::PRECISION) * std::f64::consts::LOG10_2).floor() as usize
    }
}

impl<const L: usize> fmt::Display for BigFloat<L> {
    /// Prints in scientific notation, `d.ddd…e±x`. The formatter precision
    /// (`{:.20}`) sets the number of digits after the point; the default
    /// prints every digit the precision supports.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.class {
            Class::Nan => return f.write_str("NaN"),
            Class::Inf => return f.write_str(if self.neg { "-inf" } else { "inf" }),
            _ => {}
        }
        if self.neg {
            f.write_str("-")?;
        }
        if self.class == Class::Zero {
            return f.write_str("0");
        }
        let n = f
            .precision()
            .map_or(Self::decimal_precision(), |p| p + 1)
            .clamp(1, 1000);
        let mut digits = [0u8; 1024];
        let k = self.decimal_digits(n, &mut digits);
        let digits = &digits[..n];
        let s = std::str::from_utf8(digits).map_err(|_| fmt::Error)?;
        let (first, rest) = s.split_at(1);
        f.write_str(first)?;
        if !rest.is_empty() {
            f.write_str(".")?;
            f.write_str(rest)?;
        }
        write!(f, "e{k}")
    }
}

impl<const L: usize> fmt::Debug for BigFloat<L> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl<const L: usize> FromStr for BigFloat<L> {
    type Err = ParseBigFloatError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{F256, F512};

    #[test]
    fn parse_round_trips_f64() {
        for s in [
            "0.1",
            "1e300",
            "-2.5e-308",
            "123456789.125",
            "5e-324",
            "1.7976931348623157e308",
        ] {
            let want: f64 = s.parse().unwrap();
            assert_eq!(F256::parse(s).unwrap().to_f64(), want, "{s}");
        }
        assert!(F256::parse("abc").is_err());
        assert!(F256::parse("").is_err());
        assert!(F256::parse("1e").is_err());
        assert!(F256::parse("nan").unwrap().is_nan());
    }

    #[test]
    fn display() {
        assert_eq!(format!("{:.5}", F256::from(1.5)), "1.50000e0");
        assert_eq!(format!("{:.3}", F256::from(-0.001234)), "-1.234e-3");
        assert_eq!(format!("{:.2}", F256::from(9.999)), "1.00e1");
        assert_eq!(format!("{}", F256::ZERO), "0");
        let third = F512::ONE / F512::from(3.0);
        let s = format!("{third:.40}");
        assert_eq!(s, "3.3333333333333333333333333333333333333333e-1");
        let pi = format!("{:.30}", F512::pi());
        assert_eq!(pi, "3.141592653589793238462643383280e0");
    }
}
