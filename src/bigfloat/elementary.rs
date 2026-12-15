//! Constants and elementary functions for [`BigFloat`].
//!
//! Argument reduction uses constants held at 2048 bits (computed once per
//! process and cached), split Cody–Waite style into a short part whose
//! multiples are exact and a correction, so `exp`, `ln` and the
//! trigonometric functions keep their accuracy for large arguments.

use std::sync::OnceLock;

use super::{BigFloat, Class, MAX_LIMBS};

type Wide = BigFloat<MAX_LIMBS>;

/// `Σ` of a series of terms until they fall below the working precision.
fn negligible<const L: usize>(term: &BigFloat<L>, sum: &BigFloat<L>) -> bool {
    match (term.exponent(), sum.exponent()) {
        (None, _) => true,
        (Some(t), Some(s)) => t < s - 64 * L as i64 - 4,
        (Some(_), None) => false,
    }
}

/// `atanh(1/k)` for an integer `k >= 2`, as `Σ 1 / ((2j+1) k^(2j+1))`.
fn atanh_inv(k: u64) -> Wide {
    let k2 = k * k;
    let mut power = Wide::ONE.div_u64(k); // 1 / k^(2j+1)
    let mut sum = power;
    let mut j = 1u64;
    loop {
        power = power.div_u64(k2);
        let term = power.div_u64(2 * j + 1);
        if negligible(&term, &sum) {
            return sum;
        }
        sum += term;
        j += 1;
    }
}

/// `atan(1/k)` for an integer `k >= 2`.
fn atan_inv(k: u64) -> Wide {
    let k2 = k * k;
    let mut power = Wide::ONE.div_u64(k);
    let mut sum = power;
    let mut j = 1u64;
    loop {
        power = power.div_u64(k2);
        let term = power.div_u64(2 * j + 1);
        if negligible(&term, &sum) {
            return sum;
        }
        if j % 2 == 1 {
            sum -= term;
        } else {
            sum += term;
        }
        j += 1;
    }
}

fn wide_ln2() -> Wide {
    static C: OnceLock<Wide> = OnceLock::new();
    // ln 2 = 2 atanh(1/3).
    *C.get_or_init(|| atanh_inv(3).mul_2exp(1))
}

fn wide_pi() -> Wide {
    static C: OnceLock<Wide> = OnceLock::new();
    // Machin: π = 16 atan(1/5) − 4 atan(1/239).
    *C.get_or_init(|| atan_inv(5).mul_2exp(4) - atan_inv(239).mul_2exp(2))
}

/// Splits a wide constant into `hi` (its leading `64(L−1)` bits, so that
/// `k × hi` is exact for any `|k| < 2^63`) and `lo = c − hi`.
fn split<const L: usize>(c: Wide) -> (BigFloat<L>, BigFloat<L>) {
    let mut hi: BigFloat<L> = c.convert();
    if hi.class == Class::Finite {
        hi.mant[0] = 0;
    }
    let lo: BigFloat<L> = (c - hi.convert::<MAX_LIMBS>()).convert();
    (hi, lo)
}

/// Reduces `x` to `r = x − k c` for the nearest integer `k`, with `c` a
/// wide constant. Returns `(k, r)`, or `None` when `|x / c|` is too large.
fn reduce<const L: usize>(x: BigFloat<L>, c: Wide) -> Option<(i64, BigFloat<L>)> {
    let kf = (x.to_f64() / c.to_f64()).round();
    if !(kf.abs() < 9.0e18) {
        return None;
    }
    let k = kf as i64;
    let (hi, lo) = split::<L>(c);
    let kb = BigFloat::<L>::from(k);
    Some((k, (x - kb * hi) - kb * lo))
}

impl<const L: usize> BigFloat<L> {
    /// π, accurate to the working precision.
    pub fn pi() -> Self {
        wide_pi().convert()
    }

    /// `ln 2`.
    pub fn ln2() -> Self {
        wide_ln2().convert()
    }

    /// Euler's number `e`.
    pub fn e() -> Self {
        Self::ONE.exp()
    }

    /// The square root. NaN for negative input (except `−0`).
    pub fn sqrt(self) -> Self {
        match self.class {
            Class::Nan => return self,
            Class::Zero => return self,
            Class::Inf if !self.neg => return self,
            _ => {}
        }
        if self.neg {
            return Self::NAN;
        }
        // x = m × 2^(2h) with m in [¼, 1): sqrt(x) = sqrt(m) × 2^h.
        let h = self.exp.div_euclid(2);
        let m = self.mul_2exp(-2 * h);
        let mut y = Self::from(1.0 / m.to_f64().sqrt()); // ≈ 1/√m
        let mut bits = 50u32;
        while bits < Self::PRECISION + 8 {
            // y ← y + y (1 − m y²) / 2
            let e = Self::ONE - m * y * y;
            y += (y * e).mul_2exp(-1);
            bits *= 2;
        }
        let mut s = m * y;
        // One Heron-style correction on the square root itself.
        s += ((m - s * s) * y).mul_2exp(-1);
        s.mul_2exp(h)
    }

    /// `e^x`.
    pub fn exp(self) -> Self {
        match self.class {
            Class::Nan => return self,
            Class::Zero => return Self::ONE,
            Class::Inf => return if self.neg { Self::ZERO } else { self },
            Class::Finite => {}
        }
        if self.exp > 64 {
            return if self.neg { Self::ZERO } else { Self::INFINITY };
        }
        let Some((k, r)) = reduce(self, wide_ln2()) else {
            return if self.neg { Self::ZERO } else { Self::INFINITY };
        };
        // |r| <= ln2 / 2: plain Taylor series, no squaring (which would
        // amplify the rounding error).
        let mut term = Self::ONE;
        let mut sum = Self::ONE;
        let mut n = 1u64;
        loop {
            term = (term * r).div_u64(n);
            if negligible(&term, &sum) {
                break;
            }
            sum += term;
            n += 1;
        }
        sum.mul_2exp(k)
    }

    /// `e^x − 1`, accurate for small `x`.
    pub fn exp_m1(self) -> Self {
        if self.class != Class::Finite || self.exp > -1 {
            return self.exp() - Self::ONE;
        }
        // |x| < ½: direct series, relative accuracy near 0.
        let mut term = self;
        let mut sum = self;
        let mut n = 2u64;
        loop {
            term = (term * self).div_u64(n);
            if negligible(&term, &sum) {
                return sum;
            }
            sum += term;
            n += 1;
        }
    }

    /// `2 atanh(s) = Σ 2 s^(2j+1)/(2j+1)` for small `|s|`.
    fn atanh_series2(s: Self) -> Self {
        let s2 = s * s;
        let mut power = s;
        let mut sum = s;
        let mut j = 1u64;
        loop {
            power *= s2;
            let term = power.div_u64(2 * j + 1);
            if negligible(&term, &sum) {
                return sum.mul_2exp(1);
            }
            sum += term;
            j += 1;
        }
    }

    /// The natural logarithm. NaN for negative input, `−inf` at 0.
    pub fn ln(self) -> Self {
        match self.class {
            Class::Nan => return self,
            Class::Zero => return Self::NEG_INFINITY,
            Class::Inf if !self.neg => return self,
            _ => {}
        }
        if self.neg {
            return Self::NAN;
        }
        // x = m × 2^e with m in [√½, √2).
        let mut e = self.exp;
        let mut m = self.mul_2exp(-e); // in [½, 1)
        if m.to_f64() < std::f64::consts::FRAC_1_SQRT_2 {
            m = m.mul_2exp(1);
            e -= 1;
        }
        let s = (m - Self::ONE) / (m + Self::ONE);
        let lnm = Self::atanh_series2(s);
        if e == 0 {
            return lnm;
        }
        let (hi, lo) = split::<L>(wide_ln2());
        let eb = Self::from(e);
        eb * hi + (eb * lo + lnm)
    }

    /// `ln(1 + x)`, accurate for small `x`.
    pub fn ln_1p(self) -> Self {
        if self.class == Class::Finite && self.exp <= -2 {
            // |x| < ¼: ln(1 + x) = 2 atanh(x / (2 + x)).
            let s = self / (Self::from(2.0) + self);
            return Self::atanh_series2(s);
        }
        (Self::ONE + self).ln()
    }

    /// `log2(x)`.
    pub fn log2(self) -> Self {
        self.ln() / Self::ln2()
    }

    /// `log10(x)`.
    pub fn log10(self) -> Self {
        self.ln() / Self::from(10.0).ln()
    }

    /// `x^n` by repeated squaring.
    pub fn powi(self, n: i64) -> Self {
        let mut base = self;
        let mut k = n.unsigned_abs();
        let mut acc = Self::ONE;
        while k > 0 {
            if k & 1 == 1 {
                acc *= base;
            }
            base = base * base;
            k >>= 1;
        }
        if n < 0 {
            Self::ONE / acc
        } else {
            acc
        }
    }

    /// `x^y`. Negative `x` is allowed only for integer `y`.
    pub fn powf(self, y: Self) -> Self {
        if y.is_zero() {
            return Self::ONE;
        }
        if self.is_nan() || y.is_nan() {
            return Self::NAN;
        }
        let y_int = y.is_finite() && y.trunc() == y;
        if y_int && y.abs() < Self::from(1e15) {
            return self.powi(y.to_f64() as i64);
        }
        if self.is_zero() {
            return if y.neg { Self::INFINITY } else { Self::ZERO };
        }
        if self.neg {
            return Self::NAN;
        }
        (y * self.ln()).exp()
    }

    /// Sine and cosine of `|r| <= π/4` by Taylor series.
    fn sin_cos_small(r: Self) -> (Self, Self) {
        let r2 = r * r;
        let mut s_term = r;
        let mut s = r;
        let mut c_term = Self::ONE;
        let mut c = Self::ONE;
        let mut n = 1u64;
        loop {
            // c_term = (−1)^n r^(2n)/(2n)!, s_term = (−1)^n r^(2n+1)/(2n+1)!
            c_term = -(c_term * r2).div_u64((2 * n - 1) * (2 * n));
            s_term = -(s_term * r2).div_u64((2 * n) * (2 * n + 1));
            let done = negligible(&c_term, &c) && negligible(&s_term, &s);
            c += c_term;
            s += s_term;
            if done {
                return (s, c);
            }
            n += 1;
        }
    }

    /// `(sin x, cos x)`.
    pub fn sin_cos(self) -> (Self, Self) {
        match self.class {
            Class::Nan | Class::Inf => return (Self::NAN, Self::NAN),
            Class::Zero => return (self, Self::ONE),
            Class::Finite => {}
        }
        let half_pi = wide_pi().mul_2exp(-1);
        let Some((k, r)) = reduce(self, half_pi) else {
            // Beyond 2^63 quarter turns every bit of the result is noise
            // at this precision anyway.
            return (Self::NAN, Self::NAN);
        };
        let (s, c) = Self::sin_cos_small(r);
        match k.rem_euclid(4) {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        }
    }

    /// The sine.
    pub fn sin(self) -> Self {
        self.sin_cos().0
    }

    /// The cosine.
    pub fn cos(self) -> Self {
        self.sin_cos().1
    }

    /// The tangent.
    pub fn tan(self) -> Self {
        let (s, c) = self.sin_cos();
        s / c
    }

    /// The arctangent, in `[−π/2, π/2]`.
    pub fn atan(self) -> Self {
        match self.class {
            Class::Nan | Class::Zero => return self,
            Class::Inf => {
                let h = Self::pi().mul_2exp(-1);
                return if self.neg { -h } else { h };
            }
            Class::Finite => {}
        }
        if self.abs() > Self::ONE {
            let h = Self::pi().mul_2exp(-1);
            let inner = (Self::ONE / self).atan();
            return if self.neg { -h - inner } else { h - inner };
        }
        // atan x = 2 atan(x / (1 + √(1 + x²))), three times: |x| <= tan(π/32).
        let mut x = self;
        for _ in 0..3 {
            x = x / (Self::ONE + (Self::ONE + x * x).sqrt());
        }
        let x2 = x * x;
        let mut power = x;
        let mut sum = x;
        let mut j = 1u64;
        loop {
            power = -(power * x2);
            let term = power.div_u64(2 * j + 1);
            if negligible(&term, &sum) {
                return sum.mul_2exp(3);
            }
            sum += term;
            j += 1;
        }
    }

    /// The four-quadrant arctangent of `self / x`, in `(−π, π]`.
    pub fn atan2(self, x: Self) -> Self {
        let y = self;
        if y.is_nan() || x.is_nan() {
            return Self::NAN;
        }
        let pi = Self::pi();
        if x.is_zero() {
            if y.is_zero() {
                return Self::ZERO;
            }
            let h = pi.mul_2exp(-1);
            return if y.neg { -h } else { h };
        }
        let a = (y / x).atan();
        if !x.neg {
            a
        } else if y.neg {
            a - pi
        } else {
            a + pi
        }
    }

    /// The arcsine, for `x` in `[−1, 1]`.
    pub fn asin(self) -> Self {
        if self.abs() > Self::ONE {
            return Self::NAN;
        }
        if self.abs() == Self::ONE {
            let h = Self::pi().mul_2exp(-1);
            return if self.neg { -h } else { h };
        }
        (self / ((Self::ONE - self) * (Self::ONE + self)).sqrt()).atan()
    }

    /// The arccosine, for `x` in `[−1, 1]`.
    pub fn acos(self) -> Self {
        if self.abs() > Self::ONE || self.is_nan() {
            return Self::NAN;
        }
        Self::pi().mul_2exp(-1) - self.asin()
    }

    /// The hyperbolic sine.
    pub fn sinh(self) -> Self {
        let em1 = self.exp_m1();
        // sinh x = (e^x − e^−x)/2 = em1 (1 + 1/(1 + em1)) / 2.
        (em1 + em1 / (Self::ONE + em1)).mul_2exp(-1)
    }

    /// The hyperbolic cosine.
    pub fn cosh(self) -> Self {
        let e = self.abs().exp();
        (e + Self::ONE / e).mul_2exp(-1)
    }

    /// The hyperbolic tangent.
    pub fn tanh(self) -> Self {
        if self.abs() > Self::from(64.0 * L as f64) {
            return if self.neg { -Self::ONE } else { Self::ONE };
        }
        // tanh x = em1(2x) / (em1(2x) + 2).
        let t = self.mul_2exp(1).exp_m1();
        t / (t + Self::from(2.0))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{F128, F256, F512};
    use std::f64::consts::{E, LN_2, PI};

    #[test]
    fn constants() {
        assert_eq!(F256::pi().to_f64(), PI);
        assert_eq!(F256::ln2().to_f64(), LN_2);
        assert_eq!(F256::e().to_f64(), E);
        // π to 60 digits.
        let pi =
            F256::parse("3.14159265358979323846264338327950288419716939937510582097494").unwrap();
        assert!(((F256::pi() - pi) / pi).abs().to_f64() < 1e-59);
        let ln2 =
            F512::parse("0.693147180559945309417232121458176568075500134360255254120680").unwrap();
        assert!(((F512::ln2() - ln2) / ln2).abs().to_f64() < 1e-59);
    }

    #[test]
    fn exp_ln_round_trip() {
        for &x in &[
            1e-30f64, 1e-5, 0.3, 1.0, 2.5, 10.0, 123.456, 700.0, -700.0, -1e-3,
        ] {
            let b = F512::from(x);
            let back = b.exp().ln();
            // ln(exp(x)) is ill-conditioned near 0; compare absolutely there.
            let err = ((back - b) / b.abs().max(F512::ONE)).abs().to_f64();
            assert!(err < 1e-145, "x={x} err={err}");
            assert_eq!(b.exp().to_f64(), x.exp(), "exp({x})");
        }
        assert_eq!(F256::from(1e-20).ln_1p().to_f64(), 1e-20);
        assert_eq!(F256::from(1e-20).exp_m1().to_f64(), 1e-20);
        assert_eq!(F256::from(2.0).ln().to_f64(), LN_2);
        assert_eq!(F256::from(1e300).ln().to_f64(), 1e300f64.ln());
    }

    #[test]
    fn sqrt_is_accurate() {
        for &x in &[2.0f64, 3.0, 0.5, 1e-300, 1e300, 12345.678] {
            let b = F512::from(x);
            let r = b.sqrt();
            let err = ((r * r - b) / b).abs().to_f64();
            assert!(err < 1e-150, "x={x} err={err}");
            assert_eq!(r.to_f64(), x.sqrt());
        }
        assert!(F128::from(-1.0).sqrt().is_nan());
    }

    #[test]
    fn trig() {
        for &x in &[0.1f64, 0.5, 1.0, 2.0, 3.0, 10.0, 100.0, -7.5, 1e6] {
            let b = F512::from(x);
            let (s, c) = b.sin_cos();
            let one = s * s + c * c;
            assert!((one - F512::ONE).abs().to_f64() < 1e-150, "x={x}");
            assert_eq!(s.to_f64(), x.sin(), "sin({x})");
            assert_eq!(c.to_f64(), x.cos(), "cos({x})");
        }
        for &x in &[0.1f64, 0.9, 1.0, 3.0, -50.0, 1e10] {
            let b = F512::from(x);
            let back = b.atan().tan();
            assert!(((back - b) / b).abs().to_f64() < 1e-140, "x={x}");
        }
        assert_eq!(F256::ONE.atan().to_f64(), PI / 4.0);
        let pi6 =
            F256::parse("0.523598775598298873077107230546583814032861566562517636829157").unwrap();
        assert!(((F256::from(0.5).asin() - pi6) / pi6).abs().to_f64() < 1e-59);
    }

    #[test]
    fn pow() {
        assert_eq!(F256::from(2.0).powi(10).to_f64(), 1024.0);
        assert_eq!(F256::from(2.0).powi(-2).to_f64(), 0.25);
        let r = F256::from(2.0).powf(F256::from(0.5));
        assert_eq!(r.to_f64(), std::f64::consts::SQRT_2);
        assert_eq!(F256::from(-2.0).powf(F256::from(3.0)).to_f64(), -8.0);
        assert!(F256::from(-2.0).powf(F256::from(0.5)).is_nan());
    }
}
