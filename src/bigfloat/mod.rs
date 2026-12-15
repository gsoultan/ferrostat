//! Arbitrary-precision binary floating point, in pure Rust.
//!
//! [`BigFloat<L>`] is a floating-point number whose significand has
//! `64 × L` bits (so `L = 8` gives 512 bits, about 154 decimal digits).
//! The precision is fixed at compile time, so a `BigFloat` is `Copy`, lives
//! on the stack and **never allocates**.
//!
//! Enable it with the `bigfloat` cargo feature:
//!
//! ```toml
//! ferrostat = { version = "0.1", features = ["bigfloat"] }
//! ```
//!
//! # Accuracy
//!
//! * `+`, `−`, `×`, `÷` and conversion from `f64`, integers and decimal
//!   strings are **correctly rounded** (round to nearest, ties to even).
//! * [`to_f64`](BigFloat::to_f64) is correctly rounded, subnormals included.
//! * `sqrt`, `exp`, `ln`, the trigonometric functions and constants are
//!   accurate to within a few units in the last place of the working
//!   precision, i.e. a relative error of about `2^(−64L + 4)`.
//! * The special functions in [`special`] lose a few more bits to
//!   argument-dependent conditioning, but at 512 bits they are still good
//!   to far more digits than any `f64` can hold, which makes them suitable
//!   as test oracles: rounding them to `f64` gives the correctly rounded
//!   result except in astronomically rare cases.
//!
//! # Example
//!
//! ```
//! use ferrostat::bigfloat::F256;
//!
//! let x = F256::from(2.0);
//! let r = x.sqrt();
//! assert_eq!(r.to_f64(), std::f64::consts::SQRT_2);
//! // Far beyond f64: 1e-30 is lost when added to 1 in f64, but not here.
//! let tiny = F256::parse("1e-30").unwrap();
//! assert_eq!(((F256::ONE + tiny) - F256::ONE).to_f64(), 1e-30);
//! ```
//!
//! Infinities and NaN are supported so that arithmetic is total: `x / 0`
//! is `±inf`, `0 / 0` and `ln(−1)` are NaN. No operation panics.

// The limb arithmetic below converts between u64, u128, i128 and i64 on
// purpose; every such cast is range-checked by construction.
#![allow(clippy::cast_possible_wrap)]

mod elementary;
mod fmt;
pub use fmt::ParseBigFloatError;
pub mod special;

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Largest supported number of limbs (2048 bits).
pub const MAX_LIMBS: usize = 32;
/// Scratch buffer size, large enough for a full product plus guard limbs.
const BUF: usize = 2 * MAX_LIMBS + 4;
/// Exponents beyond this magnitude overflow to infinity or underflow to 0.
const EXP_LIMIT: i64 = 1 << 60;

/// A 128-bit float (about 38 decimal digits).
pub type F128 = BigFloat<2>;
/// A 256-bit float (about 77 decimal digits).
pub type F256 = BigFloat<4>;
/// A 512-bit float (about 154 decimal digits).
pub type F512 = BigFloat<8>;
/// A 1024-bit float (about 308 decimal digits).
pub type F1024 = BigFloat<16>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Zero,
    Finite,
    Inf,
    Nan,
}

/// A binary floating-point number with a `64 × L`-bit significand.
///
/// The value is `±0.m × 2^exp` with the significand `m` in `[½, 1)`.
/// `L` must be between 2 and [`MAX_LIMBS`]; other values fail to compile.
#[derive(Clone, Copy)]
pub struct BigFloat<const L: usize> {
    class: Class,
    neg: bool,
    /// Binary exponent: the value is `mant / 2^(64L) × 2^exp`.
    exp: i64,
    /// Significand limbs, little-endian; the top bit of the last is set.
    mant: [u64; L],
}

impl<const L: usize> BigFloat<L> {
    const CHECK: () = assert!(L >= 2 && L <= MAX_LIMBS, "BigFloat needs 2..=32 limbs");

    /// Bits of precision in the significand.
    pub const PRECISION: u32 = 64 * L as u32;

    /// Zero.
    pub const ZERO: Self = Self {
        class: Class::Zero,
        neg: false,
        exp: 0,
        mant: [0; L],
    };
    /// One.
    pub const ONE: Self = Self::pow2(1);
    /// Positive infinity.
    pub const INFINITY: Self = Self {
        class: Class::Inf,
        neg: false,
        exp: 0,
        mant: [0; L],
    };
    /// Negative infinity.
    pub const NEG_INFINITY: Self = Self {
        class: Class::Inf,
        neg: true,
        exp: 0,
        mant: [0; L],
    };
    /// Not a number.
    pub const NAN: Self = Self {
        class: Class::Nan,
        neg: false,
        exp: 0,
        mant: [0; L],
    };

    /// `2^(e − 1)`.
    const fn pow2(e: i64) -> Self {
        let () = Self::CHECK;
        let mut mant = [0; L];
        mant[L - 1] = 1 << 63;
        Self {
            class: Class::Finite,
            neg: false,
            exp: e,
            mant,
        }
    }

    /// Exactly `2^k`.
    pub fn exp2i(k: i64) -> Self {
        Self::pow2(k.saturating_add(1)).checked_exp()
    }

    fn checked_exp(self) -> Self {
        if self.class != Class::Finite {
            return self;
        }
        if self.exp > EXP_LIMIT {
            return if self.neg {
                Self::NEG_INFINITY
            } else {
                Self::INFINITY
            };
        }
        if self.exp < -EXP_LIMIT {
            return Self::ZERO.with_sign(self.neg);
        }
        self
    }

    fn with_sign(mut self, neg: bool) -> Self {
        if self.class != Class::Nan {
            self.neg = neg;
        }
        self
    }

    /// Rounds the magnitude `buf × 2^(exp_top − 64·len)` (little-endian
    /// limbs) to `L` limbs, nearest-even, with `sticky` standing for any
    /// nonzero bits below `buf`.
    fn pack(neg: bool, exp_top: i64, buf: &[u64], sticky: bool) -> Self {
        let () = Self::CHECK;
        let Some(top) = buf.iter().rposition(|&w| w != 0) else {
            return Self::ZERO.with_sign(neg);
        };
        let len = buf.len();
        // Shift so that the top set bit lands at the top of tmp[top].
        let lz = buf[top].leading_zeros();
        let mut tmp = [0u64; BUF];
        let n = top + 1;
        if lz == 0 {
            tmp[..n].copy_from_slice(&buf[..n]);
        } else {
            for i in (0..n).rev() {
                let lo = if i > 0 { buf[i - 1] >> (64 - lz) } else { 0 };
                tmp[i] = (buf[i] << lz) | lo;
            }
        }
        let exp = exp_top - 64 * (len - n) as i64 - i64::from(lz);
        let mut mant = [0u64; L];
        let (round, rest) = if n >= L {
            mant.copy_from_slice(&tmp[n - L..n]);
            if n > L {
                let below = &tmp[..n - L];
                let r = below[n - L - 1] >> 63 == 1;
                let s = below[n - L - 1] << 1 != 0 || below[..n - L - 1].iter().any(|&w| w != 0);
                (r, s || sticky)
            } else {
                (false, sticky)
            }
        } else {
            mant[L - n..].copy_from_slice(&tmp[..n]);
            (false, sticky)
        };
        let mut out = Self {
            class: Class::Finite,
            neg,
            exp,
            mant,
        };
        if round && (rest || mant[0] & 1 == 1) {
            out.increment_ulp();
        }
        out.checked_exp()
    }

    /// Adds one unit in the last place to the magnitude.
    fn increment_ulp(&mut self) {
        for w in &mut self.mant {
            let (v, carry) = w.overflowing_add(1);
            *w = v;
            if !carry {
                return;
            }
        }
        // Carried out of the top: the significand was all ones.
        self.mant[L - 1] = 1 << 63;
        self.exp += 1;
    }

    /// Whether this is zero (of either sign).
    pub fn is_zero(&self) -> bool {
        self.class == Class::Zero
    }
    /// Whether this is NaN.
    pub fn is_nan(&self) -> bool {
        self.class == Class::Nan
    }
    /// Whether this is infinite.
    pub fn is_infinite(&self) -> bool {
        self.class == Class::Inf
    }
    /// Whether this is neither infinite nor NaN.
    pub fn is_finite(&self) -> bool {
        matches!(self.class, Class::Zero | Class::Finite)
    }
    /// Whether the sign bit is set (true for `−0` too).
    pub fn is_sign_negative(&self) -> bool {
        self.neg
    }

    /// The binary exponent `e` with `|x| = m × 2^e`, `m` in `[½, 1)`.
    /// `None` for zero, infinities and NaN.
    pub fn exponent(&self) -> Option<i64> {
        (self.class == Class::Finite).then_some(self.exp)
    }

    /// The absolute value.
    pub fn abs(self) -> Self {
        self.with_sign(false)
    }

    /// `x × 2^k`, exact unless it overflows or underflows.
    pub fn mul_2exp(mut self, k: i64) -> Self {
        if self.class == Class::Finite {
            self.exp = self.exp.saturating_add(k);
        }
        self.checked_exp()
    }

    /// Converts to `f64`, correctly rounded (nearest, ties to even).
    pub fn to_f64(&self) -> f64 {
        let sign = if self.neg { -1.0 } else { 1.0 };
        match self.class {
            Class::Nan => return f64::NAN,
            Class::Inf => return sign * f64::INFINITY,
            Class::Zero => return sign * 0.0,
            Class::Finite => {}
        }
        // Value = 1.f × 2^(exp − 1).
        let e = self.exp - 1;
        if e > 1023 {
            return sign * f64::INFINITY;
        }
        let top = self.mant[L - 1];
        let low_nonzero = self.mant[..L - 1].iter().any(|&w| w != 0);
        // Number of bits of `top` that fall below the f64 significand.
        let shift = if e >= -1022 { 11 } else { 11 + (-1022 - e) };
        if shift > 64 {
            // Below half the smallest subnormal (or exactly half of it, which
            // rounds to even, i.e. zero, unless more bits follow).
            let half = shift == 65 && (top << 1 != 0 || low_nonzero);
            let bits = u64::from(half);
            return sign * f64::from_bits(bits);
        }
        let kept = if shift == 64 { 0 } else { top >> shift };
        let round = (top >> (shift - 1)) & 1 == 1;
        let sticky = (shift > 1 && top << (65 - shift) != 0) || low_nonzero;
        let mut bits = if e >= -1022 {
            // Biased exponent in the top field, fraction below (hidden bit dropped).
            (((e + 1023) as u64) << 52) | (kept & ((1 << 52) - 1))
        } else {
            kept
        };
        if round && (sticky || bits & 1 == 1) {
            // A carry out of the fraction correctly bumps the exponent, up to
            // the bit pattern of infinity.
            bits += 1;
        }
        sign * f64::from_bits(bits)
    }

    /// Exact conversion from an `f64`.
    pub fn from_f64(x: f64) -> Self {
        if x.is_nan() {
            return Self::NAN;
        }
        if x.is_infinite() {
            return if x > 0.0 {
                Self::INFINITY
            } else {
                Self::NEG_INFINITY
            };
        }
        let neg = x.is_sign_negative();
        if x == 0.0 {
            return Self::ZERO.with_sign(neg);
        }
        let bits = x.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1 << 52) - 1);
        let (m, e) = if biased == 0 {
            (frac, -1074)
        } else {
            (frac | (1 << 52), biased - 1075)
        };
        // x = m × 2^e.
        Self::pack(neg, e + 64, &[m], false)
    }

    /// Exact conversion from an unsigned 128-bit integer when it fits in
    /// the precision (always, since `L >= 2`).
    pub fn from_u128(v: u128) -> Self {
        Self::pack(false, 128, &[v as u64, (v >> 64) as u64], false)
    }

    /// Exact conversion from a signed 128-bit integer.
    pub fn from_i128(v: i128) -> Self {
        Self::from_u128(v.unsigned_abs()).with_sign(v < 0)
    }

    fn cmp_mag(&self, other: &Self) -> Ordering {
        match (self.class, other.class) {
            (Class::Zero, Class::Zero) => Ordering::Equal,
            (Class::Zero, _) => Ordering::Less,
            (_, Class::Zero) => Ordering::Greater,
            (Class::Inf, Class::Inf) => Ordering::Equal,
            (Class::Inf, _) => Ordering::Greater,
            (_, Class::Inf) => Ordering::Less,
            _ => self
                .exp
                .cmp(&other.exp)
                .then_with(|| self.mant.iter().rev().cmp(other.mant.iter().rev())),
        }
    }

    fn add_signed(self, rhs: Self, rhs_neg: bool) -> Self {
        let rhs = rhs.with_sign(rhs_neg);
        match (self.class, rhs.class) {
            (Class::Nan, _) | (_, Class::Nan) => return Self::NAN,
            (Class::Inf, Class::Inf) => {
                return if self.neg == rhs.neg { self } else { Self::NAN };
            }
            (Class::Inf, _) => return self,
            (_, Class::Inf) => return rhs,
            (Class::Zero, Class::Zero) => return Self::ZERO.with_sign(self.neg && rhs.neg),
            (Class::Zero, _) => return rhs,
            (_, Class::Zero) => return self,
            _ => {}
        }
        // Order by magnitude: |a| >= |b|.
        let (a, b) = if self.cmp_mag(&rhs) == Ordering::Less {
            (rhs, self)
        } else {
            (self, rhs)
        };
        let shift = (a.exp - b.exp) as u64;
        // Frame: L + 2 limbs, `a` in the top L, two guard limbs below.
        let n = L + 2;
        let mut x = [0u64; BUF];
        x[2..n].copy_from_slice(&a.mant);
        let mut y = [0u64; BUF];
        let sticky;
        let total_bits = 64 * n as u64;
        if shift < total_bits {
            let limbs = (shift / 64) as usize;
            let bits = (shift % 64) as u32;
            // y = b.mant placed at limbs 2..n, then shifted right by `shift`.
            let mut src = [0u64; BUF];
            src[2..n].copy_from_slice(&b.mant);
            for i in 0..n {
                let j = i + limbs;
                let lo = if j < n { src[j] } else { 0 };
                let hi = if j + 1 < n { src[j + 1] } else { 0 };
                y[i] = if bits == 0 {
                    lo
                } else {
                    (lo >> bits) | (hi << (64 - bits))
                };
            }
            // Bits shifted out of the frame.
            let lost_limbs = limbs.min(n);
            sticky = src[..lost_limbs].iter().any(|&w| w != 0)
                || (bits != 0 && limbs < n && src[limbs] << (64 - bits) != 0);
        } else {
            sticky = true;
        }
        if a.neg == b.neg {
            let mut carry = 0u64;
            for i in 0..n {
                let (s1, c1) = x[i].overflowing_add(y[i]);
                let (s2, c2) = s1.overflowing_add(carry);
                x[i] = s2;
                carry = u64::from(c1) + u64::from(c2);
            }
            x[n] = carry;
            Self::pack(a.neg, a.exp + 64, &x[..n + 1], sticky)
        } else {
            // Subtract; a sticky remainder of b means the true difference is
            // slightly smaller, so borrow one unit at the bottom.
            let mut borrow = u64::from(sticky);
            for i in 0..n {
                let (d1, b1) = x[i].overflowing_sub(y[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                x[i] = d2;
                borrow = u64::from(b1) + u64::from(b2);
            }
            Self::pack(a.neg, a.exp, &x[..n], sticky)
        }
    }

    fn mul_impl(self, rhs: Self) -> Self {
        let neg = self.neg != rhs.neg;
        match (self.class, rhs.class) {
            (Class::Nan, _) | (_, Class::Nan) => return Self::NAN,
            (Class::Inf, Class::Zero) | (Class::Zero, Class::Inf) => return Self::NAN,
            (Class::Inf, _) | (_, Class::Inf) => return Self::INFINITY.with_sign(neg),
            (Class::Zero, _) | (_, Class::Zero) => return Self::ZERO.with_sign(neg),
            _ => {}
        }
        let mut p = [0u64; BUF];
        for i in 0..L {
            let mut carry: u128 = 0;
            let a = u128::from(self.mant[i]);
            for j in 0..L {
                let t = a * u128::from(rhs.mant[j]) + u128::from(p[i + j]) + carry;
                p[i + j] = t as u64;
                carry = t >> 64;
            }
            p[i + L] = carry as u64;
        }
        Self::pack(neg, self.exp + rhs.exp, &p[..2 * L], false)
    }

    fn div_impl(self, rhs: Self) -> Self {
        let neg = self.neg != rhs.neg;
        match (self.class, rhs.class) {
            (Class::Nan, _) | (_, Class::Nan) => return Self::NAN,
            (Class::Inf, Class::Inf) | (Class::Zero, Class::Zero) => return Self::NAN,
            (Class::Inf, _) | (_, Class::Zero) => return Self::INFINITY.with_sign(neg),
            (Class::Zero, _) | (_, Class::Inf) => return Self::ZERO.with_sign(neg),
            _ => {}
        }
        // Knuth's algorithm D. Dividend u = self.mant × 2^(64·(L+2)), with an
        // extra zero limb on top; divisor v = rhs.mant (already normalized).
        let g = L + 2;
        let m = g + L; // dividend limbs
        let mut u = [0u64; BUF];
        u[g..m].copy_from_slice(&self.mant);
        let v = &rhs.mant;
        let mut q = [0u64; BUF];
        let vt = u128::from(v[L - 1]);
        let vs = u128::from(v[L - 2]);
        for j in (0..=m - L).rev() {
            let num = (u128::from(u[j + L]) << 64) | u128::from(u[j + L - 1]);
            let mut qhat = num / vt;
            let mut rhat = num % vt;
            while qhat >> 64 != 0 || qhat * vs > ((rhat << 64) | u128::from(u[j + L - 2])) {
                qhat -= 1;
                rhat += vt;
                if rhat >> 64 != 0 {
                    break;
                }
            }
            // u[j..=j+L] −= qhat × v.
            let mut k: i128 = 0;
            for i in 0..L {
                let p = qhat * u128::from(v[i]);
                let t = i128::from(u[i + j]) - k - (p & u128::from(u64::MAX)) as i128;
                u[i + j] = t as u64;
                k = (p >> 64) as i128 - (t >> 64);
            }
            let t = i128::from(u[j + L]) - k;
            u[j + L] = t as u64;
            let mut qj = qhat as u64;
            if t < 0 {
                // Overshot by one: add v back.
                qj = qj.wrapping_sub(1);
                let mut carry: u128 = 0;
                for i in 0..L {
                    let s = u128::from(u[i + j]) + u128::from(v[i]) + carry;
                    u[i + j] = s as u64;
                    carry = s >> 64;
                }
                u[j + L] = u[j + L].wrapping_add(carry as u64);
            }
            q[j] = qj;
        }
        let qlen = m - L + 1;
        let sticky = u[..L].iter().any(|&w| w != 0);
        // self/rhs = q × 2^(−64g) × 2^(self.exp − rhs.exp).
        let exp_top = self.exp - rhs.exp - 64 * g as i64 + 64 * qlen as i64;
        Self::pack(neg, exp_top, &q[..qlen], sticky)
    }

    /// Multiplies by a small integer, correctly rounded.
    pub fn mul_u64(self, k: u64) -> Self {
        self * Self::from_u128(u128::from(k))
    }

    /// Divides by a small integer, correctly rounded.
    pub fn div_u64(self, k: u64) -> Self {
        if self.class != Class::Finite || k == 0 {
            return self / Self::from_u128(u128::from(k));
        }
        // Long division limb by limb, with two extra quotient limbs.
        let n = L + 2;
        let mut q = [0u64; BUF];
        let mut rem: u128 = 0;
        let d = u128::from(k);
        for i in (0..n).rev() {
            let limb = if i >= 2 { self.mant[i - 2] } else { 0 };
            let cur = (rem << 64) | u128::from(limb);
            q[i] = (cur / d) as u64;
            rem = cur % d;
        }
        Self::pack(self.neg, self.exp, &q[..n], rem != 0)
    }

    /// The largest integer not greater than `self`.
    pub fn floor(self) -> Self {
        let t = self.trunc();
        if self.neg && t != self {
            t - Self::ONE
        } else {
            t
        }
    }

    /// The integer part, rounding toward zero.
    pub fn trunc(mut self) -> Self {
        if self.class != Class::Finite {
            return self;
        }
        if self.exp <= 0 {
            return Self::ZERO.with_sign(self.neg);
        }
        let int_bits = self.exp as u64;
        if int_bits >= 64 * L as u64 {
            return self;
        }
        let frac_bits = 64 * L as u64 - int_bits;
        for (i, w) in self.mant.iter_mut().enumerate() {
            let lo = 64 * i as u64;
            if lo + 64 <= frac_bits {
                *w = 0;
            } else if lo < frac_bits {
                let k = frac_bits - lo;
                *w &= !((1u64 << k) - 1);
            }
        }
        self
    }

    /// The nearest integer, ties away from zero.
    pub fn round(self) -> Self {
        let half = Self::pow2(0);
        if self.neg {
            -((-self) + half).floor()
        } else {
            (self + half).floor()
        }
    }

    /// The square of `self`.
    pub fn square(self) -> Self {
        self * self
    }

    /// The smaller of two values (NaN if either is).
    pub fn min(self, other: Self) -> Self {
        if self.is_nan() || other.is_nan() {
            Self::NAN
        } else if other < self {
            other
        } else {
            self
        }
    }

    /// The larger of two values (NaN if either is).
    pub fn max(self, other: Self) -> Self {
        if self.is_nan() || other.is_nan() {
            Self::NAN
        } else if other > self {
            other
        } else {
            self
        }
    }

    /// Converts to a different precision, correctly rounded.
    pub fn convert<const M: usize>(&self) -> BigFloat<M> {
        match self.class {
            Class::Nan => BigFloat::<M>::NAN,
            Class::Inf => BigFloat::<M>::INFINITY.with_sign(self.neg),
            Class::Zero => BigFloat::<M>::ZERO.with_sign(self.neg),
            Class::Finite => BigFloat::<M>::pack(self.neg, self.exp, &self.mant, false),
        }
    }

    /// One unit in the last place of `self`'s precision, relative to `|self|`:
    /// `2^(exp − 64L)`. Zero for non-finite or zero values.
    pub fn ulp(&self) -> Self {
        if self.class != Class::Finite {
            return Self::ZERO;
        }
        Self::exp2i(self.exp - 64 * L as i64)
    }
}

impl<const L: usize> Default for BigFloat<L> {
    fn default() -> Self {
        Self::ZERO
    }
}

impl<const L: usize> PartialEq for BigFloat<L> {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl<const L: usize> PartialOrd for BigFloat<L> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }
        if self.is_zero() && other.is_zero() {
            return Some(Ordering::Equal);
        }
        let neg_a = self.neg && !self.is_zero();
        let neg_b = other.neg && !other.is_zero();
        Some(match (neg_a, neg_b) {
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
            (false, false) => self.cmp_mag(other),
            (true, true) => other.cmp_mag(self),
        })
    }
}

impl<const L: usize> Neg for BigFloat<L> {
    type Output = Self;
    fn neg(self) -> Self {
        let n = !self.neg;
        self.with_sign(n)
    }
}

impl<const L: usize> Add for BigFloat<L> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let n = rhs.neg;
        self.add_signed(rhs, n)
    }
}

impl<const L: usize> Sub for BigFloat<L> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        let n = !rhs.neg;
        self.add_signed(rhs, n)
    }
}

impl<const L: usize> Mul for BigFloat<L> {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        self.mul_impl(rhs)
    }
}

impl<const L: usize> Div for BigFloat<L> {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.div_impl(rhs)
    }
}

macro_rules! assign_ops {
    ($($tr:ident $m:ident $op:tt),*) => {$(
        impl<const L: usize> $tr for BigFloat<L> {
            fn $m(&mut self, rhs: Self) {
                *self = *self $op rhs;
            }
        }
    )*};
}
assign_ops!(AddAssign add_assign +, SubAssign sub_assign -, MulAssign mul_assign *, DivAssign div_assign /);

macro_rules! mixed_f64_ops {
    ($($tr:ident $m:ident),*) => {$(
        impl<const L: usize> $tr<f64> for BigFloat<L> {
            type Output = Self;
            fn $m(self, rhs: f64) -> Self {
                $tr::$m(self, Self::from_f64(rhs))
            }
        }
        impl<const L: usize> $tr<BigFloat<L>> for f64 {
            type Output = BigFloat<L>;
            fn $m(self, rhs: BigFloat<L>) -> BigFloat<L> {
                $tr::$m(BigFloat::<L>::from_f64(self), rhs)
            }
        }
    )*};
}
mixed_f64_ops!(Add add, Sub sub, Mul mul, Div div);

impl<const L: usize> From<f64> for BigFloat<L> {
    fn from(x: f64) -> Self {
        Self::from_f64(x)
    }
}

impl<const L: usize> From<f32> for BigFloat<L> {
    fn from(x: f32) -> Self {
        Self::from_f64(f64::from(x))
    }
}

macro_rules! from_ints {
    ($($t:ty),*) => {$(
        impl<const L: usize> From<$t> for BigFloat<L> {
            fn from(v: $t) -> Self {
                Self::from_i128(i128::from(v))
            }
        }
    )*};
}
from_ints!(i8, i16, i32, i64, u8, u16, u32, u64);

impl<const L: usize> From<u128> for BigFloat<L> {
    fn from(v: u128) -> Self {
        Self::from_u128(v)
    }
}

impl<const L: usize> From<i128> for BigFloat<L> {
    fn from(v: i128) -> Self {
        Self::from_i128(v)
    }
}

impl<const L: usize> From<BigFloat<L>> for f64 {
    fn from(x: BigFloat<L>) -> f64 {
        x.to_f64()
    }
}

impl<const L: usize> std::iter::Sum for BigFloat<L> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |a, b| a + b)
    }
}

impl<const L: usize> std::iter::Product for BigFloat<L> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, |a, b| a * b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type F = F256;

    #[test]
    fn f64_round_trip() {
        for &x in &[
            0.0,
            -0.0,
            1.0,
            -2.5,
            0.1,
            1e300,
            -1e-300,
            f64::MIN_POSITIVE,
            5e-324,
            f64::MAX,
            123456.789,
        ] {
            let b = F::from(x);
            assert_eq!(b.to_f64().to_bits(), x.to_bits(), "{x}");
        }
        assert!(F::from(f64::NAN).to_f64().is_nan());
        assert_eq!(F::from(f64::INFINITY).to_f64(), f64::INFINITY);
    }

    #[test]
    fn exact_arithmetic_matches_f64_when_exact() {
        let a = F::from(3.0);
        let b = F::from(0.5);
        assert_eq!((a + b).to_f64(), 3.5);
        assert_eq!((a - b).to_f64(), 2.5);
        assert_eq!((b - a).to_f64(), -2.5);
        assert_eq!((a * b).to_f64(), 1.5);
        assert_eq!((a / b).to_f64(), 6.0);
        assert!((a - a).is_zero());
    }

    #[test]
    fn rounding_to_f64_is_correct() {
        // 0.1 + 0.2 in high precision rounds to 0.30000000000000004 because
        // the inputs are the binary values, but 1/3 rounds correctly.
        let third = F::ONE / F::from(3.0);
        assert_eq!(third.to_f64(), 1.0 / 3.0);
        let seventh = F::from(2.0) / F::from(7.0);
        assert_eq!(seventh.to_f64(), 2.0 / 7.0);
        // Halfway cases between f64 neighbours round to even.
        let one = F::ONE;
        let half_ulp = F::exp2i(-53);
        assert_eq!((one + half_ulp).to_f64(), 1.0);
        assert_eq!(
            (one + half_ulp + F::exp2i(-200)).to_f64(),
            1.0 + f64::EPSILON
        );
        // Subnormal rounding.
        let tiny = F::from(5e-324) * F::from(0.75);
        assert_eq!(tiny.to_f64(), 5e-324);
        let tinier = F::from(5e-324) * F::from(0.5);
        assert_eq!(tinier.to_f64(), 0.0);
        assert_eq!(F::from(f64::MAX).mul_u64(2).to_f64(), f64::INFINITY);
    }

    #[test]
    fn cancellation_is_exact() {
        let big = F::from(1e16);
        let s = big + F::ONE - big;
        assert_eq!(s.to_f64(), 1.0);
        let x = F::exp2i(100) + F::exp2i(-100);
        assert_eq!((x - F::exp2i(100)).to_f64(), 2f64.powi(-100));
    }

    #[test]
    fn division_is_consistent_with_multiplication() {
        let mut x = F::from(1.2345);
        for k in 1..200u64 {
            let y = F::from(k as f64 * 0.37 + 0.11);
            let q = x / y;
            let back = q * y;
            let err = ((back - x) / x).abs().to_f64();
            assert!(err < 1e-70, "k={k} err={err}");
            x += F::from(0.013);
        }
        assert_eq!((F::from(10.0).div_u64(4)).to_f64(), 2.5);
        assert_eq!((F::from(1.0).div_u64(3)).to_f64(), 1.0 / 3.0);
    }

    #[test]
    fn specials_propagate() {
        assert!((F::ONE / F::ZERO).is_infinite());
        assert!((F::ZERO / F::ZERO).is_nan());
        assert!((F::INFINITY - F::INFINITY).is_nan());
        assert!(F::NAN != F::NAN);
        assert!(F::from(-1.0) < F::from(0.5));
        assert!(F::from(-1.0) < F::from(-0.5));
    }

    #[test]
    fn floor_trunc_round() {
        assert_eq!(F::from(2.75).floor().to_f64(), 2.0);
        assert_eq!(F::from(-2.25).floor().to_f64(), -3.0);
        assert_eq!(F::from(-2.75).trunc().to_f64(), -2.0);
        assert_eq!(F::from(2.5).round().to_f64(), 3.0);
        assert_eq!(F::from(0.25).floor().to_f64(), 0.0);
        assert_eq!(F::from(1e30).floor().to_f64(), 1e30);
    }

    #[test]
    fn precision_conversion() {
        let x = F512::ONE / F512::from(3.0);
        let y: F128 = x.convert();
        assert_eq!(y.to_f64(), 1.0 / 3.0);
        let z: F512 = y.convert();
        assert!(((z - x) / x).abs().to_f64() < 1e-37);
    }
}
