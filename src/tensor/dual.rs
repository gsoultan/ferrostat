//! Dual numbers: a value and its derivative along one direction, for
//! forward-mode differentiation through the tape ([`jvp`](super::jvp),
//! [`hessian`](super::hessian)).
//!
//! `Dual<F>` is a [`Float`], so a `Tape<Dual<F>>` runs every operation
//! with tangents carried along: forward mode on its values, and forward
//! over reverse mode on its gradients (Hessian-vector products). The
//! operations that compute through `f64` internally (linear algebra,
//! Fourier transforms, `cumsum`, `logcumsumexp`, `var`, `fmod`,
//! `digamma`, batch norm and the samplers) return an error on duals
//! instead of dropping the tangent.

use super::Float;
use std::iter::Sum;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// `re + du·ε` with `ε² = 0`: a value and its tangent.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dual<F: Float = f64> {
    /// The value.
    pub re: F,
    /// The tangent (directional derivative).
    pub du: F,
}

impl<F: Float> Dual<F> {
    /// A value with tangent `du`.
    pub fn new(re: F, du: F) -> Self {
        Dual { re, du }
    }

    /// A constant: tangent zero.
    pub fn constant(re: F) -> Self {
        Dual { re, du: F::ZERO }
    }

    fn chain(self, re: F, d: F) -> Self {
        Dual {
            re,
            du: self.du * d,
        }
    }
}

impl<F: Float> PartialOrd for Dual<F> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.re.partial_cmp(&other.re)
    }
}

impl<F: Float> Add for Dual<F> {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Dual {
            re: self.re + o.re,
            du: self.du + o.du,
        }
    }
}

impl<F: Float> Sub for Dual<F> {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Dual {
            re: self.re - o.re,
            du: self.du - o.du,
        }
    }
}

impl<F: Float> Mul for Dual<F> {
    type Output = Self;
    #[inline]
    fn mul(self, o: Self) -> Self {
        Dual {
            re: self.re * o.re,
            du: self.du * o.re + self.re * o.du,
        }
    }
}

impl<F: Float> Div for Dual<F> {
    type Output = Self;
    #[inline]
    fn div(self, o: Self) -> Self {
        let q = self.re / o.re;
        Dual {
            re: q,
            du: (self.du - q * o.du) / o.re,
        }
    }
}

impl<F: Float> Neg for Dual<F> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Dual {
            re: -self.re,
            du: -self.du,
        }
    }
}

macro_rules! assign {
    ($tr:ident, $f:ident, $op:tt) => {
        impl<F: Float> $tr for Dual<F> {
            #[inline]
            fn $f(&mut self, o: Self) {
                *self = *self $op o;
            }
        }
    };
}
assign!(AddAssign, add_assign, +);
assign!(SubAssign, sub_assign, -);
assign!(MulAssign, mul_assign, *);
assign!(DivAssign, div_assign, /);

impl<F: Float> Sum for Dual<F> {
    fn sum<I: Iterator<Item = Self>>(it: I) -> Self {
        it.fold(Self::default(), |a, b| a + b)
    }
}

impl<F: Float> Float for Dual<F> {
    const ZERO: Self = Dual {
        re: F::ZERO,
        du: F::ZERO,
    };
    const ONE: Self = Dual {
        re: F::ONE,
        du: F::ZERO,
    };
    const NEG_INFINITY: Self = Dual {
        re: F::NEG_INFINITY,
        du: F::ZERO,
    };
    const EPSILON: Self = Dual {
        re: F::EPSILON,
        du: F::ZERO,
    };
    const MIN_POSITIVE: Self = Dual {
        re: F::MIN_POSITIVE,
        du: F::ZERO,
    };
    const DUAL: bool = true;

    fn from_f64(v: f64) -> Self {
        Self::constant(F::from_f64(v))
    }
    /// The value alone: the tangent is dropped.
    fn to_f64(self) -> f64 {
        self.re.to_f64()
    }
    fn lift(self, f: fn(f64) -> f64, df: fn(f64) -> f64) -> Self {
        let x = self.re.to_f64();
        self.chain(F::from_f64(f(x)), F::from_f64(df(x)))
    }
    fn exp(self) -> Self {
        let e = self.re.exp();
        self.chain(e, e)
    }
    fn exp_m1(self) -> Self {
        self.chain(self.re.exp_m1(), self.re.exp())
    }
    fn ln(self) -> Self {
        self.chain(self.re.ln(), F::ONE / self.re)
    }
    fn ln_1p(self) -> Self {
        self.chain(self.re.ln_1p(), F::ONE / (F::ONE + self.re))
    }
    fn sqrt(self) -> Self {
        let s = self.re.sqrt();
        self.chain(s, F::from_f64(0.5) / s)
    }
    fn tanh(self) -> Self {
        let t = self.re.tanh();
        self.chain(t, F::ONE - t * t)
    }
    fn sin(self) -> Self {
        self.chain(self.re.sin(), self.re.cos())
    }
    fn cos(self) -> Self {
        self.chain(self.re.cos(), -self.re.sin())
    }
    /// The tangent at 0 is 0, as the tape's `abs` gradient.
    fn abs(self) -> Self {
        if self.re < F::ZERO {
            -self
        } else if self.re > F::ZERO {
            self
        } else {
            Dual {
                re: self.re.abs(),
                du: F::ZERO,
            }
        }
    }
    fn powf(self, y: Self) -> Self {
        let r = self.re.powf(y.re);
        // d(xʸ) = y·xʸ⁻¹·dx + xʸ·ln x·dy; each term only when its
        // tangent is not zero, so a constant exponent of a negative base
        // stays finite.
        let mut du = F::ZERO;
        if self.du != F::ZERO {
            du += self.du * y.re * self.re.powf(y.re - F::ONE);
        }
        if y.du != F::ZERO {
            du += y.du * r * self.re.ln();
        }
        Dual { re: r, du }
    }
    fn max(self, other: Self) -> Self {
        if self.re.is_nan() || other.re > self.re {
            other
        } else {
            self
        }
    }
    fn min(self, other: Self) -> Self {
        if self.re.is_nan() || other.re < self.re {
            other
        } else {
            self
        }
    }
    fn is_nan(self) -> bool {
        self.re.is_nan()
    }
    fn is_finite(self) -> bool {
        self.re.is_finite()
    }
    fn erf(self) -> Self {
        let x = self.re;
        let d = F::from_f64(std::f64::consts::FRAC_2_SQRT_PI) * (-(x * x)).exp();
        self.chain(x.erf(), d)
    }
}
