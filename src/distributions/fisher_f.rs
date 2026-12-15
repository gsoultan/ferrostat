//! The F distribution.

use super::{beta_inc_pair, is_prob, positive, Continuous};
use crate::error::Result;
use crate::random::Rng;
use crate::special::{beta_inc_inv, digamma, ln_beta, ln_gamma};

/// Snedecor's F distribution with `d1` and `d2` degrees of freedom: the
/// ratio of two independent χ² variables, each divided by its degrees of
/// freedom. Used by ANOVA and variance-ratio tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FisherF {
    d1: f64,
    d2: f64,
    ln_b: f64,
}

impl FisherF {
    /// An F distribution with `d1 > 0` and `d2 > 0` degrees of freedom.
    pub fn new(d1: f64, d2: f64) -> Result<Self> {
        let (d1, d2) = (
            positive("d1 must be finite and > 0", d1)?,
            positive("d2 must be finite and > 0", d2)?,
        );
        Ok(Self {
            d1,
            d2,
            ln_b: ln_beta(d1 / 2.0, d2 / 2.0)?,
        })
    }

    /// The numerator degrees of freedom.
    pub fn d1(&self) -> f64 {
        self.d1
    }

    /// The denominator degrees of freedom.
    pub fn d2(&self) -> f64 {
        self.d2
    }
}

impl FisherF {
    /// `(cdf, sf)` at `x`.
    fn tails(&self, x: f64) -> (f64, f64) {
        if x.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if x <= 0.0 {
            return (0.0, 1.0);
        }
        if x.is_infinite() {
            return (1.0, 0.0);
        }
        let (d1, d2) = (self.d1, self.d2);
        let dx = d1 * x;
        beta_inc_pair(d1 / 2.0, d2 / 2.0, dx / (dx + d2), d2 / (dx + d2))
    }
}

impl Continuous for FisherF {
    fn pdf(&self, x: f64) -> f64 {
        if x == 0.0 {
            return if self.d1 < 2.0 {
                f64::INFINITY
            } else if self.d1 == 2.0 {
                1.0
            } else {
                0.0
            };
        }
        self.ln_pdf(x).exp()
    }
    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 {
            return self.pdf(0.0).ln();
        }
        let (d1, d2) = (self.d1, self.d2);
        0.5 * d1 * (d1 / d2).ln() + (0.5 * d1 - 1.0) * x.ln()
            - 0.5 * (d1 + d2) * (d1 * x / d2).ln_1p()
            - self.ln_b
    }
    fn cdf(&self, x: f64) -> f64 {
        self.tails(x).0
    }
    fn sf(&self, x: f64) -> f64 {
        self.tails(x).1
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        if p > 0.5 {
            // 1 − y would lose digits; solve the upper tail instead.
            return self.isf(1.0 - p);
        }
        let y = beta_inc_inv(self.d1 / 2.0, self.d2 / 2.0, p).unwrap_or(f64::NAN);
        self.d2 * y / (self.d1 * (1.0 - y))
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        if q > 0.5 {
            return self.ppf(1.0 - q);
        }
        // z = d2 / (d2 + d1 x) solves I_z(d2/2, d1/2) = q.
        let z = beta_inc_inv(self.d2 / 2.0, self.d1 / 2.0, q).unwrap_or(f64::NAN);
        self.d2 * (1.0 - z) / (self.d1 * z)
    }
    fn mean(&self) -> f64 {
        let d2 = self.d2;
        if d2 > 2.0 {
            d2 / (d2 - 2.0)
        } else {
            f64::INFINITY
        }
    }
    fn variance(&self) -> f64 {
        let (d1, d2) = (self.d1, self.d2);
        if d2 > 4.0 {
            2.0 * d2 * d2 * (d1 + d2 - 2.0) / (d1 * (d2 - 2.0).powi(2) * (d2 - 4.0))
        } else {
            f64::INFINITY
        }
    }
    fn skewness(&self) -> f64 {
        let (d1, d2) = (self.d1, self.d2);
        if d2 > 6.0 {
            (2.0 * d1 + d2 - 2.0) * (8.0 * (d2 - 4.0)).sqrt()
                / ((d2 - 6.0) * (d1 * (d1 + d2 - 2.0)).sqrt())
        } else {
            f64::NAN
        }
    }
    fn kurtosis(&self) -> f64 {
        let (d1, d2) = (self.d1, self.d2);
        if d2 > 8.0 {
            12.0 * (d1 * (5.0 * d2 - 22.0) * (d1 + d2 - 2.0) + (d2 - 4.0) * (d2 - 2.0).powi(2))
                / (d1 * (d2 - 6.0) * (d2 - 8.0) * (d1 + d2 - 2.0))
        } else {
            f64::NAN
        }
    }
    fn entropy(&self) -> f64 {
        let (h1, h2) = (self.d1 / 2.0, self.d2 / 2.0);
        ln_gamma(h1) + ln_gamma(h2) - ln_gamma(h1 + h2) + (1.0 - h1) * digamma(h1)
            - (1.0 + h2) * digamma(h2)
            + (h1 + h2) * digamma(h1 + h2)
            + (self.d2 / self.d1).ln()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        let x1 = 2.0 * rng.standard_gamma(self.d1 / 2.0).unwrap_or(f64::NAN);
        let x2 = 2.0 * rng.standard_gamma(self.d2 / 2.0).unwrap_or(f64::NAN);
        (x1 / self.d1) / (x2 / self.d2)
    }
}
