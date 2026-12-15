//! The beta distribution.

use super::{beta_inc_pair, data_len, is_prob, positive, trigamma, Continuous};
use crate::error::{invalid, Result, StatError};
use crate::random::Rng;
use crate::special::{beta_inc_inv, digamma, ln_beta};

/// The beta distribution on `[0, 1]` with shape parameters `a` and `b`,
/// density `x^(a−1) (1−x)^(b−1) / B(a, b)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beta {
    a: f64,
    b: f64,
    ln_b: f64,
}

impl Beta {
    /// A beta distribution with shapes `a > 0` and `b > 0`.
    pub fn new(a: f64, b: f64) -> Result<Self> {
        let (a, b) = (
            positive("a must be finite and > 0", a)?,
            positive("b must be finite and > 0", b)?,
        );
        Ok(Self {
            a,
            b,
            ln_b: ln_beta(a, b)?,
        })
    }

    /// The first shape parameter `a` (often α).
    pub fn a(&self) -> f64 {
        self.a
    }

    /// The second shape parameter `b` (often β).
    pub fn b(&self) -> f64 {
        self.b
    }

    /// The maximum-likelihood fit on `[0, 1]` (SciPy's
    /// `beta.fit(data, floc=0, fscale=1)`): method-of-moments start, then
    /// Newton's method. Data must lie strictly inside `(0, 1)` and not be
    /// all equal.
    pub fn fit(data: &[f64]) -> Result<Self> {
        let n = data_len(data)?;
        if data.iter().any(|&x| !(x > 0.0 && x < 1.0)) {
            return Err(invalid("beta fit needs data strictly inside (0, 1)"));
        }
        let mean = data.iter().sum::<f64>() / n;
        let var = data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        if !(var > 0.0) {
            return Err(invalid("beta fit needs data that are not all equal"));
        }
        let g1 = data.iter().map(|x| x.ln()).sum::<f64>() / n;
        let g2 = data.iter().map(|x| (-x).ln_1p()).sum::<f64>() / n;
        let common = (mean * (1.0 - mean) / var - 1.0).max(1e-3);
        let (mut a, mut b) = (mean * common, (1.0 - mean) * common);
        for _ in 0..200 {
            let dab = digamma(a + b);
            let f1 = digamma(a) - dab - g1;
            let f2 = digamma(b) - dab - g2;
            let tab = trigamma(a + b);
            let (j11, j22, j12) = (trigamma(a) - tab, trigamma(b) - tab, -tab);
            let det = j11 * j22 - j12 * j12;
            let da = (j22 * f1 - j12 * f2) / det;
            let db = (j11 * f2 - j12 * f1) / det;
            // Halve the step until both shapes stay positive.
            let mut t = 1.0;
            while a - t * da <= 0.0 || b - t * db <= 0.0 {
                t /= 2.0;
            }
            let (na, nb) = (a - t * da, b - t * db);
            if (na - a).abs() <= 1e-14 * a && (nb - b).abs() <= 1e-14 * b {
                return Self::new(na, nb);
            }
            a = na;
            b = nb;
        }
        Err(StatError::NoConvergence {
            algorithm: "beta maximum-likelihood fit",
            iterations: 200,
        })
    }
}

impl Continuous for Beta {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if !(0.0..=1.0).contains(&x) {
            return 0.0;
        }
        if x == 0.0 || x == 1.0 {
            let shape = if x == 0.0 { self.a } else { self.b };
            return if shape < 1.0 {
                f64::INFINITY
            } else if shape == 1.0 {
                (-self.ln_b).exp()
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
        if !(0.0..=1.0).contains(&x) {
            return f64::NEG_INFINITY;
        }
        if x == 0.0 || x == 1.0 {
            return self.pdf(x).ln();
        }
        (self.a - 1.0) * x.ln() + (self.b - 1.0) * (-x).ln_1p() - self.ln_b
    }
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let x = x.clamp(0.0, 1.0);
        beta_inc_pair(self.a, self.b, x, 1.0 - x).0
    }
    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let x = x.clamp(0.0, 1.0);
        beta_inc_pair(self.a, self.b, x, 1.0 - x).1
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        if p > 0.5 {
            // Solve the smaller tail, where the inverse is most accurate.
            return self.isf(1.0 - p);
        }
        beta_inc_inv(self.a, self.b, p).unwrap_or(f64::NAN)
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        if q > 0.5 {
            return beta_inc_inv(self.a, self.b, 1.0 - q).unwrap_or(f64::NAN);
        }
        1.0 - beta_inc_inv(self.b, self.a, q).unwrap_or(f64::NAN)
    }
    fn mean(&self) -> f64 {
        self.a / (self.a + self.b)
    }
    fn variance(&self) -> f64 {
        let s = self.a + self.b;
        self.a * self.b / (s * s * (s + 1.0))
    }
    fn skewness(&self) -> f64 {
        let (a, b) = (self.a, self.b);
        2.0 * (b - a) * (a + b + 1.0).sqrt() / ((a + b + 2.0) * (a * b).sqrt())
    }
    fn kurtosis(&self) -> f64 {
        let (a, b) = (self.a, self.b);
        6.0 * ((a - b).powi(2) * (a + b + 1.0) - a * b * (a + b + 2.0))
            / (a * b * (a + b + 2.0) * (a + b + 3.0))
    }
    fn entropy(&self) -> f64 {
        let (a, b) = (self.a, self.b);
        self.ln_b - (a - 1.0) * digamma(a) - (b - 1.0) * digamma(b) + (a + b - 2.0) * digamma(a + b)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        rng.beta(self.a, self.b).unwrap_or(f64::NAN)
    }
}
