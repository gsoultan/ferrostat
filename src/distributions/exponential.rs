//! The exponential distribution.

use super::{data_len, is_prob, positive, Continuous};
use crate::error::{invalid, Result};
use crate::random::Rng;

/// The exponential distribution with rate `λ` (mean `1/λ`), density
/// `λ e^(−λx)` on `x >= 0`. SciPy's `expon(scale=1/λ)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Exponential {
    rate: f64,
}

impl Exponential {
    /// An exponential distribution with `rate > 0`.
    pub fn new(rate: f64) -> Result<Self> {
        Ok(Self {
            rate: positive("rate must be finite and > 0", rate)?,
        })
    }

    /// The rate `λ`.
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// The maximum-likelihood fit `λ = 1 / mean` (SciPy's
    /// `expon.fit(data, floc=0)`). Data must be non-negative with a
    /// positive mean.
    pub fn fit(data: &[f64]) -> Result<Self> {
        let n = data_len(data)?;
        if data.iter().any(|&x| !(x >= 0.0)) {
            return Err(invalid("exponential fit needs non-negative data"));
        }
        Self::new(n / data.iter().sum::<f64>())
    }
}

impl Continuous for Exponential {
    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x < 0.0 {
            f64::NEG_INFINITY
        } else {
            self.rate.ln() - self.rate * x
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            0.0
        } else {
            -(-self.rate * x).exp_m1()
        }
    }
    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            1.0
        } else {
            (-self.rate * x).exp()
        }
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        -(-p).ln_1p() / self.rate
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        -q.ln() / self.rate
    }
    fn mean(&self) -> f64 {
        1.0 / self.rate
    }
    fn variance(&self) -> f64 {
        1.0 / (self.rate * self.rate)
    }
    fn skewness(&self) -> f64 {
        2.0
    }
    fn kurtosis(&self) -> f64 {
        6.0
    }
    fn entropy(&self) -> f64 {
        1.0 - self.rate.ln()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        rng.standard_exponential() / self.rate
    }
}
