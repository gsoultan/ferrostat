//! The log-normal distribution.

use super::{data_len, Continuous, Normal};
use crate::error::{invalid, Result};
use crate::random::Rng;

/// The log-normal distribution: `X = e^Y` with `Y ~ N(μ, σ²)`. The
/// parameters are those of `Y`, as in NumPy's `lognormal(mean, sigma)`;
/// SciPy's `lognorm(s=σ, scale=e^μ)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogNormal {
    log: Normal,
}

impl LogNormal {
    /// A log-normal distribution whose logarithm has mean `mu` and standard
    /// deviation `sigma > 0`.
    pub fn new(mu: f64, sigma: f64) -> Result<Self> {
        Ok(Self {
            log: Normal::new(mu, sigma)?,
        })
    }

    /// μ, the mean of `ln X`.
    pub fn mu(&self) -> f64 {
        self.log.mu()
    }

    /// σ, the standard deviation of `ln X`.
    pub fn sigma(&self) -> f64 {
        self.log.sigma()
    }

    /// The maximum-likelihood fit (SciPy's `lognorm.fit(data, floc=0)`):
    /// the mean and population standard deviation of `ln x`. Data must be
    /// positive and not all equal.
    pub fn fit(data: &[f64]) -> Result<Self> {
        data_len(data)?;
        if data.iter().any(|&x| !(x > 0.0)) {
            return Err(invalid("log-normal fit needs positive data"));
        }
        let logs: Vec<f64> = data.iter().map(|x| x.ln()).collect();
        Ok(Self {
            log: Normal::fit(&logs)?,
        })
    }
}

impl Continuous for LogNormal {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            0.0
        } else {
            self.log.pdf(x.ln()) / x
        }
    }
    fn ln_pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            f64::NEG_INFINITY
        } else {
            self.log.ln_pdf(x.ln()) - x.ln()
        }
    }
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            0.0
        } else {
            self.log.cdf(x.ln())
        }
    }
    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if x <= 0.0 {
            1.0
        } else {
            self.log.sf(x.ln())
        }
    }
    fn ppf(&self, p: f64) -> f64 {
        self.log.ppf(p).exp()
    }
    fn isf(&self, q: f64) -> f64 {
        self.log.isf(q).exp()
    }
    fn mean(&self) -> f64 {
        let s = self.sigma();
        (self.mu() + 0.5 * s * s).exp()
    }
    fn variance(&self) -> f64 {
        let s2 = self.sigma() * self.sigma();
        s2.exp_m1() * (2.0 * self.mu() + s2).exp()
    }
    fn median(&self) -> f64 {
        self.mu().exp()
    }
    fn skewness(&self) -> f64 {
        let s2 = self.sigma() * self.sigma();
        (s2.exp() + 2.0) * s2.exp_m1().sqrt()
    }
    fn kurtosis(&self) -> f64 {
        let s2 = self.sigma() * self.sigma();
        (4.0 * s2).exp() + 2.0 * (3.0 * s2).exp() + 3.0 * (2.0 * s2).exp() - 6.0
    }
    fn entropy(&self) -> f64 {
        self.log.entropy() + self.mu()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        self.log.sample(rng).exp()
    }
}
