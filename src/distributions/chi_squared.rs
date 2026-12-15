//! The chi-squared distribution.

use super::{positive, Continuous, Gamma};
use crate::error::Result;
use crate::random::Rng;

/// The χ² distribution with `k` degrees of freedom: the sum of `k` squared
/// standard normal variables. It is `Gamma(k/2, scale 2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChiSquared {
    df: f64,
    gamma: Gamma,
}

impl ChiSquared {
    /// A χ² distribution with `df > 0` degrees of freedom (not necessarily
    /// an integer).
    pub fn new(df: f64) -> Result<Self> {
        let df = positive("df must be finite and > 0", df)?;
        Ok(Self {
            df,
            gamma: Gamma::new(df / 2.0, 2.0)?,
        })
    }

    /// The degrees of freedom.
    pub fn df(&self) -> f64 {
        self.df
    }
}

impl Continuous for ChiSquared {
    fn pdf(&self, x: f64) -> f64 {
        self.gamma.pdf(x)
    }
    fn ln_pdf(&self, x: f64) -> f64 {
        self.gamma.ln_pdf(x)
    }
    fn cdf(&self, x: f64) -> f64 {
        self.gamma.cdf(x)
    }
    fn sf(&self, x: f64) -> f64 {
        self.gamma.sf(x)
    }
    fn ppf(&self, p: f64) -> f64 {
        self.gamma.ppf(p)
    }
    fn isf(&self, q: f64) -> f64 {
        self.gamma.isf(q)
    }
    fn mean(&self) -> f64 {
        self.df
    }
    fn variance(&self) -> f64 {
        2.0 * self.df
    }
    fn skewness(&self) -> f64 {
        (8.0 / self.df).sqrt()
    }
    fn kurtosis(&self) -> f64 {
        12.0 / self.df
    }
    fn entropy(&self) -> f64 {
        self.gamma.entropy()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        self.gamma.sample(rng)
    }
}
