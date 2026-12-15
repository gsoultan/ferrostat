//! Student's t distribution.

use std::f64::consts::PI;

use super::{beta_inc_pair, is_prob, positive, Continuous};
use crate::error::Result;
use crate::random::Rng;
use crate::special::{beta_inc_inv, digamma, ln_beta, ln_gamma};

/// Student's t distribution with `ν` degrees of freedom: the distribution
/// of t statistics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentT {
    df: f64,
    ln_norm: f64,
}

impl StudentT {
    /// A t distribution with `df > 0` degrees of freedom.
    pub fn new(df: f64) -> Result<Self> {
        let df = positive("df must be finite and > 0", df)?;
        let ln_norm = ln_gamma((df + 1.0) / 2.0) - ln_gamma(df / 2.0) - 0.5 * (df * PI).ln();
        Ok(Self { df, ln_norm })
    }

    /// The degrees of freedom `ν`.
    pub fn df(&self) -> f64 {
        self.df
    }

    /// `P(T <= t)` for `t <= 0`: `I_x(ν/2, 1/2) / 2` with `x = ν/(ν+t²)`.
    fn lower_tail(&self, t: f64) -> f64 {
        let (nu, t2) = (self.df, t * t);
        0.5 * beta_inc_pair(nu / 2.0, 0.5, nu / (nu + t2), t2 / (nu + t2)).0
    }

    /// The `t >= 0` with lower-tail probability `1 − q` (that is, upper
    /// tail `q`), for `q` in `(0, 1/2]`.
    fn upper_quantile(&self, q: f64) -> f64 {
        let nu = self.df;
        if q > 0.04 {
            // Near the centre: solve I_z(1/2, ν/2) = 1 − 2q for z = t²/(ν+t²).
            let z = beta_inc_inv(0.5, nu / 2.0, 1.0 - 2.0 * q).unwrap_or(f64::NAN);
            (nu * z / (1.0 - z)).sqrt()
        } else {
            let x = beta_inc_inv(nu / 2.0, 0.5, 2.0 * q).unwrap_or(f64::NAN);
            (nu * (1.0 - x) / x).sqrt()
        }
    }
}

impl Continuous for StudentT {
    fn ln_pdf(&self, t: f64) -> f64 {
        self.ln_norm - (self.df + 1.0) / 2.0 * (t * t / self.df).ln_1p()
    }
    fn cdf(&self, t: f64) -> f64 {
        if t.is_nan() {
            return f64::NAN;
        }
        if t.is_infinite() {
            return if t > 0.0 { 1.0 } else { 0.0 };
        }
        if t <= 0.0 {
            self.lower_tail(t)
        } else {
            1.0 - self.lower_tail(-t)
        }
    }
    fn sf(&self, t: f64) -> f64 {
        self.cdf(-t)
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        if p == 0.0 {
            return f64::NEG_INFINITY;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        if p == 0.5 {
            return 0.0;
        }
        if p < 0.5 {
            -self.upper_quantile(p)
        } else {
            self.upper_quantile(1.0 - p)
        }
    }
    fn isf(&self, q: f64) -> f64 {
        -self.ppf(q)
    }
    fn mean(&self) -> f64 {
        if self.df > 1.0 {
            0.0
        } else {
            f64::NAN
        }
    }
    fn variance(&self) -> f64 {
        let nu = self.df;
        if nu > 2.0 {
            nu / (nu - 2.0)
        } else if nu > 1.0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    }
    fn median(&self) -> f64 {
        0.0
    }
    fn skewness(&self) -> f64 {
        if self.df > 3.0 {
            0.0
        } else {
            f64::NAN
        }
    }
    fn kurtosis(&self) -> f64 {
        let nu = self.df;
        if nu > 4.0 {
            6.0 / (nu - 4.0)
        } else if nu > 2.0 {
            f64::INFINITY
        } else {
            f64::NAN
        }
    }
    fn entropy(&self) -> f64 {
        let nu = self.df;
        (nu + 1.0) / 2.0 * (digamma((nu + 1.0) / 2.0) - digamma(nu / 2.0))
            + 0.5 * nu.ln()
            + ln_beta(nu / 2.0, 0.5).unwrap_or(f64::NAN)
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        let z = rng.standard_normal();
        let chi2 = 2.0 * rng.standard_gamma(self.df / 2.0).unwrap_or(f64::NAN);
        z / (chi2 / self.df).sqrt()
    }
}
