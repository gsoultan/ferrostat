//! The gamma distribution.

use super::{data_len, is_prob, positive, trigamma, Continuous};
use crate::error::{invalid, Result, StatError};
use crate::random::Rng;
use crate::special::{digamma, gamma_p, gamma_p_inv, gamma_q, gamma_q_inv, ln_gamma};

/// The gamma distribution with shape `k` and scale `θ` (SciPy's
/// `gamma(a=k, scale=θ)`), density `x^(k−1) e^(−x/θ) / (Γ(k) θ^k)` on
/// `x >= 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gamma {
    shape: f64,
    scale: f64,
}

impl Gamma {
    /// A gamma distribution with `shape > 0` and `scale > 0`.
    pub fn new(shape: f64, scale: f64) -> Result<Self> {
        Ok(Self {
            shape: positive("shape must be finite and > 0", shape)?,
            scale: positive("scale must be finite and > 0", scale)?,
        })
    }

    /// A gamma distribution with `shape > 0` and `rate = 1 / scale > 0`.
    pub fn with_rate(shape: f64, rate: f64) -> Result<Self> {
        Self::new(shape, 1.0 / positive("rate must be finite and > 0", rate)?)
    }

    /// The shape `k`.
    pub fn shape(&self) -> f64 {
        self.shape
    }

    /// The scale `θ`.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The maximum-likelihood fit with the location fixed at 0 (SciPy's
    /// `gamma.fit(data, floc=0)`). Data must be positive and not all equal.
    pub fn fit(data: &[f64]) -> Result<Self> {
        let n = data_len(data)?;
        if data.iter().any(|&x| !(x > 0.0) || !x.is_finite()) {
            return Err(invalid("gamma fit needs finite positive data"));
        }
        let mean = data.iter().sum::<f64>() / n;
        let mean_ln = data.iter().map(|x| x.ln()).sum::<f64>() / n;
        let s = mean.ln() - mean_ln;
        if !(s > 0.0) {
            return Err(invalid("gamma fit needs data that are not all equal"));
        }
        // Minka (2002): a close starting point, then Newton on
        // ln k − ψ(k) = s.
        let mut k = (3.0 - s + ((s - 3.0).powi(2) + 24.0 * s).sqrt()) / (12.0 * s);
        for _ in 0..100 {
            let f = k.ln() - digamma(k) - s;
            let step = f / (1.0 / k - trigamma(k));
            let next = if k - step > 0.0 { k - step } else { k / 2.0 };
            if (next - k).abs() <= 1e-15 * k {
                return Self::new(next, mean / next);
            }
            k = next;
        }
        Err(StatError::NoConvergence {
            algorithm: "gamma maximum-likelihood fit",
            iterations: 100,
        })
    }
}

impl Continuous for Gamma {
    fn pdf(&self, x: f64) -> f64 {
        if x == 0.0 {
            return if self.shape < 1.0 {
                f64::INFINITY
            } else if self.shape == 1.0 {
                1.0 / self.scale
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
        let z = x / self.scale;
        (self.shape - 1.0) * z.ln() - z - ln_gamma(self.shape) - self.scale.ln()
    }

    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 0.0;
        }
        gamma_p(self.shape, x / self.scale).unwrap_or(f64::NAN)
    }

    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x <= 0.0 {
            return 1.0;
        }
        gamma_q(self.shape, x / self.scale).unwrap_or(f64::NAN)
    }

    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        self.scale * gamma_p_inv(self.shape, p).unwrap_or(f64::NAN)
    }

    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        self.scale * gamma_q_inv(self.shape, q).unwrap_or(f64::NAN)
    }

    fn mean(&self) -> f64 {
        self.shape * self.scale
    }

    fn variance(&self) -> f64 {
        self.shape * self.scale * self.scale
    }

    fn skewness(&self) -> f64 {
        2.0 / self.shape.sqrt()
    }

    fn kurtosis(&self) -> f64 {
        6.0 / self.shape
    }

    fn entropy(&self) -> f64 {
        let k = self.shape;
        k + self.scale.ln() + ln_gamma(k) + (1.0 - k) * digamma(k)
    }

    fn sample(&self, rng: &mut Rng) -> f64 {
        // The shape was validated at construction, so this cannot fail.
        self.scale * rng.standard_gamma(self.shape).unwrap_or(f64::NAN)
    }
}
