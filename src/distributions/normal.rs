//! The normal (Gaussian) distribution.

use std::f64::consts::{PI, SQRT_2};
use std::ops::{Add, Neg, Sub};

use super::{check_len, data_len, finite, is_prob, positive, Continuous, LN_SQRT_2PI};
use crate::eft::{two_prod, two_sum};
use crate::error::{invalid, Result};
use crate::random::Rng;
use crate::special::{erf, erfc_dd, erfc_inv};

/// The normal distribution `N(μ, σ²)`.
///
/// This also covers everything in Python's `statistics.NormalDist`:
/// [`from_samples`](Normal::from_samples), [`overlap`](Normal::overlap),
/// [`zscore`](Normal::zscore), [`quantiles`](Normal::quantiles), and
/// arithmetic (`+`/`-` with a constant or another independent normal,
/// [`scale`](Normal::scale) for `*` and `/`).
///
/// ```
/// use ferrostat::distributions::{Continuous, Normal};
///
/// let birth_weights = Normal::new(3500.0, 600.0).unwrap();
/// assert!((birth_weights.cdf(2500.0) - 0.0477903522728147).abs() < 1e-15);
/// let in_kg = birth_weights.scale(0.001).unwrap();
/// assert!((in_kg.mean() - 3.5).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normal {
    mu: f64,
    sigma: f64,
}

impl Normal {
    /// A normal distribution with mean `mu` and standard deviation
    /// `sigma > 0`.
    pub fn new(mu: f64, sigma: f64) -> Result<Self> {
        Ok(Self {
            mu: finite("mu must be finite", mu)?,
            sigma: positive("sigma must be finite and > 0", sigma)?,
        })
    }

    /// The standard normal distribution `N(0, 1)`.
    pub const fn standard() -> Self {
        Self {
            mu: 0.0,
            sigma: 1.0,
        }
    }

    /// Estimates μ and σ from data the way Python's
    /// `NormalDist.from_samples` does: the sample mean and the *sample*
    /// standard deviation (dividing by `n − 1`). Needs at least two values
    /// that are not all equal.
    pub fn from_samples(data: &[f64]) -> Result<Self> {
        check_len(data, 2)?;
        let mean = crate::descriptive::mean(data)?;
        let sd = crate::descriptive::std_dev(data)?;
        Self::new(mean, sd)
    }

    /// The maximum-likelihood fit, as `scipy.stats.norm.fit`: the sample
    /// mean and the *population* standard deviation (dividing by `n`).
    pub fn fit(data: &[f64]) -> Result<Self> {
        data_len(data)?;
        let mean = crate::descriptive::mean(data)?;
        let sd = crate::descriptive::pstd_dev(data)?;
        Self::new(mean, sd)
    }

    /// The mean μ.
    pub fn mu(&self) -> f64 {
        self.mu
    }

    /// The standard deviation σ.
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// How many standard deviations `x` lies above the mean.
    pub fn zscore(&self, x: f64) -> f64 {
        (x - self.mu) / self.sigma
    }

    /// Divides the distribution into `n` intervals of equal probability and
    /// returns the `n − 1` cut points, like Python's `NormalDist.quantiles`.
    pub fn quantiles(&self, n: usize) -> Result<Vec<f64>> {
        if n < 1 {
            return Err(invalid("quantiles needs n >= 1"));
        }
        Ok((1..n).map(|i| self.ppf(i as f64 / n as f64)).collect())
    }

    /// The overlapping coefficient: the area shared by the two densities,
    /// between 0 and 1 (Python's `NormalDist.overlap`).
    pub fn overlap(&self, other: &Normal) -> f64 {
        // Inman and Bradley (1989); the algorithm used by Python.
        let (x, y) = if (other.sigma, other.mu) < (self.sigma, self.mu) {
            (other, self)
        } else {
            (self, other)
        };
        let (xv, yv) = (x.variance(), y.variance());
        let dv = yv - xv;
        let dm = (y.mu - x.mu).abs();
        if dv == 0.0 {
            return 1.0 - erf(dm / (2.0 * x.sigma * SQRT_2));
        }
        let a = x.mu * yv - y.mu * xv;
        let b = x.sigma * y.sigma * (dm * dm + dv * (yv / xv).ln()).sqrt();
        let x1 = (a + b) / dv;
        let x2 = (a - b) / dv;
        1.0 - ((y.cdf(x1) - x.cdf(x1)).abs() + (y.cdf(x2) - x.cdf(x2)).abs())
    }

    /// The distribution of `k · X`: Python's `NormalDist * k`, or `/ (1/k)`.
    /// Fails when `k` is zero or not finite.
    pub fn scale(&self, k: f64) -> Result<Self> {
        if k == 0.0 || !k.is_finite() {
            return Err(invalid("scale factor must be finite and non-zero"));
        }
        Self::new(self.mu * k, self.sigma * k.abs())
    }
}

impl Default for Normal {
    fn default() -> Self {
        Self::standard()
    }
}

impl Continuous for Normal {
    fn pdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        (-0.5 * z * z).exp() / (self.sigma * (2.0 * PI).sqrt())
    }

    fn ln_pdf(&self, x: f64) -> f64 {
        let z = (x - self.mu) / self.sigma;
        -0.5 * z * z - self.sigma.ln() - LN_SQRT_2PI
    }

    fn cdf(&self, x: f64) -> f64 {
        let (t, dt) = self.erfc_arg(x);
        0.5 * erfc_dd(-t, -dt)
    }

    fn sf(&self, x: f64) -> f64 {
        let (t, dt) = self.erfc_arg(x);
        0.5 * erfc_dd(t, dt)
    }

    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        self.mu - self.sigma * SQRT_2 * std_erfc_inv(2.0 * p)
    }

    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        self.mu + self.sigma * SQRT_2 * std_erfc_inv(2.0 * q)
    }

    fn mean(&self) -> f64 {
        self.mu
    }

    fn variance(&self) -> f64 {
        self.sigma * self.sigma
    }

    fn std_dev(&self) -> f64 {
        self.sigma
    }

    fn median(&self) -> f64 {
        self.mu
    }

    fn skewness(&self) -> f64 {
        0.0
    }

    fn kurtosis(&self) -> f64 {
        0.0
    }

    fn entropy(&self) -> f64 {
        0.5 + LN_SQRT_2PI + self.sigma.ln()
    }

    fn sample(&self, rng: &mut Rng) -> f64 {
        self.mu + self.sigma * rng.standard_normal()
    }
}

impl Normal {
    /// `(x − μ)/(σ√2)` as a double-double `t + dt`. In the tails erfc
    /// magnifies the argument's relative error by about `2t²`, so the
    /// rounding of `x − μ`, of `√2` and of the division is carried along
    /// instead of costing thousands of ulps.
    fn erfc_arg(&self, x: f64) -> (f64, f64) {
        /// `√2 − SQRT_2`.
        const SQRT_2_LO: f64 = -9.667_293_313_452_913e-17;
        let (n, n_lo) = two_sum(x, -self.mu);
        let (d, d_err) = two_prod(self.sigma, SQRT_2);
        let d_lo = d_err + self.sigma * SQRT_2_LO;
        let t = n / d;
        if !t.is_finite() || t == 0.0 {
            return (t, 0.0);
        }
        // n + n_lo − t (d + d_lo), with t·d split exactly.
        let (p, p_lo) = two_prod(t, d);
        let r = ((n - p) - p_lo) + n_lo - t * d_lo;
        let dt = r / d;
        (t, if dt.is_finite() { dt } else { 0.0 })
    }
}

/// `erfc⁻¹` on `[0, 2]` with the infinite ends, never failing.
fn std_erfc_inv(z: f64) -> f64 {
    if z <= 0.0 {
        f64::INFINITY
    } else if z >= 2.0 {
        f64::NEG_INFINITY
    } else {
        erfc_inv(z).unwrap_or(f64::NAN)
    }
}

/// The standard normal quantile, used by other distributions.
pub(crate) fn std_normal_ppf(p: f64) -> f64 {
    if !is_prob(p) {
        return f64::NAN;
    }
    -SQRT_2 * std_erfc_inv(2.0 * p)
}

impl Add<f64> for Normal {
    type Output = Normal;
    /// Shifts the mean (Python's `NormalDist + c`).
    fn add(self, c: f64) -> Normal {
        Normal {
            mu: self.mu + c,
            sigma: self.sigma,
        }
    }
}

impl Sub<f64> for Normal {
    type Output = Normal;
    /// Shifts the mean down (Python's `NormalDist - c`).
    fn sub(self, c: f64) -> Normal {
        self + (-c)
    }
}

impl Add for Normal {
    type Output = Normal;
    /// The sum of two independent normal variables.
    fn add(self, o: Normal) -> Normal {
        Normal {
            mu: self.mu + o.mu,
            sigma: self.sigma.hypot(o.sigma),
        }
    }
}

impl Sub for Normal {
    type Output = Normal;
    /// The difference of two independent normal variables.
    fn sub(self, o: Normal) -> Normal {
        Normal {
            mu: self.mu - o.mu,
            sigma: self.sigma.hypot(o.sigma),
        }
    }
}

impl Neg for Normal {
    type Output = Normal;
    fn neg(self) -> Normal {
        Normal {
            mu: -self.mu,
            sigma: self.sigma,
        }
    }
}
