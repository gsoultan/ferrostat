//! The Dirichlet distribution on the probability simplex.

use crate::error::{invalid, Result, StatError};
use crate::linalg::Matrix;
use crate::random::Rng;
use crate::special::{digamma, ln_gamma};

/// The Dirichlet distribution with concentrations `α₁ … α_k` (`k >= 2`),
/// density `Π x_i^(α_i − 1) / B(α)` on the simplex `Σ x_i = 1`. SciPy's
/// `dirichlet(α)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Dirichlet {
    alpha: Vec<f64>,
    /// `α₀ = Σ α_i`.
    total: f64,
    /// `ln B(α) = Σ ln Γ(α_i) − ln Γ(α₀)`.
    ln_beta: f64,
}

/// How far a point's sum may be from one (SciPy's tolerance).
const SIMPLEX_TOL: f64 = 1e-9;

impl Dirichlet {
    /// A Dirichlet distribution; every concentration finite and `> 0`.
    pub fn new(alpha: &[f64]) -> Result<Self> {
        if alpha.len() < 2 {
            return Err(StatError::NotEnoughData {
                needed: 2,
                got: alpha.len(),
            });
        }
        if alpha.iter().any(|a| a.is_nan()) {
            return Err(StatError::NaNInput);
        }
        if alpha.iter().any(|&a| !(a > 0.0 && a.is_finite())) {
            return Err(invalid("concentrations must be finite and > 0"));
        }
        let total: f64 = alpha.iter().sum();
        let ln_beta = alpha.iter().map(|&a| ln_gamma(a)).sum::<f64>() - ln_gamma(total);
        Ok(Self {
            alpha: alpha.to_vec(),
            total,
            ln_beta,
        })
    }

    /// The concentrations.
    pub fn alpha(&self) -> &[f64] {
        &self.alpha
    }

    /// The number of categories `k`.
    pub fn dim(&self) -> usize {
        self.alpha.len()
    }

    /// `ln B(α)`, the log normalizing constant.
    pub fn ln_beta(&self) -> f64 {
        self.ln_beta
    }

    fn check_point(&self, x: &[f64]) -> Result<()> {
        if x.len() != self.alpha.len() {
            return Err(StatError::DimensionMismatch {
                expected: self.alpha.len(),
                found: x.len(),
            });
        }
        if x.iter().any(|v| v.is_nan()) {
            return Err(StatError::NaNInput);
        }
        if x.iter().any(|&v| !(0.0..=1.0).contains(&v))
            || (x.iter().sum::<f64>() - 1.0).abs() > SIMPLEX_TOL
        {
            return Err(invalid("the point must lie on the simplex"));
        }
        Ok(())
    }

    /// The log density at a point `x` of the simplex (`k` values in
    /// `[0, 1]` summing to one within 1e-9).
    pub fn ln_pdf(&self, x: &[f64]) -> Result<f64> {
        self.check_point(x)?;
        let mut s = -self.ln_beta;
        for (&a, &v) in self.alpha.iter().zip(x) {
            if a != 1.0 {
                s += (a - 1.0) * v.ln();
            }
        }
        Ok(s)
    }

    /// The density at `x`.
    pub fn pdf(&self, x: &[f64]) -> Result<f64> {
        self.ln_pdf(x).map(f64::exp)
    }

    /// The mean `α_i / α₀` into `out`.
    pub fn mean_into(&self, out: &mut [f64]) -> Result<()> {
        crate::ml::check_len(self.alpha.len(), out.len())?;
        for (o, a) in out.iter_mut().zip(&self.alpha) {
            *o = a / self.total;
        }
        Ok(())
    }

    /// The mean.
    pub fn mean(&self) -> Vec<f64> {
        self.alpha.iter().map(|a| a / self.total).collect()
    }

    /// The variances `α_i (α₀ − α_i) / (α₀² (α₀ + 1))`.
    pub fn variance(&self) -> Vec<f64> {
        let d = self.total * self.total * (self.total + 1.0);
        self.alpha
            .iter()
            .map(|a| a * (self.total - a) / d)
            .collect()
    }

    /// The covariance matrix: off the diagonal `−α_i α_j / (α₀² (α₀ + 1))`.
    pub fn covariance(&self) -> Result<Matrix> {
        let k = self.alpha.len();
        let d = self.total * self.total * (self.total + 1.0);
        let mut c = Matrix::try_zeros(k, k)?;
        for (i, &ai) in self.alpha.iter().enumerate() {
            for (j, (o, &aj)) in c.row_mut(i).iter_mut().zip(&self.alpha).enumerate() {
                *o = if i == j {
                    ai * (self.total - ai) / d
                } else {
                    -ai * aj / d
                };
            }
        }
        Ok(c)
    }

    /// The differential entropy `ln B(α) + (α₀ − k) ψ(α₀) − Σ (α_i − 1)
    /// ψ(α_i)`, in nats.
    pub fn entropy(&self) -> f64 {
        let k = self.alpha.len() as f64;
        self.ln_beta + (self.total - k) * digamma(self.total)
            - self
                .alpha
                .iter()
                .map(|&a| (a - 1.0) * digamma(a))
                .sum::<f64>()
    }

    /// One draw into `out` (`k` values), without allocating: normalized
    /// gamma draws, taken in log space so that tiny concentrations do not
    /// underflow to an all-zero vector.
    pub fn sample_into(&self, rng: &mut Rng, out: &mut [f64]) -> Result<()> {
        crate::ml::check_len(self.alpha.len(), out.len())?;
        let mut top = f64::NEG_INFINITY;
        for (o, &a) in out.iter_mut().zip(&self.alpha) {
            *o = if a >= 1.0 {
                rng.standard_gamma(a)?.ln()
            } else {
                // Γ(a) = Γ(a + 1) · U^(1/a) (Marsaglia and Tsang).
                rng.standard_gamma(a + 1.0)?.ln() + rng.next_f64_open().ln() / a
            };
            top = top.max(*o);
        }
        let mut sum = 0.0;
        for o in out.iter_mut() {
            *o = (*o - top).exp();
            sum += *o;
        }
        for o in out.iter_mut() {
            *o /= sum;
        }
        Ok(())
    }

    /// One draw in a new vector.
    pub fn sample(&self, rng: &mut Rng) -> Result<Vec<f64>> {
        let mut v = crate::ml::try_vec(self.alpha.len(), 0.0)?;
        self.sample_into(rng, &mut v)?;
        Ok(v)
    }
}
