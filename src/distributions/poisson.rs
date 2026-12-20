//! The Poisson distribution.

use super::{
    bd0, discrete_entropy, first_true, is_prob, positive, stirling_error, Discrete, LN_SQRT_2PI,
};
use crate::error::{invalid, Result};
use crate::random::Rng;
use crate::special::{gamma_p, gamma_q};

use super::binomial::sample_binomial;

/// The Poisson distribution with mean `λ`: the number of events in a fixed
/// interval when they occur independently at a constant rate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Poisson {
    lambda: f64,
}

impl Poisson {
    /// A Poisson distribution with mean `lambda > 0`.
    pub fn new(lambda: f64) -> Result<Self> {
        Ok(Self {
            lambda: positive("lambda must be finite and > 0", lambda)?,
        })
    }

    /// The mean `λ`.
    pub fn lambda(&self) -> f64 {
        self.lambda
    }

    /// The maximum-likelihood fit `λ = mean` from observed counts (at least
    /// one count must be positive).
    pub fn fit(counts: &[u64]) -> Result<Self> {
        if counts.is_empty() {
            return Err(crate::StatError::EmptyInput);
        }
        let total: f64 = counts.iter().map(|&k| k as f64).sum();
        if total == 0.0 {
            return Err(invalid("poisson fit needs at least one positive count"));
        }
        Self::new(total / counts.len() as f64)
    }

    /// An upper bound on any quantile below 1 − 1e-300.
    fn search_hi(&self) -> u64 {
        let l = self.lambda;
        (l + 40.0 * l.sqrt() + 800.0) as u64
    }
}

impl Discrete for Poisson {
    fn ln_pmf(&self, k: u64) -> f64 {
        if k == 0 {
            return -self.lambda;
        }
        // Loader's saddle-point form; the direct k ln λ − λ − ln k! cancels
        // badly for large λ.
        let kf = k as f64;
        -stirling_error(kf) - bd0(kf, self.lambda) - LN_SQRT_2PI - 0.5 * kf.ln()
    }
    fn cdf(&self, k: u64) -> f64 {
        gamma_q(k as f64 + 1.0, self.lambda).unwrap_or(f64::NAN)
    }
    fn sf(&self, k: u64) -> f64 {
        gamma_p(k as f64 + 1.0, self.lambda).unwrap_or(f64::NAN)
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        if p == 1.0 {
            return f64::INFINITY;
        }
        first_true(0, self.search_hi(), |k| self.cdf(k) >= p) as f64
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        if q == 0.0 {
            return f64::INFINITY;
        }
        first_true(0, self.search_hi(), |k| self.sf(k) <= q) as f64
    }
    fn mean(&self) -> f64 {
        self.lambda
    }
    fn variance(&self) -> f64 {
        self.lambda
    }
    fn skewness(&self) -> f64 {
        1.0 / self.lambda.sqrt()
    }
    fn kurtosis(&self) -> f64 {
        1.0 / self.lambda
    }
    fn entropy(&self) -> f64 {
        let l = self.lambda;
        if l > 1e6 {
            // Asymptotic expansion; the next term is O(λ⁻⁴).
            return 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E * l).ln()
                - 1.0 / (12.0 * l)
                - 1.0 / (24.0 * l * l)
                - 19.0 / (360.0 * l * l * l);
        }
        let s = l.sqrt();
        let lo = (l - 40.0 * s - 40.0).max(0.0) as u64;
        let hi = (l + 40.0 * s + 40.0) as u64;
        discrete_entropy(lo, hi, |k| self.ln_pmf(k))
    }
    fn sample(&self, rng: &mut Rng) -> u64 {
        sample_poisson(rng, self.lambda)
    }
}

/// Exact Poisson sampling. Large means are reduced with the gamma/binomial
/// recursion of Ahrens and Dieter: the `m`-th arrival time of a unit-rate
/// Poisson process is `Gamma(m)`. Small means use Knuth's product method.
pub(crate) fn sample_poisson(rng: &mut Rng, mut lambda: f64) -> u64 {
    if lambda > 1e15 {
        // Far beyond where the recursion's integer counts stay exact (and,
        // above 2⁶⁴, where it would never shrink λ). The normal limit is
        // exact to well under one unit in the last place here: the skewness
        // is 1/√λ < 3·10⁻⁸. The cast saturates at u64::MAX.
        let x = lambda + lambda.sqrt() * rng.standard_normal();
        return x.max(0.0).round() as u64;
    }
    let mut acc: u64 = 0;
    while lambda > 30.0 {
        let m = (lambda * 7.0 / 8.0).floor() as u64;
        let g = rng.standard_gamma(m as f64).unwrap_or(lambda);
        if g > lambda {
            // Exactly m − 1 of the earlier arrivals fall uniformly in [0, g).
            return acc.saturating_add(sample_binomial(rng, m.saturating_sub(1), lambda / g));
        }
        acc = acc.saturating_add(m);
        lambda -= g;
    }
    let limit = (-lambda).exp();
    let mut prod = rng.next_f64();
    let mut k = 0;
    while prod > limit {
        prod *= rng.next_f64();
        k += 1;
    }
    acc.saturating_add(k)
}
