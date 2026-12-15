//! The binomial distribution.

use super::{bd0, beta_inc_pair, discrete_entropy, first_true, is_prob, stirling_error, Discrete};
use crate::error::{invalid, Result};
use crate::random::Rng;

/// The binomial distribution: the number of successes in `n` independent
/// trials that each succeed with probability `p`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Binomial {
    n: u64,
    p: f64,
}

impl Binomial {
    /// A binomial distribution with `n` trials and success probability `p`
    /// in `[0, 1]`.
    pub fn new(n: u64, p: f64) -> Result<Self> {
        if !is_prob(p) {
            return Err(invalid("binomial p must be in [0, 1]"));
        }
        Ok(Self { n, p })
    }

    /// The number of trials.
    pub fn n(&self) -> u64 {
        self.n
    }

    /// The success probability.
    pub fn p(&self) -> f64 {
        self.p
    }

    /// The maximum-likelihood estimate of `p` from observed success counts,
    /// each out of `n` trials: `p = mean / n`.
    pub fn fit(n: u64, successes: &[u64]) -> Result<Self> {
        if successes.is_empty() {
            return Err(crate::StatError::EmptyInput);
        }
        if n == 0 {
            return Err(invalid("binomial fit needs n > 0"));
        }
        if successes.iter().any(|&k| k > n) {
            return Err(invalid("binomial fit: a count exceeds n"));
        }
        let total: f64 = successes.iter().map(|&k| k as f64).sum();
        Self::new(n, total / (successes.len() as f64 * n as f64))
    }
}

impl Binomial {
    /// `(cdf, sf)` at `k < n` for `0 < p < 1`: `P(X <= k) = I_{1−p}(n−k, k+1)`.
    fn tails(&self, k: u64) -> (f64, f64) {
        let (a, b) = ((self.n - k) as f64, k as f64 + 1.0);
        beta_inc_pair(a, b, 1.0 - self.p, self.p)
    }
}

impl Discrete for Binomial {
    fn ln_pmf(&self, k: u64) -> f64 {
        let (n, p) = (self.n, self.p);
        if k > n {
            return f64::NEG_INFINITY;
        }
        let q = 1.0 - p;
        if k == 0 {
            return if p == 0.0 {
                0.0
            } else {
                n as f64 * (-p).ln_1p()
            };
        }
        if k == n {
            return if p == 1.0 { 0.0 } else { n as f64 * p.ln() };
        }
        if p == 0.0 || p == 1.0 {
            return f64::NEG_INFINITY;
        }
        // Loader's saddle-point form, accurate to a few ulps for any n
        // (the direct ln C(n, k) + k ln p + … cancels for large n).
        let (nf, kf) = (n as f64, k as f64);
        let lc = stirling_error(nf)
            - stirling_error(kf)
            - stirling_error(nf - kf)
            - bd0(kf, nf * p)
            - bd0(nf - kf, nf * q);
        let lf = (2.0 * std::f64::consts::PI).ln() + kf.ln() + (-kf / nf).ln_1p();
        lc - 0.5 * lf
    }
    fn cdf(&self, k: u64) -> f64 {
        if k >= self.n {
            return 1.0;
        }
        if self.p == 0.0 {
            return 1.0;
        }
        if self.p == 1.0 {
            return 0.0;
        }
        self.tails(k).0
    }
    fn sf(&self, k: u64) -> f64 {
        if k >= self.n {
            return 0.0;
        }
        if self.p == 0.0 {
            return 0.0;
        }
        if self.p == 1.0 {
            return 1.0;
        }
        self.tails(k).1
    }
    fn ppf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        first_true(0, self.n, |k| self.cdf(k) >= q) as f64
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        first_true(0, self.n, |k| self.sf(k) <= q) as f64
    }
    fn mean(&self) -> f64 {
        self.n as f64 * self.p
    }
    fn variance(&self) -> f64 {
        self.n as f64 * self.p * (1.0 - self.p)
    }
    fn skewness(&self) -> f64 {
        (1.0 - 2.0 * self.p) / self.variance().sqrt()
    }
    fn kurtosis(&self) -> f64 {
        (1.0 - 6.0 * self.p * (1.0 - self.p)) / self.variance()
    }
    fn entropy(&self) -> f64 {
        let var = self.variance();
        if var > 1e9 {
            // Normal limit, ½ ln(2πe·npq); the error is O(1/(npq)) < 1e-9.
            // Summing the mass directly would take ~80σ > 2.5 million
            // terms, and over 10¹¹ for n near u64::MAX.
            return 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E * var).ln();
        }
        // The mass outside mean ± 40σ (+40) is far below rounding error.
        let (m, s) = (self.mean(), self.std_dev());
        let lo = (m - 40.0 * s - 40.0).max(0.0) as u64;
        let hi = ((m + 40.0 * s + 40.0) as u64).min(self.n);
        discrete_entropy(lo, hi, |k| self.ln_pmf(k))
    }
    fn sample(&self, rng: &mut Rng) -> u64 {
        sample_binomial(rng, self.n, self.p)
    }
}

/// Inversion by sequential search, for small `n · min(p, 1 − p)`.
fn binomial_inversion(rng: &mut Rng, n: u64, p: f64) -> u64 {
    if p > 0.5 {
        return n - binomial_inversion(rng, n, 1.0 - p);
    }
    if p <= 0.0 || n == 0 {
        return 0;
    }
    let q = 1.0 - p;
    let ratio = p / q;
    let mut pmf = q.powf(n as f64);
    let mut cdf = pmf;
    let u = rng.next_f64();
    let mut k = 0;
    while u > cdf && k < n {
        pmf *= ratio * (n - k) as f64 / (k + 1) as f64;
        k += 1;
        cdf += pmf;
        if pmf == 0.0 {
            break;
        }
    }
    k
}

/// Exact binomial sampling. Large `n` is reduced with Devroye's order
/// statistic recursion (the `a`-th of `n` uniforms is `Beta(a, n − a + 1)`),
/// which needs `O(log n)` beta draws; the remainder uses inversion.
pub(crate) fn sample_binomial(rng: &mut Rng, n: u64, p: f64) -> u64 {
    if p > 0.5 {
        return n - sample_binomial(rng, n, 1.0 - p);
    }
    let (mut n, mut p) = (n, p);
    let mut acc = 0;
    while n as f64 * p.min(1.0 - p) > 30.0 {
        let a = 1 + n / 2;
        // a <= n here, so this cannot overflow even for n = u64::MAX.
        let b = n - a + 1;
        let y = rng.beta(a as f64, b as f64).unwrap_or(0.5);
        if y >= p {
            // The a − 1 uniforms below the a-th are uniform on [0, y).
            n = a - 1;
            p /= y;
        } else {
            // The a uniforms up to y all succeed; the rest are uniform on (y, 1].
            acc += a;
            n = b - 1;
            p = (p - y) / (1.0 - y);
        }
    }
    acc + binomial_inversion(rng, n, p)
}
