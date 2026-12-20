//! Probability distributions.
//!
//! Every continuous distribution implements [`Continuous`] and every
//! discrete one implements [`Discrete`], so they share one API in the style
//! of `scipy.stats`: density, CDF, survival function, quantile function and
//! its complement, moments, entropy and sampling.
//!
//! Constructors validate their parameters and return
//! [`Result`]. After that, the evaluation methods take a
//! single number and behave like `f64` methods: they never fail and return
//! `NaN` for a probability outside `[0, 1]` or a `NaN` argument.
//! A moment that does not exist is `NaN` (or `inf` where it diverges, as
//! in SciPy).
//!
//! ```
//! use ferrostat::distributions::{Continuous, Normal, StudentT};
//!
//! let z = Normal::standard();
//! assert!((z.cdf(1.959963984540054) - 0.975).abs() < 1e-15);
//!
//! let t = StudentT::new(10.0).unwrap();
//! let critical = t.ppf(0.975);
//! assert!((critical - 2.228138851986274).abs() < 1e-12);
//! ```

// Evaluated in hot loops: index only through `get`, iterators and
// pattern matching, so out-of-bounds access cannot panic.
#![deny(clippy::indexing_slicing)]

mod bernoulli;
mod beta;
mod binomial;
mod categorical;
mod chi_squared;
mod dirichlet;
mod exponential;
mod fisher_f;
mod gamma;
mod kl;
mod laplace;
mod lognormal;
mod mvn;
pub(crate) mod normal;
pub(crate) mod poisson;
mod student_t;
mod studentized_range;
mod uniform;

pub use bernoulli::Bernoulli;
pub use beta::Beta;
pub use binomial::Binomial;
pub use categorical::Categorical;
pub use chi_squared::ChiSquared;
pub use dirichlet::Dirichlet;
pub use exponential::Exponential;
pub use fisher_f::FisherF;
pub use gamma::Gamma;
pub use kl::KlDivergence;
pub use laplace::Laplace;
pub use lognormal::LogNormal;
pub use mvn::MultivariateNormal;
pub use normal::Normal;
pub use poisson::Poisson;
pub use student_t::StudentT;
pub use studentized_range::StudentizedRange;
pub use uniform::Uniform;

use crate::error::{invalid, Result};
use crate::random::Rng;

/// A continuous probability distribution on the real line.
pub trait Continuous {
    /// The probability density function at `x`.
    fn pdf(&self, x: f64) -> f64 {
        self.ln_pdf(x).exp()
    }
    /// The natural logarithm of the density at `x` (`-inf` outside the
    /// support), accurate where the density itself would underflow.
    fn ln_pdf(&self, x: f64) -> f64;
    /// The cumulative distribution function `P(X <= x)`.
    fn cdf(&self, x: f64) -> f64;
    /// The survival function `P(X > x) = 1 − cdf(x)`, computed directly so
    /// that small upper tails keep their precision.
    fn sf(&self, x: f64) -> f64 {
        1.0 - self.cdf(x)
    }
    /// The quantile function (inverse CDF): the `x` with `cdf(x) = p`.
    /// `NaN` unless `p` is in `[0, 1]`.
    fn ppf(&self, p: f64) -> f64;
    /// The inverse survival function: the `x` with `sf(x) = q`.
    fn isf(&self, q: f64) -> f64 {
        self.ppf(1.0 - q)
    }
    /// The mean.
    fn mean(&self) -> f64;
    /// The variance.
    fn variance(&self) -> f64;
    /// The standard deviation.
    fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }
    /// The median, `ppf(0.5)`.
    fn median(&self) -> f64 {
        self.ppf(0.5)
    }
    /// The skewness.
    fn skewness(&self) -> f64;
    /// The excess kurtosis (0 for a normal distribution), as SciPy reports.
    fn kurtosis(&self) -> f64;
    /// The differential entropy, in nats.
    fn entropy(&self) -> f64;
    /// The central interval holding probability `confidence`, as
    /// `(ppf((1 − c)/2), ppf((1 + c)/2))`. `NaN`s unless `confidence` is in
    /// `[0, 1]`.
    fn interval(&self, confidence: f64) -> (f64, f64) {
        if !(0.0..=1.0).contains(&confidence) {
            return (f64::NAN, f64::NAN);
        }
        let tail = (1.0 - confidence) / 2.0;
        (self.ppf(tail), self.isf(tail))
    }
    /// One random draw.
    fn sample(&self, rng: &mut Rng) -> f64;
    /// Fills `out` with random draws, without allocating.
    fn fill(&self, rng: &mut Rng, out: &mut [f64]) {
        for x in out {
            *x = self.sample(rng);
        }
    }
    /// `n` random draws in a new vector.
    fn samples(&self, rng: &mut Rng, n: usize) -> Vec<f64> {
        let mut v = vec![0.0; n];
        self.fill(rng, &mut v);
        v
    }
}

/// A discrete probability distribution on the non-negative integers.
pub trait Discrete {
    /// The probability mass function `P(X = k)`.
    fn pmf(&self, k: u64) -> f64 {
        self.ln_pmf(k).exp()
    }
    /// The natural logarithm of the probability mass at `k`.
    fn ln_pmf(&self, k: u64) -> f64;
    /// The cumulative distribution function `P(X <= k)`.
    fn cdf(&self, k: u64) -> f64;
    /// The survival function `P(X > k)`, computed directly.
    fn sf(&self, k: u64) -> f64 {
        1.0 - self.cdf(k)
    }
    /// The quantile function: the smallest `k` with `cdf(k) >= p`, as an
    /// `f64` so that an unbounded upper end can be `inf`. `NaN` unless `p`
    /// is in `[0, 1]`.
    fn ppf(&self, p: f64) -> f64;
    /// The inverse survival function: the smallest `k` with `sf(k) <= q`.
    fn isf(&self, q: f64) -> f64;
    /// The mean.
    fn mean(&self) -> f64;
    /// The variance.
    fn variance(&self) -> f64;
    /// The standard deviation.
    fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }
    /// The skewness.
    fn skewness(&self) -> f64;
    /// The excess kurtosis.
    fn kurtosis(&self) -> f64;
    /// The entropy, in nats.
    fn entropy(&self) -> f64;
    /// One random draw.
    fn sample(&self, rng: &mut Rng) -> u64;
    /// Fills `out` with random draws, without allocating.
    fn fill(&self, rng: &mut Rng, out: &mut [u64]) {
        for k in out {
            *k = self.sample(rng);
        }
    }
}

/// `true` for a probability in `[0, 1]` (so `false` for `NaN`).
pub(crate) fn is_prob(p: f64) -> bool {
    (0.0..=1.0).contains(&p)
}

/// Requires a finite, strictly positive parameter; `msg` is the static
/// error message (errors never allocate).
pub(crate) fn positive(msg: &'static str, v: f64) -> Result<f64> {
    if v > 0.0 && v.is_finite() {
        Ok(v)
    } else {
        Err(invalid(msg))
    }
}

/// Requires a finite parameter; `msg` is the static error message.
pub(crate) fn finite(msg: &'static str, v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(invalid(msg))
    }
}

/// Smallest integer `k` in `[lo, hi]` with `pred(k)` true, for a predicate
/// that is monotone (false then true). Returns `hi` if none is true below.
pub(crate) fn first_true(mut lo: u64, mut hi: u64, pred: impl Fn(u64) -> bool) -> u64 {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if pred(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// Trigamma `ψ'(x)` for `x > 0`: recurrence up to 6, then the asymptotic
/// series. Used by maximum-likelihood fits.
pub(crate) fn trigamma(mut x: f64) -> f64 {
    let mut acc = 0.0;
    while x < 6.0 {
        acc += 1.0 / (x * x);
        x += 1.0;
    }
    let x2 = 1.0 / (x * x);
    acc + 1.0 / x
        + x2 / 2.0
        + (1.0 / x) * x2 * (1.0 / 6.0 - x2 * (1.0 / 30.0 - x2 * (1.0 / 42.0 - x2 * (1.0 / 30.0))))
}

/// Entropy of a discrete distribution, summing `−p ln p` over `[lo, hi]`.
pub(crate) fn discrete_entropy(lo: u64, hi: u64, ln_pmf: impl Fn(u64) -> f64) -> f64 {
    let mut h = 0.0;
    for k in lo..=hi {
        let lp = ln_pmf(k);
        if lp > f64::NEG_INFINITY {
            h -= lp.exp() * lp;
        }
    }
    h
}

/// Checks that data is non-empty and NaN-free and returns its length as
/// `f64`.
pub(crate) fn data_len(data: &[f64]) -> Result<f64> {
    crate::error::check_data(data)?;
    Ok(data.len() as f64)
}

/// `ln(√(2π))`.
pub(crate) const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

/// The Stirling error `ln(n!) − ln(√(2πn) (n/e)^n)` (Loader, 2000).
pub(crate) fn stirling_error(n: f64) -> f64 {
    if n <= 15.0 {
        if n == 0.0 {
            return LN_SQRT_2PI;
        }
        return crate::special::ln_gamma(n + 1.0) - (n + 0.5) * n.ln() + n - LN_SQRT_2PI;
    }
    const S0: f64 = 1.0 / 12.0;
    const S1: f64 = 1.0 / 360.0;
    const S2: f64 = 1.0 / 1260.0;
    const S3: f64 = 1.0 / 1680.0;
    const S4: f64 = 1.0 / 1188.0;
    let nn = n * n;
    if n > 500.0 {
        (S0 - S1 / nn) / n
    } else if n > 80.0 {
        (S0 - (S1 - S2 / nn) / nn) / n
    } else if n > 35.0 {
        (S0 - (S1 - (S2 - S3 / nn) / nn) / nn) / n
    } else {
        (S0 - (S1 - (S2 - (S3 - S4 / nn) / nn) / nn) / nn) / n
    }
}

/// The deviance term `x ln(x/m) + m − x`, computed without cancellation
/// when `x` is close to `m` (Loader, 2000).
pub(crate) fn bd0(x: f64, m: f64) -> f64 {
    if (x - m).abs() < 0.1 * (x + m) {
        let v = (x - m) / (x + m);
        let mut s = (x - m) * v;
        let mut ej = 2.0 * x * v;
        let v2 = v * v;
        let mut j = 1.0;
        loop {
            ej *= v2;
            j += 2.0;
            let s1 = s + ej / j;
            if s1 == s {
                return s1;
            }
            s = s1;
        }
    }
    x * (x / m).ln() + m - x
}

/// The regularized incomplete beta `(I_x(a, b), 1 − I_x(a, b))` given both
/// `x` and `y = 1 − x`, each computed accurately by the caller. Evaluates
/// whichever side converges directly, so neither tail loses precision to
/// cancellation or to rounding in `1 − x`.
pub(crate) fn beta_inc_pair(a: f64, b: f64, x: f64, y: f64) -> (f64, f64) {
    use crate::special::beta_inc;
    if x < (a + 1.0) / (a + b + 2.0) {
        let lower = beta_inc(a, b, x).unwrap_or(f64::NAN);
        (lower, 1.0 - lower)
    } else {
        let upper = beta_inc(b, a, y).unwrap_or(f64::NAN);
        (1.0 - upper, upper)
    }
}

/// Requires NaN-free data with at least `n` values.
pub(crate) fn check_len(data: &[f64], n: usize) -> Result<()> {
    crate::error::check_data(data)?;
    if data.len() < n {
        return Err(crate::StatError::NotEnoughData {
            needed: n,
            got: data.len(),
        });
    }
    Ok(())
}
