//! The categorical distribution over `0..k`.

use super::{is_prob, Discrete};
use crate::error::{invalid, Result, StatError};
use crate::random::Rng;

/// A distribution over the categories `0..k` with probabilities `p₀ …
/// p_{k−1}` (normalized to sum to one), as `torch.distributions.
/// Categorical`. The CDF and survival function are stored with
/// compensated sums, so sampling and quantiles take `O(log k)` and never
/// allocate.
#[derive(Debug, Clone, PartialEq)]
pub struct Categorical {
    probs: Vec<f64>,
    /// `P(X <= k)`.
    cdf: Vec<f64>,
    /// `P(X > k)`.
    sf: Vec<f64>,
}

/// Neumaier's compensated running sums of `v`, from the left.
fn running(v: impl Iterator<Item = f64>, out: &mut Vec<f64>) {
    let (mut s, mut c) = (0.0f64, 0.0f64);
    for x in v {
        let t = s + x;
        c += if s.abs() >= x.abs() {
            (s - t) + x
        } else {
            (x - t) + s
        };
        s = t;
        out.push(s + c);
    }
}

impl Categorical {
    /// A categorical distribution with weights `probs` (non-negative,
    /// finite, at least one positive), divided by their sum.
    pub fn new(probs: &[f64]) -> Result<Self> {
        if probs.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if probs.iter().any(|p| p.is_nan()) {
            return Err(StatError::NaNInput);
        }
        if probs.iter().any(|&p| !(p >= 0.0 && p.is_finite())) {
            return Err(invalid("probabilities must be finite and >= 0"));
        }
        let mut total = Vec::with_capacity(probs.len());
        running(probs.iter().copied(), &mut total);
        let sum = total.last().copied().unwrap_or(0.0);
        if !(sum > 0.0 && sum.is_finite()) {
            return Err(invalid("probabilities must have a positive, finite sum"));
        }
        Ok(Self::build(probs.iter().map(|p| p / sum).collect()))
    }

    /// A categorical distribution with probabilities `softmax(logits)`;
    /// logits must be finite.
    pub fn from_logits(logits: &[f64]) -> Result<Self> {
        if logits.is_empty() {
            return Err(StatError::EmptyInput);
        }
        if logits.iter().any(|v| v.is_nan()) {
            return Err(StatError::NaNInput);
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(invalid("logits must be finite"));
        }
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = logits.iter().map(|v| (v - m).exp()).collect();
        Self::new(&e)
    }

    fn build(probs: Vec<f64>) -> Self {
        let k = probs.len();
        let mut cdf = Vec::with_capacity(k);
        running(probs.iter().copied(), &mut cdf);
        let mut sf = Vec::with_capacity(k);
        // P(X > k) sums the tail from the right.
        sf.push(0.0);
        running(probs.iter().rev().copied(), &mut sf);
        sf.pop();
        sf.reverse();
        for (c, s) in cdf.iter_mut().zip(&sf) {
            // Each is at most one; the last CDF value is exactly one.
            *c = c.min(1.0);
            if *s == 0.0 {
                *c = 1.0;
            }
        }
        Self { probs, cdf, sf }
    }

    /// The number of categories `k`.
    pub fn n_categories(&self) -> usize {
        self.probs.len()
    }

    /// The normalized probabilities.
    pub fn probs(&self) -> &[f64] {
        &self.probs
    }

    /// The maximum-likelihood fit over `k` categories: each category's
    /// share of `data`. Values must be below `k`.
    pub fn fit(data: &[u64], k: usize) -> Result<Self> {
        if data.is_empty() || k == 0 {
            return Err(StatError::EmptyInput);
        }
        let mut counts = vec![0.0; k];
        for &v in data {
            match usize::try_from(v).ok().and_then(|i| counts.get_mut(i)) {
                Some(c) => *c += 1.0,
                None => return Err(invalid("category outside 0..k")),
            }
        }
        Self::new(&counts)
    }

    /// `Σ (k − mean)^m p_k`.
    fn central(&self, m: i32) -> f64 {
        let mu = self.mean();
        self.probs
            .iter()
            .enumerate()
            .map(|(k, p)| (k as f64 - mu).powi(m) * p)
            .sum()
    }
}

impl Discrete for Categorical {
    fn pmf(&self, k: u64) -> f64 {
        usize::try_from(k)
            .ok()
            .and_then(|i| self.probs.get(i))
            .copied()
            .unwrap_or(0.0)
    }
    fn ln_pmf(&self, k: u64) -> f64 {
        self.pmf(k).ln()
    }
    fn cdf(&self, k: u64) -> f64 {
        usize::try_from(k)
            .ok()
            .and_then(|i| self.cdf.get(i))
            .copied()
            .unwrap_or(1.0)
    }
    fn sf(&self, k: u64) -> f64 {
        usize::try_from(k)
            .ok()
            .and_then(|i| self.sf.get(i))
            .copied()
            .unwrap_or(0.0)
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        self.cdf.partition_point(|&c| c < p) as f64
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        self.sf.partition_point(|&s| s > q) as f64
    }
    fn mean(&self) -> f64 {
        self.probs
            .iter()
            .enumerate()
            .map(|(k, p)| k as f64 * p)
            .sum()
    }
    fn variance(&self) -> f64 {
        self.central(2)
    }
    fn skewness(&self) -> f64 {
        self.central(3) / self.central(2).powf(1.5)
    }
    fn kurtosis(&self) -> f64 {
        let v = self.central(2);
        self.central(4) / (v * v) - 3.0
    }
    fn entropy(&self) -> f64 {
        self.probs
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|p| -p * p.ln())
            .sum()
    }
    fn sample(&self, rng: &mut Rng) -> u64 {
        let u = rng.next_f64();
        // The first category whose CDF passes u; never one of zero mass.
        let k = self.cdf.partition_point(|&c| c <= u);
        k.min(self.probs.len().saturating_sub(1)) as u64
    }
}
