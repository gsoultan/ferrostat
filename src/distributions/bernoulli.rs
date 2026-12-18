//! The Bernoulli distribution.

use super::{is_prob, Discrete};
use crate::error::{invalid, Result};
use crate::random::Rng;

/// The Bernoulli distribution: 1 with probability `p`, else 0. SciPy's
/// `bernoulli(p)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bernoulli {
    p: f64,
    /// `1 − p`, kept separately so that a fit from a logit keeps both
    /// tails' precision.
    q: f64,
}

impl Bernoulli {
    /// A Bernoulli distribution with `p` in `[0, 1]`.
    pub fn new(p: f64) -> Result<Self> {
        if !is_prob(p) {
            return Err(invalid("p must be in [0, 1]"));
        }
        Ok(Self { p, q: 1.0 - p })
    }

    /// A Bernoulli distribution with `p = 1 / (1 + e^(−logit))`, a finite
    /// log-odds.
    pub fn from_logit(logit: f64) -> Result<Self> {
        if !logit.is_finite() {
            return Err(invalid("logit must be finite"));
        }
        let sig = |z: f64| {
            if z >= 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let e = z.exp();
                e / (1.0 + e)
            }
        };
        Ok(Self {
            p: sig(logit),
            q: sig(-logit),
        })
    }

    /// The probability of a 1.
    pub fn p(&self) -> f64 {
        self.p
    }

    /// `1 − p`.
    pub(super) fn q(&self) -> f64 {
        self.q
    }

    /// The log-odds `ln(p / (1 − p))`.
    pub fn logit(&self) -> f64 {
        self.p.ln() - self.q.ln()
    }

    /// The maximum-likelihood fit: `p` is the share of ones. Every value
    /// must be 0 or 1.
    pub fn fit(data: &[u64]) -> Result<Self> {
        if data.is_empty() {
            return Err(crate::error::StatError::EmptyInput);
        }
        let mut ones = 0usize;
        for &k in data {
            match k {
                0 => {}
                1 => ones += 1,
                _ => return Err(invalid("bernoulli fit needs 0/1 data")),
            }
        }
        Self::new(ones as f64 / data.len() as f64)
    }

    /// `ln p` and `ln(1 − p)`, each from the more precise of `p` and `q`.
    pub(super) fn ln_pq(&self) -> (f64, f64) {
        if self.p < 0.5 {
            (self.p.ln(), (-self.p).ln_1p())
        } else {
            ((-self.q).ln_1p(), self.q.ln())
        }
    }
}

impl Discrete for Bernoulli {
    fn pmf(&self, k: u64) -> f64 {
        match k {
            0 => self.q,
            1 => self.p,
            _ => 0.0,
        }
    }
    fn ln_pmf(&self, k: u64) -> f64 {
        let (lp, lq) = self.ln_pq();
        match k {
            0 => lq,
            1 => lp,
            _ => f64::NEG_INFINITY,
        }
    }
    fn cdf(&self, k: u64) -> f64 {
        if k == 0 {
            self.q
        } else {
            1.0
        }
    }
    fn sf(&self, k: u64) -> f64 {
        if k == 0 {
            self.p
        } else {
            0.0
        }
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            f64::NAN
        } else if p <= self.q {
            0.0
        } else {
            1.0
        }
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            f64::NAN
        } else if self.p <= q {
            0.0
        } else {
            1.0
        }
    }
    fn mean(&self) -> f64 {
        self.p
    }
    fn variance(&self) -> f64 {
        self.p * self.q
    }
    fn skewness(&self) -> f64 {
        (self.q - self.p) / (self.p * self.q).sqrt()
    }
    fn kurtosis(&self) -> f64 {
        let pq = self.p * self.q;
        (1.0 - 6.0 * pq) / pq
    }
    fn entropy(&self) -> f64 {
        let (lp, lq) = self.ln_pq();
        let term = |w: f64, l: f64| if w > 0.0 { -w * l } else { 0.0 };
        term(self.p, lp) + term(self.q, lq)
    }
    fn sample(&self, rng: &mut Rng) -> u64 {
        u64::from(rng.next_f64() < self.p)
    }
}
