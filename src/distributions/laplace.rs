//! The Laplace (double exponential) distribution.

use super::{data_len, finite, is_prob, positive, Continuous};
use crate::error::Result;
use crate::random::Rng;

/// The Laplace distribution with location `μ` and scale `b`, density
/// `e^(−|x − μ|/b) / (2b)`. SciPy's `laplace(loc=μ, scale=b)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Laplace {
    loc: f64,
    scale: f64,
}

impl Laplace {
    /// A Laplace distribution with finite `loc` and `scale > 0`.
    pub fn new(loc: f64, scale: f64) -> Result<Self> {
        Ok(Self {
            loc: finite("loc must be finite", loc)?,
            scale: positive("scale must be finite and > 0", scale)?,
        })
    }

    /// The location `μ`.
    pub fn loc(&self) -> f64 {
        self.loc
    }

    /// The scale `b`.
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The maximum-likelihood fit (SciPy's `laplace.fit`): `μ` is the
    /// median and `b` the mean absolute deviation from it. Copies the
    /// data once to find the median.
    pub fn fit(data: &[f64]) -> Result<Self> {
        let n = data_len(data)?;
        let mut v = data.to_vec();
        let mid = v.len() / 2;
        v.select_nth_unstable_by(mid, f64::total_cmp);
        let hi = v.get(mid).copied().unwrap_or(f64::NAN);
        let median = if v.len() % 2 == 1 {
            hi
        } else {
            let lo = v
                .get(..mid)
                .and_then(|h| h.iter().copied().max_by(f64::total_cmp))
                .unwrap_or(hi);
            lo + (hi - lo) / 2.0
        };
        let dev = data.iter().map(|x| (x - median).abs()).sum::<f64>() / n;
        Self::new(median, dev)
    }
}

impl Continuous for Laplace {
    fn ln_pdf(&self, x: f64) -> f64 {
        -(2.0 * self.scale).ln() - (x - self.loc).abs() / self.scale
    }
    fn cdf(&self, x: f64) -> f64 {
        let z = (x - self.loc) / self.scale;
        if z.is_nan() {
            f64::NAN
        } else if z <= 0.0 {
            0.5 * z.exp()
        } else {
            1.0 - 0.5 * (-z).exp()
        }
    }
    fn sf(&self, x: f64) -> f64 {
        let z = (x - self.loc) / self.scale;
        if z.is_nan() {
            f64::NAN
        } else if z >= 0.0 {
            0.5 * (-z).exp()
        } else {
            1.0 - 0.5 * z.exp()
        }
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        if p <= 0.5 {
            self.loc + self.scale * (2.0 * p).ln()
        } else {
            self.loc - self.scale * (2.0 * (1.0 - p)).ln()
        }
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        if q <= 0.5 {
            self.loc - self.scale * (2.0 * q).ln()
        } else {
            self.loc + self.scale * (2.0 * (1.0 - q)).ln()
        }
    }
    fn mean(&self) -> f64 {
        self.loc
    }
    fn variance(&self) -> f64 {
        2.0 * self.scale * self.scale
    }
    fn median(&self) -> f64 {
        self.loc
    }
    fn skewness(&self) -> f64 {
        0.0
    }
    fn kurtosis(&self) -> f64 {
        3.0
    }
    fn entropy(&self) -> f64 {
        1.0 + (2.0 * self.scale).ln()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        // A random sign times an exponential draw.
        let bits = rng.next_u64();
        // The top 53 bits give u in [0, 1) and the lowest bit the sign.
        let u = (bits >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
        let e = -(-u).ln_1p();
        if bits & 1 == 0 {
            self.loc + self.scale * e
        } else {
            self.loc - self.scale * e
        }
    }
}
