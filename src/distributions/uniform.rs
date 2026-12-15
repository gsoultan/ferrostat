//! The continuous uniform distribution.

use super::{data_len, finite, is_prob, Continuous};
use crate::error::{invalid, Result};
use crate::random::Rng;

/// The continuous uniform distribution on `[low, high]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Uniform {
    low: f64,
    high: f64,
}

impl Uniform {
    /// A uniform distribution on `[low, high]` with finite `low < high`.
    pub fn new(low: f64, high: f64) -> Result<Self> {
        let (low, high) = (
            finite("low must be finite", low)?,
            finite("high must be finite", high)?,
        );
        if !(low < high) {
            return Err(invalid("uniform needs low < high"));
        }
        Ok(Self { low, high })
    }

    /// The lower end.
    pub fn low(&self) -> f64 {
        self.low
    }

    /// The upper end.
    pub fn high(&self) -> f64 {
        self.high
    }

    /// The maximum-likelihood fit: the data's minimum and maximum.
    pub fn fit(data: &[f64]) -> Result<Self> {
        data_len(data)?;
        let lo = data.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Self::new(lo, hi)
    }

    fn width(&self) -> f64 {
        self.high - self.low
    }
}

impl Continuous for Uniform {
    fn pdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            f64::NAN
        } else if (self.low..=self.high).contains(&x) {
            1.0 / self.width()
        } else {
            0.0
        }
    }
    fn ln_pdf(&self, x: f64) -> f64 {
        self.pdf(x).ln()
    }
    fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        ((x - self.low) / self.width()).clamp(0.0, 1.0)
    }
    fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        ((self.high - x) / self.width()).clamp(0.0, 1.0)
    }
    fn ppf(&self, p: f64) -> f64 {
        if !is_prob(p) {
            return f64::NAN;
        }
        self.low + p * self.width()
    }
    fn isf(&self, q: f64) -> f64 {
        if !is_prob(q) {
            return f64::NAN;
        }
        self.high - q * self.width()
    }
    fn mean(&self) -> f64 {
        0.5 * (self.low + self.high)
    }
    fn variance(&self) -> f64 {
        self.width() * self.width() / 12.0
    }
    fn skewness(&self) -> f64 {
        0.0
    }
    fn kurtosis(&self) -> f64 {
        -1.2
    }
    fn entropy(&self) -> f64 {
        self.width().ln()
    }
    fn sample(&self, rng: &mut Rng) -> f64 {
        self.low + self.width() * rng.next_f64()
    }
}
