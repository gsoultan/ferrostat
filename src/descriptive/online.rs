//! Streaming statistics in constant memory.

use super::kernels;
use crate::error::{Result, StatError};

/// Mean, variance, skewness, kurtosis, minimum and maximum, updated one
/// value at a time in constant memory.
///
/// Suited to data that arrives continuously, such as request latencies,
/// sensor readings or metrics. Updates use Welford's algorithm extended to
/// higher moments (Pébay, 2008), and two accumulators can be
/// [`merge`](Self::merge)d, so data can be processed in parallel chunks.
///
/// ```
/// use ferrostat::descriptive::OnlineStats;
///
/// let mut s = OnlineStats::new();
/// for x in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
///     s.push(x).unwrap();
/// }
/// assert_eq!(s.mean(), 5.0);
/// assert!((s.population_variance() - 4.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OnlineStats {
    n: u64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    min: f64,
    max: f64,
}

impl Default for OnlineStats {
    fn default() -> Self {
        Self::new()
    }
}

impl OnlineStats {
    /// An empty accumulator.
    pub fn new() -> Self {
        Self {
            n: 0,
            mean: 0.0,
            m2: 0.0,
            m3: 0.0,
            m4: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    /// Adds one value. `NaN` is rejected and leaves the state unchanged.
    #[inline]
    pub fn push(&mut self, x: f64) -> Result<()> {
        if x.is_nan() {
            return Err(StatError::NaNInput);
        }
        let n1 = self.n as f64;
        self.n += 1;
        let n = self.n as f64;
        let delta = x - self.mean;
        let delta_n = delta / n;
        let delta_n2 = delta_n * delta_n;
        let term1 = delta * delta_n * n1;
        self.mean += delta_n;
        self.m4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * self.m2
            - 4.0 * delta_n * self.m3;
        self.m3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * self.m2;
        self.m2 += term1;
        self.min = self.min.min(x);
        self.max = self.max.max(x);
        Ok(())
    }

    /// Adds every value from an iterator. Stops at the first `NaN`.
    pub fn extend<I: IntoIterator<Item = f64>>(&mut self, values: I) -> Result<()> {
        for x in values {
            self.push(x)?;
        }
        Ok(())
    }

    /// Adds every value of a slice as one batch.
    ///
    /// Much faster than pushing one value at a time: the batch's moments
    /// are computed with the vectorized two-pass kernels and then
    /// [`merge`](Self::merge)d in, which is also more accurate. The update is
    /// all-or-nothing: if the slice contains `NaN`, nothing is added.
    pub fn extend_from_slice(&mut self, data: &[f64]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        let center = kernels::checked_center(data)?;
        let mean = center.hi;
        if !mean.is_finite() {
            // Infinite values: the incremental updates handle them as
            // `push` always has.
            let mut next = *self;
            for &x in data {
                next.push(x)?;
            }
            *self = next;
            return Ok(());
        }
        let (min, max) = kernels::checked_min_max(data)?;
        let [s1, s2, s3, s4] = kernels::central_sums(data, center);
        let n = data.len() as f64;
        let batch = OnlineStats {
            n: data.len() as u64,
            mean,
            m2: s2 - s1 * s1 / n,
            m3: s3,
            m4: s4,
            min,
            max,
        };
        *self = self.merge(&batch);
        Ok(())
    }

    /// Builds an accumulator from a slice (see [`extend_from_slice`](Self::extend_from_slice)).
    pub fn from_slice(data: &[f64]) -> Result<Self> {
        let mut s = Self::new();
        s.extend_from_slice(data)?;
        Ok(s)
    }

    /// Combines two accumulators as if all values had been pushed into one.
    #[must_use]
    pub fn merge(&self, other: &OnlineStats) -> OnlineStats {
        if self.n == 0 {
            return *other;
        }
        if other.n == 0 {
            return *self;
        }
        let (na, nb) = (self.n as f64, other.n as f64);
        let n = na + nb;
        let delta = other.mean - self.mean;
        let d2 = delta * delta;
        let mean = self.mean + delta * nb / n;
        let m2 = self.m2 + other.m2 + d2 * na * nb / n;
        let m3 = self.m3
            + other.m3
            + d2 * delta * na * nb * (na - nb) / (n * n)
            + 3.0 * delta * (na * other.m2 - nb * self.m2) / n;
        let m4 = self.m4
            + other.m4
            + d2 * d2 * na * nb * (na * na - na * nb + nb * nb) / (n * n * n)
            + 6.0 * d2 * (na * na * other.m2 + nb * nb * self.m2) / (n * n)
            + 4.0 * delta * (na * other.m3 - nb * self.m3) / n;
        OnlineStats {
            n: self.n + other.n,
            mean,
            m2,
            m3,
            m4,
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    /// Number of values seen.
    pub fn count(&self) -> u64 {
        self.n
    }

    /// True if no values have been pushed.
    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// Mean (`NaN` when empty).
    pub fn mean(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            self.mean
        }
    }

    /// Sample variance, dividing by `n − 1` (`NaN` with fewer than 2 values).
    pub fn variance(&self) -> f64 {
        if self.n < 2 {
            f64::NAN
        } else {
            self.m2 / (self.n - 1) as f64
        }
    }

    /// Population variance, dividing by `n` (`NaN` when empty).
    pub fn population_variance(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            self.m2 / self.n as f64
        }
    }

    /// Sample standard deviation.
    pub fn std_dev(&self) -> f64 {
        self.variance().sqrt()
    }

    /// Population standard deviation.
    pub fn population_std_dev(&self) -> f64 {
        self.population_variance().sqrt()
    }

    /// Skewness, the biased moment coefficient `g₁` (`NaN` when undefined).
    pub fn skewness(&self) -> f64 {
        if self.n == 0 || self.m2 == 0.0 {
            return f64::NAN;
        }
        (self.n as f64).sqrt() * self.m3 / self.m2.powf(1.5)
    }

    /// Excess kurtosis, the biased `g₂` (`NaN` when undefined).
    pub fn kurtosis(&self) -> f64 {
        if self.n == 0 || self.m2 == 0.0 {
            return f64::NAN;
        }
        self.n as f64 * self.m4 / (self.m2 * self.m2) - 3.0
    }

    /// Smallest value seen (`NaN` when empty).
    pub fn min(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            self.min
        }
    }

    /// Largest value seen (`NaN` when empty).
    pub fn max(&self) -> f64 {
        if self.n == 0 {
            f64::NAN
        } else {
            self.max
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptive::{kurtosis_with, mean, skewness_with, variance};

    #[test]
    fn matches_batch() {
        let d: Vec<f64> = (0..100)
            .map(|i| ((i * 37) % 101) as f64 * 0.37 + (i as f64).sqrt())
            .collect();
        let s = OnlineStats::from_slice(&d).unwrap();
        assert!((s.mean() - mean(&d).unwrap()).abs() < 1e-12);
        assert!((s.variance() - variance(&d).unwrap()).abs() < 1e-10);
        assert!((s.skewness() - skewness_with(&d, true).unwrap()).abs() < 1e-10);
        assert!((s.kurtosis() - kurtosis_with(&d, true, true).unwrap()).abs() < 1e-10);
    }

    #[test]
    fn merge_equals_sequential() {
        let d: Vec<f64> = (0..57)
            .map(|i| (i as f64 * 1.3).sin() * 10.0 + i as f64)
            .collect();
        let whole = OnlineStats::from_slice(&d).unwrap();
        let a = OnlineStats::from_slice(&d[..20]).unwrap();
        let b = OnlineStats::from_slice(&d[20..]).unwrap();
        let m = a.merge(&b);
        assert_eq!(m.count(), whole.count());
        for (x, y) in [
            (m.mean(), whole.mean()),
            (m.variance(), whole.variance()),
            (m.skewness(), whole.skewness()),
            (m.kurtosis(), whole.kurtosis()),
            (m.min(), whole.min()),
            (m.max(), whole.max()),
        ] {
            assert!((x - y).abs() < 1e-10, "{x} vs {y}");
        }
        assert_eq!(OnlineStats::new().merge(&a), a);
    }

    #[test]
    fn rejects_nan_and_handles_empty() {
        let mut s = OnlineStats::new();
        assert!(s.mean().is_nan());
        assert!(s.push(f64::NAN).is_err());
        assert!(s.is_empty());
        s.push(3.0).unwrap();
        assert!(s.variance().is_nan());
        assert_eq!(s.population_variance(), 0.0);
        // Batches are all-or-nothing.
        assert!(s.extend_from_slice(&[1.0, f64::NAN]).is_err());
        assert_eq!(s.count(), 1);
    }

    #[test]
    fn batch_matches_pushes() {
        let d: Vec<f64> = (0..1003)
            .map(|i| (i as f64 * 0.7).cos() * 3.0 + 5.0)
            .collect();
        let mut pushed = OnlineStats::new();
        pushed.extend(d.iter().copied()).unwrap();
        let mut batched = OnlineStats::new();
        batched.extend_from_slice(&d[..10]).unwrap();
        batched.extend_from_slice(&d[10..]).unwrap();
        assert_eq!(pushed.count(), batched.count());
        for (x, y) in [
            (pushed.mean(), batched.mean()),
            (pushed.variance(), batched.variance()),
            (pushed.skewness(), batched.skewness()),
            (pushed.kurtosis(), batched.kurtosis()),
            (pushed.min(), batched.min()),
            (pushed.max(), batched.max()),
        ] {
            assert!((x - y).abs() < 1e-9, "{x} vs {y}");
        }
    }
}
