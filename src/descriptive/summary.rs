//! A one-call summary of a data set.

use std::fmt;

use super::kernels;
use super::quantile::{quantiles_in_place, QuantileMethod};
use super::shape::{kurtosis_from, skewness_from};
use crate::error::Result;

/// Summary statistics returned by [`describe`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Number of values.
    pub count: usize,
    /// Arithmetic mean.
    pub mean: f64,
    /// Sample standard deviation (`n − 1`); `NaN` for a single value.
    pub std_dev: f64,
    /// Smallest value.
    pub min: f64,
    /// First quartile (type 7).
    pub q1: f64,
    /// Median.
    pub median: f64,
    /// Third quartile (type 7).
    pub q3: f64,
    /// Largest value.
    pub max: f64,
    /// Biased skewness `g₁`; `NaN` for constant data.
    pub skewness: f64,
    /// Biased excess kurtosis `g₂`; `NaN` for constant data.
    pub kurtosis: f64,
}

/// Count, mean, standard deviation, five-number summary, skewness and
/// kurtosis in one call (like pandas' `describe` plus shape).
///
/// Four passes over the data plus partial selection for the quartiles,
/// `O(n)` expected time overall. Inputs of up to 512 values are handled on
/// the stack; larger ones use one scratch copy. Use [`describe_in_place`]
/// to avoid the copy.
pub fn describe(data: &[f64]) -> Result<Summary> {
    let partial = Moments::of(data)?;
    kernels::with_scratch(data, |buf| partial.finish(buf))
}

/// [`describe`] on a buffer the caller owns, reordering it instead of
/// copying it. Allocation-free. Afterwards `buf` holds the same values in
/// an unspecified order.
pub fn describe_in_place(buf: &mut [f64]) -> Result<Summary> {
    let partial = Moments::of(buf)?;
    partial.finish(buf)
}

/// Everything in a [`Summary`] except the quartiles.
struct Moments {
    count: usize,
    mean: f64,
    ssd: f64,
    m3: f64,
    m4: f64,
    min: f64,
    max: f64,
}

impl Moments {
    fn of(data: &[f64]) -> Result<Self> {
        // Rejects empty input and NaN.
        let (min, max) = kernels::checked_min_max(data)?;
        let center = kernels::checked_center(data)?;
        let mean = center.hi;
        let nf = data.len() as f64;
        let [s1, s2, s3, s4] = kernels::central_sums(data, center);
        Ok(Self {
            count: data.len(),
            mean,
            ssd: s2 - s1 * s1 / nf,
            m3: s3 / nf,
            m4: s4 / nf,
            min,
            max,
        })
    }

    fn finish(self, buf: &mut [f64]) -> Result<Summary> {
        let mut q = [0.0; 3];
        quantiles_in_place(buf, &[0.25, 0.5, 0.75], QuantileMethod::Linear, &mut q)?;
        let [q1, median, q3] = q;
        let n = self.count as f64;
        let m2 = self.ssd / n;
        let constant = m2 == 0.0;
        Ok(Summary {
            count: self.count,
            mean: self.mean,
            std_dev: if self.count > 1 {
                (self.ssd / (n - 1.0)).sqrt()
            } else {
                f64::NAN
            },
            min: self.min,
            q1,
            median,
            q3,
            max: self.max,
            skewness: if constant {
                f64::NAN
            } else {
                skewness_from(n, m2, self.m3, true)?
            },
            kurtosis: if constant {
                f64::NAN
            } else {
                kurtosis_from(n, m2, self.m4, true, true)?
            },
        })
    }
}

impl fmt::Display for Summary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let p = f.precision().unwrap_or(4);
        let rows = [
            ("mean", self.mean),
            ("std", self.std_dev),
            ("min", self.min),
            ("25%", self.q1),
            ("50%", self.median),
            ("75%", self.q3),
            ("max", self.max),
            ("skewness", self.skewness),
            ("kurtosis", self.kurtosis),
        ];
        writeln!(f, "{:<9} {}", "count", self.count)?;
        for (i, (name, v)) in rows.iter().enumerate() {
            write!(f, "{name:<9} {v:.p$}")?;
            if i + 1 < rows.len() {
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary() {
        let s = describe(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert_eq!(s.count, 5);
        assert_eq!(s.mean, 3.0);
        assert_eq!(
            (s.min, s.q1, s.median, s.q3, s.max),
            (1.0, 2.0, 3.0, 4.0, 5.0)
        );
        assert_eq!(s.skewness, 0.0);
        let text = format!("{s:.2}");
        assert!(text.contains("mean      3.00"));
        let one = describe(&[7.0]).unwrap();
        assert!(one.std_dev.is_nan() && one.skewness.is_nan());
    }
}
