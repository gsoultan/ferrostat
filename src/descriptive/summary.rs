//! A one-call summary of a data set.

use std::fmt;

use super::{kurtosis_with, mean, pstd_dev, quantiles, skewness_with, std_dev, QuantileMethod};
use crate::error::{check_data, Result};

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
pub fn describe(data: &[f64]) -> Result<Summary> {
    check_data(data)?;
    let q = quantiles(data, &[0.0, 0.25, 0.5, 0.75, 1.0], QuantileMethod::Linear)?;
    let constant = pstd_dev(data)? == 0.0;
    Ok(Summary {
        count: data.len(),
        mean: mean(data)?,
        std_dev: if data.len() > 1 {
            std_dev(data)?
        } else {
            f64::NAN
        },
        min: q[0],
        q1: q[1],
        median: q[2],
        q3: q[3],
        max: q[4],
        skewness: if constant {
            f64::NAN
        } else {
            skewness_with(data, true)?
        },
        kurtosis: if constant {
            f64::NAN
        } else {
            kurtosis_with(data, true, true)?
        },
    })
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
