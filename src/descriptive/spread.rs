//! Measures of spread.

use super::{mean, median, quantile, sorted};
use crate::error::{check_data, check_len, invalid, Result};

/// Sum of squared deviations from the mean, using a corrected two-pass
/// algorithm (more accurate than the textbook `E[x²] − E[x]²`, which loses
/// precision badly).
fn sum_sq_dev(data: &[f64]) -> Result<f64> {
    let m = mean(data)?;
    let (mut ss, mut comp) = (0.0, 0.0);
    for &x in data {
        let d = x - m;
        ss += d * d;
        comp += d;
    }
    Ok(ss - comp * comp / data.len() as f64)
}

/// Sample variance (divides by `n − 1`). Needs at least two values.
pub fn variance(data: &[f64]) -> Result<f64> {
    check_len(data, 2)?;
    Ok(sum_sq_dev(data)? / (data.len() - 1) as f64)
}

/// Population variance (divides by `n`).
pub fn pvariance(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    Ok(sum_sq_dev(data)? / data.len() as f64)
}

/// Sample standard deviation. Needs at least two values.
pub fn std_dev(data: &[f64]) -> Result<f64> {
    Ok(variance(data)?.sqrt())
}

/// Population standard deviation.
pub fn pstd_dev(data: &[f64]) -> Result<f64> {
    Ok(pvariance(data)?.sqrt())
}

/// Smallest value.
pub fn min(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    Ok(data.iter().copied().fold(f64::INFINITY, f64::min))
}

/// Largest value.
pub fn max(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    Ok(data.iter().copied().fold(f64::NEG_INFINITY, f64::max))
}

/// `max − min`.
pub fn range(data: &[f64]) -> Result<f64> {
    Ok(max(data)? - min(data)?)
}

/// Interquartile range, `Q3 − Q1`, with the default (type 7) quantiles.
pub fn iqr(data: &[f64]) -> Result<f64> {
    let s = sorted(data);
    check_data(data)?;
    Ok(quantile(&s, 0.75)? - quantile(&s, 0.25)?)
}

/// Median absolute deviation, `scale · median(|x − median(x)|)`.
///
/// Use `scale = 1.0` for the raw MAD, or `scale = 1.4826` to make it a
/// consistent estimator of the standard deviation for normal data (SciPy's
/// `scale="normal"`).
pub fn median_abs_deviation(data: &[f64], scale: f64) -> Result<f64> {
    if !(scale > 0.0) || !scale.is_finite() {
        return Err(invalid("scale must be > 0"));
    }
    let m = median(data)?;
    let dev: Vec<f64> = data.iter().map(|x| (x - m).abs()).collect();
    Ok(scale * median(&dev)?)
}

/// Coefficient of variation: sample standard deviation divided by the mean.
pub fn coefficient_of_variation(data: &[f64]) -> Result<f64> {
    let m = mean(data)?;
    if m == 0.0 {
        return Err(invalid(
            "coefficient of variation is undefined when the mean is 0",
        ));
    }
    Ok(std_dev(data)? / m)
}

/// Standard error of the mean: `std_dev / √n`.
pub fn sem(data: &[f64]) -> Result<f64> {
    Ok(std_dev(data)? / (data.len() as f64).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread() {
        let d = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        assert_eq!(pvariance(&d).unwrap(), 4.0);
        assert_eq!(pstd_dev(&d).unwrap(), 2.0);
        assert!((variance(&d).unwrap() - 32.0 / 7.0).abs() < 1e-12);
        assert_eq!(range(&d).unwrap(), 7.0);
        assert!(variance(&[1.0]).is_err());
        assert_eq!(
            median_abs_deviation(&[1.0, 1.0, 2.0, 2.0, 4.0, 6.0, 9.0], 1.0).unwrap(),
            1.0
        );
    }

    #[test]
    fn variance_is_stable_with_large_offset() {
        let d: Vec<f64> = [4.0, 7.0, 13.0, 16.0].iter().map(|x| x + 1e9).collect();
        assert!((variance(&d).unwrap() - 30.0).abs() < 1e-6);
    }
}
