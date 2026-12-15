//! Measures of spread.

use super::kernels;
use super::median_in_place;
use super::quantile::{quantiles_in_place, QuantileMethod};
use crate::error::{check_data, invalid, Result};

/// Sample variance (divides by `n − 1`). Needs at least two values.
///
/// Corrected two-pass algorithm (far more accurate than the textbook
/// `E[x²] − E[x]²`); three vectorizable passes, no allocation.
pub fn variance(data: &[f64]) -> Result<f64> {
    kernels::require_len(data, 2)?;
    let (_, ssd) = kernels::mean_and_ssd(data)?;
    Ok(ssd / (data.len() - 1) as f64)
}

/// Population variance (divides by `n`).
pub fn pvariance(data: &[f64]) -> Result<f64> {
    let (_, ssd) = kernels::mean_and_ssd(data)?;
    Ok(ssd / data.len() as f64)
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
    Ok(kernels::checked_min_max(data)?.0)
}

/// Largest value.
pub fn max(data: &[f64]) -> Result<f64> {
    Ok(kernels::checked_min_max(data)?.1)
}

/// `max − min`, in one pass.
pub fn range(data: &[f64]) -> Result<f64> {
    let (lo, hi) = kernels::checked_min_max(data)?;
    Ok(hi - lo)
}

/// Interquartile range, `Q3 − Q1`, with the default (type 7) quantiles.
///
/// `O(n)` expected time by partial selection; inputs of up to 512 values
/// are handled on the stack.
pub fn iqr(data: &[f64]) -> Result<f64> {
    check_data(data)?;
    let mut q = [0.0; 2];
    kernels::with_scratch(data, |buf| {
        quantiles_in_place(buf, &[0.25, 0.75], QuantileMethod::Linear, &mut q)
    })?;
    let [q1, q3] = q;
    Ok(q3 - q1)
}

/// Median absolute deviation, `scale · median(|x − median(x)|)`.
///
/// Use `scale = 1.0` for the raw MAD, or `scale = 1.4826` to make it a
/// consistent estimator of the standard deviation for normal data (SciPy's
/// `scale="normal"`).
///
/// Uses one scratch copy of the data (on the stack for up to 512 values),
/// reused for both medians.
pub fn median_abs_deviation(data: &[f64], scale: f64) -> Result<f64> {
    if !(scale > 0.0) || !scale.is_finite() {
        return Err(invalid("scale must be > 0"));
    }
    check_data(data)?;
    kernels::with_scratch(data, |buf| {
        let m = median_in_place(buf)?;
        buf.iter_mut().for_each(|x| *x = (*x - m).abs());
        Ok(scale * median_in_place(buf)?)
    })
}

/// Coefficient of variation: sample standard deviation divided by the mean.
pub fn coefficient_of_variation(data: &[f64]) -> Result<f64> {
    let (m, ssd) = kernels::mean_and_ssd(data)?;
    if m == 0.0 {
        return Err(invalid(
            "coefficient of variation is undefined when the mean is 0",
        ));
    }
    kernels::require_len(data, 2)?;
    Ok((ssd / (data.len() - 1) as f64).sqrt() / m)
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
