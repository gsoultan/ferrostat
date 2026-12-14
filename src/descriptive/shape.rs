//! Moments, skewness, kurtosis and z-scores.

use super::{mean, std_dev};
use crate::error::{check_data, check_len, invalid, Result};

/// The `k`-th central moment, `mean((x − x̄)^k)` (population form, as
/// SciPy's `stats.moment`).
pub fn moment(data: &[f64], k: u32) -> Result<f64> {
    let m = mean(data)?;
    let terms: Vec<f64> = data.iter().map(|x| (x - m).powi(k as i32)).collect();
    Ok(super::sum(&terms) / data.len() as f64)
}

/// The `k`-th raw moment about zero, `mean(x^k)`.
pub fn raw_moment(data: &[f64], k: u32) -> Result<f64> {
    check_data(data)?;
    let terms: Vec<f64> = data.iter().map(|x| x.powi(k as i32)).collect();
    Ok(super::sum(&terms) / data.len() as f64)
}

/// Sample skewness, bias-corrected (the adjusted Fisher–Pearson
/// coefficient `G₁`, as Excel's `SKEW` and SciPy's `skew(bias=False)`).
/// Needs at least three values.
pub fn skewness(data: &[f64]) -> Result<f64> {
    skewness_with(data, false)
}

/// Skewness. With `bias = true` this is the plain moment coefficient
/// `g₁ = m₃ / m₂^{3/2}` (SciPy's default); with `bias = false` it is the
/// bias-corrected `G₁`.
pub fn skewness_with(data: &[f64], bias: bool) -> Result<f64> {
    check_len(data, if bias { 1 } else { 3 })?;
    let m2 = moment(data, 2)?;
    if m2 == 0.0 {
        return Err(invalid("skewness is undefined for constant data"));
    }
    let g1 = moment(data, 3)? / m2.powf(1.5);
    if bias {
        return Ok(g1);
    }
    let n = data.len() as f64;
    Ok(g1 * (n * (n - 1.0)).sqrt() / (n - 2.0))
}

/// Sample excess kurtosis, bias-corrected (`G₂`, as Excel's `KURT` and
/// SciPy's `kurtosis(bias=False)`). A normal distribution has 0. Needs at
/// least four values.
pub fn kurtosis(data: &[f64]) -> Result<f64> {
    kurtosis_with(data, false, true)
}

/// Kurtosis. `bias = true` gives the plain moment ratio `m₄ / m₂²`;
/// `bias = false` applies the small-sample correction. `excess = true`
/// subtracts 3 (Fisher's definition) so a normal distribution scores 0;
/// `excess = false` gives Pearson's definition.
pub fn kurtosis_with(data: &[f64], bias: bool, excess: bool) -> Result<f64> {
    check_len(data, if bias { 1 } else { 4 })?;
    let m2 = moment(data, 2)?;
    if m2 == 0.0 {
        return Err(invalid("kurtosis is undefined for constant data"));
    }
    let g2 = moment(data, 4)? / (m2 * m2) - 3.0;
    let k = if bias {
        g2
    } else {
        let n = data.len() as f64;
        ((n + 1.0) * g2 + 6.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
    };
    Ok(if excess { k } else { k + 3.0 })
}

/// Standard scores, `(x − mean) / sd`, using the sample standard deviation.
pub fn zscores(data: &[f64]) -> Result<Vec<f64>> {
    let m = mean(data)?;
    let s = std_dev(data)?;
    if s == 0.0 {
        return Err(invalid("z-scores are undefined for constant data"));
    }
    Ok(data.iter().map(|x| (x - m) / s).collect())
}
