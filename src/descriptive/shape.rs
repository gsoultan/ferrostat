//! Moments, skewness, kurtosis and z-scores.

use super::kernels;
use super::{mean, std_dev};
use crate::error::{check_data, invalid, Result, StatError};

/// Converts a moment order to the `i32` that `powi` takes.
fn order(k: u32) -> Result<i32> {
    i32::try_from(k).map_err(|_| invalid("moment order is too large"))
}

/// The `k`-th central moment, `mean((x − x̄)^k)` (population form, as
/// SciPy's `stats.moment`). No allocation; orders 2 to 4 take one fused
/// pass after the mean.
pub fn moment(data: &[f64], k: u32) -> Result<f64> {
    let c = kernels::checked_center(data)?;
    let n = data.len() as f64;
    Ok(match k {
        0 => 1.0,
        1 => kernels::csum_map(data, |x| c.dev(x)) / n,
        2..=4 => {
            let sums = kernels::central_sums(data, c);
            sums.get(k as usize - 1).copied().unwrap_or(f64::NAN) / n
        }
        _ => {
            let e = order(k)?;
            kernels::csum_map(data, |x| c.dev(x).powi(e)) / n
        }
    })
}

/// The `k`-th raw moment about zero, `mean(x^k)`.
pub fn raw_moment(data: &[f64], k: u32) -> Result<f64> {
    check_data(data)?;
    let e = order(k)?;
    Ok(kernels::csum_map(data, |x| x.powi(e)) / data.len() as f64)
}

/// `(n, m2, m3, m4)`: the count and the population central moments, from
/// two passes for the mean and one fused pass for the moments.
fn central_moments(data: &[f64]) -> Result<(f64, f64, f64, f64)> {
    let c = kernels::checked_center(data)?;
    let n = data.len() as f64;
    let [_, s2, s3, s4] = kernels::central_sums(data, c);
    Ok((n, s2 / n, s3 / n, s4 / n))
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
    kernels::require_len(data, if bias { 1 } else { 3 })?;
    let (n, m2, m3, _) = central_moments(data)?;
    skewness_from(n, m2, m3, bias)
}

pub(crate) fn skewness_from(n: f64, m2: f64, m3: f64, bias: bool) -> Result<f64> {
    if m2 == 0.0 {
        return Err(invalid("skewness is undefined for constant data"));
    }
    let g1 = m3 / m2.powf(1.5);
    if bias {
        return Ok(g1);
    }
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
    kernels::require_len(data, if bias { 1 } else { 4 })?;
    let (n, m2, _, m4) = central_moments(data)?;
    kurtosis_from(n, m2, m4, bias, excess)
}

pub(crate) fn kurtosis_from(n: f64, m2: f64, m4: f64, bias: bool, excess: bool) -> Result<f64> {
    if m2 == 0.0 {
        return Err(invalid("kurtosis is undefined for constant data"));
    }
    let g2 = m4 / (m2 * m2) - 3.0;
    let k = if bias {
        g2
    } else {
        ((n + 1.0) * g2 + 6.0) * (n - 1.0) / ((n - 2.0) * (n - 3.0))
    };
    Ok(if excess { k } else { k + 3.0 })
}

/// Standard scores, `(x − mean) / sd`, using the sample standard deviation.
pub fn zscores(data: &[f64]) -> Result<Vec<f64>> {
    let mut out = vec![0.0; data.len()];
    zscores_into(data, &mut out)?;
    Ok(out)
}

/// Standard scores written to `out`, which must have the same length as
/// `data`. The allocation-free form of [`zscores`].
pub fn zscores_into(data: &[f64], out: &mut [f64]) -> Result<()> {
    if out.len() != data.len() {
        return Err(StatError::DimensionMismatch {
            expected: data.len(),
            found: out.len(),
        });
    }
    let m = mean(data)?;
    let s = std_dev(data)?;
    if s == 0.0 {
        return Err(invalid("z-scores are undefined for constant data"));
    }
    for (o, &x) in out.iter_mut().zip(data) {
        *o = (x - m) / s;
    }
    Ok(())
}
