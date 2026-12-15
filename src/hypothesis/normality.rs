//! Moment-based normality tests: D'Agostino's skewness and kurtosis tests,
//! their omnibus `normaltest`, and Jarque–Bera.

use super::{norm_sf, symmetric_p, Alternative, ChiSquareTest};
use crate::descriptive::kernels::{central_sums, checked_center};
use crate::error::{check_data, invalid, Result, StatError};

/// The result of a test with a standard normal reference statistic.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZTest {
    /// The z score.
    pub statistic: f64,
    /// The p-value for the chosen alternative.
    pub p_value: f64,
}

/// Biased sample skewness `g₁ = m₃ / m₂^{3/2}` and kurtosis `b₂ = m₄ / m₂²`
/// (not excess) of finite, non-constant data.
fn moments(data: &[f64], min_len: usize) -> Result<(f64, f64, f64)> {
    check_data(data)?;
    let n = data.len();
    if n < min_len {
        return Err(StatError::NotEnoughData {
            needed: min_len,
            got: n,
        });
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(invalid("data must be finite"));
    }
    let c = checked_center(data)?;
    let [_, s2, s3, s4] = central_sums(data, c);
    let nf = n as f64;
    let (m2, m3, m4) = (s2 / nf, s3 / nf, s4 / nf);
    if !(m2 > 0.0) {
        return Err(invalid("data must not be constant"));
    }
    Ok((nf, m3 / (m2 * m2.sqrt()), m4 / (m2 * m2)))
}

/// D'Agostino's z for the sample skewness `g₁` of `n` values.
fn skew_z(n: f64, g1: f64) -> f64 {
    let y = g1 * ((n + 1.0) * (n + 3.0) / (6.0 * (n - 2.0))).sqrt();
    let beta2 = 3.0 * (n * n + 27.0 * n - 70.0) * (n + 1.0) * (n + 3.0)
        / ((n - 2.0) * (n + 5.0) * (n + 7.0) * (n + 9.0));
    let w2 = -1.0 + (2.0 * (beta2 - 1.0)).sqrt();
    let delta = 1.0 / (0.5 * w2.ln()).sqrt();
    let alpha = (2.0 / (w2 - 1.0)).sqrt();
    delta * (y / alpha).asinh()
}

/// Anscombe and Glynn's z for the sample kurtosis `b₂` of `n` values.
fn kurtosis_z(n: f64, b2: f64) -> f64 {
    let e = 3.0 * (n - 1.0) / (n + 1.0);
    let var_b2 = 24.0 * n * (n - 2.0) * (n - 3.0) / ((n + 1.0) * (n + 1.0) * (n + 3.0) * (n + 5.0));
    let x = (b2 - e) / var_b2.sqrt();
    let sqrt_beta1 = 6.0 * (n * n - 5.0 * n + 2.0) / ((n + 7.0) * (n + 9.0))
        * (6.0 * (n + 3.0) * (n + 5.0) / (n * (n - 2.0) * (n - 3.0))).sqrt();
    let a = 6.0
        + 8.0 / sqrt_beta1 * (2.0 / sqrt_beta1 + (1.0 + 4.0 / (sqrt_beta1 * sqrt_beta1)).sqrt());
    let term1 = 1.0 - 2.0 / (9.0 * a);
    let denom = 1.0 + x * (2.0 / (a - 4.0)).sqrt();
    if denom == 0.0 {
        return f64::NAN;
    }
    let term2 = denom.signum() * ((1.0 - 2.0 / a) / denom.abs()).cbrt();
    (term1 - term2) / (2.0 / (9.0 * a)).sqrt()
}

/// D'Agostino's test of `H₀: the skewness is that of a normal
/// distribution` (SciPy's `skewtest`). Needs at least 8 values, not all
/// equal. One pass, no allocation.
///
/// SciPy replaces a skewness of exactly 0 by a tiny positive value before
/// transforming it, so for perfectly symmetric data it reports a small
/// non-zero z; this function returns `z = 0` (p-value 1, two-sided), the
/// limit of the transformation.
///
/// ```
/// use ferrostat::hypothesis::{skewtest, Alternative};
///
/// let r = skewtest(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8000.0], Alternative::TwoSided).unwrap();
/// assert!((r.statistic - 3.571773510360407).abs() < 1e-12);
/// ```
pub fn skewtest(data: &[f64], alternative: Alternative) -> Result<ZTest> {
    let (n, g1, _) = moments(data, 8)?;
    let z = skew_z(n, g1);
    Ok(ZTest {
        statistic: z,
        p_value: symmetric_p(z, alternative, norm_sf),
    })
}

/// Anscombe and Glynn's test of `H₀: the kurtosis is that of a normal
/// distribution` (SciPy's `kurtosistest`). Needs at least 5 values, not
/// all equal (the approximation is meant for 20 or more). One pass, no
/// allocation.
///
/// ```
/// use ferrostat::hypothesis::{kurtosistest, Alternative};
///
/// let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
///             13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0];
/// let r = kurtosistest(&data, Alternative::TwoSided).unwrap();
/// assert!(r.statistic < 0.0); // uniform data are platykurtic
/// ```
pub fn kurtosistest(data: &[f64], alternative: Alternative) -> Result<ZTest> {
    let (n, _, b2) = moments(data, 5)?;
    let z = kurtosis_z(n, b2);
    Ok(ZTest {
        statistic: z,
        p_value: symmetric_p(z, alternative, norm_sf),
    })
}

/// D'Agostino and Pearson's omnibus test of `H₀: data come from a normal
/// distribution` (SciPy's `normaltest`): the sum of the squared
/// [`skewtest`] and [`kurtosistest`] z scores, referred to χ² with 2
/// degrees of freedom. Needs at least 8 values, not all equal. One pass,
/// no allocation.
pub fn normaltest(data: &[f64]) -> Result<ChiSquareTest> {
    let (n, g1, b2) = moments(data, 8)?;
    let (zs, zk) = (skew_z(n, g1), kurtosis_z(n, b2));
    let statistic = zs * zs + zk * zk;
    chi2_2(statistic)
}

/// Jarque–Bera test of `H₀: data come from a normal distribution` (SciPy's
/// `jarque_bera`): `n/6 · (g₁² + (b₂ − 3)²/4)` referred to χ² with 2
/// degrees of freedom (a large-sample test). Needs at least 2 values, not
/// all equal. One pass, no allocation.
///
/// ```
/// use ferrostat::hypothesis::jarque_bera;
///
/// let r = jarque_bera(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8000.0]).unwrap();
/// assert!((r.statistic - 10.14963415120101).abs() < 1e-12);
/// ```
pub fn jarque_bera(data: &[f64]) -> Result<ChiSquareTest> {
    let (n, g1, b2) = moments(data, 2)?;
    let k = b2 - 3.0;
    chi2_2(n / 6.0 * (g1 * g1 + k * k / 4.0))
}

#[allow(clippy::unnecessary_wraps)]
fn chi2_2(statistic: f64) -> Result<ChiSquareTest> {
    let p_value = if statistic.is_nan() {
        f64::NAN
    } else {
        // χ²₂ upper tail is exactly exp(−x/2).
        (-0.5 * statistic).exp()
    };
    Ok(ChiSquareTest {
        statistic,
        p_value,
        df: 2.0,
    })
}
