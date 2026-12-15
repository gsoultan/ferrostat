//! Quantiles and percentile ranks.

use super::sorted;
use crate::error::{check_data, invalid, Result, StatError};

/// The nine sample quantile definitions of Hyndman and Fan (1996), numbered
/// as R's `quantile(type = …)`. NumPy's `method=` names are given for each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QuantileMethod {
    /// Type 1, inverse of the empirical CDF (NumPy `inverted_cdf`).
    InvertedCdf,
    /// Type 2, like type 1 but averaging at discontinuities
    /// (NumPy `averaged_inverted_cdf`).
    AveragedInvertedCdf,
    /// Type 3, nearest even order statistic (NumPy `closest_observation`).
    ClosestObservation,
    /// Type 4, linear interpolation of the empirical CDF
    /// (NumPy `interpolated_inverted_cdf`).
    InterpolatedInvertedCdf,
    /// Type 5, piecewise linear with knots at the midpoints (NumPy `hazen`).
    Hazen,
    /// Type 6, `p(k) = k / (n + 1)` (NumPy `weibull`; Minitab, SPSS).
    Weibull,
    /// Type 7, `p(k) = (k − 1) / (n − 1)`. The default in R and NumPy
    /// (NumPy `linear`).
    #[default]
    Linear,
    /// Type 8, approximately median-unbiased; recommended by Hyndman and Fan
    /// (NumPy `median_unbiased`).
    MedianUnbiased,
    /// Type 9, approximately unbiased for normal data
    /// (NumPy `normal_unbiased`).
    NormalUnbiased,
}

impl QuantileMethod {
    /// All nine methods, in R's type order 1 to 9.
    pub const ALL: [QuantileMethod; 9] = [
        Self::InvertedCdf,
        Self::AveragedInvertedCdf,
        Self::ClosestObservation,
        Self::InterpolatedInvertedCdf,
        Self::Hazen,
        Self::Weibull,
        Self::Linear,
        Self::MedianUnbiased,
        Self::NormalUnbiased,
    ];

    /// The method for R's `type` number (1 to 9).
    pub fn from_r_type(t: u8) -> Option<Self> {
        Self::ALL.get(usize::from(t).checked_sub(1)?).copied()
    }
}

/// Quantile of already-sorted data.
fn sorted_quantile(s: &[f64], p: f64, method: QuantileMethod) -> f64 {
    use QuantileMethod::*;
    let n = s.len();
    let nf = n as f64;
    // x(k) with 1-based k, clamped to the data.
    let x = |k: f64| -> f64 {
        if k < 1.0 {
            s[0]
        } else if k >= nf {
            s[n - 1]
        } else {
            s[k as usize - 1]
        }
    };
    match method {
        InvertedCdf | AveragedInvertedCdf | ClosestObservation => {
            let m = if method == ClosestObservation {
                -0.5
            } else {
                0.0
            };
            let np = nf * p + m;
            let j = np.floor();
            let g = np - j;
            let gamma = match method {
                InvertedCdf => {
                    if g > 0.0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                AveragedInvertedCdf => {
                    if g > 0.0 {
                        1.0
                    } else {
                        0.5
                    }
                }
                _ => {
                    if g == 0.0 && (j as i64) % 2 == 0 {
                        0.0
                    } else {
                        1.0
                    }
                }
            };
            let lo = x(j);
            let hi = x(j + 1.0);
            if gamma == 0.0 {
                lo
            } else if gamma == 1.0 {
                hi
            } else {
                (1.0 - gamma) * lo + gamma * hi
            }
        }
        _ => {
            // Continuous types: Q(p) = x(j) + g (x(j+1) − x(j)), j = floor(h),
            // with h = n p + m computed as in R.
            let (alpha, beta) = match method {
                InterpolatedInvertedCdf => (0.0, 1.0),
                Hazen => (0.5, 0.5),
                Weibull => (0.0, 0.0),
                Linear => (1.0, 1.0),
                MedianUnbiased => (1.0 / 3.0, 1.0 / 3.0),
                _ => (3.0 / 8.0, 3.0 / 8.0),
            };
            let h = alpha + p * (nf + 1.0 - alpha - beta);
            let j = h.floor();
            // Snap tiny floating-point noise to avoid off-by-one interpolation.
            let g = h - j;
            let g = if g < 4.0 * f64::EPSILON { 0.0 } else { g };
            let lo = x(j);
            let hi = x(j + 1.0);
            if g == 0.0 {
                lo
            } else {
                lo + g * (hi - lo)
            }
        }
    }
}

fn check_p(p: f64) -> Result<()> {
    if p.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(0.0..=1.0).contains(&p) {
        return Err(invalid("quantile probability must be in [0, 1]"));
    }
    Ok(())
}

/// The `p`-quantile (`p` in `[0, 1]`) with the default method,
/// [`QuantileMethod::Linear`] (R type 7, NumPy's default).
///
/// ```
/// use ferrostat::descriptive::quantile;
/// assert_eq!(quantile(&[1.0, 2.0, 3.0, 4.0], 0.5).unwrap(), 2.5);
/// ```
pub fn quantile(data: &[f64], p: f64) -> Result<f64> {
    quantile_with(data, p, QuantileMethod::Linear)
}

/// The `p`-quantile with a chosen definition.
pub fn quantile_with(data: &[f64], p: f64, method: QuantileMethod) -> Result<f64> {
    check_data(data)?;
    check_p(p)?;
    Ok(sorted_quantile(&sorted(data), p, method))
}

/// Several quantiles at once, sorting the data only once.
pub fn quantiles(data: &[f64], ps: &[f64], method: QuantileMethod) -> Result<Vec<f64>> {
    check_data(data)?;
    for &p in ps {
        check_p(p)?;
    }
    let s = sorted(data);
    Ok(ps.iter().map(|&p| sorted_quantile(&s, p, method)).collect())
}

/// How [`percentile_rank`] treats values equal to the score, matching
/// SciPy's `percentileofscore(kind=…)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PercentileKind {
    /// Average of `Weak` and `Strict`, with ties counted at their mean rank
    /// (SciPy's default).
    #[default]
    Rank,
    /// Percentage of values `<=` the score (the empirical CDF).
    Weak,
    /// Percentage of values `<` the score.
    Strict,
    /// Mean of `Weak` and `Strict`.
    Mean,
}

/// The percentile rank of `score` within `data`, from 0 to 100.
pub fn percentile_rank(data: &[f64], score: f64, kind: PercentileKind) -> Result<f64> {
    check_data(data)?;
    if score.is_nan() {
        return Err(StatError::NaNInput);
    }
    let n = data.len() as f64;
    let left = data.iter().filter(|&&x| x < score).count() as f64;
    let right = data.iter().filter(|&&x| x <= score).count() as f64;
    Ok(match kind {
        PercentileKind::Rank => {
            let plus1 = if right > left { 1.0 } else { 0.0 };
            (left + right + plus1) * 50.0 / n
        }
        PercentileKind::Weak => right / n * 100.0,
        PercentileKind::Strict => left / n * 100.0,
        PercentileKind::Mean => (left + right) / n * 50.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_linear() {
        let d = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(quantile(&d, 0.25).unwrap(), 2.0);
        assert_eq!(quantile(&d, 0.0).unwrap(), 1.0);
        assert_eq!(quantile(&d, 1.0).unwrap(), 5.0);
        assert!(quantile(&d, 1.5).is_err());
        assert_eq!(QuantileMethod::from_r_type(7), Some(QuantileMethod::Linear));
        assert_eq!(QuantileMethod::from_r_type(0), None);
    }

    #[test]
    fn percentile_ranks() {
        // SciPy docs: percentileofscore([1, 2, 3, 3, 4], 3, kind=...)
        let d = [1.0, 2.0, 3.0, 3.0, 4.0];
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Rank).unwrap(),
            70.0
        );
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Weak).unwrap(),
            80.0
        );
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Strict).unwrap(),
            40.0
        );
        assert_eq!(
            percentile_rank(&d, 3.0, PercentileKind::Mean).unwrap(),
            60.0
        );
    }
}

/// How [`quantile_cuts`] places its cut points, matching the `method`
/// argument of Python's `statistics.quantiles`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CutMethod {
    /// Treats the data as a sample from a larger population, so cut points
    /// can fall outside the observed range (`method='exclusive'`, the
    /// Python default; close to R type 6).
    #[default]
    Exclusive,
    /// Treats the data as the whole population, so the minimum and
    /// maximum are the 0th and 100th percentiles (`method='inclusive'`;
    /// R type 7).
    Inclusive,
}

/// Divides `data` into `n` groups of equal probability and returns the
/// `n − 1` cut points, exactly as Python's `statistics.quantiles(data, n=n,
/// method=...)` does. `n = 4` gives quartiles, `n = 100` percentiles.
pub fn quantile_cuts(data: &[f64], n: usize, method: CutMethod) -> Result<Vec<f64>> {
    if n < 1 {
        return Err(invalid("quantile_cuts needs n >= 1"));
    }
    check_data(data)?;
    let s = sorted(data);
    let ld = s.len();
    if ld == 1 {
        return Ok(vec![s[0]; n - 1]);
    }
    let nf = n as f64;
    let mut out = Vec::with_capacity(n - 1);
    match method {
        CutMethod::Inclusive => {
            let m = ld - 1;
            for i in 1..n {
                // j < m because i < n, so s[j + 1] is in bounds.
                let (j, delta) = ((i * m) / n, ((i * m) % n) as f64);
                out.push((s[j] * (nf - delta) + s[j + 1] * delta) / nf);
            }
        }
        CutMethod::Exclusive => {
            let m = (ld + 1) as i128;
            let n_i = n as i128;
            for i in 1..n as i128 {
                // Python's exact integer arithmetic, including its clamping
                // (which extrapolates beyond the data at the extremes).
                let j = (i * m / n_i).clamp(1, ld as i128 - 1);
                let delta = (i * m - j * n_i) as f64;
                let j = j as usize;
                out.push((s[j - 1] * (nf - delta) + s[j] * delta) / nf);
            }
        }
    }
    Ok(out)
}
