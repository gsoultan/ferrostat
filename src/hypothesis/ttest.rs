//! Student's and Welch's t-tests.

use super::{check_confidence, symmetric_p, Alternative};
use crate::descriptive::kernels::{csum_zip2, mean_and_ssd, require_len};
use crate::distributions::{Continuous, StudentT};
use crate::error::{check_same_len, Result, StatError};

/// Whether a two-sample t-test assumes equal variances.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Variances {
    /// Student's t-test with a pooled variance (SciPy's `equal_var=True`).
    #[default]
    Equal,
    /// Welch's t-test with the Welch–Satterthwaite degrees of freedom
    /// (`equal_var=False`).
    Unequal,
}

/// The result of a t-test.
///
/// `estimate` is the quantity the test is about: the sample mean for
/// [`ttest_1samp`], the difference of means for [`ttest_ind`] and the mean
/// difference for [`ttest_rel`]. The statistic is
/// `(estimate − null value) / std_err`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TTest {
    /// The t statistic.
    pub statistic: f64,
    /// The p-value for the chosen alternative.
    pub p_value: f64,
    /// Degrees of freedom of the t distribution (not an integer for Welch).
    pub df: f64,
    /// The estimate: a mean or a difference of means.
    pub estimate: f64,
    /// The standard error of the estimate.
    pub std_err: f64,
    /// The alternative the p-value and interval are for.
    pub alternative: Alternative,
}

impl TTest {
    /// The confidence interval for [`estimate`](Self::estimate) at level
    /// `confidence` (for example `0.95`), as SciPy's
    /// `result.confidence_interval()`. One-sided alternatives give a
    /// one-sided interval: `(−∞, upper)` for [`Alternative::Less`] and
    /// `(lower, ∞)` for [`Alternative::Greater`].
    pub fn confidence_interval(&self, confidence: f64) -> Result<(f64, f64)> {
        let c = check_confidence(confidence)?;
        let t = StudentT::new(self.df)?;
        let (est, se) = (self.estimate, self.std_err);
        Ok(match self.alternative {
            Alternative::TwoSided => {
                let q = t.isf((1.0 - c) / 2.0);
                (est - q * se, est + q * se)
            }
            Alternative::Less => (f64::NEG_INFINITY, est + t.isf(1.0 - c) * se),
            Alternative::Greater => (est - t.isf(1.0 - c) * se, f64::INFINITY),
        })
    }
}

/// Builds the result; the p-value comes from `t(df)`.
fn finish(estimate: f64, null: f64, std_err: f64, df: f64, alt: Alternative) -> Result<TTest> {
    let statistic = (estimate - null) / std_err;
    let dist = StudentT::new(df)?;
    Ok(TTest {
        statistic,
        p_value: symmetric_p(statistic, alt, |t| dist.sf(t)),
        df,
        estimate,
        std_err,
        alternative: alt,
    })
}

/// Mean and sum of squared deviations, requiring two or more NaN-free values.
fn moments(data: &[f64]) -> Result<(f64, f64)> {
    require_len(data, 2)?;
    let (m, ssd) = mean_and_ssd(data)?;
    if m.is_nan() || ssd.is_nan() {
        // Only an infinity of each sign gets here (NaN was rejected).
        return Err(StatError::InvalidParameter("data must be finite"));
    }
    Ok((m, ssd))
}

/// One-sample t-test of `H₀: mean = popmean` (SciPy's `ttest_1samp`).
///
/// Needs at least two values. Three passes over the data, no allocation.
/// If all values are equal the standard error is 0 and the statistic is
/// `±∞` (p-value 0) or `NaN` when the mean equals `popmean`, as in SciPy.
pub fn ttest_1samp(data: &[f64], popmean: f64, alternative: Alternative) -> Result<TTest> {
    if popmean.is_nan() {
        return Err(StatError::NaNInput);
    }
    let (m, ssd) = moments(data)?;
    let n = data.len() as f64;
    let se = (ssd / (n - 1.0) / n).sqrt();
    finish(m, popmean, se, n - 1.0, alternative)
}

/// Two-sample t-test of `H₀: mean(a) = mean(b)` (SciPy's `ttest_ind`).
///
/// [`Variances::Equal`] pools the variances (Student); [`Variances::Unequal`]
/// is Welch's test. Each sample needs at least two values. The estimate is
/// `mean(a) − mean(b)`. No allocation.
pub fn ttest_ind(
    a: &[f64],
    b: &[f64],
    variances: Variances,
    alternative: Alternative,
) -> Result<TTest> {
    let (ma, ssa) = moments(a)?;
    let (mb, ssb) = moments(b)?;
    let (na, nb) = (a.len() as f64, b.len() as f64);
    let (se, df) = match variances {
        Variances::Equal => {
            let df = na + nb - 2.0;
            let pooled = (ssa + ssb) / df;
            ((pooled * (1.0 / na + 1.0 / nb)).sqrt(), df)
        }
        Variances::Unequal => {
            let va = ssa / (na - 1.0) / na;
            let vb = ssb / (nb - 1.0) / nb;
            let s = va + vb;
            let df = s * s / (va * va / (na - 1.0) + vb * vb / (nb - 1.0));
            // Both samples constant: 0/0. SciPy reports NaN; any df works
            // since the statistic is ±∞ or NaN, so use the Student df.
            let df = if df.is_nan() { na + nb - 2.0 } else { df };
            (s.sqrt(), df)
        }
    };
    finish(ma - mb, 0.0, se, df, alternative)
}

/// Paired t-test of `H₀: mean(a − b) = 0` (SciPy's `ttest_rel`).
///
/// `a` and `b` must have the same length, at least two. Works on the
/// differences without storing them: no allocation.
pub fn ttest_rel(a: &[f64], b: &[f64], alternative: Alternative) -> Result<TTest> {
    check_same_len(a, b)?;
    require_len(a, 2)?;
    if a.iter().chain(b).any(|x| x.is_nan()) {
        return Err(StatError::NaNInput);
    }
    let n = a.len() as f64;
    let (sum, _) = csum_zip2(a, b, |x, y| x - y, |_, _| 0.0);
    let m = sum / n;
    // Corrected two-pass variance of the differences.
    let (ss, comp) = csum_zip2(
        a,
        b,
        |x, y| {
            let d = x - y - m;
            d * d
        },
        |x, y| x - y - m,
    );
    let ssd = ss - comp * comp / n;
    if !m.is_finite() || ssd.is_nan() {
        return Err(StatError::InvalidParameter("data must be finite"));
    }
    let se = (ssd / (n - 1.0) / n).sqrt();
    finish(m, 0.0, se, n - 1.0, alternative)
}
