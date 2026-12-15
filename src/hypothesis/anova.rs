//! One-way analysis of variance.

use crate::descriptive::kernels::{checked_mean, mean_and_ssd};
use crate::distributions::{Continuous, FisherF};
use crate::error::{Result, StatError};

/// Group means kept on the stack between the two passes.
const CACHE: usize = 64;

/// The result of a one-way ANOVA.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anova {
    /// The F statistic: between-group over within-group mean square.
    pub statistic: f64,
    /// `P(F >= statistic)` under the null hypothesis of equal means.
    pub p_value: f64,
    /// Between-group degrees of freedom, `k − 1`.
    pub df_between: f64,
    /// Within-group degrees of freedom, `N − k`.
    pub df_within: f64,
}

/// One-way ANOVA of `H₀: every group has the same mean` (SciPy's
/// `f_oneway`).
///
/// Takes two or more groups, each non-empty, with more values in total
/// than groups. Accepts any slice of slices, such as `&[&[f64]]` or
/// `&[Vec<f64>]`. Two passes over each group, no allocation.
///
/// When every group is constant the within-group variance is 0: the
/// statistic is `∞` (p-value 0) if the group means differ and `NaN` if they
/// are all equal, as in SciPy.
///
/// ```
/// use ferrostat::hypothesis::f_oneway;
///
/// let a = [6.0, 8.0, 4.0, 5.0, 3.0, 4.0];
/// let b = [8.0, 12.0, 9.0, 11.0, 6.0, 8.0];
/// let c = [13.0, 9.0, 11.0, 8.0, 7.0, 12.0];
/// let r = f_oneway(&[&a[..], &b[..], &c[..]]).unwrap();
/// assert!((r.statistic - 9.264705882352942).abs() < 1e-12);
/// assert!(r.p_value < 0.01);
/// ```
pub fn f_oneway<G: AsRef<[f64]>>(groups: &[G]) -> Result<Anova> {
    let k = groups.len();
    if k < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: k });
    }
    // Pass 1: group sizes, means and within-group sums of squares.
    let mut total_n = 0usize;
    let mut weighted_sum = 0.0;
    let mut ss_within = 0.0;
    // Group means of the first `CACHE` groups, so pass 2 need not rescan.
    let mut cache = [0.0; CACHE];
    for (i, g) in groups.iter().enumerate() {
        let g = g.as_ref();
        let (m, ssd) = mean_and_ssd(g)?;
        if !m.is_finite() {
            return Err(StatError::InvalidParameter("data must be finite"));
        }
        if let Some(c) = cache.get_mut(i) {
            *c = m;
        }
        total_n += g.len();
        weighted_sum += m * g.len() as f64;
        ss_within += ssd;
    }
    if total_n <= k {
        return Err(StatError::NotEnoughData {
            needed: k + 1,
            got: total_n,
        });
    }
    let grand = weighted_sum / total_n as f64;
    // Pass 2: between-group sum of squares from the group means. Means
    // beyond the stack cache are recomputed, so any number of groups stays
    // allocation-free.
    let mut ss_between = 0.0;
    for (i, g) in groups.iter().enumerate() {
        let g = g.as_ref();
        let m = match cache.get(i) {
            Some(&m) => m,
            None => checked_mean(g)?,
        };
        let d = m - grand;
        ss_between += g.len() as f64 * d * d;
    }
    let df_between = (k - 1) as f64;
    let df_within = (total_n - k) as f64;
    let statistic = (ss_between / df_between) / (ss_within / df_within);
    let p_value = FisherF::new(df_between, df_within)?.sf(statistic);
    Ok(Anova {
        statistic,
        p_value,
        df_between,
        df_within,
    })
}
