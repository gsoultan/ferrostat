//! Tukey's honestly significant difference test.

use super::{check_confidence, Scratch, StackScratch, Workspace};
use crate::descriptive::kernels::mean_and_ssd;
use crate::distributions::StudentizedRange;
use crate::error::{invalid, Result, StatError};

/// One pairwise comparison from [`tukey_hsd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TukeyPair {
    /// Index of the first group.
    pub i: usize,
    /// Index of the second group (`j > i`).
    pub j: usize,
    /// `mean(groups[i]) − mean(groups[j])` (SciPy's `statistic[i, j]`).
    pub mean_difference: f64,
    /// The standard error that scales the difference: `√(MSE (1/nᵢ + 1/nⱼ) / 2)`
    /// with equal variances, `√((sᵢ²/nᵢ + sⱼ²/nⱼ) / 2)` without.
    pub std_err: f64,
    /// `|mean_difference| / std_err`, referred to the studentized range.
    pub statistic: f64,
    /// Degrees of freedom: `N − k`, or the Welch value for this pair.
    pub df: f64,
    /// `P(Q > statistic)` for the studentized range of `k` groups.
    pub p_value: f64,
    /// The number of groups `k`.
    pub k: usize,
}

impl TukeyPair {
    /// The simultaneous confidence interval for the mean difference at
    /// `level` (SciPy's `confidence_interval(level)`):
    /// `mean_difference ± q_level · std_err`, with `q_level` the `level`
    /// quantile of the studentized range.
    ///
    /// Each call inverts the studentized range (about ten CDF
    /// evaluations). With equal variances every pair shares `k` and `df`:
    /// compute the quantile once with [`StudentizedRange::ppf`] and pass it
    /// to [`interval`](Self::interval).
    pub fn confidence_interval(&self, level: f64) -> Result<(f64, f64)> {
        let level = check_confidence(level)?;
        let q = StudentizedRange::new(self.k as f64, self.df)?.ppf(level);
        Ok(self.interval(q))
    }

    /// `mean_difference ± critical · std_err`.
    pub fn interval(&self, critical: f64) -> (f64, f64) {
        let half = critical * self.std_err;
        (self.mean_difference - half, self.mean_difference + half)
    }
}

/// Tukey's HSD test of all pairwise differences between group means
/// (SciPy `tukey_hsd`, with `equal_var=False` the Games–Howell test).
///
/// Writes the `k(k − 1)/2` comparisons `(i, j)`, `i < j`, to `out` in the
/// order `(0, 1), (0, 2), …, (1, 2), …` and returns how many it wrote.
/// Each group needs at least two finite values; `out` must have room.
///
/// The p-values come from [`StudentizedRange`], a double integral, so
/// each costs milliseconds; everything else is two passes over the data.
/// Scratch: `3k` values; up to 512 live on the stack, see
/// [`tukey_hsd_with`].
///
/// ```
/// use ferrostat::hypothesis::{tukey_hsd, TukeyPair};
///
/// let a = [24.5, 23.5, 26.4, 27.1, 29.9];
/// let b = [28.4, 34.2, 29.5, 32.2, 30.1];
/// let c = [26.1, 28.3, 24.3, 26.2, 27.8];
/// let mut out = [TukeyPair { i: 0, j: 0, mean_difference: 0.0, std_err: 0.0,
///                            statistic: 0.0, df: 0.0, p_value: 0.0, k: 0 }; 3];
/// let n = tukey_hsd(&[&a[..], &b[..], &c[..]], true, &mut out).unwrap();
/// assert_eq!(n, 3);
/// assert!(out[0].p_value < 0.02); // a vs b
/// assert!(out[1].p_value > 0.9); // a vs c
/// ```
pub fn tukey_hsd<G: AsRef<[f64]>>(
    groups: &[G],
    equal_var: bool,
    out: &mut [TukeyPair],
) -> Result<usize> {
    tukey(groups, equal_var, out, &mut StackScratch::new())
}

/// [`tukey_hsd`] using `ws` for scratch: no allocation once `ws` has grown
/// to the size needed.
pub fn tukey_hsd_with<G: AsRef<[f64]>>(
    groups: &[G],
    equal_var: bool,
    out: &mut [TukeyPair],
    ws: &mut Workspace,
) -> Result<usize> {
    tukey(groups, equal_var, out, ws)
}

fn tukey<G: AsRef<[f64]>>(
    groups: &[G],
    equal_var: bool,
    out: &mut [TukeyPair],
    scratch: &mut impl Scratch,
) -> Result<usize> {
    let k = groups.len();
    if k < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: k });
    }
    let pairs = k * (k - 1) / 2;
    if out.len() < pairs {
        return Err(StatError::DimensionMismatch {
            expected: pairs,
            found: out.len(),
        });
    }
    let buf = scratch.slice(3 * k);
    let (count, rest) = buf.split_at_mut(k);
    let (mean, var) = rest.split_at_mut(k);
    let (mut total, mut ssd_sum) = (0.0, 0.0);
    for (((g, c), m), v) in groups
        .iter()
        .zip(count.iter_mut())
        .zip(mean.iter_mut())
        .zip(var.iter_mut())
    {
        let g = g.as_ref();
        if g.len() < 2 {
            return Err(StatError::NotEnoughData {
                needed: 2,
                got: g.len(),
            });
        }
        let (mu, ssd) = mean_and_ssd(g)?;
        if !(mu.is_finite() && ssd.is_finite()) {
            return Err(invalid("data must be finite"));
        }
        let n = g.len() as f64;
        *c = n;
        *m = mu;
        *v = ssd / (n - 1.0);
        total += n;
        ssd_sum += ssd;
    }
    let df_pooled = total - k as f64;
    let mse = ssd_sum / df_pooled;
    let kf = k as f64;
    // One distribution for every pair when the df agree.
    let pooled = if equal_var {
        Some(StudentizedRange::new(kf, df_pooled)?)
    } else {
        None
    };
    let mut slot = out.iter_mut();
    for i in 0..k {
        for j in i + 1..k {
            let get = |s: &[f64], x: usize| s.get(x).copied().unwrap_or(f64::NAN);
            let (ni, nj) = (get(count, i), get(count, j));
            let (vi, vj) = (get(var, i), get(var, j));
            let diff = get(mean, i) - get(mean, j);
            let (se, df) = if equal_var {
                ((mse * (1.0 / ni + 1.0 / nj) / 2.0).sqrt(), df_pooled)
            } else {
                let (a, b) = (vi / ni, vj / nj);
                let df = (a + b) * (a + b) / (a * a / (ni - 1.0) + b * b / (nj - 1.0));
                (((a + b) / 2.0).sqrt(), df)
            };
            let statistic = diff.abs() / se;
            let p_value = match pooled {
                Some(d) => d.sf(statistic),
                None if df > 0.0 => StudentizedRange::new(kf, df)?.sf(statistic),
                None => f64::NAN,
            };
            if let Some(o) = slot.next() {
                *o = TukeyPair {
                    i,
                    j,
                    mean_difference: diff,
                    std_err: se,
                    statistic,
                    df,
                    p_value,
                    k,
                };
            }
        }
    }
    Ok(pairs)
}
