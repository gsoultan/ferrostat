//! Tests for equal variances: Bartlett, Levene (Brown–Forsythe) and
//! Fligner–Killeen.

use super::{sort, ChiSquareTest, Scratch, StackScratch, Workspace};
use crate::descriptive::kernels::mean_and_ssd;
use crate::distributions::normal::std_normal_ppf;
use crate::distributions::{ChiSquared, Continuous, FisherF};
use crate::error::{check_data, invalid, Result, StatError};

/// The result of an F-referenced test ([`levene`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FTest {
    /// The F (W) statistic.
    pub statistic: f64,
    /// `P(F >= statistic)`.
    pub p_value: f64,
    /// Numerator degrees of freedom.
    pub df_num: f64,
    /// Denominator degrees of freedom.
    pub df_den: f64,
}

/// The location each group's absolute deviations are measured from, for
/// [`levene`] and [`fligner`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Center {
    /// The group median (SciPy's default; Levene's test is then the
    /// Brown–Forsythe test).
    #[default]
    Median,
    /// The group mean (Levene's original test).
    Mean,
    /// The trimmed mean, cutting `⌊p·n⌋` values from each end, as SciPy's
    /// `trim_mean(proportiontocut=p)`; SciPy's default `p` is `0.05`.
    Trimmed(f64),
}

/// Checks the groups: at least 2, each non-empty and NaN-free and finite;
/// returns the total and largest sizes.
fn check_groups<G: AsRef<[f64]>>(groups: &[G], min_len: usize) -> Result<(usize, usize)> {
    let k = groups.len();
    if k < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: k });
    }
    let (mut total, mut max) = (0usize, 0usize);
    for g in groups {
        let g = g.as_ref();
        check_data(g)?;
        if g.len() < min_len {
            return Err(StatError::NotEnoughData {
                needed: min_len,
                got: g.len(),
            });
        }
        if g.iter().any(|v| !v.is_finite()) {
            return Err(invalid("data must be finite"));
        }
        total += g.len();
        max = max.max(g.len());
    }
    Ok((total, max))
}

/// The center of `g`, using `buf` (at least `g.len()` long) for sorting.
fn center_of(g: &[f64], center: Center, buf: &mut [f64]) -> Result<f64> {
    match center {
        Center::Mean => crate::descriptive::kernels::checked_mean(g),
        Center::Median => {
            let b = buf.get_mut(..g.len()).unwrap_or_default();
            b.copy_from_slice(g);
            sort(b);
            crate::descriptive::median_sorted(b)
        }
        Center::Trimmed(p) => {
            if !(0.0..0.5).contains(&p) {
                return Err(invalid("trim proportion must be in [0, 0.5)"));
            }
            let b = buf.get_mut(..g.len()).unwrap_or_default();
            b.copy_from_slice(g);
            sort(b);
            let cut = (p * g.len() as f64) as usize;
            let kept = b.get(cut..g.len() - cut).unwrap_or_default();
            crate::descriptive::kernels::checked_mean(kept)
        }
    }
}

// ---------------------------------------------------------------------------
// Bartlett
// ---------------------------------------------------------------------------

/// Bartlett's test of `H₀: every group has the same variance` (SciPy's
/// `bartlett`). Assumes normal data; see [`levene`] or [`fligner`] for
/// robust alternatives.
///
/// Takes two or more groups with at least 2 values each, none constant.
/// The p-value is the χ² upper tail with `k − 1` degrees of freedom. Two
/// passes over each group, no allocation.
///
/// ```
/// use ferrostat::hypothesis::bartlett;
///
/// let a = [8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99];
/// let b = [8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05];
/// let c = [8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98];
/// let r = bartlett(&[&a[..], &b[..], &c[..]]).unwrap();
/// assert!((r.statistic - 22.789434813726768).abs() < 1e-10);
/// assert!(r.p_value < 1e-4);
/// ```
pub fn bartlett<G: AsRef<[f64]>>(groups: &[G]) -> Result<ChiSquareTest> {
    let (total, _) = check_groups(groups, 2)?;
    let k = groups.len() as f64;
    let nf = total as f64;
    let (mut pooled, mut sum_ln, mut sum_inv) = (0.0, 0.0, 0.0);
    for g in groups {
        let g = g.as_ref();
        let (_, ssd) = mean_and_ssd(g)?;
        let df = g.len() as f64 - 1.0;
        let var = ssd / df;
        if !(var > 0.0) {
            return Err(invalid("groups must not be constant"));
        }
        pooled += ssd;
        sum_ln += df * var.ln();
        sum_inv += 1.0 / df;
    }
    let sp = pooled / (nf - k);
    let numer = (nf - k) * sp.ln() - sum_ln;
    let denom = 1.0 + (sum_inv - 1.0 / (nf - k)) / (3.0 * (k - 1.0));
    let statistic = (numer / denom).max(0.0);
    let df = k - 1.0;
    Ok(ChiSquareTest {
        statistic,
        p_value: ChiSquared::new(df)?.sf(statistic),
        df,
    })
}

// ---------------------------------------------------------------------------
// Levene
// ---------------------------------------------------------------------------

/// Levene's test of `H₀: every group has the same variance` (SciPy's
/// `levene`): a one-way ANOVA on the absolute deviations `|xᵢⱼ − cᵢ|` from
/// each group's [`Center`]. With [`Center::Median`] (SciPy's default) it is
/// the Brown–Forsythe test, robust to non-normal data.
///
/// Takes two or more non-empty groups with more values in total than
/// groups. The p-value is the F upper tail with `k − 1` and `N − k`
/// degrees of freedom.
///
/// Scratch: `k` centers plus the largest group for the median or trimmed
/// mean; up to 512 values live on the stack, see [`levene_with`].
///
/// ```
/// use ferrostat::hypothesis::{levene, Center};
///
/// let a = [8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99];
/// let b = [8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05];
/// let c = [8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98];
/// let r = levene(&[&a[..], &b[..], &c[..]], Center::Median).unwrap();
/// assert!((r.statistic - 7.584952754501659).abs() < 1e-10);
/// assert!((r.p_value - 0.002431505967249681).abs() < 1e-12);
/// ```
pub fn levene<G: AsRef<[f64]>>(groups: &[G], center: Center) -> Result<FTest> {
    levene_impl(groups, center, &mut StackScratch::new())
}

/// [`levene`] using `ws` for scratch.
pub fn levene_with<G: AsRef<[f64]>>(
    groups: &[G],
    center: Center,
    ws: &mut Workspace,
) -> Result<FTest> {
    levene_impl(groups, center, ws)
}

fn levene_impl<G: AsRef<[f64]>>(
    groups: &[G],
    center: Center,
    scratch: &mut impl Scratch,
) -> Result<FTest> {
    let (total, max) = check_groups(groups, 1)?;
    let k = groups.len();
    if total <= k {
        return Err(StatError::NotEnoughData {
            needed: k + 1,
            got: total,
        });
    }
    let buf = scratch.slice(2 * k + max);
    let (centers, rest) = buf.split_at_mut(k);
    let (zbars, tmp) = rest.split_at_mut(k);
    // Group centers and mean absolute deviations.
    let mut zbar_all = 0.0;
    for ((c, zb), g) in centers.iter_mut().zip(zbars.iter_mut()).zip(groups) {
        let g = g.as_ref();
        *c = center_of(g, center, tmp)?;
        let cc = *c;
        *zb = g.iter().map(|&v| (v - cc).abs()).sum::<f64>() / g.len() as f64;
        zbar_all += *zb * g.len() as f64;
    }
    let nf = total as f64;
    zbar_all /= nf;
    let (mut between, mut within) = (0.0, 0.0);
    for ((&c, &zb), g) in centers.iter().zip(zbars.iter()).zip(groups) {
        let g = g.as_ref();
        between += g.len() as f64 * (zb - zbar_all) * (zb - zbar_all);
        within += g
            .iter()
            .map(|&v| {
                let d = (v - c).abs() - zb;
                d * d
            })
            .sum::<f64>();
    }
    let df_num = (k - 1) as f64;
    let df_den = nf - k as f64;
    let statistic = (df_den * between) / (df_num * within);
    let p_value = if statistic.is_nan() {
        f64::NAN
    } else {
        FisherF::new(df_num, df_den)?.sf(statistic)
    };
    Ok(FTest {
        statistic,
        p_value,
        df_num,
        df_den,
    })
}

// ---------------------------------------------------------------------------
// Fligner–Killeen
// ---------------------------------------------------------------------------

/// Fligner–Killeen test of `H₀: every group has the same variance` (SciPy's
/// `fligner`), a rank test on the absolute deviations from each group's
/// [`Center`] that is robust to non-normal data.
///
/// The pooled deviations are ranked (ties averaged) and scored
/// `aᵢ = Φ⁻¹(1/2 + rᵢ / (2(N + 1)))`; the statistic is
/// `Σ nⱼ (āⱼ − ā)² / s²ₐ`, referred to χ² with `k − 1` degrees of
/// freedom. `NaN` if every deviation is the same.
///
/// Scratch: `N + k + max nⱼ` values; up to 512 live on the stack, see
/// [`fligner_with`]. `O(N log N)`.
///
/// ```
/// use ferrostat::hypothesis::{fligner, Center};
///
/// let a = [8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99];
/// let b = [8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05];
/// let c = [8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98];
/// let r = fligner(&[&a[..], &b[..], &c[..]], Center::Median).unwrap();
/// assert!((r.statistic - 10.803687663522238).abs() < 1e-12);
/// assert!((r.p_value - 0.00450826080004775).abs() < 1e-14);
/// ```
pub fn fligner<G: AsRef<[f64]>>(groups: &[G], center: Center) -> Result<ChiSquareTest> {
    fligner_impl(groups, center, &mut StackScratch::new())
}

/// [`fligner`] using `ws` for scratch.
pub fn fligner_with<G: AsRef<[f64]>>(
    groups: &[G],
    center: Center,
    ws: &mut Workspace,
) -> Result<ChiSquareTest> {
    fligner_impl(groups, center, ws)
}

fn fligner_impl<G: AsRef<[f64]>>(
    groups: &[G],
    center: Center,
    scratch: &mut impl Scratch,
) -> Result<ChiSquareTest> {
    let (total, max) = check_groups(groups, 1)?;
    let k = groups.len();
    let buf = scratch.slice(total + k + max);
    let (pooled, rest) = buf.split_at_mut(total);
    let (centers, tmp) = rest.split_at_mut(k);
    let mut at = 0;
    for (c, g) in centers.iter_mut().zip(groups) {
        let g = g.as_ref();
        *c = center_of(g, center, tmp)?;
        let cc = *c;
        for (dst, &v) in pooled.get_mut(at..at + g.len()).unwrap_or_default().iter_mut().zip(g) {
            *dst = (v - cc).abs();
        }
        at += g.len();
    }
    sort(pooled);
    let pooled = &*pooled;
    let nf = total as f64;
    let score = |rank: f64| std_normal_ppf(rank / (2.0 * (nf + 1.0)) + 0.5);
    // Mean and variance of the scores, by tie group of the sorted pool.
    let (mut sum, mut i) = (0.0, 0usize);
    while let Some(&v) = pooled.get(i) {
        let t = pooled.get(i..).unwrap_or_default().iter().take_while(|&&s| s == v).count();
        sum += t as f64 * score((2 * i + t + 1) as f64 / 2.0);
        i += t;
    }
    let abar = sum / nf;
    let (mut ss, mut i) = (0.0, 0usize);
    while let Some(&v) = pooled.get(i) {
        let t = pooled.get(i..).unwrap_or_default().iter().take_while(|&&s| s == v).count();
        let d = score((2 * i + t + 1) as f64 / 2.0) - abar;
        ss += t as f64 * d * d;
        i += t;
    }
    let var = ss / (nf - 1.0);
    let mut between = 0.0;
    for (&c, g) in centers.iter().zip(groups) {
        let g = g.as_ref();
        let s: f64 = g
            .iter()
            .map(|&v| {
                let d = (v - c).abs();
                let below = pooled.partition_point(|&s| s < d);
                let through = pooled.partition_point(|&s| s <= d);
                score((below + through + 1) as f64 / 2.0)
            })
            .sum();
        let m = s / g.len() as f64 - abar;
        between += g.len() as f64 * m * m;
    }
    let statistic = between / var;
    let df = (k - 1) as f64;
    let p_value = if statistic.is_nan() {
        f64::NAN
    } else {
        ChiSquared::new(df)?.sf(statistic)
    };
    Ok(ChiSquareTest {
        statistic,
        p_value,
        df,
    })
}
