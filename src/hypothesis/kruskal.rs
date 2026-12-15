//! Rank analyses of variance: Kruskal–Wallis H and Friedman's χ².

use super::{sort, ChiSquareTest, Scratch, StackScratch, Workspace};
use crate::distributions::{ChiSquared, Continuous};
use crate::error::{Result, StatError};

/// The average rank (1-based) of `v` in `sorted`, ties sharing the mean of
/// their positions. `v` must be one of the values.
#[inline]
fn average_rank(sorted: &[f64], v: f64) -> f64 {
    let below = sorted.partition_point(|&s| s < v);
    let through = sorted.partition_point(|&s| s <= v);
    // Ranks below+1 ..= through, averaged.
    (below + through + 1) as f64 / 2.0
}

/// `Σ (t³ − t)` over the tie groups of a sorted slice.
fn tie_term(sorted: &[f64]) -> f64 {
    let mut total = 0.0;
    let mut rest = sorted;
    while let Some(&v) = rest.first() {
        let t = rest.iter().take_while(|&&s| s == v).count();
        let tf = t as f64;
        total += tf * tf * tf - tf;
        rest = rest.get(t..).unwrap_or_default();
    }
    total
}

/// χ² upper tail with `df` degrees of freedom; NaN stays NaN.
fn chi2_result(statistic: f64, df: f64) -> Result<ChiSquareTest> {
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

// ---------------------------------------------------------------------------
// Kruskal–Wallis
// ---------------------------------------------------------------------------

/// Kruskal–Wallis H test of `H₀: every group comes from the same
/// distribution` (SciPy's `kruskal`), the rank analogue of
/// [`f_oneway`](super::f_oneway).
///
/// Takes two or more non-empty, NaN-free groups. Ties get average ranks
/// and the statistic is divided by the tie correction
/// `1 − Σ(t³ − t)/(N³ − N)`; the p-value is the χ² upper tail with `k − 1`
/// degrees of freedom. When every value is the same the statistic and
/// p-value are `NaN`, as in SciPy.
///
/// H is computed as `12/(N(N+1)) · Σ nᵢ (R̄ᵢ − (N+1)/2)²`, which equals
/// SciPy's `12/(N(N+1)) · Σ Rᵢ²/nᵢ − 3(N+1)` but does not cancel, so it
/// stays exact to a few ulps even when the groups barely differ.
///
/// Scratch: `N` values (the pooled sorted sample); up to 512 values live on
/// the stack, see [`kruskal_with`]. `O(N log N)`.
///
/// ```
/// use ferrostat::hypothesis::kruskal;
///
/// let a = [2.9, 3.0, 2.5, 2.6, 3.2];
/// let b = [3.8, 2.7, 4.0, 2.4];
/// let c = [2.8, 3.4, 3.7, 2.2, 2.0];
/// let r = kruskal(&[&a[..], &b[..], &c[..]]).unwrap();
/// assert!((r.statistic - 0.7714285714285722).abs() < 1e-12);
/// assert!((r.p_value - 0.6799647735788936).abs() < 1e-12);
/// assert_eq!(r.df, 2.0);
/// ```
pub fn kruskal<G: AsRef<[f64]>>(groups: &[G]) -> Result<ChiSquareTest> {
    kruskal_impl(groups, &mut StackScratch::new())
}

/// [`kruskal`] using `ws` for scratch: no allocation once `ws` holds `N`
/// values.
pub fn kruskal_with<G: AsRef<[f64]>>(groups: &[G], ws: &mut Workspace) -> Result<ChiSquareTest> {
    kruskal_impl(groups, ws)
}

fn kruskal_impl<G: AsRef<[f64]>>(
    groups: &[G],
    scratch: &mut impl Scratch,
) -> Result<ChiSquareTest> {
    let k = groups.len();
    if k < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: k });
    }
    let mut total = 0usize;
    for g in groups {
        crate::error::check_data(g.as_ref())?;
        total += g.as_ref().len();
    }
    let pooled = scratch.slice(total);
    let mut at = 0;
    for g in groups {
        let g = g.as_ref();
        if let Some(dst) = pooled.get_mut(at..at + g.len()) {
            dst.copy_from_slice(g);
        }
        at += g.len();
    }
    sort(pooled);
    let pooled = &*pooled;
    let n = total as f64;
    let mid = (n + 1.0) / 2.0;
    let mut ss = 0.0;
    for g in groups {
        let g = g.as_ref();
        let rank_sum: f64 = g.iter().map(|&v| average_rank(pooled, v)).sum();
        let d = rank_sum / g.len() as f64 - mid;
        ss += g.len() as f64 * d * d;
    }
    let ties = 1.0 - tie_term(pooled) / (n * n * n - n);
    let statistic = if ties > 0.0 {
        12.0 / (n * (n + 1.0)) * ss / ties
    } else {
        f64::NAN
    };
    chi2_result(statistic, (k - 1) as f64)
}

// ---------------------------------------------------------------------------
// Friedman
// ---------------------------------------------------------------------------

/// Friedman test of `H₀: k repeated measurements (treatments) have the same
/// distribution` (SciPy's `friedmanchisquare`), the rank analogue of a
/// repeated-measures ANOVA.
///
/// `samples` holds `k >= 3` treatments, each with one value per block (so
/// all the same length `n >= 1`); value `i` of every treatment belongs to
/// block `i`. Values are ranked within each block, ties get average ranks,
/// and the statistic is divided by the tie correction
/// `1 − Σ t(t² − 1) / (k(k² − 1) n)`. The p-value is the χ² upper tail with
/// `k − 1` degrees of freedom. If every block is entirely tied the
/// statistic and p-value are `NaN`, as in SciPy.
///
/// Scratch: `2k` values; up to 512 live on the stack, see
/// [`friedmanchisquare_with`]. `O(n · k log k)`.
///
/// ```
/// use ferrostat::hypothesis::friedmanchisquare;
///
/// let before = [72.0, 96.0, 88.0, 92.0, 74.0, 76.0, 82.0];
/// let immediately = [120.0, 120.0, 132.0, 120.0, 101.0, 96.0, 112.0];
/// let five_min = [76.0, 95.0, 104.0, 96.0, 84.0, 72.0, 76.0];
/// let r = friedmanchisquare(&[&before[..], &immediately[..], &five_min[..]]).unwrap();
/// assert!((r.statistic - 10.57142857142857).abs() < 1e-12);
/// assert!((r.p_value - 0.005063414171757498).abs() < 1e-14);
/// ```
pub fn friedmanchisquare<G: AsRef<[f64]>>(samples: &[G]) -> Result<ChiSquareTest> {
    friedman_impl(samples, &mut StackScratch::new())
}

/// [`friedmanchisquare`] using `ws` for scratch: no allocation once `ws`
/// holds `2k` values.
pub fn friedmanchisquare_with<G: AsRef<[f64]>>(
    samples: &[G],
    ws: &mut Workspace,
) -> Result<ChiSquareTest> {
    friedman_impl(samples, ws)
}

fn friedman_impl<G: AsRef<[f64]>>(
    samples: &[G],
    scratch: &mut impl Scratch,
) -> Result<ChiSquareTest> {
    let k = samples.len();
    if k < 3 {
        return Err(StatError::NotEnoughData { needed: 3, got: k });
    }
    let n = samples.first().map_or(0, |s| s.as_ref().len());
    for s in samples {
        let s = s.as_ref();
        if s.len() != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: s.len(),
            });
        }
        crate::error::check_data(s)?;
    }
    let buf = scratch.slice(2 * k);
    let (block, rank_sums) = buf.split_at_mut(k);
    rank_sums.fill(0.0);
    let mut ties = 0.0;
    for i in 0..n {
        for (b, s) in block.iter_mut().zip(samples) {
            *b = s.as_ref().get(i).copied().unwrap_or(0.0);
        }
        sort(block);
        ties += tie_term(block);
        for (r, s) in rank_sums.iter_mut().zip(samples) {
            *r += average_rank(block, s.as_ref().get(i).copied().unwrap_or(0.0));
        }
    }
    let (kf, nf) = (k as f64, n as f64);
    let mid = nf * (kf + 1.0) / 2.0;
    let ss: f64 = rank_sums.iter().map(|&r| (r - mid) * (r - mid)).sum();
    let c = 1.0 - ties / (kf * (kf * kf - 1.0) * nf);
    let statistic = if c > 0.0 {
        12.0 / (kf * nf * (kf + 1.0)) * ss / c
    } else {
        f64::NAN
    };
    chi2_result(statistic, kf - 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_and_ties() {
        let s = [1.0, 2.0, 2.0, 2.0, 5.0];
        assert_eq!(average_rank(&s, 1.0), 1.0);
        assert_eq!(average_rank(&s, 2.0), 3.0);
        assert_eq!(average_rank(&s, 5.0), 5.0);
        assert_eq!(tie_term(&s), 24.0);
        assert_eq!(tie_term(&[]), 0.0);
    }
}
