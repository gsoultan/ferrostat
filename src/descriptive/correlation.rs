//! Covariance, correlation and ranks.

use super::kernels;
use crate::error::{check_data, check_same_len, invalid, Result, StatError};
use crate::linalg::Matrix;

/// Checks a pair of series: equal lengths, at least two values. NaN is
/// caught by the means that every caller computes next.
fn check_pair(x: &[f64], y: &[f64]) -> Result<()> {
    check_same_len(x, y)?;
    kernels::require_len(x, 2)?;
    kernels::require_len(y, 2)
}

/// Sample covariance of two equal-length series (divides by `n − 1`).
/// No allocation.
pub fn covariance(x: &[f64], y: &[f64]) -> Result<f64> {
    check_pair(x, y)?;
    let cx = kernels::checked_center(x)?;
    let cy = kernels::checked_center(y)?;
    let [s] = kernels::csum_multi_zip(x, y, |a, b| [cx.dev(a) * cy.dev(b)]);
    Ok(s / (x.len() - 1) as f64)
}

/// Pearson's correlation coefficient `r`, in `[−1, 1]`. No allocation.
pub fn pearson(x: &[f64], y: &[f64]) -> Result<f64> {
    check_pair(x, y)?;
    let cx = kernels::checked_center(x)?;
    let cy = kernels::checked_center(y)?;
    let [sxx, syy, sxy] = kernels::cross_sums(x, y, cx, cy);
    if sxx == 0.0 || syy == 0.0 {
        return Err(invalid(
            "correlation is undefined when a series is constant",
        ));
    }
    Ok((sxy / (sxx.sqrt() * syy.sqrt())).clamp(-1.0, 1.0))
}

/// Alias for [`pearson`].
pub fn correlation(x: &[f64], y: &[f64]) -> Result<f64> {
    pearson(x, y)
}

/// Ranks starting at 1, with tied values given the average of their ranks
/// (SciPy's `rankdata(method="average")`).
pub fn rank(data: &[f64]) -> Result<Vec<f64>> {
    let mut ranks = vec![0.0; data.len()];
    rank_into(data, &mut ranks)?;
    Ok(ranks)
}

/// Average ranks written to `out`, which must have the same length as
/// `data`. Uses one internal scratch buffer of `(value, index)` pairs.
pub fn rank_into(data: &[f64], out: &mut [f64]) -> Result<()> {
    crate::error::check_data(data)?;
    if out.len() != data.len() {
        return Err(StatError::DimensionMismatch {
            expected: data.len(),
            found: out.len(),
        });
    }
    // Sorting (value, index) pairs keeps the comparisons cache-friendly,
    // unlike sorting indices that point back into `data`.
    let mut pairs: Vec<(f64, usize)> = data.iter().copied().zip(0..).collect();
    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut start = 0usize;
    for group in pairs.chunk_by(|a, b| a.0 == b.0) {
        let len = group.len();
        // Average of the 1-based ranks start+1 ..= start+len.
        let avg = start as f64 + (len as f64 + 1.0) / 2.0;
        for &(_, i) in group {
            if let Some(r) = out.get_mut(i) {
                *r = avg;
            }
        }
        start += len;
    }
    Ok(())
}

/// Spearman's rank correlation `ρ`: Pearson's `r` on the average ranks.
pub fn spearman(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_len(x, y)?;
    pearson(&rank(x)?, &rank(y)?)
}

/// Kendall's rank correlation `τ-b`, which corrects for ties (SciPy's
/// default).
///
/// Uses Knight's `O(n log n)` algorithm: sort the pairs by `x` (then `y`),
/// count discordant pairs as the inversions of the `y` sequence with a
/// merge sort, and correct for ties from the run lengths. Two scratch
/// buffers of length `n` are allocated.
pub fn kendall_tau(x: &[f64], y: &[f64]) -> Result<f64> {
    check_pair(x, y)?;
    if kernels::has_nan(x) || kernels::has_nan(y) {
        return Err(StatError::NaNInput);
    }
    let n = x.len();
    // `+ 0.0` turns -0.0 into +0.0, so the sort agrees with `==` on ties.
    let mut pairs: Vec<(f64, f64)> = x.iter().zip(y).map(|(&a, &b)| (a + 0.0, b + 0.0)).collect();
    pairs.sort_unstable_by(|p, q| p.0.total_cmp(&q.0).then(p.1.total_cmp(&q.1)));

    // Tied pairs: in x, and in both x and y.
    let pairs_in = |run: usize| (run as u128) * (run as u128).saturating_sub(1) / 2;
    let tie_x: u128 = pairs
        .chunk_by(|a, b| a.0 == b.0)
        .map(|g| pairs_in(g.len()))
        .sum();
    let tie_xy: u128 = pairs
        .chunk_by(|a, b| a == b)
        .map(|g| pairs_in(g.len()))
        .sum();

    // Discordant pairs = inversions of y in this order (pairs tied in x are
    // sorted by y, so they contribute none).
    let mut ys: Vec<f64> = pairs.iter().map(|p| p.1).collect();
    drop(pairs);
    let mut scratch = vec![0.0; n];
    let discordant = count_inversions(&mut ys, &mut scratch);

    // ys is now sorted: count ties in y.
    let tie_y: u128 = ys.chunk_by(|a, b| a == b).map(|g| pairs_in(g.len())).sum();

    let total = pairs_in(n);
    let concordant_minus_discordant =
        total as f64 - tie_x as f64 - tie_y as f64 + tie_xy as f64 - 2.0 * discordant as f64;
    let denom = ((total - tie_x) as f64).sqrt() * ((total - tie_y) as f64).sqrt();
    if denom == 0.0 {
        return Err(invalid(
            "Kendall's tau is undefined when a series is constant",
        ));
    }
    Ok((concordant_minus_discordant / denom).clamp(-1.0, 1.0))
}

/// Sorts `v` ascending with a bottom-up merge sort and returns the number
/// of strict inversions (`i < j` with `v[i] > v[j]`). `scratch` must be at
/// least as long as `v`.
fn count_inversions(v: &mut [f64], scratch: &mut [f64]) -> u128 {
    let n = v.len();
    let Some(scratch) = scratch.get_mut(..n) else {
        return 0;
    };
    let mut inversions: u128 = 0;
    let mut width = 1usize;
    // Alternate the roles of the two buffers to avoid copying back.
    let mut src_is_v = true;
    while width < n {
        let (src, dst): (&[f64], &mut [f64]) = if src_is_v {
            (&*v, &mut *scratch)
        } else {
            (&*scratch, &mut *v)
        };
        for (s, d) in src.chunks(2 * width).zip(dst.chunks_mut(2 * width)) {
            let (left, right) = s.split_at(width.min(s.len()));
            inversions += merge_count(left, right, d);
        }
        src_is_v = !src_is_v;
        width = width.saturating_mul(2);
    }
    if !src_is_v {
        v.copy_from_slice(scratch);
    }
    inversions
}

/// Merges two sorted runs into `out`, returning how many (left, right)
/// pairs have `left > right`.
fn merge_count(left: &[f64], right: &[f64], out: &mut [f64]) -> u128 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut inversions: u128 = 0;
    for slot in out.iter_mut() {
        let take_left = match (left.get(i), right.get(j)) {
            (Some(&a), Some(&b)) => {
                if b < a {
                    // `b` jumps ahead of every remaining left value.
                    inversions += (left.len() - i) as u128;
                    false
                } else {
                    true
                }
            }
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        if take_left {
            *slot = left.get(i).copied().unwrap_or_default();
            i += 1;
        } else {
            *slot = right.get(j).copied().unwrap_or_default();
            j += 1;
        }
    }
    inversions
}

/// The sample covariance matrix of the columns of `data` (each row is an
/// observation, each column a variable).
pub fn covariance_matrix(data: &Matrix) -> Result<Matrix> {
    let (n, p) = data.shape();
    if p == 0 {
        return Err(StatError::EmptyInput);
    }
    if n < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: n });
    }
    if kernels::has_nan(data.as_slice()) {
        return Err(StatError::NaNInput);
    }
    let means = data.col_means();
    let mut centered = data.clone();
    for row in centered.as_mut_slice().chunks_exact_mut(p) {
        for (v, m) in row.iter_mut().zip(&means) {
            *v -= m;
        }
    }
    let mut g = centered.gram();
    let inv = 1.0 / (n - 1) as f64;
    g.as_mut_slice().iter_mut().for_each(|v| *v *= inv);
    Ok(g)
}

/// The Pearson correlation matrix of the columns of `data`.
pub fn correlation_matrix(data: &Matrix) -> Result<Matrix> {
    let cov = covariance_matrix(data)?;
    let sd: Vec<f64> = cov.diag().iter().map(|v| v.sqrt()).collect();
    if sd.contains(&0.0) {
        return Err(invalid(
            "correlation is undefined when a column is constant",
        ));
    }
    let p = sd.len();
    let mut r = cov;
    for (i, (row, &si)) in r.as_mut_slice().chunks_exact_mut(p).zip(&sd).enumerate() {
        for (j, (v, &sj)) in row.iter_mut().zip(&sd).enumerate() {
            *v = if i == j {
                1.0
            } else {
                (*v / (si * sj)).clamp(-1.0, 1.0)
            };
        }
    }
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_with_ties() {
        assert_eq!(
            rank(&[10.0, 20.0, 10.0, 30.0]).unwrap(),
            vec![1.5, 3.0, 1.5, 4.0]
        );
    }

    /// The original `O(n²)` pair count, kept as a test oracle.
    fn kendall_naive(x: &[f64], y: &[f64]) -> f64 {
        let n = x.len();
        let (mut c, mut d, mut tx, mut ty) = (0i64, 0i64, 0i64, 0i64);
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = x[i] - x[j];
                let dy = y[i] - y[j];
                if dx == 0.0 && dy == 0.0 {
                    tx += 1;
                    ty += 1;
                } else if dx == 0.0 {
                    tx += 1;
                } else if dy == 0.0 {
                    ty += 1;
                } else if (dx > 0.0) == (dy > 0.0) {
                    c += 1;
                } else {
                    d += 1;
                }
            }
        }
        let n0 = i64::try_from(n * (n - 1) / 2).unwrap();
        (c - d) as f64 / (((n0 - tx) as f64) * ((n0 - ty) as f64)).sqrt()
    }

    #[test]
    fn kendall_matches_naive_with_ties() {
        let mut rng = crate::random::Rng::seed_from_u64(11);
        for n in [2usize, 3, 7, 50, 257] {
            for levels in [3u64, 10, 1000] {
                let x: Vec<f64> = (0..n).map(|_| rng.below(levels).unwrap() as f64).collect();
                let y: Vec<f64> = (0..n)
                    .map(|_| rng.below(levels).unwrap() as f64 - 0.0)
                    .collect();
                let want = kendall_naive(&x, &y);
                match kendall_tau(&x, &y) {
                    Ok(got) => assert!((got - want).abs() < 1e-12, "n={n}: {got} vs {want}"),
                    Err(_) => assert!(!want.is_finite()),
                }
            }
        }
        // -0.0 and 0.0 are ties.
        let t = kendall_tau(&[-0.0, 0.0, 1.0], &[1.0, 2.0, 3.0]).unwrap();
        assert!((t - kendall_naive(&[-0.0, 0.0, 1.0], &[1.0, 2.0, 3.0])).abs() < 1e-12);
    }

    #[test]
    fn perfect_correlations() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [2.0, 4.0, 6.0, 8.0];
        assert!((pearson(&x, &y).unwrap() - 1.0).abs() < 1e-15);
        assert!((spearman(&x, &[1.0, 8.0, 27.0, 64.0]).unwrap() - 1.0).abs() < 1e-15);
        assert!((kendall_tau(&x, &[4.0, 3.0, 2.0, 1.0]).unwrap() + 1.0).abs() < 1e-15);
        assert!(pearson(&x, &[1.0, 1.0, 1.0, 1.0]).is_err());
        assert!(pearson(&x, &[1.0]).is_err());
    }
}

/// Slope and intercept of a simple linear regression, as returned by
/// [`linear_regression`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearFit {
    /// The slope.
    pub slope: f64,
    /// The intercept (0 for [`linear_regression_through_origin`]).
    pub intercept: f64,
}

impl LinearFit {
    /// The fitted value `intercept + slope · x`.
    pub fn predict(&self, x: f64) -> f64 {
        self.intercept + self.slope * x
    }
}

/// Ordinary least-squares line `y ≈ slope · x + intercept`, like Python's
/// `statistics.linear_regression`. Needs at least two points and `x`
/// values that are not all equal.
pub fn linear_regression(x: &[f64], y: &[f64]) -> Result<LinearFit> {
    check_same_len(x, y)?;
    kernels::require_len(x, 2)?;
    check_data(x)?;
    check_data(y)?;
    let n = x.len() as f64;
    let (mx, my) = (x.iter().sum::<f64>() / n, y.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (&a, &b) in x.iter().zip(y) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
    }
    if sxx == 0.0 {
        return Err(invalid("x values are all equal"));
    }
    let slope = sxy / sxx;
    Ok(LinearFit {
        slope,
        intercept: my - slope * mx,
    })
}

/// Least-squares line through the origin, `y ≈ slope · x`, like Python's
/// `statistics.linear_regression(x, y, proportional=True)`.
pub fn linear_regression_through_origin(x: &[f64], y: &[f64]) -> Result<LinearFit> {
    check_same_len(x, y)?;
    check_data(x)?;
    check_data(y)?;
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| a * b).sum();
    let sxx: f64 = x.iter().map(|a| a * a).sum();
    if sxx == 0.0 {
        return Err(invalid("x values are all zero"));
    }
    Ok(LinearFit {
        slope: sxy / sxx,
        intercept: 0.0,
    })
}
