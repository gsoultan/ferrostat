//! Covariance, correlation and ranks.

use super::mean;
use crate::error::{check_data, check_len, check_same_len, invalid, Result, StatError};
use crate::linalg::Matrix;

/// Sample covariance of two equal-length series (divides by `n − 1`).
pub fn covariance(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_len(x, y)?;
    check_len(x, 2)?;
    check_data(y)?;
    let mx = mean(x)?;
    let my = mean(y)?;
    let terms: Vec<f64> = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).collect();
    Ok(super::sum(&terms) / (x.len() - 1) as f64)
}

/// Pearson's correlation coefficient `r`, in `[−1, 1]`.
pub fn pearson(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_len(x, y)?;
    check_len(x, 2)?;
    check_data(y)?;
    let mx = mean(x)?;
    let my = mean(y)?;
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in x.iter().zip(y) {
        let (dx, dy) = (a - mx, b - my);
        sxy += dx * dy;
        sxx += dx * dx;
        syy += dy * dy;
    }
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
    check_data(data)?;
    let mut idx: Vec<usize> = (0..data.len()).collect();
    idx.sort_by(|&i, &j| data[i].total_cmp(&data[j]));
    let mut ranks = vec![0.0; data.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && data[idx[j + 1]] == data[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            ranks[k] = avg;
        }
        i = j + 1;
    }
    Ok(ranks)
}

/// Spearman's rank correlation `ρ`: Pearson's `r` on the average ranks.
pub fn spearman(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_len(x, y)?;
    pearson(&rank(x)?, &rank(y)?)
}

/// Kendall's rank correlation `τ-b`, which corrects for ties (SciPy's
/// default). This version counts pairs directly in `O(n²)` time.
pub fn kendall_tau(x: &[f64], y: &[f64]) -> Result<f64> {
    check_same_len(x, y)?;
    check_len(x, 2)?;
    check_data(y)?;
    let n = x.len();
    let (mut concordant, mut discordant) = (0i64, 0i64);
    let (mut tie_x, mut tie_y) = (0i64, 0i64);
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = x[i] - x[j];
            let dy = y[i] - y[j];
            if dx == 0.0 && dy == 0.0 {
                // Tied in both: counts in neither denominator term.
                tie_x += 1;
                tie_y += 1;
            } else if dx == 0.0 {
                tie_x += 1;
            } else if dy == 0.0 {
                tie_y += 1;
            } else if (dx > 0.0) == (dy > 0.0) {
                concordant += 1;
            } else {
                discordant += 1;
            }
        }
    }
    let n0 = (n * (n - 1) / 2) as i64;
    let denom = (((n0 - tie_x) as f64) * ((n0 - tie_y) as f64)).sqrt();
    if denom == 0.0 {
        return Err(invalid(
            "Kendall's tau is undefined when a series is constant",
        ));
    }
    Ok((concordant - discordant) as f64 / denom)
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
    if data.as_slice().iter().any(|x| x.is_nan()) {
        return Err(StatError::NaNInput);
    }
    let means = data.col_means();
    let mut centered = data.clone();
    for i in 0..n {
        for (v, m) in centered.row_mut(i).iter_mut().zip(&means) {
            *v -= m;
        }
    }
    Ok(centered.gram().scale(1.0 / (n - 1) as f64))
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
    let mut r = Matrix::zeros(p, p);
    for i in 0..p {
        for j in 0..p {
            r[(i, j)] = if i == j {
                1.0
            } else {
                (cov[(i, j)] / (sd[i] * sd[j])).clamp(-1.0, 1.0)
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
