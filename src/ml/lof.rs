//! Local outlier factor.

use super::kdtree::KdTree;
use super::knn::Distance;
use super::{check_len, check_predict, check_train, par, try_vec, with_scratch, Predict};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use std::sync::atomic::{AtomicBool, Ordering};

/// Local outlier factor (Breunig et al., 2000), like scikit-learn's
/// `LocalOutlierFactor`: a row's local density (the inverse of its mean
/// reachability distance to its `k` nearest neighbours) compared with its
/// neighbours' densities. Inliers score near 1, outliers well above.
///
/// After fitting, [`FittedLof::negative_outlier_factor`] holds
/// scikit-learn's `negative_outlier_factor_` for the training rows and
/// [`FittedLof::is_outlier`] its `fit_predict`. New rows can be scored
/// against the training set ([`FittedLof::score_samples_into`], the
/// `novelty=True` mode), and [`Predict`] flags them.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::LocalOutlierFactor;
///
/// let mut rows: Vec<Vec<f64>> = (0..50).map(|i| vec![(i % 10) as f64 * 0.1, (i / 10) as f64 * 0.1]).collect();
/// rows.push(vec![5.0, 5.0]);
/// let x = Matrix::from_rows(&rows).unwrap();
/// let m = LocalOutlierFactor::new(10).fit(&x).unwrap();
/// assert!(m.is_outlier()[50]);
/// assert!(!m.is_outlier()[22]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalOutlierFactor {
    k: usize,
    metric: Distance,
    contamination: Option<f64>,
}

impl LocalOutlierFactor {
    /// `k` neighbours (scikit-learn's default is 20), Euclidean distance,
    /// outliers below the offset `−1.5`.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            metric: Distance::Euclidean,
            contamination: None,
        }
    }

    /// The distance between rows.
    pub fn metric(mut self, m: Distance) -> Self {
        self.metric = m;
        self
    }

    /// The expected share of outliers, in `(0, 0.5]`: the offset becomes
    /// that quantile of the training scores.
    pub fn contamination(mut self, c: f64) -> Self {
        self.contamination = Some(c);
        self
    }

    /// Scores the rows of `x` (at least two rows).
    pub fn fit(&self, x: &Matrix) -> Result<FittedLof> {
        if self.k == 0 {
            return Err(StatError::InvalidParameter("k must be >= 1"));
        }
        if self.contamination.is_some_and(|c| !(c > 0.0 && c <= 0.5)) {
            return Err(StatError::InvalidParameter(
                "contamination must be in (0, 0.5]",
            ));
        }
        check_train(x)?;
        let (n, d) = x.shape();
        if n < 2 {
            return Err(StatError::NotEnoughData { needed: 2, got: n });
        }
        let k = self.k.min(n - 1);
        let tree = KdTree::new(x, self.metric)?;
        // Each row's k nearest other rows and their distances.
        let mut nbr = try_vec(n * k, (0.0, 0usize))?;
        par::rows(&mut nbr, k, k * d * 8, |first, block| {
            for (j, b) in block.chunks_exact_mut(k).enumerate() {
                let i = first + j;
                tree.nearest(x.row(i), Some(i as u32), b);
                for v in b.iter_mut() {
                    v.0 = self.metric.finish(v.0);
                }
            }
        });
        let mut kdist = try_vec(n, 0.0)?;
        for (kd, b) in kdist.iter_mut().zip(nbr.chunks_exact(k)) {
            *kd = b[k - 1].0;
        }
        let mut lrd = try_vec(n, 0.0)?;
        par::rows(&mut lrd, 1, k, |first, block| {
            for (j, l) in block.iter_mut().enumerate() {
                let b = &nbr[(first + j) * k..(first + j + 1) * k];
                let reach: f64 = b.iter().map(|&(dist, o)| dist.max(kdist[o])).sum();
                *l = 1.0 / (reach / k as f64 + 1e-10);
            }
        });
        let mut nof = try_vec(n, 0.0)?;
        par::rows(&mut nof, 1, k, |first, block| {
            for (j, v) in block.iter_mut().enumerate() {
                let i = first + j;
                let b = &nbr[i * k..(i + 1) * k];
                let mean: f64 = b.iter().map(|&(_, o)| lrd[o]).sum::<f64>() / k as f64;
                *v = -mean / lrd[i];
            }
        });
        drop(nbr);
        let offset = match self.contamination {
            None => -1.5,
            Some(c) => {
                let mut s = nof.clone();
                s.sort_unstable_by(f64::total_cmp);
                let pos = c * (n - 1) as f64;
                let lo = pos.floor() as usize;
                let hi = (lo + 1).min(n - 1);
                s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
            }
        };
        Ok(FittedLof {
            tree,
            k,
            kdist,
            lrd,
            nof,
            offset,
            d,
        })
    }
}

/// A fitted [`LocalOutlierFactor`].
#[derive(Debug, Clone)]
pub struct FittedLof {
    tree: KdTree,
    k: usize,
    kdist: Vec<f64>,
    lrd: Vec<f64>,
    nof: Vec<f64>,
    offset: f64,
    d: usize,
}

impl FittedLof {
    /// `−LOF` of each training row (scikit-learn's
    /// `negative_outlier_factor_`): near −1 for inliers, lower for outliers.
    pub fn negative_outlier_factor(&self) -> &[f64] {
        &self.nof
    }

    /// The threshold below which a score is an outlier.
    pub fn offset(&self) -> f64 {
        self.offset
    }

    /// Whether each training row is an outlier (scikit-learn's
    /// `fit_predict`).
    pub fn is_outlier(&self) -> Vec<bool> {
        self.nof.iter().map(|&v| v < self.offset).collect()
    }

    /// How far each training row is from the farthest of its neighbours.
    pub fn k_distances(&self) -> &[f64] {
        &self.kdist
    }

    /// The local reachability density of each training row.
    pub fn local_reachability_density(&self) -> &[f64] {
        &self.lrd
    }

    #[inline]
    fn score_row(&self, row: &[f64], best: &mut [(f64, usize)]) -> f64 {
        let found = self.tree.nearest(row, None, best);
        let mut reach = 0.0;
        let mut dens = 0.0;
        for &(dist, o) in &best[..found] {
            reach += self.tree.metric.finish(dist).max(self.kdist[o]);
            dens += self.lrd[o];
        }
        let f = found.max(1) as f64;
        let lrd = 1.0 / (reach / f + 1e-10);
        -(dens / f) / lrd
    }

    /// Writes `−LOF` of each new row of `x`, measured against the training
    /// rows (scikit-learn's `score_samples` with `novelty=True`). Never
    /// allocates for `k ≤ 32`.
    pub fn score_samples_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.d)?;
        check_len(x.rows(), out.len())?;
        let failed = AtomicBool::new(false);
        par::rows(out, 1, self.k * self.d * 8, |first, block| {
            let r = with_scratch(self.k, (0.0, 0usize), |best| {
                for (j, o) in block.iter_mut().enumerate() {
                    *o = self.score_row(x.row(first + j), best);
                }
            });
            if r.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }
}

impl Predict for FittedLof {
    /// `true` for an outlier.
    type Output = bool;
    fn predict_into(&self, x: &Matrix, out: &mut [bool]) -> Result<()> {
        check_predict(x, self.d)?;
        check_len(x.rows(), out.len())?;
        let failed = AtomicBool::new(false);
        par::rows(out, 1, self.k * self.d * 8, |first, block| {
            let r = with_scratch(self.k, (0.0, 0usize), |best| {
                for (j, o) in block.iter_mut().enumerate() {
                    *o = self.score_row(x.row(first + j), best) < self.offset;
                }
            });
            if r.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }
}
