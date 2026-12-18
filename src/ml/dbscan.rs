//! DBSCAN density-based clustering.

use super::kdtree::KdTree;
use super::knn::Distance;
use super::{check_train, par, try_vec};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;

/// DBSCAN (Ester et al., 1996), like scikit-learn's `DBSCAN`: a row with at
/// least `min_samples` rows (itself included) within `eps` is a core point;
/// core points within `eps` of each other share a cluster, every row within
/// `eps` of a core point joins its cluster, and the rest are noise.
///
/// Neighbourhoods come from a k-d tree, counted in parallel. Clusters are
/// numbered in the order of their first core point by row; a border point
/// within reach of two clusters joins the one found first.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::Dbscan;
///
/// let x = Matrix::from_rows(&[
///     vec![0.0, 0.0], vec![0.1, 0.0], vec![0.0, 0.1],
///     vec![5.0, 5.0], vec![5.1, 5.0], vec![5.0, 5.1],
///     vec![20.0, 20.0],
/// ]).unwrap();
/// let m = Dbscan::new(0.5, 3).fit(&x).unwrap();
/// assert_eq!(m.labels(), [Some(0), Some(0), Some(0), Some(1), Some(1), Some(1), None]);
/// assert_eq!(m.n_clusters(), 2);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dbscan {
    eps: f64,
    min_samples: usize,
    metric: Distance,
}

impl Dbscan {
    /// Neighbourhood radius `eps` and core threshold `min_samples`
    /// (scikit-learn's defaults are 0.5 and 5), Euclidean distance.
    pub fn new(eps: f64, min_samples: usize) -> Self {
        Self {
            eps,
            min_samples,
            metric: Distance::Euclidean,
        }
    }

    /// The distance between rows.
    pub fn metric(mut self, m: Distance) -> Self {
        self.metric = m;
        self
    }

    /// Clusters the rows of `x`.
    pub fn fit(&self, x: &Matrix) -> Result<FittedDbscan> {
        if !(self.eps > 0.0 && self.eps.is_finite()) || self.min_samples == 0 {
            return Err(StatError::InvalidParameter(
                "eps must be > 0 and min_samples >= 1",
            ));
        }
        check_train(x)?;
        let n = x.rows();
        let tree = KdTree::new(x, self.metric)?;
        let r = self.metric.reduce(self.eps);
        let mut core = try_vec(n, false)?;
        let min = self.min_samples;
        par::rows(&mut core, 1, 64 * x.cols(), |first, block| {
            for (j, c) in block.iter_mut().enumerate() {
                let mut count = 0usize;
                tree.within(x.row(first + j), r, |_, _| count += 1);
                *c = count >= min;
            }
        });
        let mut labels: Vec<Option<usize>> = try_vec(n, None)?;
        let mut queue: Vec<u32> = Vec::new();
        let mut clusters = 0;
        for start in 0..n {
            if !core[start] || labels[start].is_some() {
                continue;
            }
            let c = clusters;
            clusters += 1;
            labels[start] = Some(c);
            queue.clear();
            queue.push(start as u32);
            let mut head = 0;
            while head < queue.len() {
                let p = queue[head] as usize;
                head += 1;
                tree.within(x.row(p), r, |q, _| {
                    let q = q as usize;
                    if labels[q].is_none() {
                        labels[q] = Some(c);
                        if core[q] {
                            queue.push(q as u32);
                        }
                    }
                });
            }
        }
        Ok(FittedDbscan {
            labels,
            core,
            n_clusters: clusters,
        })
    }
}

/// A fitted [`Dbscan`]: the clustering of the training rows.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedDbscan {
    labels: Vec<Option<usize>>,
    core: Vec<bool>,
    n_clusters: usize,
}

impl FittedDbscan {
    /// Each row's cluster, `None` for noise (scikit-learn's `-1`).
    pub fn labels(&self) -> &[Option<usize>] {
        &self.labels
    }

    /// Whether each row is a core point.
    pub fn core(&self) -> &[bool] {
        &self.core
    }

    /// The number of clusters found.
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }
}
