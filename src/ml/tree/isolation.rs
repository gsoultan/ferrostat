//! Isolation forest anomaly detection.

use super::grow::{Node, Tree};
use super::walk::each_leaf;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{check_finite, check_len, check_predict, check_train, par, try_vec, Lent, Predict};
use crate::random::Rng;
use crate::watch::Steps;

/// Isolation forest (Liu, Ting and Zhou, 2008), like scikit-learn's
/// `IsolationForest`: each tree splits a random subsample on random
/// features at random thresholds until every row is alone or the height
/// limit `⌈log₂ ψ⌉` is reached. Anomalies are isolated in fewer splits, so
/// a short average path means an outlier.
///
/// [`FittedIsolationForest::score_samples_into`] gives scikit-learn's
/// `score_samples`, `−2^(−E[h(x)] / c(ψ))` (lower is more anomalous), and
/// [`Predict`] answers `true` for rows whose score falls below the offset:
/// `−0.5` by default, or the training scores' `contamination` quantile.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{IsolationForest, Predict};
/// use ferrostat::random::Rng;
///
/// let mut rows: Vec<Vec<f64>> = (0..200).map(|i| vec![(i % 20) as f64 * 0.05, (i / 20) as f64 * 0.1]).collect();
/// rows.push(vec![25.0, -30.0]);
/// let x = Matrix::from_rows(&rows).unwrap();
/// let m = IsolationForest::new(100).fit(&x, &mut Rng::seed_from_u64(0)).unwrap();
/// let outlier = m.predict(&x).unwrap();
/// assert!(outlier[200]);
/// assert!(!outlier[105]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IsolationForest {
    n_trees: usize,
    max_samples: usize,
    contamination: Option<f64>,
}

impl IsolationForest {
    /// `n_trees` trees on subsamples of 256 rows (or all rows if fewer).
    pub const fn new(n_trees: usize) -> Self {
        Self {
            n_trees,
            max_samples: 256,
            contamination: None,
        }
    }

    /// Rows per tree's subsample (default 256).
    pub fn max_samples(mut self, n: usize) -> Self {
        self.max_samples = n;
        self
    }

    /// The expected share of anomalies, in `(0, 0.5]`: the offset becomes
    /// that quantile of the training scores instead of `−0.5`.
    pub fn contamination(mut self, c: f64) -> Self {
        self.contamination = Some(c);
        self
    }

    /// Fits the forest to the rows of `x`.
    pub fn fit(&self, x: &Matrix, rng: &mut Rng) -> Result<FittedIsolationForest> {
        if self.n_trees == 0 || self.max_samples == 0 {
            return Err(StatError::InvalidParameter(
                "n_trees and max_samples must be >= 1",
            ));
        }
        if self.contamination.is_some_and(|c| !(c > 0.0 && c <= 0.5)) {
            return Err(StatError::InvalidParameter(
                "contamination must be in (0, 0.5]",
            ));
        }
        check_train(x)?;
        let (n, d) = x.shape();
        let psi = self.max_samples.min(n);
        let height = (psi as f64).log2().ceil() as usize;
        let key = rng.next_u64();
        let mut slots: Vec<Option<Result<Tree>>> = Vec::new();
        slots
            .try_reserve_exact(self.n_trees)
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        slots.resize_with(self.n_trees, || None);
        let steps = Steps::new(self.n_trees);
        let kept = Lent::new();
        par::rows(&mut slots, 1, psi * d * 8, |first, block| {
            let mut work = kept.take().unwrap_or_else(|| Work::new(n, d));
            for (j, slot) in block.iter_mut().enumerate() {
                let mut r = Rng::stream(key, (first + j) as u64);
                let tree = (steps.check()).and_then(|()| work.build(x, psi, height, &mut r));
                let on = steps.add(usize::from(tree.is_ok()));
                *slot = Some(on.and(tree));
            }
            kept.give(work);
        });
        let mut trees = Vec::with_capacity(self.n_trees);
        for s in slots {
            trees.push(s.ok_or(StatError::InvalidParameter("tree not grown"))??);
        }
        let mut model = FittedIsolationForest {
            trees,
            norm: average_path(psi),
            n_features: d,
            offset: -0.5,
        };
        if let Some(c) = self.contamination {
            let mut s = try_vec(n, 0.0)?;
            model.scores(x, &mut s);
            s.sort_unstable_by(f64::total_cmp);
            model.offset = percentile(&s, 100.0 * c);
        }
        Ok(model)
    }
}

/// `c(n)`: the average path length of an unsuccessful search in a binary
/// search tree of `n` keys, used to normalize path lengths.
fn average_path(n: usize) -> f64 {
    match n {
        0 | 1 => 0.0,
        2 => 1.0,
        _ => {
            let m = (n - 1) as f64;
            2.0 * (m.ln() + std::f64::consts::EULER_GAMMA) - 2.0 * m / n as f64
        }
    }
}

/// NumPy's default (linear) percentile of sorted values.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let pos = q / 100.0 * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// What growing trees one after another writes down.
struct Work {
    /// All rows, in order between trees.
    pick: Vec<u32>,
    /// Which row each of the drawn was swapped with.
    drawn: Vec<usize>,
    feats: Vec<u32>,
    nodes: Vec<Node>,
    values: Vec<f64>,
    /// Nodes to split: the node, its rows' start and end, and its depth.
    open: Vec<(usize, usize, usize, usize)>,
}

impl Work {
    fn new(n: usize, d: usize) -> Self {
        Self {
            pick: (0..n as u32).collect(),
            drawn: Vec::new(),
            feats: (0..d as u32).collect(),
            nodes: Vec::new(),
            values: Vec::new(),
            open: Vec::new(),
        }
    }

    /// One isolation tree on `psi` rows drawn without replacement.
    fn build(&mut self, x: &Matrix, psi: usize, height: usize, rng: &mut Rng) -> Result<Tree> {
        let (n, d) = x.shape();
        // Partial Fisher–Yates draws the subsample.
        self.drawn.clear();
        for j in 0..psi {
            let r = j + rng.below((n - j) as u64)? as usize;
            self.pick.swap(j, r);
            self.drawn.push(r);
        }
        for (f, i) in self.feats.iter_mut().zip(0..) {
            *f = i;
        }
        let grown = self.grow(x, psi, height, rng, d);
        // The drawn rows' places are as they were before the next tree.
        for (j, &r) in self.drawn.iter().enumerate() {
            self.pick[j] = j as u32;
            self.pick[r] = r as u32;
        }
        grown
    }

    fn grow(
        &mut self,
        x: &Matrix,
        psi: usize,
        height: usize,
        rng: &mut Rng,
        d: usize,
    ) -> Result<Tree> {
        let Self {
            pick,
            feats,
            nodes,
            values,
            open,
            ..
        } = self;
        let pick = &mut pick[..psi];
        nodes.clear();
        values.clear();
        open.clear();
        let blank = Node::leaf(0);
        nodes.push(blank);
        open.push((0, 0, psi, 0));
        while let Some((at, s, e, depth)) = open.pop() {
            let size = e - s;
            let mut chosen = None;
            if depth < height && size > 1 {
                // Random features in random order until one varies in the node.
                for j in 0..d {
                    let r = j + rng.below((d - j) as u64)? as usize;
                    feats.swap(j, r);
                    let f = feats[j] as usize;
                    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                    for &i in &pick[s..e] {
                        let v = x[(i as usize, f)];
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    if hi > lo {
                        chosen = Some((f, lo, hi));
                        break;
                    }
                }
            }
            let Some((f, lo, hi)) = chosen else {
                nodes[at] = Node::leaf(values.len() as u32);
                values.push(depth as f64 + average_path(size));
                continue;
            };
            let mut t = lo + rng.next_f64() * (hi - lo);
            if t >= hi {
                t = lo;
            }
            // Partition: values ≤ t first.
            let mut m = s;
            for k in s..e {
                if x[(pick[k] as usize, f)] <= t {
                    pick.swap(m, k);
                    m += 1;
                }
            }
            let (l, r) = (nodes.len(), nodes.len() + 1);
            nodes[at] = Node {
                feature: f as u32,
                threshold: t,
                left: l as u32,
                right: r as u32,
                ..blank
            };
            nodes.extend([blank; 2]);
            open.extend([(r, m, e, depth + 1), (l, s, m, depth + 1)]);
        }
        Ok(Tree::new(nodes.to_vec(), values.to_vec(), 1, Vec::new()))
    }
}

/// A fitted [`IsolationForest`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedIsolationForest {
    pub(super) trees: Vec<Tree>,
    pub(super) norm: f64,
    pub(super) n_features: usize,
    pub(super) offset: f64,
}

impl FittedIsolationForest {
    /// The number of features the model was trained on.
    pub fn n_features(&self) -> usize {
        self.n_features
    }

    /// The threshold on [`score_samples_into`](Self::score_samples_into)
    /// below which a row is an anomaly.
    pub fn offset(&self) -> f64 {
        self.offset
    }

    #[inline]
    fn score_row(&self, row: &[f64]) -> f64 {
        self.score(self.trees.iter().map(|t| t.predict(row)[0]).sum())
    }

    /// The score of a row whose depths add up to `total`.
    fn score(&self, total: f64) -> f64 {
        let mean = total / self.trees.len() as f64;
        if self.norm > 0.0 {
            -(2f64).powf(-mean / self.norm)
        } else {
            -1.0
        }
    }

    fn scores(&self, x: &Matrix, out: &mut [f64]) {
        par::rows(out, 1, self.trees.len() * 8, |first, block| {
            block.fill(0.0);
            let to = first + block.len();
            each_leaf(&self.trees, x, first, to, |t, at, leaves| {
                let values = &self.trees[t].values;
                for (o, &l) in block[at - first..].iter_mut().zip(leaves) {
                    *o += values[l as usize];
                }
            });
            block.iter_mut().for_each(|o| *o = self.score(*o));
        });
    }

    /// scikit-learn's `score_samples` for one row: in `[−1, 0)`, lower is
    /// more anomalous.
    pub fn score_one(&self, row: &[f64]) -> Result<f64> {
        check_len(self.n_features, row.len())?;
        check_finite(row)?;
        Ok(self.score_row(row))
    }

    /// Writes scikit-learn's `score_samples` of each row of `x` into `out`.
    /// Never allocates.
    pub fn score_samples_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.n_features)?;
        check_len(x.rows(), out.len())?;
        self.scores(x, out);
        Ok(())
    }

    /// Writes `score − offset` of each row (scikit-learn's
    /// `decision_function`; negative means anomaly). Never allocates.
    pub fn decision_function_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        self.score_samples_into(x, out)?;
        out.iter_mut().for_each(|v| *v -= self.offset);
        Ok(())
    }
}

impl Predict for FittedIsolationForest {
    /// `true` for an anomaly.
    type Output = bool;
    fn predict_into(&self, x: &Matrix, out: &mut [bool]) -> Result<()> {
        check_predict(x, self.n_features)?;
        check_len(x.rows(), out.len())?;
        par::rows(out, 1, self.trees.len() * 8, |first, block| {
            for (j, o) in block.iter_mut().enumerate() {
                *o = self.score_row(x.row(first + j)) < self.offset;
            }
        });
        Ok(())
    }
}
