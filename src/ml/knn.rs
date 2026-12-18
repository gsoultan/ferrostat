//! k-nearest-neighbour classification and regression (brute force).

use super::{
    argmax, check_finite, check_len, check_out, check_predict, check_train, count_classes, par,
    with_scratch, Predict, PredictProba,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use std::sync::atomic::{AtomicBool, Ordering};

/// How the distance between two rows is measured.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Distance {
    /// `√Σ (aᵢ − bᵢ)²` (the default).
    Euclidean,
    /// `Σ |aᵢ − bᵢ|`.
    Manhattan,
    /// `max |aᵢ − bᵢ|`.
    Chebyshev,
    /// `(Σ |aᵢ − bᵢ|ᵖ)^(1/p)` for `p ≥ 1`.
    Minkowski(f64),
}

impl Distance {
    /// A monotone stand-in for the distance (the Euclidean distance
    /// squared, the Minkowski sum before the root), cheaper to compute and
    /// ordering neighbours the same way.
    #[inline]
    pub(crate) fn reduced(self, a: &[f64], b: &[f64]) -> f64 {
        match self {
            Distance::Euclidean => super::sq_dist(a, b),
            Distance::Manhattan => a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum(),
            Distance::Chebyshev => a.iter().zip(b).fold(0.0, |m, (x, y)| m.max((x - y).abs())),
            Distance::Minkowski(p) => a.iter().zip(b).map(|(x, y)| (x - y).abs().powf(p)).sum(),
        }
    }

    #[inline]
    pub(crate) fn finish(self, reduced: f64) -> f64 {
        match self {
            Distance::Euclidean => reduced.sqrt(),
            Distance::Minkowski(p) => reduced.powf(1.0 / p),
            Distance::Manhattan | Distance::Chebyshev => reduced,
        }
    }

    /// The reduced form of a distance: the inverse of [`finish`](Self::finish).
    #[inline]
    pub(crate) fn reduce(self, dist: f64) -> f64 {
        match self {
            Distance::Euclidean => dist * dist,
            Distance::Minkowski(p) => dist.powf(p),
            Distance::Manhattan | Distance::Chebyshev => dist,
        }
    }

    /// The reduced distance from `q` to the nearest point of the box
    /// `[lo, hi]`: a lower bound for every point inside it.
    #[inline]
    pub(crate) fn reduced_to_box(self, q: &[f64], lo: &[f64], hi: &[f64]) -> f64 {
        let gaps = q
            .iter()
            .zip(lo.iter().zip(hi))
            .map(|(&v, (&l, &h))| (l - v).max(v - h).max(0.0));
        match self {
            Distance::Euclidean => gaps.map(|g| g * g).sum(),
            Distance::Manhattan => gaps.sum(),
            Distance::Chebyshev => gaps.fold(0.0, f64::max),
            Distance::Minkowski(p) => gaps.map(|g| g.powf(p)).sum(),
        }
    }

    pub(crate) fn check(self) -> Result<()> {
        match self {
            Distance::Minkowski(p) if !(p >= 1.0 && p.is_finite()) => Err(
                StatError::InvalidParameter("Minkowski p must be finite and >= 1"),
            ),
            _ => Ok(()),
        }
    }
}

/// How the neighbours' answers are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Weights {
    /// Every neighbour counts alike (the default).
    Uniform,
    /// A neighbour counts `1 / distance`; neighbours at distance 0 take all
    /// the weight.
    Distance,
}

/// Settings shared by the classifier and the regressor.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Config {
    k: usize,
    distance: Distance,
    weights: Weights,
}

impl Config {
    fn new() -> Self {
        Self {
            k: 5,
            distance: Distance::Euclidean,
            weights: Weights::Uniform,
        }
    }

    fn check(&self, n: usize) -> Result<()> {
        if self.k == 0 {
            return Err(StatError::InvalidParameter("k must be >= 1"));
        }
        if self.k > n {
            return Err(StatError::NotEnoughData {
                needed: self.k,
                got: n,
            });
        }
        self.distance.check()
    }
}

/// The `k` nearest training rows of a query, kept sorted by distance (ties
/// by index) in a caller-provided buffer: no allocation per query.
#[inline]
fn nearest(train: &Matrix, query: &[f64], distance: Distance, best: &mut [(f64, usize)]) {
    let k = best.len();
    let mut filled = 0;
    for j in 0..train.rows() {
        let dist = distance.reduced(query, train.row(j));
        if filled == k && !(dist < best[k - 1].0) {
            continue;
        }
        // Insertion into the sorted prefix; later indices lose ties.
        let mut pos = if filled < k { filled } else { k - 1 };
        while pos > 0 && best[pos - 1].0 > dist {
            if pos < k {
                best[pos] = best[pos - 1];
            }
            pos -= 1;
        }
        best[pos] = (dist, j);
        if filled < k {
            filled += 1;
        }
    }
    for b in best.iter_mut() {
        b.0 = distance.finish(b.0);
    }
}

/// Turns a scratch-allocation failure flag into the call's result.
fn alloc_result(failed: AtomicBool) -> Result<()> {
    if failed.into_inner() {
        Err(StatError::InvalidParameter("allocation too large"))
    } else {
        Ok(())
    }
}

/// Weights of the neighbours into `w`; returns their sum.
#[inline]
fn neighbour_weights(best: &[(f64, usize)], weights: Weights, w: &mut [f64]) -> f64 {
    match weights {
        Weights::Uniform => {
            w.iter_mut().for_each(|v| *v = 1.0);
            best.len() as f64
        }
        Weights::Distance => {
            let exact = best.iter().any(|b| b.0 == 0.0);
            let mut sum = 0.0;
            for (v, b) in w.iter_mut().zip(best) {
                *v = if exact {
                    f64::from(u8::from(b.0 == 0.0))
                } else {
                    1.0 / b.0
                };
                sum += *v;
            }
            sum
        }
    }
}

macro_rules! builder {
    ($t:ident) => {
        impl Default for $t {
            fn default() -> Self {
                Self::new()
            }
        }
        impl $t {
            /// `k = 5`, Euclidean distance, uniform weights.
            pub fn new() -> Self {
                Self {
                    config: Config::new(),
                }
            }
            /// The number of neighbours, `≥ 1`.
            pub fn k(mut self, k: usize) -> Self {
                self.config.k = k;
                self
            }
            /// The distance between rows.
            pub fn distance(mut self, d: Distance) -> Self {
                self.config.distance = d;
                self
            }
            /// How neighbours are weighted.
            pub fn weights(mut self, w: Weights) -> Self {
                self.config.weights = w;
                self
            }
        }
    };
}

/// k-nearest-neighbour classifier: the weighted share of each class among
/// the `k` training rows nearest a query.
///
/// Fitting keeps a copy of the training rows; each query compares with all
/// of them in `O(n·d)` time. Prediction allocates nothing for `k` and the
/// class count up to 64.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{KnnClassifier, Predict};
///
/// let x = Matrix::from_rows(&[vec![0.0], vec![0.1], vec![0.2], vec![5.0], vec![5.1], vec![5.2]]).unwrap();
/// let m = KnnClassifier::new().k(3).fit(&x, &[0, 0, 0, 1, 1, 1]).unwrap();
/// assert_eq!(m.predict(&Matrix::from_rows(&[vec![0.3], vec![4.0]]).unwrap()).unwrap(), [0, 1]);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnnClassifier {
    config: Config,
}
builder!(KnnClassifier);

impl KnnClassifier {
    /// Stores the training rows and labels.
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedKnnClassifier> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        self.config.check(x.rows())?;
        let n_classes = count_classes(y)?;
        Ok(FittedKnnClassifier {
            config: self.config,
            x: x.clone(),
            y: y.to_vec(),
            n_classes,
        })
    }
}

/// A fitted [`KnnClassifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedKnnClassifier {
    config: Config,
    x: Matrix,
    y: Vec<usize>,
    n_classes: usize,
}

impl FittedKnnClassifier {
    /// The `k` nearest training rows of `query` as `(distance, row index)`,
    /// nearest first, written into `out` (length `k`). Never allocates.
    pub fn kneighbors(&self, query: &[f64], out: &mut [(f64, usize)]) -> Result<()> {
        check_len(self.x.cols(), query.len())?;
        check_len(self.config.k, out.len())?;
        check_finite(query)?;
        nearest(&self.x, query, self.config.distance, out);
        Ok(())
    }

    fn votes(&self, row: &[f64], best: &mut [(f64, usize)], weights: &mut [f64], out: &mut [f64]) {
        nearest(&self.x, row, self.config.distance, best);
        let total = neighbour_weights(best, self.config.weights, weights);
        out.iter_mut().for_each(|v| *v = 0.0);
        for (b, w) in best.iter().zip(weights.iter()) {
            out[self.y[b.1]] += w;
        }
        let inv = 1.0 / total;
        out.iter_mut().for_each(|v| *v *= inv);
    }
}

impl Predict for FittedKnnClassifier {
    type Output = usize;

    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.x.cols())?;
        check_len(x.rows(), out.len())?;
        let k = self.config.k;
        let failed = AtomicBool::new(false);
        par::rows(out, 1, self.x.rows() * self.x.cols(), |first, block| {
            let r = with_scratch(k, (0.0, 0), |best| {
                with_scratch(k, 0.0, |weights| {
                    with_scratch(self.n_classes, 0.0, |votes| {
                        for (j, o) in block.iter_mut().enumerate() {
                            self.votes(x.row(first + j), best, weights, votes);
                            *o = argmax(votes);
                        }
                    })
                })
            });
            if !matches!(r, Ok(Ok(Ok(())))) {
                failed.store(true, Ordering::Relaxed);
            }
        });
        alloc_result(failed)
    }
}

impl PredictProba for FittedKnnClassifier {
    fn n_classes(&self) -> usize {
        self.n_classes
    }

    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.x.cols())?;
        check_out(out, x.rows(), self.n_classes)?;
        let k = self.config.k;
        let classes = self.n_classes;
        let failed = AtomicBool::new(false);
        par::rows(
            out.as_mut_slice(),
            classes,
            self.x.rows() * self.x.cols(),
            |first, block| {
                let r = with_scratch(k, (0.0, 0), |best| {
                    with_scratch(k, 0.0, |weights| {
                        for (j, row) in block.chunks_exact_mut(classes).enumerate() {
                            self.votes(x.row(first + j), best, weights, row);
                        }
                    })
                });
                if !matches!(r, Ok(Ok(()))) {
                    failed.store(true, Ordering::Relaxed);
                }
            },
        );
        alloc_result(failed)
    }
}

/// k-nearest-neighbour regressor: the weighted mean answer of the `k`
/// training rows nearest a query.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnnRegressor {
    config: Config,
}
builder!(KnnRegressor);

impl KnnRegressor {
    /// Stores the training rows and targets.
    pub fn fit(&self, x: &Matrix, y: &[f64]) -> Result<FittedKnnRegressor> {
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        check_finite(y)?;
        self.config.check(x.rows())?;
        Ok(FittedKnnRegressor {
            config: self.config,
            x: x.clone(),
            y: y.to_vec(),
        })
    }
}

/// A fitted [`KnnRegressor`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedKnnRegressor {
    config: Config,
    x: Matrix,
    y: Vec<f64>,
}

impl Predict for FittedKnnRegressor {
    type Output = f64;

    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.x.cols())?;
        check_len(x.rows(), out.len())?;
        let k = self.config.k;
        let failed = AtomicBool::new(false);
        par::rows(out, 1, self.x.rows() * self.x.cols(), |first, block| {
            let r = with_scratch(k, (0.0, 0), |best| {
                with_scratch(k, 0.0, |weights| {
                    for (j, o) in block.iter_mut().enumerate() {
                        nearest(&self.x, x.row(first + j), self.config.distance, best);
                        let total = neighbour_weights(best, self.config.weights, weights);
                        let mut sum = 0.0;
                        for (b, w) in best.iter().zip(weights.iter()) {
                            sum += w * self.y[b.1];
                        }
                        *o = sum / total;
                    }
                })
            });
            if !matches!(r, Ok(Ok(()))) {
                failed.store(true, Ordering::Relaxed);
            }
        });
        alloc_result(failed)
    }
}
