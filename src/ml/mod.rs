//! Machine learning estimators: supervised models that learn from labelled
//! rows and unsupervised models that find structure in unlabelled ones.
//!
//! Every estimator follows the same shape. A configuration type
//! (`LogisticRegression`, `KMeans`, ...) is built with chained setters and
//! fitted with `fit`, which returns a different, *fitted* type
//! (`FittedLogisticRegression`, `FittedKMeans`, ...). Only fitted types can
//! predict, so predicting with an untrained model does not compile.
//!
//! Rows are the rows of a [`Matrix`]; class labels are `usize` values
//! `0..k`; regression targets are `f64`.
//!
//! ## Performance contract
//!
//! - Prediction never allocates in its `*_into` forms: they write into a
//!   buffer the caller owns ([`Predict::predict_into`],
//!   [`PredictProba::predict_proba_into`]). The plain forms allocate the
//!   result and nothing else.
//! - Fitting allocates the fitted model and a fixed set of buffers up front,
//!   then iterates without allocating.
//! - Every iterative fit stops after its iteration cap and reports
//!   [`StatError::NoConvergence`] rather than running on.
//! - No function panics on bad input: empty data, NaN, infinities,
//!   mismatched sizes and invalid settings are errors.
//!
//! ## Estimators
//!
//! | Type | Task | Like scikit-learn's |
//! |---|---|---|
//! | [`LinearRegression`] | regression, with optional L1/L2 penalties | `LinearRegression`, `Ridge`, `Lasso`, `ElasticNet` |
//! | [`LogisticRegression`] | binary and multinomial classification, L1/L2 | `LogisticRegression` |
//! | [`GaussianNb`], [`MultinomialNb`], [`BernoulliNb`] | classification | `GaussianNB`, `MultinomialNB`, `BernoulliNB` |
//! | [`KnnClassifier`], [`KnnRegressor`] | classification, regression | `KNeighborsClassifier`, `KNeighborsRegressor` |
//! | [`KMeans`] | clustering | `KMeans` (k-means++ initialization) |
//! | [`DecisionTreeClassifier`], [`DecisionTreeRegressor`] | CART trees | `DecisionTreeClassifier`, `DecisionTreeRegressor` |
//! | [`RandomForestClassifier`], [`RandomForestRegressor`] | bagged trees | `RandomForestClassifier`, `RandomForestRegressor` |
//! | [`GradientBoostingClassifier`], [`GradientBoostingRegressor`] | boosted trees | XGBoost / LightGBM / `HistGradientBoosting*` |
//! | [`IsolationForest`] | anomaly detection | `IsolationForest` |
//! | [`GaussianMixture`] | soft clustering, density | `GaussianMixture` |
//! | [`Dbscan`] | density clustering | `DBSCAN` |
//! | [`AgglomerativeClustering`] | hierarchical clustering | `AgglomerativeClustering`, SciPy `linkage` |
//! | [`LocalOutlierFactor`] | anomaly detection | `LocalOutlierFactor` |
//! | [`Pca`] | dimensionality reduction | `PCA` |
//! | [`Svc`], [`Svr`] | kernel SVM (SMO) | `SVC`, `SVR` |
//! | [`LinearSvc`] | linear SVM (dual coordinate descent) | `LinearSVC` |
//! | [`MlpClassifier`], [`MlpRegressor`] | neural network for tables | `MLPClassifier`, `MLPRegressor` |
//! | [`ConvClassifier`] | convolutional network for pictures, in memory or in files | none; airbench94 in PyTorch |
//!
//! Boosted trees and the networks for tables can train across processes and
//! machines, linked by a [`TcpGroup`] or any other [`Group`].
//!
//! Linear models, trees, networks, naive Bayes, k-NN, k-means, support vector
//! machines, PCA, Gaussian mixtures and isolation forests are saved as `.mim`
//! files by [`Export`] and read again by [`Restore`]. [`TableModel`] opens any
//! of these files without being told which kind it holds, but for those of
//! networks for pictures.
//!
//! Trees grow on histograms of binned features; see the tree types' docs for
//! the details.

mod agglomerative;
mod cnn;
mod dbscan;
mod dense;
mod gmm;
mod kdtree;
mod kernel;
mod kmeans;
mod knn;
mod knots;
mod linear;
mod lof;
mod logistic;
mod mlp;
mod moments;
mod naive_bayes;
pub(crate) mod par;
mod pca;
mod saved;
mod svm;
mod table;
mod tcp;
mod tree;

pub use agglomerative::{AgglomerativeClustering, FittedAgglomerative, Linkage, Merge};
pub use cnn::{ConvClassifier, FittedConvClassifier, PictureFiles, Pictures};
pub use dbscan::{Dbscan, FittedDbscan};
pub use gmm::{CovarianceType, FittedGaussianMixture, GaussianMixture};
pub use kmeans::{FittedKMeans, KMeans};
pub use knn::{
    Distance, FittedKnnClassifier, FittedKnnRegressor, KnnClassifier, KnnRegressor, Weights,
};
pub use linear::{FittedLinearRegression, LinearRegression};
pub use lof::{FittedLof, LocalOutlierFactor};
pub use logistic::{FittedLogisticRegression, LogisticRegression, Solver};
pub use mlp::{FittedMlpClassifier, FittedMlpRegressor, MlpClassifier, MlpRegressor};
pub use naive_bayes::{
    BernoulliNb, FittedBernoulliNb, FittedGaussianNb, FittedMultinomialNb, GaussianNb,
    MultinomialNb,
};
pub use pca::{FittedPca, Pca};
pub use saved::{Export, Restore};
pub use svm::{
    FittedLinearSvc, FittedSvc, FittedSvr, Gamma, Kernel, LinearSvc, LinearSvcSolver, Svc, SvcLoss,
    Svr,
};
pub use table::{Answers, TableModel};
pub use tcp::TcpGroup;
pub(crate) use tree::Shared;
pub use tree::{
    load_xgboost, xgboost_params, Category, ClassCriterion, DecisionTreeClassifier,
    DecisionTreeRegressor, FittedDecisionTreeClassifier, FittedDecisionTreeRegressor,
    FittedGradientBoostingClassifier, FittedGradientBoostingRegressor, FittedIsolationForest,
    FittedRandomForestClassifier, FittedRandomForestRegressor, GradientBoostingClassifier,
    GradientBoostingRegressor, Group, IsolationForest, Loss, MaxFeatures, RandomForestClassifier,
    RandomForestRegressor, XgboostConfig, XgboostEstimator, XgboostModel,
};

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use looma::prelude::*;
use std::sync::Mutex;

/// Models that answer one value per row.
pub trait Predict {
    /// What the model answers for a row: `usize` class labels for
    /// classifiers and clusterers, `f64` for regressors.
    type Output: Copy;

    /// Writes the answer for each row of `x` into `out`, which must hold
    /// exactly `x.rows()` values. Never allocates.
    fn predict_into(&self, x: &Matrix, out: &mut [Self::Output]) -> Result<()>;

    /// The answer for each row of `x`.
    fn predict(&self, x: &Matrix) -> Result<Vec<Self::Output>>
    where
        Self::Output: Default,
    {
        let mut out = try_vec(x.rows(), Self::Output::default())?;
        self.predict_into(x, &mut out)?;
        Ok(out)
    }
}

/// Classifiers that give a probability for each class.
pub trait PredictProba {
    /// The number of classes, and so the number of columns of a
    /// probability matrix.
    fn n_classes(&self) -> usize;

    /// Writes the class probabilities of each row of `x` into `out`, a
    /// `x.rows() × n_classes()` matrix. Each row of `out` sums to 1. Never
    /// allocates.
    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()>;

    /// The class probabilities of each row of `x`, one row per row of `x`
    /// and one column per class.
    fn predict_proba(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = Matrix::try_zeros(x.rows(), self.n_classes())?;
        self.predict_proba_into(x, &mut out)?;
        Ok(out)
    }
}

/// Models that map each row to a new row, such as scalers and PCA.
pub trait Transform {
    /// The number of columns a transformed row has.
    fn output_cols(&self) -> usize;

    /// Writes the transformed rows of `x` into `out`, a
    /// `x.rows() × output_cols()` matrix. Never allocates.
    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()>;

    /// The transformed rows of `x`.
    fn transform(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = Matrix::try_zeros(x.rows(), self.output_cols())?;
        self.transform_into(x, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// Shared checks and kernels.

/// A vector of `n` copies of `value`, reporting an allocation that cannot
/// succeed as an error instead of aborting.
pub(crate) fn try_vec<T: Clone>(n: usize, value: T) -> Result<Vec<T>> {
    /// From so many bytes on the system gives out zeros page by page.
    const LARGE: usize = 1 << 18;
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
    if size_of::<T>().saturating_mul(n) < LARGE {
        v.resize(n, value);
        return Ok(v);
    }
    // There is room, so that this can't fail. Zeros are not written here, and the
    // threads that fill the vector get its pages side by side.
    drop(v);
    Ok(vec![value; n])
}

/// The first `len` items of `buf`, made longer with copies of `value` if need be;
/// those it had are stale.
pub(crate) fn grown<T: Clone>(buf: &mut Vec<T>, len: usize, value: T) -> Result<&mut [T]> {
    if buf.len() < len {
        buf.try_reserve(len - buf.len())
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        buf.resize(len, value);
    }
    Ok(&mut buf[..len])
}

/// `count` lists of at least `len` zeros each, in the memory of `lists`.
pub(crate) fn blank(
    lists: &mut Vec<Vec<f64>>,
    count: usize,
    len: usize,
) -> Result<&mut [Vec<f64>]> {
    let lists = grown(lists, count, Vec::new())?;
    for list in &mut *lists {
        grown(list, len, 0.0)?[..len].fill(0.0);
    }
    Ok(lists)
}

/// What threads write down while they work, lent to the next that asks.
pub(crate) struct Lent<T>(Mutex<Vec<T>>);

impl<T> Lent<T> {
    pub fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// One that was given back, if there is any.
    pub fn take(&self) -> Option<T> {
        self.0.lock().map_or(None, |mut all| all.pop())
    }

    pub fn give(&self, one: T) {
        if let Ok(mut all) = self.0.lock() {
            all.push(one);
        }
    }
}

/// An empty list in the memory of `list`, for items that differ in no more than
/// how long they borrow.
pub(crate) fn emptied<A, B>(mut list: Vec<A>) -> Vec<B> {
    list.clear();
    // Collecting a vector's own iterator keeps its memory.
    list.into_iter().filter_map(|_| None).collect()
}

/// Requires a training matrix with at least one row and one column and only
/// finite values.
pub(crate) fn check_train(x: &Matrix) -> Result<()> {
    if x.rows() == 0 || x.cols() == 0 {
        return Err(StatError::EmptyInput);
    }
    check_finite(x.as_slice())
}

/// Requires finite values: NaN is [`StatError::NaNInput`], ±∞ is an
/// invalid parameter.
pub(crate) fn check_finite(data: &[f64]) -> Result<()> {
    /// Parts of long data, and numbers worth a thread.
    const PARTS: usize = 64;
    const WORTH: usize = 1 << 15;
    let each = data.len().div_ceil(PARTS).max(WORTH);
    if data.len() <= each {
        return all_finite(data);
    }
    let mut found = [const { Ok(()) }; PARTS];
    (found.par_iter_mut())
        .zip(data.par_chunks(each))
        .for_each(|(found, data)| *found = all_finite(data));
    found.into_iter().collect()
}

fn all_finite(data: &[f64]) -> Result<()> {
    // Nothing but what isn't finite times 0 is other than 0; a run without
    // a branch is checked many numbers at a time.
    for run in data.chunks(1024) {
        let odd = run
            .iter()
            .fold(0u64, |odd, v| odd | (v * 0.0).to_bits() << 1);
        if odd == 0 {
            continue;
        }
        if let Some(v) = run.iter().find(|v| !v.is_finite()) {
            return Err(if v.is_nan() {
                StatError::NaNInput
            } else {
                StatError::InvalidParameter("data must be finite")
            });
        }
    }
    Ok(())
}

/// Requires `x` to have `cols` columns and finite values (prediction input).
pub(crate) fn check_predict(x: &Matrix, cols: usize) -> Result<()> {
    if x.cols() != cols {
        return Err(StatError::DimensionMismatch {
            expected: cols,
            found: x.cols(),
        });
    }
    check_finite(x.as_slice())
}

/// Requires `found == expected`.
pub(crate) fn check_len(expected: usize, found: usize) -> Result<()> {
    if expected != found {
        return Err(StatError::DimensionMismatch { expected, found });
    }
    Ok(())
}

/// Requires `out` to be `rows × cols`.
pub(crate) fn check_out(out: &Matrix, rows: usize, cols: usize) -> Result<()> {
    check_len(rows, out.rows())?;
    check_len(cols, out.cols())
}

/// The number of classes in `y` (its largest label plus one); at least two.
pub(crate) fn count_classes(y: &[usize]) -> Result<usize> {
    let max = y.iter().copied().max().ok_or(StatError::EmptyInput)?;
    if max == 0 {
        return Err(StatError::InvalidParameter(
            "classification needs at least two classes (labels 0 and 1)",
        ));
    }
    max.checked_add(1)
        .ok_or(StatError::InvalidParameter("class label too large"))
}

/// The `given` number of classes, which must take in every label, or that of `y`.
pub(crate) fn classes_of(y: &[usize], given: Option<usize>) -> Result<usize> {
    let Some(k) = given else {
        return count_classes(y);
    };
    let top = y.iter().copied().max().ok_or(StatError::EmptyInput)?;
    if k < 2 || top >= k {
        return Err(StatError::InvalidParameter(
            "n_classes must be at least 2 and above every label",
        ));
    }
    Ok(k)
}

/// The index of the largest value; the first one on ties.
#[inline]
pub(crate) fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// Turns log-likelihoods into probabilities in place (a stable softmax).
/// Entries may be `-∞`; if all are, the result is uniform.
#[inline]
pub(crate) fn softmax_in_place(v: &mut [f64]) {
    let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max == f64::NEG_INFINITY {
        let u = 1.0 / v.len() as f64;
        v.iter_mut().for_each(|x| *x = u);
        return;
    }
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = 1.0 / sum;
    v.iter_mut().for_each(|x| *x *= inv);
}

/// Squared Euclidean distance.
#[inline]
pub(crate) fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (x, y) in a.iter().zip(b) {
        let d = x - y;
        s += d * d;
    }
    s
}

/// Runs `f` with a scratch buffer of `n` copies of `init`: on the stack when
/// `n ≤ 64`, so typical predictions allocate nothing, on the heap otherwise.
#[inline]
pub(crate) fn with_scratch<T: Copy, R>(
    n: usize,
    init: T,
    f: impl FnOnce(&mut [T]) -> R,
) -> Result<R> {
    const STACK: usize = 64;
    if n <= STACK {
        let mut buf = [init; STACK];
        Ok(f(&mut buf[..n]))
    } else {
        let mut buf = try_vec(n, init)?;
        Ok(f(&mut buf))
    }
}
