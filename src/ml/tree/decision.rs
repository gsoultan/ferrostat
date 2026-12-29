//! CART decision trees and random forests.

use super::bins::Bins;
use super::category::{check_tree_predict, check_tree_rows, prepare, tag_widths, Category};
use super::grow::{Criterion, GrowConfig, GrowWork, Grower, Tree};
use super::packed::{self, Amounts, Classes, PackedGrower, Target};
use super::walk::{each_leaf, with_block};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{
    argmax, check_finite, check_len, check_out, count_classes, par, try_vec, Predict, PredictProba,
};
use crate::random::Rng;
use std::sync::atomic::{AtomicBool, Ordering};

// ---------------------------------------------------------------------------
// Criteria.

/// Bytes the histograms of a tree's open nodes may hold together. A forest
/// grows a tree per thread, so less than one boosted tree may; it is also
/// faster, for they stay in cache.
const HIST_BUDGET: usize = 16 << 20;

/// How a classification tree measures node impurity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClassCriterion {
    /// Gini impurity `1 − Σ pₖ²` (the default).
    #[default]
    Gini,
    /// Shannon entropy `−Σ pₖ log₂ pₖ`.
    Entropy,
}

/// Row statistics `[weight, one-hot class...]`.
struct ClassCrit {
    k: usize,
    kind: ClassCriterion,
    min_leaf: f64,
}

impl Criterion for ClassCrit {
    fn dim(&self) -> usize {
        1 + self.k
    }
    fn leaf_width(&self) -> usize {
        self.k
    }
    /// `−n · impurity` up to a constant, so the gain is the weighted
    /// impurity decrease `n·I(P) − n_L·I(L) − n_R·I(R)`.
    fn score(&self, s: &[f64], _lo: f64, _hi: f64) -> f64 {
        let w = s[0];
        if w <= 0.0 {
            return 0.0;
        }
        match self.kind {
            ClassCriterion::Gini => s[1..].iter().map(|c| c * c).sum::<f64>() / w,
            ClassCriterion::Entropy => s[1..]
                .iter()
                .filter(|&&c| c > 0.0)
                .map(|&c| c * (c / w).log2())
                .sum(),
        }
    }
    fn valid(&self, s: &[f64]) -> bool {
        s[0] >= self.min_leaf
    }
    fn leaf(&self, s: &[f64], _lo: f64, _hi: f64, out: &mut [f64]) {
        let w = s[0];
        for (o, c) in out.iter_mut().zip(&s[1..]) {
            *o = if w > 0.0 { c / w } else { 0.0 };
        }
    }
    fn pure(&self, s: &[f64]) -> bool {
        s[1..].iter().any(|&c| c >= s[0])
    }
    /// Two classes need one order (by class 1's share: Breiman's exact
    /// result); more classes try each class's share in turn.
    fn orders(&self) -> usize {
        if self.k == 2 {
            1
        } else {
            self.k
        }
    }
    fn cat_key(&self, s: &[f64], o: usize) -> f64 {
        let c = if self.k == 2 { 1 } else { o };
        if s[0] > 0.0 {
            s[1 + c] / s[0]
        } else {
            0.0
        }
    }
}

/// Row statistics `[weight, y − ȳ, (y − ȳ)²]`; centring keeps the sums of
/// squares accurate for targets with a large mean.
struct MseCrit {
    min_leaf: f64,
    offset: f64,
}

impl Criterion for MseCrit {
    fn dim(&self) -> usize {
        3
    }
    fn leaf_width(&self) -> usize {
        1
    }
    /// `(Σy)²/n`, so the gain is the decrease in the summed squared error.
    fn score(&self, s: &[f64], _lo: f64, _hi: f64) -> f64 {
        if s[0] <= 0.0 {
            0.0
        } else {
            s[1] * s[1] / s[0]
        }
    }
    fn valid(&self, s: &[f64]) -> bool {
        s[0] >= self.min_leaf
    }
    fn leaf(&self, s: &[f64], _lo: f64, _hi: f64, out: &mut [f64]) {
        out[0] = self.offset + if s[0] > 0.0 { s[1] / s[0] } else { 0.0 };
    }
    fn pure(&self, s: &[f64]) -> bool {
        s[0] <= 0.0 || s[2] - s[1] * s[1] / s[0] <= 1e-13 * s[2]
    }
}

// ---------------------------------------------------------------------------
// Shared settings.

/// How many features a split considers, drawn afresh at every node.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MaxFeatures {
    /// Every feature (the default for trees and regression forests).
    #[default]
    All,
    /// `⌈√d⌉` features (the default for classification forests).
    Sqrt,
    /// `⌈log₂ d⌉` features.
    Log2,
    /// This many features (at least 1, at most `d`).
    Count(usize),
    /// This fraction of the features, rounded up (in `(0, 1]`).
    Fraction(f64),
}

impl MaxFeatures {
    /// The number of features per node for `d` features; 0 means all.
    fn resolve(self, d: usize) -> Result<usize> {
        let k = match self {
            Self::All => return Ok(0),
            Self::Sqrt => (d as f64).sqrt().ceil() as usize,
            Self::Log2 => (d as f64).log2().ceil() as usize,
            Self::Count(c) => {
                if c == 0 {
                    return Err(StatError::InvalidParameter("max_features must be >= 1"));
                }
                c
            }
            Self::Fraction(f) => {
                if !(f > 0.0 && f <= 1.0) {
                    return Err(StatError::InvalidParameter(
                        "max_features fraction must be in (0, 1]",
                    ));
                }
                (f * d as f64).ceil() as usize
            }
        };
        let k = k.clamp(1, d);
        Ok(if k >= d { 0 } else { k })
    }
}

/// Settings every CART tree shares.
#[derive(Debug, Clone, PartialEq)]
struct TreeParams {
    max_depth: Option<usize>,
    max_leaves: Option<usize>,
    min_samples_split: usize,
    min_samples_leaf: usize,
    min_impurity_decrease: f64,
    max_features: MaxFeatures,
    max_bins: usize,
    cats: Vec<Category>,
}

impl TreeParams {
    const fn new(max_features: MaxFeatures) -> Self {
        Self {
            max_depth: None,
            max_leaves: None,
            min_samples_split: 2,
            min_samples_leaf: 1,
            min_impurity_decrease: 0.0,
            max_features,
            max_bins: 256,
            cats: Vec::new(),
        }
    }

    fn config(&self, n: usize, d: usize) -> Result<GrowConfig> {
        if self.min_samples_split < 2 || self.min_samples_leaf < 1 {
            return Err(StatError::InvalidParameter(
                "min_samples_split must be >= 2 and min_samples_leaf >= 1",
            ));
        }
        if !(self.min_impurity_decrease >= 0.0 && self.min_impurity_decrease.is_finite()) {
            return Err(StatError::InvalidParameter(
                "min_impurity_decrease must be finite and >= 0",
            ));
        }
        if self.max_leaves.is_some_and(|l| l < 2) {
            return Err(StatError::InvalidParameter("max_leaves must be >= 2"));
        }
        Ok(GrowConfig {
            max_depth: self.max_depth.unwrap_or(usize::MAX),
            max_leaves: self.max_leaves.unwrap_or(usize::MAX),
            min_gain: self.min_impurity_decrease * n as f64,
            min_split: self.min_samples_split as f64,
            node_features: self.max_features.resolve(d)?,
            allow_equal: true,
            hist_budget: HIST_BUDGET,
            level_frac: 1.0,
            node_frac: 1.0,
            even: false,
        })
    }
}

macro_rules! tree_setters {
    () => {
        /// The deepest a tree may grow (unlimited by default).
        pub fn max_depth(mut self, depth: usize) -> Self {
            self.params.max_depth = Some(depth);
            self
        }

        /// The most leaves a tree may have (unlimited by default); nodes
        /// with the largest gain split first.
        pub fn max_leaves(mut self, leaves: usize) -> Self {
            self.params.max_leaves = Some(leaves);
            self
        }

        /// Nodes with fewer rows are not split (default 2).
        pub fn min_samples_split(mut self, n: usize) -> Self {
            self.params.min_samples_split = n;
            self
        }

        /// Every leaf keeps at least this many rows (default 1).
        pub fn min_samples_leaf(mut self, n: usize) -> Self {
            self.params.min_samples_leaf = n;
            self
        }

        /// A split must lower the impurity, weighted by the share of rows
        /// in the node, by at least this much (default 0), as in
        /// scikit-learn.
        pub fn min_impurity_decrease(mut self, v: f64) -> Self {
            self.params.min_impurity_decrease = v;
            self
        }

        /// How many features each split considers.
        pub fn max_features(mut self, m: MaxFeatures) -> Self {
            self.params.max_features = m;
            self
        }

        /// The most bins per feature, 2 to 256 (default 256). A feature
        /// with missing values (NaN) keeps one of them for those.
        pub fn max_bins(mut self, bins: usize) -> Self {
            self.params.max_bins = bins;
            self
        }

        /// Columns of categories, split on sets of categories rather than
        /// thresholds (see [`Category`]).
        pub fn categorical(mut self, cats: &[Category]) -> Self {
            self.params.cats = cats.to_vec();
            self
        }
    };
}

// ---------------------------------------------------------------------------
// Growing one tree or a forest.

/// A tree and its per-feature split gains.
type GrownTree = (Tree, Vec<f64>);

/// Grows `n_trees` trees in parallel. Tree `t` draws from
/// `Rng::stream(key, t)`, so the forest does not depend on the thread
/// count. Returns the trees and the mean of their normalized importances.
fn grow_forest<C: Criterion>(
    grower: &Grower<'_, C>,
    features: &[u32],
    cats: &[Category],
    n_trees: usize,
    bootstrap: bool,
    key: u64,
) -> Result<(Vec<Tree>, Vec<f64>)> {
    let (n, d) = (grower.bins.n, grower.bins.d);
    grow_all(n, d, cats, n_trees, key, |rng, work| {
        grow_one(grower, features, bootstrap, rng, work)
    })
}

/// Grows `n_trees` trees in parallel with `one`, which may keep buffers
/// from one tree to the next; see [`grow_forest`].
fn grow_all<W>(
    n: usize,
    d: usize,
    cats: &[Category],
    n_trees: usize,
    key: u64,
    one: impl Fn(Rng, &mut Option<W>) -> Result<GrownTree> + Sync,
) -> Result<(Vec<Tree>, Vec<f64>)> {
    let mut slots: Vec<Option<Result<GrownTree>>> = Vec::new();
    slots
        .try_reserve_exact(n_trees)
        .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
    slots.resize_with(n_trees, || None);
    par::rows(
        &mut slots,
        1,
        n.saturating_mul(d).saturating_mul(16),
        |first, block| {
            let mut work = None;
            for (j, slot) in block.iter_mut().enumerate() {
                let t = (first + j) as u64;
                *slot = Some(one(Rng::stream(key, t), &mut work));
            }
        },
    );
    let mut trees = Vec::with_capacity(n_trees);
    let mut importance = try_vec(d, 0.0)?;
    for slot in slots {
        let (mut tree, imp) = slot.ok_or(StatError::InvalidParameter("tree not grown"))??;
        tag_widths(&mut tree, cats);
        let total: f64 = imp.iter().sum();
        if total > 0.0 {
            for (a, v) in importance.iter_mut().zip(&imp) {
                *a += v / total;
            }
        }
        trees.push(tree);
    }
    normalize(&mut importance);
    Ok((trees, importance))
}

/// Forests of at least this many trees grow each from its own packed
/// records; smaller ones share out the nodes of each tree instead.
const PACKED_TREES: usize = 4;

/// What a forest is grown from, whatever its trees predict.
struct Forest<'a> {
    bins: &'a Bins,
    raw: &'a Matrix,
    features: &'a [u32],
    params: &'a TreeParams,
    config: GrowConfig,
    n_trees: usize,
    bootstrap: bool,
    key: u64,
}

impl Forest<'_> {
    /// Grows the forest from packed records, or returns nothing when they
    /// don't suit it.
    fn packed<C: Criterion, T: Target>(
        &self,
        crit: &C,
        target: &T,
    ) -> Option<Result<(Vec<Tree>, Vec<f64>)>> {
        let suits = self.n_trees >= PACKED_TREES
            && self.params.max_leaves.is_none()
            && packed::fits::<T>(self.features.len(), self.bins.n);
        suits.then(|| {
            let grower = PackedGrower {
                bins: self.bins,
                raw: self.raw,
                crit,
                target,
                least: self.params.min_samples_leaf as f64,
                config: self.config,
                features: self.features,
            };
            let (n, d, cats) = (self.bins.n, self.bins.d, &self.params.cats);
            grow_all(
                n,
                d,
                cats,
                self.n_trees,
                self.key,
                |mut rng, _: &mut Option<()>| grower.grow(self.bootstrap, &mut rng),
            )
        })
    }

    /// Grows the forest from the rows' statistics.
    fn general<C: Criterion>(&self, crit: &C, stats: &[f64]) -> Result<(Vec<Tree>, Vec<f64>)> {
        let grower = Grower {
            bins: self.bins,
            stats,
            crit,
            raw: Some(self.raw),
            config: self.config,
            shared: super::group::Shared(None),
        };
        grow_forest(
            &grower,
            self.features,
            &self.params.cats,
            self.n_trees,
            self.bootstrap,
            self.key,
        )
    }
}

fn grow_one<C: Criterion>(
    grower: &Grower<'_, C>,
    features: &[u32],
    bootstrap: bool,
    mut rng: Rng,
    work: &mut Option<GrowWork>,
) -> Result<(Tree, Vec<f64>)> {
    let (n, d) = (grower.bins.n, grower.bins.d);
    let w = match work {
        Some(w) => w,
        None => work.insert(GrowWork::new(n, d)?),
    };
    let rows = if bootstrap {
        // n draws with replacement, listed in row order (duplicates
        // repeated) so histogram passes read the codes sequentially.
        let mut counts = try_vec(n, 0u32)?;
        for _ in 0..n {
            let i = rng.below(n as u64)? as usize;
            counts[i] += 1;
        }
        let mut rows = try_vec(n, 0u32)?;
        let mut k = 0;
        for (i, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                rows[k] = i as u32;
                k += 1;
            }
        }
        rows
    } else {
        (0..n as u32).collect()
    };
    let mut importance = try_vec(d, 0.0)?;
    let grown = grower.grow(&rows, features, &mut rng, &mut importance, w)?;
    Ok((grown.tree, importance))
}

fn normalize(v: &mut [f64]) {
    let total: f64 = v.iter().sum();
    if total > 0.0 {
        v.iter_mut().for_each(|x| *x /= total);
    }
}

/// Classification statistics: weight 1 and a one-hot class.
fn class_stats(y: &[usize], k: usize) -> Result<Vec<f64>> {
    let dim = 1 + k;
    let mut stats = try_vec(
        y.len()
            .checked_mul(dim)
            .ok_or(StatError::InvalidParameter("allocation too large"))?,
        0.0,
    )?;
    for (row, &c) in stats.chunks_exact_mut(dim).zip(y) {
        row[0] = 1.0;
        row[1 + c] = 1.0;
    }
    Ok(stats)
}

/// The mean of the targets, which must be finite.
fn centre(y: &[f64]) -> Result<f64> {
    check_finite(y)?;
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    // A second pass removes the first pass's rounding from the mean.
    Ok(mean + y.iter().map(|v| v - mean).sum::<f64>() / y.len() as f64)
}

/// Regression statistics around the mean target; returns them and the mean.
fn reg_stats(y: &[f64]) -> Result<(Vec<f64>, f64)> {
    let mean = centre(y)?;
    let mut stats = try_vec(
        y.len()
            .checked_mul(3)
            .ok_or(StatError::InvalidParameter("allocation too large"))?,
        0.0,
    )?;
    for (row, &v) in stats.as_chunks_mut::<3>().0.iter_mut().zip(y) {
        let c = v - mean;
        row[0] = 1.0;
        row[1] = c;
        row[2] = c * c;
    }
    Ok((stats, mean))
}

// ---------------------------------------------------------------------------
// Prediction over a set of trees.

/// Averages the leaf values of `trees` for each row of `x` into `out`
/// (`width` values per row).
fn predict_mean(trees: &[Tree], x: &Matrix, width: usize, out: &mut [f64]) {
    par::rows(out, width, trees.len() * 16, |first, block| {
        mean_rows(trees, x, width, first, block);
    });
}

/// Those of the rows from `first` on.
fn mean_rows(trees: &[Tree], x: &Matrix, width: usize, first: usize, out: &mut [f64]) {
    out.fill(0.0);
    let to = first + out.len() / width.max(1);
    each_leaf(trees, x, first, to, |t, at, leaves| {
        let tree = &trees[t];
        let out = &mut out[(at - first) * width..];
        if let [_] = tree.values(0) {
            for (o, &l) in out.iter_mut().zip(leaves) {
                *o += tree.values[l as usize];
            }
            return;
        }
        for (o, &l) in out.chunks_exact_mut(width).zip(leaves) {
            for (a, v) in o.iter_mut().zip(tree.values(l as usize)) {
                *a += v;
            }
        }
    });
    if trees.len() > 1 {
        let scale = 1.0 / trees.len() as f64;
        out.iter_mut().for_each(|v| *v *= scale);
    }
}

fn predict_class(trees: &[Tree], k: usize, x: &Matrix, out: &mut [usize]) -> Result<()> {
    let failed = AtomicBool::new(false);
    par::rows(out, 1, trees.len() * 16, |first, block| {
        let done = with_block(k, |p| {
            let rows = p.len() / k;
            for (b, out) in block.chunks_mut(rows).enumerate() {
                let p = &mut p[..out.len() * k];
                mean_rows(trees, x, k, first + b * rows, p);
                for (o, p) in out.iter_mut().zip(p.chunks_exact(k)) {
                    *o = argmax(p);
                }
            }
        });
        if done.is_err() {
            failed.store(true, Ordering::Relaxed);
        }
    });
    if failed.into_inner() {
        return Err(StatError::InvalidParameter("allocation too large"));
    }
    Ok(())
}

macro_rules! impl_classifier {
    ($fitted:ty) => {
        impl $fitted {
            /// The number of features the model was trained on.
            pub fn n_features(&self) -> usize {
                self.n_features
            }

            /// Each feature's share of the total impurity decrease
            /// (mean decrease in impurity); sums to 1 unless no split was
            /// made.
            pub fn feature_importances(&self) -> &[f64] {
                &self.importances
            }

            /// The class probabilities of one row.
            pub fn predict_proba_one(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
                check_len(self.n_features, row.len())?;
                check_len(self.n_classes, out.len())?;
                check_tree_rows(row)?;
                out.iter_mut().for_each(|v| *v = 0.0);
                let scale = 1.0 / self.trees().len() as f64;
                for t in self.trees() {
                    for (a, v) in out.iter_mut().zip(t.predict(row)) {
                        *a += v;
                    }
                }
                out.iter_mut().for_each(|v| *v *= scale);
                Ok(())
            }
        }

        impl Predict for $fitted {
            type Output = usize;
            fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
                check_tree_predict(x, self.n_features)?;
                check_len(x.rows(), out.len())?;
                predict_class(self.trees(), self.n_classes, x, out)
            }
        }

        impl PredictProba for $fitted {
            fn n_classes(&self) -> usize {
                self.n_classes
            }
            fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
                check_tree_predict(x, self.n_features)?;
                check_out(out, x.rows(), self.n_classes)?;
                predict_mean(self.trees(), x, self.n_classes, out.as_mut_slice());
                Ok(())
            }
        }
    };
}

macro_rules! impl_regressor {
    ($fitted:ty) => {
        impl $fitted {
            /// The number of features the model was trained on.
            pub fn n_features(&self) -> usize {
                self.n_features
            }

            /// Each feature's share of the total squared-error decrease;
            /// sums to 1 unless no split was made.
            pub fn feature_importances(&self) -> &[f64] {
                &self.importances
            }

            /// The prediction for one row.
            pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
                check_len(self.n_features, row.len())?;
                check_tree_rows(row)?;
                let s: f64 = self.trees().iter().map(|t| t.predict(row)[0]).sum();
                Ok(s * (1.0 / self.trees().len() as f64))
            }
        }

        impl Predict for $fitted {
            type Output = f64;
            fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
                check_tree_predict(x, self.n_features)?;
                check_len(x.rows(), out.len())?;
                predict_mean(self.trees(), x, 1, out);
                Ok(())
            }
        }
    };
}

// ---------------------------------------------------------------------------
// Decision trees.

/// A CART classification tree (Gini or entropy), like scikit-learn's
/// `DecisionTreeClassifier`.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{DecisionTreeClassifier, Predict};
///
/// // XOR needs two levels of splits.
/// let x = Matrix::from_rows(&[vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]]).unwrap();
/// let y = [0, 1, 1, 0];
/// let m = DecisionTreeClassifier::new().fit(&x, &y).unwrap();
/// assert_eq!(m.predict(&x).unwrap(), y);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionTreeClassifier {
    params: TreeParams,
    criterion: ClassCriterion,
    seed: u64,
}

impl Default for DecisionTreeClassifier {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeClassifier {
    /// Gini impurity, grown until every leaf is pure.
    pub const fn new() -> Self {
        Self {
            params: TreeParams::new(MaxFeatures::All),
            criterion: ClassCriterion::Gini,
            seed: 0,
        }
    }

    tree_setters!();

    /// The impurity measure.
    pub fn criterion(mut self, c: ClassCriterion) -> Self {
        self.criterion = c;
        self
    }

    /// Seed for drawing features when `max_features` is not `All`.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fits the tree to rows `x` with class labels `y` in `0..k`.
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedDecisionTreeClassifier> {
        let prep = prepare(x, &self.params.cats)?;
        check_len(x.rows(), y.len())?;
        let k = count_classes(y)?;
        let (n, d) = x.shape();
        let config = self.params.config(n, prep.features.len())?;
        let bins = Bins::new(&prep.x, self.params.max_bins, &prep.kinds)?;
        let stats = class_stats(y, k)?;
        let crit = ClassCrit {
            k,
            kind: self.criterion,
            min_leaf: self.params.min_samples_leaf as f64,
        };
        let grower = Grower {
            bins: &bins,
            stats: &stats,
            crit: &crit,
            raw: Some(&prep.x),
            config,
            shared: super::group::Shared(None),
        };
        let (mut trees, importances) = grow_forest(
            &grower,
            &prep.features,
            &self.params.cats,
            1,
            false,
            self.seed,
        )?;
        let tree = trees
            .pop()
            .ok_or(StatError::InvalidParameter("tree not grown"))?;
        Ok(FittedDecisionTreeClassifier {
            tree: [tree],
            n_classes: k,
            n_features: d,
            importances,
        })
    }
}

/// A fitted [`DecisionTreeClassifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedDecisionTreeClassifier {
    pub(super) tree: [Tree; 1],
    pub(super) n_classes: usize,
    pub(super) n_features: usize,
    pub(super) importances: Vec<f64>,
}

impl FittedDecisionTreeClassifier {
    fn trees(&self) -> &[Tree] {
        &self.tree
    }

    /// The number of leaves.
    pub fn n_leaves(&self) -> usize {
        self.tree[0].values.len() / self.tree[0].width.max(1)
    }

    /// The depth of the deepest leaf (0 for a single leaf).
    pub fn depth(&self) -> usize {
        self.tree[0].depth()
    }
}

impl_classifier!(FittedDecisionTreeClassifier);

/// A CART regression tree (squared error), like scikit-learn's
/// `DecisionTreeRegressor`.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{DecisionTreeRegressor, Predict};
///
/// let x = Matrix::from_rows(&[vec![1.0], vec![2.0], vec![3.0], vec![4.0]]).unwrap();
/// let m = DecisionTreeRegressor::new().max_depth(1).fit(&x, &[1.0, 1.0, 5.0, 5.0]).unwrap();
/// assert_eq!(m.predict(&x).unwrap(), [1.0, 1.0, 5.0, 5.0]);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionTreeRegressor {
    params: TreeParams,
    seed: u64,
}

impl Default for DecisionTreeRegressor {
    fn default() -> Self {
        Self::new()
    }
}

impl DecisionTreeRegressor {
    /// Squared error, grown until every leaf is constant.
    pub const fn new() -> Self {
        Self {
            params: TreeParams::new(MaxFeatures::All),
            seed: 0,
        }
    }

    tree_setters!();

    /// Seed for drawing features when `max_features` is not `All`.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Fits the tree to rows `x` with targets `y`.
    pub fn fit(&self, x: &Matrix, y: &[f64]) -> Result<FittedDecisionTreeRegressor> {
        let prep = prepare(x, &self.params.cats)?;
        check_len(x.rows(), y.len())?;
        let (n, d) = x.shape();
        let config = self.params.config(n, prep.features.len())?;
        let (stats, mean) = reg_stats(y)?;
        let bins = Bins::new(&prep.x, self.params.max_bins, &prep.kinds)?;
        let crit = MseCrit {
            min_leaf: self.params.min_samples_leaf as f64,
            offset: mean,
        };
        let grower = Grower {
            bins: &bins,
            stats: &stats,
            crit: &crit,
            raw: Some(&prep.x),
            config,
            shared: super::group::Shared(None),
        };
        let (mut trees, importances) = grow_forest(
            &grower,
            &prep.features,
            &self.params.cats,
            1,
            false,
            self.seed,
        )?;
        let tree = trees
            .pop()
            .ok_or(StatError::InvalidParameter("tree not grown"))?;
        Ok(FittedDecisionTreeRegressor {
            tree: [tree],
            n_features: d,
            importances,
        })
    }
}

/// A fitted [`DecisionTreeRegressor`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedDecisionTreeRegressor {
    pub(super) tree: [Tree; 1],
    pub(super) n_features: usize,
    pub(super) importances: Vec<f64>,
}

impl FittedDecisionTreeRegressor {
    fn trees(&self) -> &[Tree] {
        &self.tree
    }

    /// The number of leaves.
    pub fn n_leaves(&self) -> usize {
        self.tree[0].values.len()
    }

    /// The depth of the deepest leaf (0 for a single leaf).
    pub fn depth(&self) -> usize {
        self.tree[0].depth()
    }
}

impl_regressor!(FittedDecisionTreeRegressor);

// ---------------------------------------------------------------------------
// Random forests.

/// A random forest of classification trees, like scikit-learn's
/// `RandomForestClassifier`: each tree grows on a bootstrap sample, each
/// split considers `max_features` features (`√d` by default), and the
/// forest averages the trees' class probabilities.
///
/// Trees grow in parallel; tree `t` draws from its own random stream, so the
/// forest is the same on any number of threads.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Predict, RandomForestClassifier};
/// use ferrostat::random::Rng;
///
/// let x = Matrix::from_rows(&[
///     vec![0.0, 0.1], vec![0.2, 0.0], vec![0.1, 0.2], vec![0.3, 0.1],
///     vec![5.0, 5.1], vec![5.2, 5.0], vec![5.1, 5.2], vec![5.3, 5.1],
/// ]).unwrap();
/// let y = [0, 0, 0, 0, 1, 1, 1, 1];
/// let m = RandomForestClassifier::new(25).fit(&x, &y, &mut Rng::seed_from_u64(1)).unwrap();
/// assert_eq!(m.predict(&x).unwrap(), y);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RandomForestClassifier {
    params: TreeParams,
    criterion: ClassCriterion,
    n_trees: usize,
    bootstrap: bool,
}

impl RandomForestClassifier {
    /// `n_trees` Gini trees on bootstrap samples, `√d` features per split.
    pub const fn new(n_trees: usize) -> Self {
        Self {
            params: TreeParams::new(MaxFeatures::Sqrt),
            criterion: ClassCriterion::Gini,
            n_trees,
            bootstrap: true,
        }
    }

    tree_setters!();

    /// The impurity measure.
    pub fn criterion(mut self, c: ClassCriterion) -> Self {
        self.criterion = c;
        self
    }

    /// Whether each tree grows on a bootstrap sample (default `true`); if
    /// not, every tree sees every row.
    pub fn bootstrap(mut self, on: bool) -> Self {
        self.bootstrap = on;
        self
    }

    /// Fits the forest to rows `x` with class labels `y` in `0..k`.
    pub fn fit(
        &self,
        x: &Matrix,
        y: &[usize],
        rng: &mut Rng,
    ) -> Result<FittedRandomForestClassifier> {
        if self.n_trees == 0 {
            return Err(StatError::InvalidParameter("n_trees must be >= 1"));
        }
        let prep = prepare(x, &self.params.cats)?;
        check_len(x.rows(), y.len())?;
        let k = count_classes(y)?;
        let (n, d) = x.shape();
        let config = self.params.config(n, prep.features.len())?;
        let bins = Bins::new(&prep.x, self.params.max_bins, &prep.kinds)?;
        let crit = ClassCrit {
            k,
            kind: self.criterion,
            min_leaf: self.params.min_samples_leaf as f64,
        };
        let forest = Forest {
            bins: &bins,
            raw: &prep.x,
            features: &prep.features,
            params: &self.params,
            config,
            n_trees: self.n_trees,
            bootstrap: self.bootstrap,
            key: rng.next_u64(),
        };
        let entropy = self.criterion == ClassCriterion::Entropy;
        let packed = match k {
            1 | 2 => forest.packed(&crit, &Classes::<2> { y, entropy }),
            3 | 4 => forest.packed(&crit, &Classes::<4> { y, entropy }),
            5..=8 => forest.packed(&crit, &Classes::<8> { y, entropy }),
            9..=16 => forest.packed(&crit, &Classes::<16> { y, entropy }),
            _ => None,
        };
        let (trees, importances) = match packed {
            Some(grown) => grown?,
            None => forest.general(&crit, &class_stats(y, k)?)?,
        };
        Ok(FittedRandomForestClassifier {
            trees,
            n_classes: k,
            n_features: d,
            importances,
        })
    }
}

/// A fitted [`RandomForestClassifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedRandomForestClassifier {
    pub(super) trees: Vec<Tree>,
    pub(super) n_classes: usize,
    pub(super) n_features: usize,
    pub(super) importances: Vec<f64>,
}

impl FittedRandomForestClassifier {
    fn trees(&self) -> &[Tree] {
        &self.trees
    }

    /// The number of trees.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }
}

impl_classifier!(FittedRandomForestClassifier);

/// A random forest of regression trees, like scikit-learn's
/// `RandomForestRegressor`: bootstrap samples, every feature at each split
/// by default, and the mean of the trees' predictions.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{Predict, RandomForestRegressor};
/// use ferrostat::random::Rng;
///
/// let x = Matrix::from_rows(&[vec![1.0], vec![2.0], vec![3.0], vec![10.0], vec![11.0], vec![12.0]]).unwrap();
/// let y = [1.0, 1.0, 1.0, 9.0, 9.0, 9.0];
/// let m = RandomForestRegressor::new(50).fit(&x, &y, &mut Rng::seed_from_u64(3)).unwrap();
/// let p = m.predict(&Matrix::from_rows(&[vec![1.5], vec![11.5]]).unwrap()).unwrap();
/// assert!(p[0] < 3.0 && p[1] > 7.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct RandomForestRegressor {
    params: TreeParams,
    n_trees: usize,
    bootstrap: bool,
}

impl RandomForestRegressor {
    /// `n_trees` squared-error trees on bootstrap samples.
    pub const fn new(n_trees: usize) -> Self {
        Self {
            params: TreeParams::new(MaxFeatures::All),
            n_trees,
            bootstrap: true,
        }
    }

    tree_setters!();

    /// Whether each tree grows on a bootstrap sample (default `true`).
    pub fn bootstrap(mut self, on: bool) -> Self {
        self.bootstrap = on;
        self
    }

    /// Fits the forest to rows `x` with targets `y`.
    pub fn fit(&self, x: &Matrix, y: &[f64], rng: &mut Rng) -> Result<FittedRandomForestRegressor> {
        if self.n_trees == 0 {
            return Err(StatError::InvalidParameter("n_trees must be >= 1"));
        }
        let prep = prepare(x, &self.params.cats)?;
        check_len(x.rows(), y.len())?;
        let (n, d) = x.shape();
        let config = self.params.config(n, prep.features.len())?;
        let mean = centre(y)?;
        let bins = Bins::new(&prep.x, self.params.max_bins, &prep.kinds)?;
        let crit = MseCrit {
            min_leaf: self.params.min_samples_leaf as f64,
            offset: mean,
        };
        let forest = Forest {
            bins: &bins,
            raw: &prep.x,
            features: &prep.features,
            params: &self.params,
            config,
            n_trees: self.n_trees,
            bootstrap: self.bootstrap,
            key: rng.next_u64(),
        };
        let (trees, importances) = match forest.packed(&crit, &Amounts { y, mean }) {
            Some(grown) => grown?,
            None => forest.general(&crit, &reg_stats(y)?.0)?,
        };
        Ok(FittedRandomForestRegressor {
            trees,
            n_features: d,
            importances,
        })
    }
}

/// A fitted [`RandomForestRegressor`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedRandomForestRegressor {
    pub(super) trees: Vec<Tree>,
    pub(super) n_features: usize,
    pub(super) importances: Vec<f64>,
}

impl FittedRandomForestRegressor {
    fn trees(&self) -> &[Tree] {
        &self.trees
    }

    /// The number of trees.
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }
}

impl_regressor!(FittedRandomForestRegressor);

macro_rules! impl_forest_merge {
    ($fitted:ident, $($classes:ident)?) => {
        impl $fitted {
            /// One forest that answers with the weighted mean of what
            /// `models` answer: all their trees side by side, each model's
            /// scaled so that it weighs `weights[i]` (alike when `None`;
            /// they need not sum to 1). This is how forests grown on
            /// separate shares of the rows, as on several machines, become
            /// one. The models must have the same features (and classes).
            pub fn merge(models: &[&Self], weights: Option<&[f64]>) -> Result<Self> {
                let w = super::merge_weights(models.len(), weights)?;
                let first = models[0];
                for m in models {
                    check_len(first.n_features, m.n_features)?;
                    $(check_len(first.$classes, m.$classes)?;)?
                }
                let total: usize = models.iter().map(|m| m.trees.len()).sum();
                let mut trees = Vec::new();
                trees
                    .try_reserve(total)
                    .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
                for (m, &wi) in models.iter().zip(&w) {
                    // The merged forest divides by `total`; model i's mean
                    // divided by its own count.
                    let s = wi * total as f64 / m.trees.len().max(1) as f64;
                    for t in &m.trees {
                        let mut t = t.clone();
                        t.scale(s);
                        trees.push(t);
                    }
                }
                let importances = super::merge_importances(
                    first.n_features,
                    models.iter().map(|m| m.importances.as_slice()),
                    &w,
                );
                Ok(Self {
                    trees,
                    $($classes: first.$classes,)?
                    n_features: first.n_features,
                    importances,
                })
            }
        }
    };
}

impl_forest_merge!(FittedRandomForestClassifier, n_classes);
impl_forest_merge!(FittedRandomForestRegressor,);

#[cfg(test)]
mod tests {
    use super::*;

    /// Past the histogram budget, open nodes keep no histogram and build
    /// theirs from their rows: with integer targets every sum is exact,
    /// so the tree is the very one grown with every histogram kept.
    #[test]
    fn a_tight_histogram_budget_grows_the_same_tree() {
        let (n, d) = (3000, 6);
        let mut rng = Rng::seed_from_u64(11);
        let data: Vec<f64> = (0..n * d)
            .map(|_| (rng.below(200).unwrap_or(0)) as f64)
            .collect();
        let x = Matrix::from_vec(n, d, data).unwrap();
        let mut y: Vec<f64> = (0..n)
            .map(|i| ((x[(i, 0)] as usize * 7 + x[(i, 3)] as usize * 3) % 50) as f64)
            .collect();
        // A whole-number mean keeps every centered statistic whole.
        let sum: f64 = y.iter().sum();
        y[0] += (n as f64 - sum % n as f64) % n as f64;
        let grow = |budget: usize| {
            let params = DecisionTreeRegressor::new();
            let mut config = params.params.config(n, d).unwrap();
            config.hist_budget = budget;
            let (stats, mean) = reg_stats(&y).unwrap();
            let kinds = super::super::bins::Kinds::scan(&x, &[]).unwrap();
            let bins = Bins::new(&x, 256, &kinds).unwrap();
            let crit = MseCrit {
                min_leaf: 1.0,
                offset: mean,
            };
            let grower = Grower {
                bins: &bins,
                stats: &stats,
                crit: &crit,
                raw: Some(&x),
                config,
                shared: crate::ml::tree::group::Shared(None),
            };
            let features: Vec<u32> = (0..d as u32).collect();
            grow_forest(&grower, &features, &[], 1, false, 1).unwrap().0
        };
        let full = grow(super::super::grow::HIST_BUDGET);
        let tight = grow(1);
        assert!(full[0].nodes.len() > 1000);
        assert_eq!(full, tight);
    }
}
