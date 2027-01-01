//! CART decision trees and random forests.

use super::bins::Bins;
use super::category::{check_tree_predict, check_tree_rows, prepare, tag_widths, Category};
use super::grow::{Criterion, GrowConfig, GrowWork, Grower, Tree};
use super::packed::{self, Amounts, Classes, PackedGrower, Target};
use super::tuned::{self, Grown, Truth};
use super::walk::{each_leaf, with_block};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{
    argmax, check_finite, check_len, check_out, classes_of, grown, par, try_vec, Lent, Predict,
    PredictProba,
};
use crate::random::Rng;
use crate::watch::Steps;
use std::ops::Range;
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
    /// Every feature (the default for trees).
    #[default]
    All,
    /// What the rows that trees leave out say is best (the default for
    /// forests). A forest of 32 trees or more grows its first eight with
    /// every feature at a split, with 60% and with a third of them, as long as
    /// fewer do better; one that tells classes starts from `⌈√d⌉` and tries
    /// more. Smaller forests, those without a bootstrap and trees on their own
    /// take the first of these.
    Auto,
    /// `⌈√d⌉` features.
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
            Self::All | Self::Auto => return Ok(0),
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
    /// How far a forest's leaves are shrunk; `None` for what is best.
    shrinkage: Option<f64>,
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
            shrinkage: None,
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
        if (self.shrinkage).is_some_and(|s| !(s >= 0.0 && s.is_finite())) {
            return Err(StatError::InvalidParameter(
                "shrinkage must be finite and >= 0",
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

macro_rules! forest_setters {
    () => {
        /// How strongly a leaf's answer is drawn towards those of the nodes
        /// above it: from a node of `n` rows, the step to a child counts
        /// `n / (n + strength)` (hierarchical shrinkage; Agarwal and others,
        /// 2022). A leaf of one row then no longer answers as if that row were
        /// all there is to know. At 0 it does, as in scikit-learn. By default
        /// the best of 0, 1, 3, 10 and 30 for the rows that trees left out, or
        /// 0 without a bootstrap.
        pub fn shrinkage(mut self, strength: f64) -> Self {
            self.params.shrinkage = Some(strength);
            self
        }
    };
}

// ---------------------------------------------------------------------------
// Growing one tree or a forest.

/// Grows the trees `which` in parallel with `one`, which writes down what it does in
/// what is `kept` from one tree to the next. Tree `t` draws from `Rng::stream(key, t)`, so
/// the forest does not depend on the thread count. Trees that `count` are
/// steps of the fit.
fn grow_all<W: Default + Send>(
    kept: &Lent<W>,
    which: Range<usize>,
    work: usize,
    key: u64,
    steps: &Steps,
    count: bool,
    one: impl Fn(u64, Rng, &mut W, &Steps) -> Result<Grown> + Sync,
) -> Result<Vec<Grown>> {
    let mut slots: Vec<Option<Result<Grown>>> = Vec::new();
    slots
        .try_reserve_exact(which.len())
        .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
    slots.resize_with(which.len(), || None);
    par::rows(&mut slots, 1, work.saturating_mul(16), |first, block| {
        let mut work = kept.take().unwrap_or_default();
        for (j, slot) in block.iter_mut().enumerate() {
            let t = (which.start + first + j) as u64;
            let tree = one(t, Rng::stream(key, t), &mut work, steps);
            let on = steps.add(usize::from(count && tree.is_ok()));
            *slot = Some(on.and(tree));
        }
        kept.give(work);
    });
    let grown = slots.into_iter();
    grown
        .map(|slot| slot.ok_or(StatError::InvalidParameter("tree not grown"))?)
        .collect()
}

/// The trees and the mean of their normalized importances.
fn finish(grown: Vec<Grown>, d: usize, cats: &[Category]) -> Result<(Vec<Tree>, Vec<f64>)> {
    let mut trees = Vec::with_capacity(grown.len());
    let mut importance = try_vec(d, 0.0)?;
    for Grown {
        mut tree, gains, ..
    } in grown
    {
        tag_widths(&mut tree, cats);
        let total: f64 = gains.iter().sum();
        if total > 0.0 {
            for (a, v) in importance.iter_mut().zip(&gains) {
                *a += v / total;
            }
        }
        trees.push(tree);
    }
    normalize(&mut importance);
    Ok((trees, importance))
}

/// Grows a tree on all rows.
fn grow_tree<C: Criterion>(
    grower: &Grower<'_, C>,
    features: &[u32],
    cats: &[Category],
    key: u64,
) -> Result<(Tree, Vec<f64>)> {
    let steps = Steps::new(1);
    let mut rng = Rng::stream(key, 0);
    steps.check()?;
    let grown = grow_one(grower, features, None, &mut rng, &mut Work::default())?;
    steps.add(1)?;
    let (mut trees, importance) = finish(vec![grown], grower.bins.d, cats)?;
    let tree = trees.pop();
    Ok((
        tree.ok_or(StatError::InvalidParameter("tree not grown"))?,
        importance,
    ))
}

/// Forests of at least this many trees grow each from its own packed
/// records; smaller ones share out the nodes of each tree instead.
const PACKED_TREES: usize = 4;

/// Trees grown to see how many features to look at at a split, and the least
/// number of trees in a forest that is worth the while.
const PILOTS: usize = 8;
const WORTH: usize = 4 * PILOTS;

/// The most rows that such a tree draws. What serves trees of so many serves
/// those of more.
const ENOUGH: usize = 1 << 16;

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
    truth: Truth<'a>,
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
            self.grow(|config, (t, draws), rng, work, steps| {
                let grower = PackedGrower {
                    bins: self.bins,
                    raw: self.raw,
                    crit,
                    target,
                    least: self.params.min_samples_leaf as f64,
                    config: *config,
                    features: self.features,
                };
                grower.grow(self.bootstrap.then_some((t, draws)), rng, work, steps)
            })
        })
    }

    /// Grows the forest from the rows' statistics.
    fn general<C: Criterion>(&self, crit: &C, stats: &[f64]) -> Result<(Vec<Tree>, Vec<f64>)> {
        self.grow(|config, drawn, rng, work, steps| {
            steps.check()?;
            let grower = Grower {
                bins: self.bins,
                stats,
                crit,
                raw: Some(self.raw),
                config: *config,
                shared: super::group::Shared(None),
            };
            let drawn = self.bootstrap.then_some(drawn);
            grow_one(&grower, self.features, drawn, rng, work)
        })
    }

    /// Grows the forest with `one`, which grows its `t`th tree from so many
    /// draws.
    fn grow<W: Default + Send>(
        &self,
        one: impl Fn(&GrowConfig, (u64, usize), &mut Rng, &mut W, &Steps) -> Result<Grown> + Sync,
    ) -> Result<(Vec<Tree>, Vec<f64>)> {
        let (n, d) = (self.bins.n, self.bins.d);
        let steps = Steps::new(self.n_trees);
        let kept = Lent::new();
        let some = |config: GrowConfig, which: Range<usize>, draws: usize, count: bool| {
            let one = |t, mut rng, work: &mut W, steps: &Steps| {
                one(&config, (t, draws), &mut rng, work, steps)
            };
            let work = draws.saturating_mul(d);
            grow_all(&kept, which, work, self.key, &steps, count, one)
        };
        let mut config = self.config;
        let mut sizes = self.sizes().into_iter();
        config.node_features = sizes.next().unwrap_or(config.node_features);
        let mut grown = Vec::new();
        if sizes.len() > 0 {
            let draws = n.min(ENOUGH);
            // Trees like the forest's are its first.
            let count = draws == n;
            let judge = |g: &[Grown]| tuned::promise(g, self.truth, n, self.n_trees);
            grown = some(config, 0..PILOTS, draws, count)?;
            let mut error = judge(&grown)?;
            for node_features in sizes {
                let next = GrowConfig {
                    node_features,
                    ..config
                };
                let others = some(next, 0..PILOTS, draws, false)?;
                let other = judge(&others)?;
                // Not when neither can be told, nor when both are infinite.
                if other.partial_cmp(&error) != Some(std::cmp::Ordering::Less) {
                    break;
                }
                (config, grown, error) = (next, others, other);
            }
            if !count {
                grown.clear();
            }
        }
        grown.extend(some(config, grown.len()..self.n_trees, n, true)?);
        tuned::shrink(&mut grown, self.truth, n, self.params.shrinkage)?;
        finish(grown, d, &self.params.cats)
    }

    /// The numbers of features to look at at a split, in the order to try
    /// them.
    fn sizes(&self) -> Vec<usize> {
        let d = self.features.len();
        if self.params.max_features != MaxFeatures::Auto {
            return Vec::new();
        }
        let part = |f: f64| ((f * d as f64).ceil() as usize).clamp(1, d);
        let mut sizes = match self.truth {
            Truth::Amounts(_) => vec![d, part(0.6), part(1.0 / 3.0)],
            Truth::Classes(..) => vec![
                ((d as f64).sqrt().ceil() as usize).clamp(1, d),
                part(1.0 / 3.0),
                part(0.6),
            ],
        };
        match self.truth {
            Truth::Amounts(_) => sizes.dedup_by(|b, a| b >= a),
            Truth::Classes(..) => sizes.dedup_by(|b, a| b <= a),
        }
        if !self.bootstrap || self.n_trees < WORTH {
            sizes.truncate(1);
        }
        sizes
    }
}

/// What growing trees one after another writes down.
#[derive(Default)]
struct Work {
    grow: Option<GrowWork>,
    /// How often each row was drawn, the rows drawn, and some that were not.
    counts: Vec<u32>,
    rows: Vec<u32>,
    left: Vec<u32>,
}

/// Grows a tree on all rows, or as the `drawn`th of a forest on so many draws
/// of them.
fn grow_one<C: Criterion>(
    grower: &Grower<'_, C>,
    features: &[u32],
    drawn: Option<(u64, usize)>,
    rng: &mut Rng,
    work: &mut Work,
) -> Result<Grown> {
    let (n, d) = (grower.bins.n, grower.bins.d);
    let w = match &mut work.grow {
        Some(w) => w,
        None => work.grow.insert(GrowWork::new(n, d)?),
    };
    work.left.clear();
    let rows = if let Some((t, draws)) = drawn {
        // Drawn with replacement, and listed in row order (duplicates
        // repeated) so histogram passes read the codes sequentially.
        let counts = grown(&mut work.counts, n, 0)?;
        counts.fill(0);
        for _ in 0..draws {
            let i = rng.below(n as u64)? as usize;
            counts[i] += 1;
        }
        let rows = grown(&mut work.rows, draws, 0)?;
        let mut k = 0;
        for (i, &c) in counts.iter().enumerate() {
            for _ in 0..c {
                rows[k] = i as u32;
                k += 1;
            }
        }
        tuned::left_out(counts, t, &mut work.left);
        rows
    } else {
        let rows = grown(&mut work.rows, n, 0)?;
        (rows.iter_mut().zip(0..)).for_each(|(r, i)| *r = i);
        rows
    };
    let mut gains = try_vec(d, 0.0)?;
    let tree = grower.grow(rows, features, rng, &mut gains, w)?;
    let sizes = w.leaf_rows.iter().map(|&(a, b)| (b - a) as f32);
    Ok(Grown {
        sizes: sizes.collect(),
        away: match grower.raw {
            Some(x) => tuned::leaves(&tree, x, &work.left),
            None => Vec::new(),
        },
        tree,
        gains,
    })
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
    n_classes: Option<usize>,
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
            n_classes: None,
        }
    }

    tree_setters!();

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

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
        let k = classes_of(y, self.n_classes)?;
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
        let (tree, importances) = grow_tree(&grower, &prep.features, &self.params.cats, self.seed)?;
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
        let (tree, importances) = grow_tree(&grower, &prep.features, &self.params.cats, self.seed)?;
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
/// split considers some of the features, and the forest averages the trees'
/// class probabilities. How many features, unless
/// [`max_features`](Self::max_features) says, the rows that the first trees
/// leave out tell (see [`MaxFeatures::Auto`]).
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
    n_classes: Option<usize>,
}

impl RandomForestClassifier {
    /// `n_trees` Gini trees on bootstrap samples, with
    /// [`MaxFeatures::Auto`] features at a split.
    pub const fn new(n_trees: usize) -> Self {
        Self {
            params: TreeParams::new(MaxFeatures::Auto),
            criterion: ClassCriterion::Gini,
            n_trees,
            bootstrap: true,
            n_classes: None,
        }
    }

    tree_setters!();
    forest_setters!();

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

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
        let k = classes_of(y, self.n_classes)?;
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
            truth: Truth::Classes(y, k),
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
/// `RandomForestRegressor`: bootstrap samples, some of the features at each
/// split, and the mean of the trees' predictions. How many features, unless
/// [`max_features`](Self::max_features) says, the rows that the first trees
/// leave out tell (see [`MaxFeatures::Auto`]).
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
    /// `n_trees` squared-error trees on bootstrap samples, with
    /// [`MaxFeatures::Auto`] features at a split.
    pub const fn new(n_trees: usize) -> Self {
        Self {
            params: TreeParams::new(MaxFeatures::Auto),
            n_trees,
            bootstrap: true,
        }
    }

    tree_setters!();
    forest_setters!();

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
            truth: Truth::Amounts(y),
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
            grow_tree(&grower, &features, &[], 1).unwrap().0
        };
        let full = grow(super::super::grow::HIST_BUDGET);
        let tight = grow(1);
        assert!(full.nodes.len() > 1000);
        assert_eq!(full, tight);
    }
}
