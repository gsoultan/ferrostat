//! Gradient-boosted trees, in the style of XGBoost and LightGBM.

use super::bins::{Bins, Kinds};
use super::category::{check_tree_predict, check_tree_rows, coded, prepare, tag_widths, Category};
use super::group::{Group, Shared};
use super::grow::{Criterion, GrowConfig, GrowWork, Grower, Tree, CAT_SMOOTH};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{
    argmax, check_finite, check_len, check_out, count_classes, par, softmax_in_place, try_vec,
    Predict, PredictProba,
};
use crate::random::Rng;

/// The loss a [`GradientBoostingRegressor`] minimizes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Loss {
    /// Squared error; predicts the conditional mean (the default).
    #[default]
    SquaredError,
    /// Absolute error; predicts the conditional median.
    AbsoluteError,
    /// Pinball loss at `alpha` in `(0, 1)`; predicts the conditional
    /// `alpha`-quantile.
    Quantile(f64),
    /// Poisson deviance with a log link, for counts (`y ≥ 0`, not all 0).
    Poisson,
    /// Gamma deviance with a log link, for positive targets.
    Gamma,
    /// Tweedie deviance with a log link and variance power `p` in `(1, 2)`,
    /// for non-negative targets with exact zeros.
    Tweedie(f64),
}

/// The objective actually optimized, regressors' and classifiers' alike.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Obj {
    Squared,
    Quantile(f64),
    Poisson,
    Gamma,
    Tweedie(f64),
    Logistic(f64),
    Softmax(usize),
}

impl Obj {
    fn outputs(self) -> usize {
        match self {
            Self::Softmax(k) => k,
            _ => 1,
        }
    }

    fn log_link(self) -> bool {
        matches!(self, Self::Poisson | Self::Gamma | Self::Tweedie(_))
    }

    /// Checks the targets; a member of a group may hold only zeros of a
    /// Poisson or Tweedie target (`shared`), the group's mean is checked.
    fn check_targets(self, y: &[f64], shared: bool) -> Result<()> {
        check_finite(y)?;
        match self {
            Self::Poisson | Self::Tweedie(_) => {
                if y.iter().any(|&v| v < 0.0) || !shared && y.iter().all(|&v| v == 0.0) {
                    return Err(StatError::InvalidParameter(
                        "Poisson and Tweedie targets must be >= 0 and not all 0",
                    ));
                }
            }
            Self::Gamma if y.iter().any(|&v| v <= 0.0) => {
                return Err(StatError::InvalidParameter("Gamma targets must be > 0"));
            }
            _ => {}
        }
        Ok(())
    }

    /// The starting raw score of each output.
    fn base(self, y: &[f64], buf: &mut Vec<f64>) -> Result<Vec<f64>> {
        let n = y.len() as f64;
        let mean = y.iter().sum::<f64>() / n;
        Ok(match self {
            Self::Squared => vec![mean + y.iter().map(|v| v - mean).sum::<f64>() / n],
            Self::Quantile(a) => {
                buf.clear();
                buf.try_reserve(y.len())
                    .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
                buf.extend_from_slice(y);
                vec![lower_quantile(buf, a)]
            }
            Self::Poisson | Self::Gamma | Self::Tweedie(_) => vec![mean.ln()],
            Self::Logistic(_) => {
                let p = mean.clamp(1e-15, 1.0 - 1e-15);
                vec![(p / (1.0 - p)).ln()]
            }
            Self::Softmax(k) => {
                let mut counts = try_vec(k, 0.0)?;
                for &v in y {
                    counts[v as usize] += 1.0;
                }
                counts
                    .iter()
                    .map(|&c: &f64| (c.max(1e-15) / n).ln())
                    .collect()
            }
        })
    }

    /// Gradient and Hessian of the loss at raw score `f` for target `y`.
    /// `lse` is the row's log-sum-exp of scores (softmax only).
    #[inline]
    fn grad(self, f: f64, y: f64, class: usize, lse: f64) -> (f64, f64) {
        match self {
            Self::Squared => (f - y, 1.0),
            Self::Quantile(a) => (if y > f { -a } else { 1.0 - a }, 1.0),
            Self::Poisson => {
                let mu = f.exp();
                (mu - y, mu.max(1e-16))
            }
            Self::Gamma => {
                let r = y * (-f).exp();
                (1.0 - r, r.max(1e-16))
            }
            Self::Tweedie(p) => {
                let a = ((1.0 - p) * f).exp();
                let b = ((2.0 - p) * f).exp();
                (-y * a + b, (-y * (1.0 - p) * a + (2.0 - p) * b).max(1e-16))
            }
            Self::Logistic(w) => {
                let p = sigmoid(f);
                let w = if y > 0.5 { w } else { 1.0 };
                (w * (p - y), w * (p * (1.0 - p)).max(1e-16))
            }
            Self::Softmax(_) => {
                let p = (f - lse).exp();
                let t = if y as usize == class { 1.0 } else { 0.0 };
                (p - t, (p * (1.0 - p)).max(1e-16))
            }
        }
    }

    /// The loss of one row given its raw scores (for early stopping).
    fn loss(self, f: &[f64], y: f64) -> f64 {
        match self {
            Self::Squared => (f[0] - y) * (f[0] - y),
            Self::Quantile(a) => {
                let r = y - f[0];
                if r >= 0.0 {
                    a * r
                } else {
                    (a - 1.0) * r
                }
            }
            Self::Poisson => f[0].exp() - y * f[0],
            Self::Gamma => y * (-f[0]).exp() + f[0],
            Self::Tweedie(p) => {
                -y * ((1.0 - p) * f[0]).exp() / (1.0 - p) + ((2.0 - p) * f[0]).exp() / (2.0 - p)
            }
            Self::Logistic(_) => {
                // log(1 + e^f) − y f, stably.
                let z = f[0];
                z.max(0.0) + (-z.abs()).exp().ln_1p() - y * z
            }
            Self::Softmax(_) => log_sum_exp(f) - f[y as usize],
        }
    }
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn log_sum_exp(v: &[f64]) -> f64 {
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// The smallest value whose share of the values at or below it reaches
/// `a` (scikit-learn's `_weighted_percentile` with unit weights). Reorders
/// `v`; `v` must not be empty.
fn lower_quantile(v: &mut [f64], a: f64) -> f64 {
    let m = v.len();
    let k = ((a * m as f64).ceil() as usize).clamp(1, m) - 1;
    let (_, q, _) = v.select_nth_unstable_by(k, f64::total_cmp);
    *q
}

/// Row statistics `[h, g]`: XGBoost's second-order split score with L1,
/// L2, `max_delta_step` and monotone bounds.
struct BoostCrit<'a> {
    lambda: f64,
    alpha: f64,
    max_delta: f64,
    min_child_weight: f64,
    monotone: &'a [i8],
}

impl Criterion for BoostCrit<'_> {
    fn dim(&self) -> usize {
        2
    }
    fn leaf_width(&self) -> usize {
        1
    }
    fn score(&self, s: &[f64], lo: f64, hi: f64) -> f64 {
        let w = self.weight(s, lo, hi);
        -(2.0 * (s[1] * w + self.alpha * w.abs()) + (s[0] + self.lambda) * w * w)
    }
    fn valid(&self, s: &[f64]) -> bool {
        s[0] >= self.min_child_weight
    }
    fn leaf(&self, s: &[f64], lo: f64, hi: f64, out: &mut [f64]) {
        out[0] = self.weight(s, lo, hi);
    }
    fn monotone(&self, f: usize) -> i8 {
        self.monotone.get(f).copied().unwrap_or(0)
    }
    /// Gradient over smoothed Hessian, as LightGBM orders categories.
    fn cat_key(&self, s: &[f64], _o: usize) -> f64 {
        s[1] / (s[0] + CAT_SMOOTH)
    }
    fn weight(&self, s: &[f64], lo: f64, hi: f64) -> f64 {
        let (h, g) = (s[0], s[1]);
        let den = h + self.lambda;
        if den <= 0.0 {
            return 0.0;
        }
        // Soft-threshold the gradient by alpha (L1).
        let t = if g > self.alpha {
            g - self.alpha
        } else if g < -self.alpha {
            g + self.alpha
        } else {
            0.0
        };
        let mut w = -t / den;
        if self.max_delta > 0.0 {
            w = w.clamp(-self.max_delta, self.max_delta);
        }
        w.clamp(lo, hi)
    }
}

/// Row statistics `[Σh, h₀, g₀, h₁, g₁, …]` for a tree whose leaves hold
/// one value per class (XGBoost's `multi_output_tree`): a split's score is
/// the sum of each class's second-order score, and `min_child_weight`
/// bounds the Hessian summed over the classes.
struct MultiCrit {
    k: usize,
    lambda: f64,
    alpha: f64,
    max_delta: f64,
    min_child_weight: f64,
}

impl MultiCrit {
    #[inline]
    fn class_weight(&self, h: f64, g: f64) -> f64 {
        let den = h + self.lambda;
        if den <= 0.0 {
            return 0.0;
        }
        let t = if g > self.alpha {
            g - self.alpha
        } else if g < -self.alpha {
            g + self.alpha
        } else {
            0.0
        };
        let w = -t / den;
        if self.max_delta > 0.0 {
            w.clamp(-self.max_delta, self.max_delta)
        } else {
            w
        }
    }
}

/// The statistics per row for `k` classes: the Hessian summed over the
/// classes, then each class's Hessian and gradient.
fn multi_dim(k: usize) -> usize {
    1 + 2 * k
}

impl Criterion for MultiCrit {
    fn dim(&self) -> usize {
        multi_dim(self.k)
    }
    fn leaf_width(&self) -> usize {
        self.k
    }
    fn score(&self, s: &[f64], _lo: f64, _hi: f64) -> f64 {
        let mut total = 0.0;
        for hg in s[1..1 + 2 * self.k].as_chunks::<2>().0 {
            let (h, g) = (hg[0], hg[1]);
            let w = self.class_weight(h, g);
            total -= 2.0 * (g * w + self.alpha * w.abs()) + (h + self.lambda) * w * w;
        }
        total
    }
    fn valid(&self, s: &[f64]) -> bool {
        s[0] >= self.min_child_weight
    }
    fn leaf(&self, s: &[f64], _lo: f64, _hi: f64, out: &mut [f64]) {
        for (o, hg) in out.iter_mut().zip(s[1..].as_chunks::<2>().0) {
            *o = self.class_weight(hg[0], hg[1]);
        }
    }
    /// One order of the categories per class, each by that class's
    /// gradient over its smoothed Hessian.
    fn orders(&self) -> usize {
        self.k
    }
    fn cat_key(&self, s: &[f64], o: usize) -> f64 {
        s[2 + 2 * o] / (s[1 + 2 * o] + CAT_SMOOTH)
    }
}

/// Settings shared by both boosters.
#[derive(Debug, Clone, PartialEq)]
struct BoostParams {
    n_rounds: usize,
    learning_rate: f64,
    max_depth: usize,
    max_leaves: Option<usize>,
    min_child_weight: f64,
    lambda: f64,
    alpha: f64,
    gamma: f64,
    max_delta_step: Option<f64>,
    subsample: f64,
    colsample_bytree: f64,
    colsample_bylevel: f64,
    colsample_bynode: f64,
    max_bins: usize,
    monotone: Vec<i8>,
    early_stopping: Option<usize>,
    cats: Vec<Category>,
    /// One tree per round with a value per class in each leaf, rather
    /// than one tree per class.
    multi_output: bool,
}

impl BoostParams {
    fn new(n_rounds: usize) -> Self {
        Self {
            n_rounds,
            learning_rate: 0.3,
            max_depth: 6,
            max_leaves: None,
            min_child_weight: 1.0,
            lambda: 1.0,
            alpha: 0.0,
            gamma: 0.0,
            max_delta_step: None,
            subsample: 1.0,
            colsample_bytree: 1.0,
            colsample_bylevel: 1.0,
            colsample_bynode: 1.0,
            max_bins: 256,
            monotone: Vec::new(),
            early_stopping: None,
            cats: Vec::new(),
            multi_output: false,
        }
    }

    fn check(&self, d: usize) -> Result<()> {
        let frac = |v: f64| v > 0.0 && v <= 1.0;
        if self.n_rounds == 0 {
            return Err(StatError::InvalidParameter("n_rounds must be >= 1"));
        }
        if !(self.learning_rate > 0.0 && self.learning_rate.is_finite()) {
            return Err(StatError::InvalidParameter("learning_rate must be > 0"));
        }
        if self.max_depth == 0 || self.max_leaves.is_some_and(|l| l < 2) {
            return Err(StatError::InvalidParameter(
                "max_depth must be >= 1 and max_leaves >= 2",
            ));
        }
        for v in [self.min_child_weight, self.lambda, self.alpha, self.gamma] {
            if !(v >= 0.0 && v.is_finite()) {
                return Err(StatError::InvalidParameter(
                    "min_child_weight, lambda, alpha and gamma must be finite and >= 0",
                ));
            }
        }
        if self
            .max_delta_step
            .is_some_and(|v| !(v >= 0.0 && v.is_finite()))
        {
            return Err(StatError::InvalidParameter(
                "max_delta_step must be finite and >= 0",
            ));
        }
        if !frac(self.subsample)
            || !frac(self.colsample_bytree)
            || !frac(self.colsample_bylevel)
            || !frac(self.colsample_bynode)
        {
            return Err(StatError::InvalidParameter(
                "subsample and colsample fractions must be in (0, 1]",
            ));
        }
        if !self.monotone.is_empty() {
            check_len(d, self.monotone.len())?;
            if self.monotone.iter().any(|m| !(-1..=1).contains(m)) {
                return Err(StatError::InvalidParameter(
                    "monotone constraints must be -1, 0 or 1",
                ));
            }
        }
        if self.early_stopping == Some(0) {
            return Err(StatError::InvalidParameter(
                "early stopping patience must be >= 1",
            ));
        }
        Ok(())
    }
}

macro_rules! boost_setters {
    () => {
        /// The number of boosting rounds (the most, with early stopping).
        pub fn n_rounds(mut self, n: usize) -> Self {
            self.params.n_rounds = n;
            self
        }

        /// Shrinks each tree's output by this factor (default 0.3, as
        /// XGBoost).
        pub fn learning_rate(mut self, eta: f64) -> Self {
            self.params.learning_rate = eta;
            self
        }

        /// The deepest a tree may grow (default 6).
        pub fn max_depth(mut self, depth: usize) -> Self {
            self.params.max_depth = depth;
            self
        }

        /// The most leaves per tree (unlimited by default); with a large
        /// `max_depth` this is LightGBM's leaf-wise growth.
        pub fn max_leaves(mut self, leaves: usize) -> Self {
            self.params.max_leaves = Some(leaves);
            self
        }

        /// The least total Hessian a child may have (default 1).
        pub fn min_child_weight(mut self, w: f64) -> Self {
            self.params.min_child_weight = w;
            self
        }

        /// L2 penalty on leaf values (default 1).
        pub fn lambda(mut self, l: f64) -> Self {
            self.params.lambda = l;
            self
        }

        /// L1 penalty on leaf values (default 0).
        pub fn alpha(mut self, a: f64) -> Self {
            self.params.alpha = a;
            self
        }

        /// The least loss reduction a split must bring (default 0).
        pub fn gamma(mut self, g: f64) -> Self {
            self.params.gamma = g;
            self
        }

        /// Caps every leaf value before shrinkage (0 means no cap; the
        /// default is no cap, or 0.7 for Poisson, Gamma and Tweedie losses
        /// as in XGBoost).
        pub fn max_delta_step(mut self, v: f64) -> Self {
            self.params.max_delta_step = Some(v);
            self
        }

        /// The fraction of rows each tree sees, drawn without replacement
        /// (default 1).
        pub fn subsample(mut self, f: f64) -> Self {
            self.params.subsample = f;
            self
        }

        /// The fraction of features each tree may use (default 1).
        pub fn colsample_bytree(mut self, f: f64) -> Self {
            self.params.colsample_bytree = f;
            self
        }

        /// The fraction of a tree's features each depth may use, drawn
        /// once per depth (default 1).
        pub fn colsample_bylevel(mut self, f: f64) -> Self {
            self.params.colsample_bylevel = f;
            self
        }

        /// The fraction of a tree's features (of a depth's, with
        /// `colsample_bylevel`) each split considers (default 1).
        pub fn colsample_bynode(mut self, f: f64) -> Self {
            self.params.colsample_bynode = f;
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

        /// Monotone constraints, one per feature: `1` forces predictions to
        /// rise with the feature, `-1` to fall, `0` leaves it free.
        pub fn monotone(mut self, constraints: &[i8]) -> Self {
            self.params.monotone = constraints.to_vec();
            self
        }

        /// With a validation set, stops once the validation loss has not
        /// improved for `patience` rounds and keeps the best round's trees.
        pub fn early_stopping(mut self, patience: usize) -> Self {
            self.params.early_stopping = Some(patience);
            self
        }
    };
}

/// A fitted booster: `outputs` trees per round, round-major, unless
/// `groups` names each tree's output (as an imported model may).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Booster {
    pub trees: Vec<Tree>,
    pub base: Vec<f64>,
    pub outputs: usize,
    pub n_features: usize,
    pub importances: Vec<f64>,
    pub best_round: usize,
    pub groups: Option<Vec<u32>>,
    /// Each tree's leaves hold `outputs` values (one tree per round).
    pub vector: bool,
}

impl Booster {
    /// Raw scores of one row into `out` (`outputs` values).
    #[inline]
    fn raw_row(&self, row: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&self.base);
        if self.vector {
            for t in &self.trees {
                for (o, v) in out.iter_mut().zip(t.predict(row)) {
                    *o += v;
                }
            }
            return;
        }
        if let Some(g) = &self.groups {
            for (t, &o) in self.trees.iter().zip(g) {
                out[o as usize] += t.predict(row)[0];
            }
            return;
        }
        for round in self.trees.chunks_exact(self.outputs) {
            for (o, t) in out.iter_mut().zip(round) {
                *o += t.predict(row)[0];
            }
        }
    }

    fn raw_into(&self, x: &Matrix, out: &mut [f64]) {
        let k = self.outputs;
        par::rows(out, k, self.trees.len() * 8, |first, block| {
            for (j, o) in block.chunks_exact_mut(k).enumerate() {
                self.raw_row(x.row(first + j), o);
            }
        });
    }
}

impl Booster {
    /// The booster answering with the weighted mean of `bs`' raw scores:
    /// their trees side by side, each scaled by its model's weight, and
    /// the weighted mean of their bases.
    fn merge(bs: &[&Booster], weights: Option<&[f64]>) -> Result<Booster> {
        let w = super::merge_weights(bs.len(), weights)?;
        let first = bs[0];
        for b in bs {
            check_len(first.n_features, b.n_features)?;
            check_len(first.outputs, b.outputs)?;
        }
        let vector = first.vector && first.outputs > 1;
        if bs.iter().any(|b| (b.vector && b.outputs > 1) != vector) {
            return Err(StatError::InvalidParameter(
                "models with one tree per class and with a value per class in each leaf can't be merged",
            ));
        }
        let grouped = !vector && bs.iter().any(|b| b.groups.is_some());
        let total: usize = bs.iter().map(|b| b.trees.len()).sum();
        let mut trees = Vec::new();
        trees
            .try_reserve(total)
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        let mut base = vec![0.0; first.outputs];
        let mut groups = Vec::new();
        if grouped {
            groups
                .try_reserve(total)
                .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
            for b in bs {
                match &b.groups {
                    Some(g) => groups.extend_from_slice(g),
                    None => groups.extend((0..b.trees.len()).map(|i| (i % b.outputs) as u32)),
                }
            }
        }
        for (b, &wi) in bs.iter().zip(&w) {
            for (o, v) in base.iter_mut().zip(&b.base) {
                *o += wi * v;
            }
            for t in &b.trees {
                let mut t = t.clone();
                t.scale(wi);
                trees.push(t);
            }
        }
        let rounds = if vector {
            total
        } else {
            total / first.outputs.max(1)
        };
        Ok(Booster {
            trees,
            base,
            outputs: first.outputs,
            n_features: first.n_features,
            importances: super::merge_importances(
                first.n_features,
                bs.iter().map(|b| b.importances.as_slice()),
                &w,
            ),
            best_round: rounds.saturating_sub(1),
            groups: grouped.then_some(groups),
            vector,
        })
    }
}

/// Member 0's bin cuts, given to every member: every member must bin alike
/// for the sums of a bin to be of the same values. A feature has missing
/// values, and as many categories, as the group's rows have.
fn shared_bins(x: &Matrix, max_bins: usize, kinds: &Kinds, shared: Shared<'_>) -> Result<Bins> {
    let mut kinds = kinds.clone();
    let mut miss: Vec<f64> = kinds
        .missing
        .iter()
        .map(|&m| f64::from(u8::from(m)))
        .collect();
    shared.sum(&mut miss)?;
    for (m, v) in kinds.missing.iter_mut().zip(&miss) {
        *m = *v > 0.5;
    }
    for c in kinds.cats.iter_mut().filter(|c| **c > 0) {
        *c = shared.max(*c as usize)?.min(super::bins::MAX_CATEGORIES) as u16;
    }
    let cuts = Bins::cuts(x, max_bins, &kinds)?;
    let mut lens: Vec<f64> = cuts.iter().map(|c| c.len() as f64).collect();
    shared.broadcast(&mut lens)?;
    let lens: Vec<usize> = lens
        .iter()
        .map(|v| v.round().clamp(0.0, 255.0) as usize)
        .collect();
    let total: usize = lens.iter().sum();
    let mut flat = try_vec(total, 0.0)?;
    if cuts.iter().map(Vec::len).sum::<usize>() == total {
        for (o, v) in flat.iter_mut().zip(cuts.iter().flatten()) {
            *o = *v;
        }
    }
    shared.broadcast(&mut flat)?;
    let mut at = 0;
    let mut out = Vec::with_capacity(lens.len());
    for &n in &lens {
        out.push(flat[at..at + n].to_vec());
        at += n;
    }
    Bins::with_cuts(x, out, kinds)
}

/// The constant raw score that best fits the whole group's targets.
fn shared_base(obj: Obj, y: &[f64], shared: Shared<'_>) -> Result<Vec<f64>> {
    let mut s = [y.iter().sum::<f64>(), y.len() as f64];
    shared.sum(&mut s)?;
    let n = s[1];
    let mean = s[0] / n;
    Ok(match obj {
        Obj::Squared => {
            // A second pass removes the first's rounding, as alone.
            let mut r = [y.iter().map(|v| v - mean).sum::<f64>()];
            shared.sum(&mut r)?;
            vec![mean + r[0] / n]
        }
        Obj::Poisson | Obj::Gamma | Obj::Tweedie(_) => {
            if !(mean > 0.0) {
                return Err(StatError::InvalidParameter(
                    "the group's targets must not all be 0",
                ));
            }
            vec![mean.ln()]
        }
        Obj::Logistic(_) => {
            let p = mean.clamp(1e-15, 1.0 - 1e-15);
            vec![(p / (1.0 - p)).ln()]
        }
        Obj::Softmax(k) => {
            let mut counts = try_vec(k, 0.0)?;
            for &v in y {
                if let Some(c) = counts.get_mut(v as usize) {
                    *c += 1.0;
                }
            }
            shared.sum(&mut counts)?;
            counts
                .iter()
                .map(|&c: &f64| (c.max(1e-15) / n).ln())
                .collect()
        }
        Obj::Quantile(_) => {
            return Err(StatError::InvalidParameter(
                "quantile losses can't be boosted by a group",
            ))
        }
    })
}

/// Draws `k` of `0..n` without replacement, in increasing order
/// (selection sampling, Knuth's Algorithm S).
fn sample_sorted(n: usize, k: usize, rng: &mut Rng, out: &mut Vec<u32>) {
    out.clear();
    let mut need = k;
    for i in 0..n {
        if need == 0 {
            break;
        }
        let left = (n - i) as f64;
        if rng.next_f64() * left < need as f64 {
            out.push(i as u32);
            need -= 1;
        }
    }
}

type Validation<'a> = Option<(&'a Matrix, &'a [f64])>;

fn boost(
    params: &BoostParams,
    obj: Obj,
    x: &Matrix,
    y: &[f64],
    val: Validation<'_>,
    rng: &mut Rng,
    shared: Shared<'_>,
) -> Result<Booster> {
    let prep = prepare(x, &params.cats)?;
    check_len(x.rows(), y.len())?;
    let (n, d) = x.shape();
    params.check(d)?;
    obj.check_targets(y, shared.on())?;
    if shared.on() && matches!(obj, Obj::Quantile(_)) {
        return Err(StatError::InvalidParameter(
            "quantile and absolute-error losses can't be boosted by a group",
        ));
    }
    if let Some((xv, yv)) = val {
        check_tree_predict(xv, d)?;
        check_len(xv.rows(), yv.len())?;
        obj.check_targets(yv, shared.on())?;
        if xv.rows() == 0 {
            return Err(StatError::EmptyInput);
        }
    }
    // Validation rows with their one-hot runs read as codes, as the
    // trees read them while they grow.
    let val_coded = match val {
        Some((xv, _)) => Some(coded(xv, &params.cats)?),
        None => None,
    };
    let val = match (val, &val_coded) {
        (Some((_, yv)), Some(xc)) => Some((&**xc, yv)),
        _ => None,
    };
    let k = obj.outputs();
    let mut buf = Vec::new();
    let (bins, base) = if shared.on() {
        (
            shared_bins(&prep.x, params.max_bins, &prep.kinds, shared)?,
            shared_base(obj, y, shared)?,
        )
    } else {
        (
            Bins::new(&prep.x, params.max_bins, &prep.kinds)?,
            obj.base(y, &mut buf)?,
        )
    };
    let allowed = &prep.features;
    let da = allowed.len();
    // Members draw columns alike from a stream of their own; rows each
    // from their own share.
    let mut col_rng = shared.on().then(|| Rng::seed_from_u64(rng.next_u64()));
    let max_delta = params
        .max_delta_step
        .unwrap_or(if obj.log_link() { 0.7 } else { 0.0 });
    let crit = BoostCrit {
        lambda: params.lambda,
        alpha: params.alpha,
        max_delta,
        min_child_weight: params.min_child_weight,
        monotone: &params.monotone,
    };
    let tree_features = ((params.colsample_bytree * da as f64).ceil() as usize).clamp(1, da);
    let by_level = params.colsample_bylevel < 1.0;
    let node_features =
        ((params.colsample_bynode * tree_features as f64).ceil() as usize).clamp(1, tree_features);
    let config = GrowConfig {
        max_depth: params.max_depth,
        max_leaves: params.max_leaves.unwrap_or(usize::MAX),
        min_gain: 2.0 * params.gamma,
        min_split: 0.0,
        node_features: if by_level || node_features >= tree_features {
            0
        } else {
            node_features
        },
        allow_equal: false,
        hist_budget: super::grow::HIST_BUDGET,
        level_frac: params.colsample_bylevel,
        node_frac: params.colsample_bynode,
    };
    let sample_rows = ((params.subsample * n as f64).round() as usize).clamp(1, n);

    let nk = n
        .checked_mul(k)
        .ok_or(StatError::InvalidParameter("allocation too large"))?;
    let mut scores = try_vec(nk, 0.0)?;
    for row in scores.chunks_exact_mut(k) {
        row.copy_from_slice(&base);
    }
    let mut lse = if k > 1 { try_vec(n, 0.0)? } else { Vec::new() };
    let multi = params.multi_output && k > 1;
    if multi && params.monotone.iter().any(|&m| m != 0) {
        return Err(StatError::InvalidParameter(
            "monotone constraints need one tree per class",
        ));
    }
    let multi_crit = MultiCrit {
        k,
        lambda: params.lambda,
        alpha: params.alpha,
        max_delta,
        min_child_weight: params.min_child_weight,
    };
    let stat_width = if multi { multi_dim(k) } else { 2 };
    let stats_len = n
        .checked_mul(stat_width)
        .ok_or(StatError::InvalidParameter("allocation too large"))?;
    let mut stats = try_vec(stats_len, 0.0)?;
    let mut work = GrowWork::new(n, d)?;
    let mut rows: Vec<u32> = Vec::new();
    let mut features: Vec<u32> = Vec::new();
    let mut importance = try_vec(d, 0.0)?;
    let mut trees: Vec<Tree> = Vec::new();
    let mut round_trees: Vec<Tree> = Vec::with_capacity(k);
    let mut val_scores = match val {
        Some((xv, _)) => {
            let mut s = try_vec(xv.rows() * k, 0.0)?;
            for row in s.chunks_exact_mut(k) {
                row.copy_from_slice(&base);
            }
            s
        }
        None => Vec::new(),
    };
    let patience = params.early_stopping.filter(|_| val.is_some());
    let (mut best_loss, mut best_round, mut since) = (f64::INFINITY, 0, 0);
    let all_rows = sample_rows == n;
    if all_rows {
        rows.extend(0..n as u32);
    }

    for round in 0..params.n_rounds {
        if !all_rows {
            sample_sorted(n, sample_rows, rng, &mut rows);
        }
        if tree_features < da {
            sample_sorted(
                da,
                tree_features,
                col_rng.as_mut().unwrap_or(rng),
                &mut features,
            );
            for f in features.iter_mut() {
                *f = allowed[*f as usize];
            }
        } else if features.len() != da {
            features.clear();
            features.extend_from_slice(allowed);
        }
        if k > 1 && !multi {
            let sc = &scores;
            par::rows(&mut lse, 1, 4 * k, |first, block| {
                for (j, o) in block.iter_mut().enumerate() {
                    let i = first + j;
                    *o = log_sum_exp(&sc[i * k..(i + 1) * k]);
                }
            });
        }
        round_trees.clear();
        if multi {
            let sc = &scores;
            let dim = multi_dim(k);
            // One pass: each row's log-sum-exp, then its k gradients.
            par::rows(&mut stats, dim, 16 * k, |first, block| {
                for (j, s) in block.chunks_exact_mut(dim).enumerate() {
                    let i = first + j;
                    let f = &sc[i * k..(i + 1) * k];
                    // The softmax with one exponential per class: each
                    // class's e^(f − max) is parked in its gradient slot,
                    // then turned into p − [y = class] and p(1 − p).
                    let m = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let mut sum = 0.0;
                    for (class, &fc) in f.iter().enumerate() {
                        let e = (fc - m).exp();
                        s[2 + 2 * class] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    let label = y[i] as usize;
                    let mut total = 0.0;
                    for class in 0..k {
                        let p = s[2 + 2 * class] * inv;
                        let h = (p * (1.0 - p)).max(1e-16);
                        s[1 + 2 * class] = h;
                        s[2 + 2 * class] = p - if class == label { 1.0 } else { 0.0 };
                        total += h;
                    }
                    s[0] = total;
                }
            });
            let grower = Grower {
                bins: &bins,
                stats: &stats,
                crit: &multi_crit,
                raw: None,
                config,
                shared,
            };
            let cr = match col_rng.as_mut() {
                Some(r) => r,
                None => &mut *rng,
            };
            let grown = grower.grow(&rows, &features, cr, &mut importance, &mut work)?;
            let mut tree = grown.tree;
            tree.scale(params.learning_rate);
            {
                // Every row walks the tree on its bin codes, in parallel:
                // cheaper than scattering k values to each leaf's rows.
                let (t, b) = (&tree, &bins);
                par::rows(&mut scores, k, 8 * k, |first, block| {
                    for (j, row) in block.chunks_exact_mut(k).enumerate() {
                        let v = t.values(t.leaf_binned(b, first + j));
                        for (o, d) in row.iter_mut().zip(v) {
                            *o += d;
                        }
                    }
                });
            }
            round_trees.push(tree);
        }
        for class in 0..k {
            if multi {
                break;
            }
            let (sc, ls) = (&scores, &lse);
            par::rows(&mut stats, 2, 16, |first, block| {
                for (j, s) in block.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let i = first + j;
                    let l = if k > 1 { ls[i] } else { 0.0 };
                    let (g, h) = obj.grad(sc[i * k + class], y[i], class, l);
                    s[0] = h;
                    s[1] = g;
                }
            });
            let grower = Grower {
                bins: &bins,
                stats: &stats,
                crit: &crit,
                raw: None,
                config,
                shared,
            };
            let cr = match col_rng.as_mut() {
                Some(r) => r,
                None => &mut *rng,
            };
            let grown = grower.grow(&rows, &features, cr, &mut importance, &mut work)?;
            let mut tree = grown.tree;
            if let Obj::Quantile(a) = obj {
                // Refit each leaf to the quantile of its rows' residuals.
                for (l, &(s, e)) in grown.leaf_rows.iter().enumerate() {
                    buf.clear();
                    buf.extend(
                        work.idx[s..e]
                            .iter()
                            .map(|&i| y[i as usize] - scores[i as usize * k]),
                    );
                    if !buf.is_empty() {
                        tree.values[l] = lower_quantile(&mut buf, a);
                    }
                }
            }
            tree.scale(params.learning_rate);
            // Update this class's scores now: the other classes' gradients
            // this round read only their own scores and the log-sum-exp
            // taken at the start of the round.
            if all_rows {
                // Every row is in a leaf's range: no tree walks needed.
                for (l, &(s, e)) in grown.leaf_rows.iter().enumerate() {
                    let v = tree.values[l];
                    for &i in &work.idx[s..e] {
                        scores[i as usize * k + class] += v;
                    }
                }
            } else {
                let (t, b) = (&tree, &bins);
                par::rows(&mut scores, k, 8, |first, block| {
                    for (j, row) in block.chunks_exact_mut(k).enumerate() {
                        row[class] += t.values[t.leaf_binned(b, first + j)];
                    }
                });
            }
            round_trees.push(tree);
        }
        let mut stop = false;
        if let (Some((xv, yv)), Some(p)) = (val, patience) {
            let rt = &round_trees;
            par::rows(&mut val_scores, k, 8 * k, |first, block| {
                for (j, row) in block.chunks_exact_mut(k).enumerate() {
                    let xr = xv.row(first + j);
                    if multi {
                        for t in rt {
                            for (s, v) in row.iter_mut().zip(t.predict(xr)) {
                                *s += v;
                            }
                        }
                    } else {
                        for (s, t) in row.iter_mut().zip(rt) {
                            *s += t.predict(xr)[0];
                        }
                    }
                }
            });
            let mut sum = [
                val_scores
                    .chunks_exact(k)
                    .zip(yv)
                    .map(|(f, &t)| obj.loss(f, t))
                    .sum::<f64>(),
                yv.len() as f64,
            ];
            shared.sum(&mut sum)?;
            let loss = sum[0] / sum[1];
            if loss < best_loss {
                best_loss = loss;
                best_round = round;
                since = 0;
            } else {
                since += 1;
                stop = since >= p;
            }
        } else {
            best_round = round;
        }
        trees
            .try_reserve(round_trees.len())
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        trees.append(&mut round_trees);
        if stop {
            break;
        }
    }
    trees.truncate((best_round + 1) * if multi { 1 } else { k });
    for t in &mut trees {
        tag_widths(t, &params.cats);
    }
    let total: f64 = importance.iter().sum();
    if total > 0.0 {
        importance.iter_mut().for_each(|v| *v /= total);
    }
    Ok(Booster {
        trees,
        base,
        outputs: k,
        n_features: d,
        importances: importance,
        best_round,
        groups: None,
        vector: multi,
    })
}

macro_rules! booster_accessors {
    () => {
        /// The number of features the model was trained on.
        pub fn n_features(&self) -> usize {
            self.b.n_features
        }

        /// The number of boosting rounds kept (the best round's, with
        /// early stopping).
        pub fn n_rounds(&self) -> usize {
            self.b.best_round + 1
        }

        /// Each feature's share of the total split gain; sums to 1 unless
        /// no split was made.
        pub fn feature_importances(&self) -> &[f64] {
            &self.b.importances
        }
    };
}

// ---------------------------------------------------------------------------

/// Gradient-boosted regression trees with XGBoost's second-order split
/// score: L1/L2 leaf penalties, minimum split gain, minimum child Hessian,
/// row and column subsampling, monotone constraints and early stopping, on
/// histogram (binned) split search.
///
/// Leaves of [`Loss::AbsoluteError`] and [`Loss::Quantile`] trees are
/// refitted to the quantile of their rows' residuals, as scikit-learn does.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{GradientBoostingRegressor, Predict};
/// use ferrostat::random::Rng;
///
/// let x = Matrix::from_rows(&(0..40).map(|i| vec![i as f64]).collect::<Vec<_>>()).unwrap();
/// let y: Vec<f64> = (0..40).map(|i| if i < 20 { 1.0 } else { 3.0 }).collect();
/// let m = GradientBoostingRegressor::new(50).lambda(0.0).fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
/// let p = m.predict(&x).unwrap();
/// assert!((p[0] - 1.0).abs() < 1e-6 && (p[39] - 3.0).abs() < 1e-6);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingRegressor {
    params: BoostParams,
    loss: Loss,
}

impl GradientBoostingRegressor {
    /// `n_rounds` trees of squared error with XGBoost's defaults: learning
    /// rate 0.3, depth 6, `lambda = 1`, `min_child_weight = 1`.
    pub fn new(n_rounds: usize) -> Self {
        Self {
            params: BoostParams::new(n_rounds),
            loss: Loss::SquaredError,
        }
    }

    boost_setters!();

    /// The loss to minimize.
    pub fn loss(mut self, loss: Loss) -> Self {
        self.loss = loss;
        self
    }

    fn obj(&self) -> Result<Obj> {
        Ok(match self.loss {
            Loss::SquaredError => Obj::Squared,
            Loss::AbsoluteError => Obj::Quantile(0.5),
            Loss::Quantile(a) => {
                if !(a > 0.0 && a < 1.0) {
                    return Err(StatError::InvalidParameter("quantile must be in (0, 1)"));
                }
                Obj::Quantile(a)
            }
            Loss::Poisson => Obj::Poisson,
            Loss::Gamma => Obj::Gamma,
            Loss::Tweedie(p) => {
                if !(p > 1.0 && p < 2.0) {
                    return Err(StatError::InvalidParameter(
                        "Tweedie power must be in (1, 2)",
                    ));
                }
                Obj::Tweedie(p)
            }
        })
    }

    /// Fits to rows `x` with targets `y`.
    pub fn fit(
        &self,
        x: &Matrix,
        y: &[f64],
        rng: &mut Rng,
    ) -> Result<FittedGradientBoostingRegressor> {
        let obj = self.obj()?;
        Ok(FittedGradientBoostingRegressor {
            b: boost(&self.params, obj, x, y, None, rng, Shared(None))?,
            log_link: obj.log_link(),
        })
    }

    /// Fits, tracking the loss on `(x_val, y_val)` after every round for
    /// [`early_stopping`](Self::early_stopping).
    pub fn fit_with_validation(
        &self,
        x: &Matrix,
        y: &[f64],
        x_val: &Matrix,
        y_val: &[f64],
        rng: &mut Rng,
    ) -> Result<FittedGradientBoostingRegressor> {
        let obj = self.obj()?;
        Ok(FittedGradientBoostingRegressor {
            b: boost(
                &self.params,
                obj,
                x,
                y,
                Some((x_val, y_val)),
                rng,
                Shared(None),
            )?,
            log_link: obj.log_link(),
        })
    }

    /// Boosts one model together with the other members of `group`, each
    /// from its own share of the rows, as XGBoost and LightGBM train
    /// across machines (see [`Group`]): every member gets the same model,
    /// the one boosting all the rows at once would give up to rounding.
    /// Every member must use the same settings and an `rng` seeded alike.
    /// `val` is this member's share of a validation set for early
    /// stopping (all or none of the members give one). Quantile and
    /// absolute-error losses can't be shared.
    pub fn fit_shared(
        &self,
        x: &Matrix,
        y: &[f64],
        val: Option<(&Matrix, &[f64])>,
        group: &dyn Group,
        rng: &mut Rng,
    ) -> Result<FittedGradientBoostingRegressor> {
        let obj = self.obj()?;
        Ok(FittedGradientBoostingRegressor {
            b: boost(&self.params, obj, x, y, val, rng, Shared(Some(group)))?,
            log_link: obj.log_link(),
        })
    }
}

/// A fitted [`GradientBoostingRegressor`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedGradientBoostingRegressor {
    pub(super) b: Booster,
    pub(super) log_link: bool,
}

impl FittedGradientBoostingRegressor {
    booster_accessors!();

    /// One model that answers with the weighted mean of `models`' raw
    /// scores (before the log link of Poisson, Gamma and Tweedie losses):
    /// their trees side by side, each scaled by its model's weight
    /// (alike when `None`). This is how ensembles boosted on separate
    /// shares of the rows, as on several machines, become one. The models
    /// must have the same features and link.
    pub fn merge(models: &[&Self], weights: Option<&[f64]>) -> Result<Self> {
        let first = models.first().ok_or(StatError::EmptyInput)?;
        if models.iter().any(|m| m.log_link != first.log_link) {
            return Err(StatError::InvalidParameter("models with different links"));
        }
        let bs: Vec<&Booster> = models.iter().map(|m| &m.b).collect();
        Ok(Self {
            b: Booster::merge(&bs, weights)?,
            log_link: first.log_link,
        })
    }

    /// The prediction for one row (the mean for log-link losses, not the
    /// raw log score).
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        check_len(self.b.n_features, row.len())?;
        check_tree_rows(row)?;
        let mut f = [0.0];
        self.b.raw_row(row, &mut f);
        Ok(if self.log_link { f[0].exp() } else { f[0] })
    }
}

impl Predict for FittedGradientBoostingRegressor {
    type Output = f64;
    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_tree_predict(x, self.b.n_features)?;
        check_len(x.rows(), out.len())?;
        self.b.raw_into(x, out);
        if self.log_link {
            out.iter_mut().for_each(|v| *v = v.exp());
        }
        Ok(())
    }
}

/// Gradient-boosted classification trees: logistic loss for two classes,
/// softmax (one tree per class per round) for more. Same settings as
/// [`GradientBoostingRegressor`], plus a weight for the positive class.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{GradientBoostingClassifier, Predict};
/// use ferrostat::random::Rng;
///
/// let x = Matrix::from_rows(&(0..30).map(|i| vec![i as f64]).collect::<Vec<_>>()).unwrap();
/// let y: Vec<usize> = (0..30).map(|i| i / 10).collect();
/// let m = GradientBoostingClassifier::new(30).fit(&x, &y, &mut Rng::seed_from_u64(0)).unwrap();
/// assert_eq!(m.predict(&x).unwrap(), y);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct GradientBoostingClassifier {
    params: BoostParams,
    pos_weight: f64,
    n_classes: Option<usize>,
}

impl GradientBoostingClassifier {
    /// `n_rounds` rounds with XGBoost's defaults.
    pub fn new(n_rounds: usize) -> Self {
        Self {
            params: BoostParams::new(n_rounds),
            pos_weight: 1.0,
            n_classes: None,
        }
    }

    boost_setters!();

    /// Weights class 1's rows by this factor (binary only; XGBoost's
    /// `scale_pos_weight`, default 1).
    pub fn pos_weight(mut self, w: f64) -> Self {
        self.pos_weight = w;
        self
    }

    /// Grows one tree per round whose leaves hold a value for every class
    /// (XGBoost's `multi_strategy = "multi_output_tree"`), instead of one
    /// tree per class. With three or more classes it trains several times
    /// faster, as each round reads the rows once rather than once per
    /// class; it can't be used with monotone constraints. Two classes
    /// grow one tree per round either way.
    pub fn multi_output_tree(mut self, on: bool) -> Self {
        self.params.multi_output = on;
        self
    }

    /// The number of classes, labels `0..k` (at least 2), for when the
    /// last ones are missing from the training rows. By default one more
    /// than the largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    fn prepare(&self, y: &[usize]) -> Result<(Obj, Vec<f64>)> {
        let k = match self.n_classes {
            Some(k) => {
                let top = y.iter().copied().max().ok_or(StatError::EmptyInput)?;
                if k < 2 || top >= k {
                    return Err(StatError::InvalidParameter(
                        "n_classes must be at least 2 and above every label",
                    ));
                }
                k
            }
            None => count_classes(y)?,
        };
        self.prepare_k(k, y)
    }

    fn prepare_k(&self, k: usize, y: &[usize]) -> Result<(Obj, Vec<f64>)> {
        if !(self.pos_weight > 0.0 && self.pos_weight.is_finite()) {
            return Err(StatError::InvalidParameter("pos_weight must be > 0"));
        }
        let obj = if k == 2 {
            Obj::Logistic(self.pos_weight)
        } else {
            Obj::Softmax(k)
        };
        Ok((obj, y.iter().map(|&c| c as f64).collect()))
    }

    /// Fits to rows `x` with class labels `y` in `0..k`.
    pub fn fit(
        &self,
        x: &Matrix,
        y: &[usize],
        rng: &mut Rng,
    ) -> Result<FittedGradientBoostingClassifier> {
        let (obj, yf) = self.prepare(y)?;
        Ok(FittedGradientBoostingClassifier {
            b: boost(&self.params, obj, x, &yf, None, rng, Shared(None))?,
            n_classes: obj.outputs().max(2),
        })
    }

    /// Fits, tracking the log-loss on `(x_val, y_val)` after every round
    /// for [`early_stopping`](Self::early_stopping).
    pub fn fit_with_validation(
        &self,
        x: &Matrix,
        y: &[usize],
        x_val: &Matrix,
        y_val: &[usize],
        rng: &mut Rng,
    ) -> Result<FittedGradientBoostingClassifier> {
        let (obj, yf) = self.prepare(y)?;
        let k = obj.outputs().max(2);
        if y_val.iter().any(|&c| c >= k) {
            return Err(StatError::InvalidParameter(
                "validation label not seen in training",
            ));
        }
        let yv: Vec<f64> = y_val.iter().map(|&c| c as f64).collect();
        Ok(FittedGradientBoostingClassifier {
            b: boost(
                &self.params,
                obj,
                x,
                &yf,
                Some((x_val, &yv)),
                rng,
                Shared(None),
            )?,
            n_classes: k,
        })
    }

    /// Boosts one model together with the other members of `group`, each
    /// from its own share of the rows (see [`Group`]): every member gets
    /// the same model, the one boosting all the rows at once would give
    /// up to rounding. Every member must use the same settings and an
    /// `rng` seeded alike. The classes are the group's: labels `0..k`
    /// for the largest label any member holds. `val` is this member's
    /// share of a validation set for early stopping (all or none of the
    /// members give one).
    pub fn fit_shared(
        &self,
        x: &Matrix,
        y: &[usize],
        val: Option<(&Matrix, &[usize])>,
        group: &dyn Group,
        rng: &mut Rng,
    ) -> Result<FittedGradientBoostingClassifier> {
        let shared = Shared(Some(group));
        let top = y.iter().copied().max().ok_or(StatError::EmptyInput)?;
        let k = shared
            .max(top)?
            .saturating_add(1)
            .max(self.n_classes.unwrap_or(0));
        if k < 2 {
            return Err(StatError::InvalidParameter(
                "classification needs at least two classes (labels 0 and 1)",
            ));
        }
        let (obj, yf) = self.prepare_k(k, y)?;
        let yv: Vec<f64>;
        let val = match val {
            Some((xv, cv)) => {
                if cv.iter().any(|&c| c >= k) {
                    return Err(StatError::InvalidParameter(
                        "validation label not seen in training",
                    ));
                }
                yv = cv.iter().map(|&c| c as f64).collect();
                Some((xv, yv.as_slice()))
            }
            None => None,
        };
        Ok(FittedGradientBoostingClassifier {
            b: boost(&self.params, obj, x, &yf, val, rng, shared)?,
            n_classes: k,
        })
    }
}

/// A fitted [`GradientBoostingClassifier`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedGradientBoostingClassifier {
    pub(super) b: Booster,
    pub(super) n_classes: usize,
}

impl FittedGradientBoostingClassifier {
    booster_accessors!();

    /// One model that answers with the weighted mean of `models`' raw
    /// scores (log-odds or softmax scores), their trees side by side,
    /// each scaled by its model's weight (alike when `None`). The models
    /// must have the same features and classes.
    pub fn merge(models: &[&Self], weights: Option<&[f64]>) -> Result<Self> {
        let first = models.first().ok_or(StatError::EmptyInput)?;
        for m in models {
            check_len(first.n_classes, m.n_classes)?;
        }
        let bs: Vec<&Booster> = models.iter().map(|m| &m.b).collect();
        Ok(Self {
            b: Booster::merge(&bs, weights)?,
            n_classes: first.n_classes,
        })
    }

    /// The class probabilities of one row.
    pub fn predict_proba_one(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        check_len(self.b.n_features, row.len())?;
        check_len(self.n_classes, out.len())?;
        check_tree_rows(row)?;
        self.proba_row(row, out);
        Ok(())
    }

    #[inline]
    fn proba_row(&self, row: &[f64], out: &mut [f64]) {
        if self.b.outputs == 1 {
            let mut f = [0.0];
            self.b.raw_row(row, &mut f);
            let p = sigmoid(f[0]);
            out[0] = 1.0 - p;
            out[1] = p;
        } else {
            self.b.raw_row(row, out);
            softmax_in_place(out);
        }
    }
}

impl Predict for FittedGradientBoostingClassifier {
    type Output = usize;
    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_tree_predict(x, self.b.n_features)?;
        check_len(x.rows(), out.len())?;
        let k = self.n_classes;
        let failed = std::sync::atomic::AtomicBool::new(false);
        par::rows(out, 1, self.b.trees.len() * 8, |first, block| {
            let r = crate::ml::with_scratch(k, 0.0, |p| {
                for (j, o) in block.iter_mut().enumerate() {
                    self.proba_row(x.row(first + j), p);
                    *o = argmax(p);
                }
            });
            if r.is_err() {
                failed.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }
}

impl PredictProba for FittedGradientBoostingClassifier {
    fn n_classes(&self) -> usize {
        self.n_classes
    }
    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_tree_predict(x, self.b.n_features)?;
        check_out(out, x.rows(), self.n_classes)?;
        let k = self.n_classes;
        par::rows(
            out.as_mut_slice(),
            k,
            self.b.trees.len() * 8,
            |first, block| {
                for (j, o) in block.chunks_exact_mut(k).enumerate() {
                    self.proba_row(x.row(first + j), o);
                }
            },
        );
        Ok(())
    }
}
