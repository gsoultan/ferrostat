//! Gradient-boosted trees, in the style of XGBoost and LightGBM.

use super::bins::{Bins, Kinds, CUT_SAMPLE};
use super::category::{check_tree_predict, check_tree_rows, coded, prepare, tag_widths, Category};
use super::even::{Columns, EvenGrower};
use super::forged::{self, Raw, Start, Told};
use super::group::{Group, Shared};
use super::grow::{Criterion, GrowConfig, GrowWork, Grower, Ridge, Tree, CAT_SMOOTH};
use super::levels;
use super::linear::{Liner, Whole, SURE};
use super::quant::{QuantGrower, QuantWork, MAX_CLASSES};
use super::sampled::{Rounds, MAX_OUTPUTS};
use super::scored;
use super::sketch;
use super::walk::{each_leaf, with_block};
use super::watch::Watch;
use crate::engine::Device;
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{
    argmax, check_finite, check_len, check_out, classes_of, par, softmax_in_place, try_vec,
    Predict, PredictProba,
};
use crate::random::Rng;
use crate::watch::{Here, Steps};
use looma::prelude::*;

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
pub(super) enum Obj {
    Squared,
    Quantile(f64),
    Poisson,
    Gamma,
    Tweedie(f64),
    Logistic(f64),
    Softmax(usize),
}

impl Obj {
    pub fn outputs(self) -> usize {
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
        let mean = par::sum(y, |v| v) / n;
        Ok(match self {
            Self::Squared => vec![mean + par::sum(y, |v| v - mean) / n],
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
    pub fn grad(self, f: f64, y: f64, class: usize, lse: f64) -> (f64, f64) {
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

    /// How far the best score of rows is from `f`, at which their Newton step
    /// is `v`.
    fn moved(self, f: f64, v: f64) -> f64 {
        match self {
            Self::Squared | Self::Quantile(_) => v,
            Self::Poisson | Self::Gamma | Self::Tweedie(_) => (1.0 + v).max(1e-3).ln(),
            Self::Logistic(_) | Self::Softmax(_) => {
                let p = sigmoid(f);
                let own = p * (1.0 - p);
                let to = (p + v * own).clamp(1e-3 * p, 1.0 - 1e-3 * (1.0 - p));
                (to / (1.0 - to)).ln() - f
            }
        }
    }

    /// The loss of one row given its raw scores (for early stopping).
    pub fn loss(self, f: &[f64], y: f64) -> f64 {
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
pub(super) fn log_sum_exp(v: &[f64]) -> f64 {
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

/// `v` within `cap` of 0, or as it is if `cap` is 0.
fn capped(v: f64, cap: f64) -> f64 {
    if cap > 0.0 {
        v.clamp(-cap, cap)
    } else {
        v
    }
}

/// Row statistics `[h, g]`: XGBoost's second-order split score with L1,
/// L2, `max_delta_step` and monotone bounds.
struct BoostCrit<'a> {
    lambda: f64,
    alpha: f64,
    max_delta: f64,
    /// The largest leaf, whatever the splits' scores say (0 is no limit).
    cap: f64,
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
        out[0] = capped(self.weight(s, lo, hi), self.cap);
    }
    fn monotone(&self, f: usize) -> i8 {
        self.monotone.get(f).copied().unwrap_or(0)
    }
    fn ridge(&self) -> Option<Ridge> {
        (self.alpha == 0.0 && self.max_delta == 0.0).then_some(Ridge {
            lambda: self.lambda,
            least: self.min_child_weight,
        })
    }
    fn look(&self) -> Option<Ridge> {
        Some(Ridge {
            lambda: self.lambda,
            least: self.min_child_weight,
        })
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
    /// The largest leaf, whatever the splits' scores say (0 is no limit).
    cap: f64,
    min_child_weight: f64,
}

impl MultiCrit {
    /// Each class's leaf value from its Hessian and gradient sums.
    fn leaf_pairs(&self, s: &[f64], out: &mut [f64]) {
        for (o, hg) in out.iter_mut().zip(s.as_chunks::<2>().0) {
            *o = capped(self.class_weight(hg[0], hg[1]), self.cap);
        }
    }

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
            *o = capped(self.class_weight(hg[0], hg[1]), self.cap);
        }
    }
    fn ridge(&self) -> Option<Ridge> {
        (self.alpha == 0.0 && self.max_delta == 0.0).then_some(Ridge {
            lambda: self.lambda,
            least: self.min_child_weight,
        })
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

/// The rows up to which every sum is taken in `f64`s.
const EXACT_ROWS: usize = 1 << 14;

/// Targets further than this from the first prediction need `f64`s.
const MOST: f64 = 1e15;

/// The rows that choose a tree's splits, unless set otherwise. Squared error
/// takes all: where targets have little noise, rows left out cost accuracy.
const SPLIT_ROWS: usize = 1 << 17;

/// The largest leaf before shrinkage, unless set, of a tree for classes, and
/// of one with lines that adds to a logarithm.
const CAP: f64 = 3.0;

/// The line over all rows that each output's scores start with. Where whole
/// lines would not lower the loss they are made shorter. `bins` and the targets `y`
/// may be those of some rows, if what a device `told` of all is there.
fn start(
    (liner, bins): (&Liner, &Bins),
    obj: Obj,
    y: &[f64],
    base: &[f64],
    lambda: f64,
    shared: Shared<'_>,
    told: Option<&Told>,
) -> Result<Vec<Whole>> {
    let l = log_sum_exp(base);
    let sure = match obj {
        Obj::Logistic(_) | Obj::Softmax(_) => 0.0,
        _ => SURE,
    };
    let mut lines = try_vec(0, Whole::default())?;
    for (class, &from) in base.iter().enumerate() {
        lines.push(liner.whole(
            bins,
            lambda,
            shared,
            |i| {
                let (g, h) = obj.grad(from, y[i], class, l);
                [h as f32, g as f32]
            },
            (|v| obj.moved(from, v), sure),
            told.map(|t| t.halves(class, |y| obj.grad(from, y, class, l))),
        )?);
    }
    if matches!(obj, Obj::Squared) || lines.iter().all(Whole::is_flat) {
        return Ok(lines);
    }
    // The loss of as many rows as place the cuts with lines `by` times as long.
    let loss = |by: f64| liner.loss(bins, &lines, by, base, shared, |f, i| obj.loss(f, y[i]));
    let none = loss(0.0)?;
    let mut by = 1.0;
    while by > 1e-3 {
        if loss(by)? < none {
            lines.iter_mut().for_each(|l| l.scale(by));
            return Ok(lines);
        }
        by *= 0.5;
    }
    lines.iter_mut().for_each(|l| *l = Whole::default());
    Ok(lines)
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
    split_rows: Option<usize>,
    cats: Vec<Category>,
    /// One tree per round with a value per class in each leaf, rather
    /// than one tree per class.
    multi_output: bool,
    device: Device,
    /// Whether trees have lines, where the other settings let them.
    linear: Option<bool>,
    symmetric: Option<bool>,
    /// The kind of trees, where that is settled.
    plan: Option<Plan>,
    /// Whether the CPU puts a table's values into bins for a device too.
    sorts: bool,
}

/// The kind of trees that a model has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Plan {
    /// Whether all nodes of a level split on the same question.
    even: bool,
    /// Whether the trees go on from a line over all rows, and have lines in their
    /// leaves.
    lines: bool,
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
            split_rows: None,
            cats: Vec::new(),
            multi_output: false,
            device: Device::Cpu,
            linear: None,
            symmetric: None,
            plan: None,
            sorts: false,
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
        if self.split_rows == Some(0) {
            return Err(StatError::InvalidParameter("split_rows must be at least 1"));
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

        /// The least total Hessian a child may have (default 1). That of a
        /// row is 1 for squared error, so 5 leaves no leaf fewer than 5 rows;
        /// for classes it is a quarter at most, so 1 leaves none fewer than 4
        /// and 1.25 none fewer than 5.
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

        /// Caps every leaf value before shrinkage (0 means no cap). The
        /// default is 0.7 for Poisson, Gamma and Tweedie losses as in
        /// XGBoost, and no cap for the others, but the leaves of classes
        /// stay within 3 of 0, which leaves the choice of splits as it is.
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
        /// Quantile and absolute-error losses reset each leaf to a quantile
        /// of its rows afterwards, which can break the rule.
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

        /// About how many rows choose a tree's splits.
        ///
        /// A table with more than twice as many has its splits chosen on a
        /// fresh sample every round. The rows whose predictions are furthest
        /// off are the likeliest to be drawn, and those drawn count for the
        /// ones left out (minimal variance sampling). All rows still set the
        /// leaves' values. A tree that may have many leaves draws at least
        /// 1,024 rows for each.
        ///
        /// By default squared error draws 262,144 and the other losses
        /// 98,304. Without lines in the leaves (see
        /// [`linear_leaves`](Self::linear_leaves)) squared error takes every
        /// row, and the others draw 131,072, as they do on a GPU.
        ///
        /// `usize::MAX` always takes every row, as do `subsample` below 1,
        /// quantile loss, `colsample_bylevel` or `colsample_bynode` below 1,
        /// and more than 32 classes.
        pub fn split_rows(mut self, rows: usize) -> Self {
            self.params.split_rows = Some(rows);
            self
        }

        /// Whether leaves hold a line over the features that their path splits
        /// on (up to the 7 nearest) instead of one number.
        ///
        /// Where the target changes smoothly that halves the error or better, and
        /// it takes little longer. Unless this is set, trees for more than 50,000
        /// rows have lines. For fewer rows, a model of 50 rounds or more tries small
        /// ones with and without lines first, each on half of up to 20,000 rows, and
        /// has none if those predict the other half better.
        ///
        /// Trees with lines go on from one line over all rows. A feature is
        /// part of it if that predicts rows it was not fitted on clearly better
        /// than steps alone, so not where the target jumps or bends.
        ///
        /// Past the values that a leaf saw in training its line goes on flat.
        /// All rows fit the lines, and `lambda` penalizes slopes too, for
        /// features in units of their spread or of how far the leaf reaches;
        /// `alpha` only affects which splits are made. A leaf's line stays within
        /// [`max_delta_step`](Self::max_delta_step) of 0, or within 3 for
        /// classes, Poisson, Gamma and Tweedie losses if that is not set.
        ///
        /// Quantile and absolute-error losses, monotone constraints and one
        /// tree for all classes leave no room for lines: `true` is an error
        /// with them.
        pub fn linear_leaves(mut self, on: bool) -> Self {
            self.params.linear = Some(on);
            self
        }

        /// Whether all nodes of a level split on the same question, as in
        /// CatBoost's trees, rather than each on its own.
        ///
        /// A question that serves a whole level is far less likely to seem
        /// good by chance, so these trees learn less of the noise and more of
        /// them can be added before a model gets worse. Each learns a little
        /// less, but takes less time to grow. A node that gains nothing from
        /// its level's question sits it out.
        ///
        /// Unless this is set, trees for more than 50,000 rows are free. For fewer
        /// rows, small models of each kind are tried on some of them, with lines and
        /// without (see [`linear_leaves`](Self::linear_leaves)), and what predicts
        /// other rows best is used. Where rounds times learning rate come to 20 or
        /// more, trees are symmetric unless free ones do clearly better. Models of
        /// fewer than 50 rounds and those that a group trains get free trees without
        /// a trial, or symmetric ones if rounds times learning rate come to 20.
        ///
        /// They can't be used with [`max_leaves`](Self::max_leaves),
        /// `colsample_bylevel` or `colsample_bynode` below 1, or one tree for
        /// more than 8 classes.
        pub fn symmetric(mut self, on: bool) -> Self {
            self.params.symmetric = Some(on);
            self
        }

        /// Where trees are grown (default [`Device::Cpu`]).
        ///
        /// A GPU takes tables of more than 16,384 rows and amounts only,
        /// trees up to 7 deep, and every loss but absolute error and
        /// quantiles. With other settings (`max_leaves`, `subsample` or a
        /// `colsample` below 1, monotone constraints, categories, one tree
        /// for all classes, a group, or statistics too uneven for whole
        /// numbers) the processor grows the trees as if no GPU was set.
        /// The table must fit in the GPU's memory.
        ///
        /// The GPU also adds up what the lines of leaves are fitted to (see
        /// [`linear_leaves`](Self::linear_leaves)). The model is not the same
        /// as the processor's, for a GPU rounds and draws rows differently,
        /// but predicts about as well. A GPU that the system does not have is
        /// an error.
        pub fn device(mut self, device: Device) -> Self {
            self.params.device = device;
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

/// Adds what `tree` answers for the rows of `x` from `first` on, which end in
/// `leaves`, to their `k` scores: to all of them (`multi`), or to `class`'s.
#[allow(clippy::too_many_arguments)]
pub(super) fn add_leaves(
    tree: &Tree,
    multi: bool,
    class: usize,
    x: &Matrix,
    first: usize,
    leaves: &[u32],
    out: &mut [f64],
    k: usize,
) {
    if multi {
        for (o, &l) in out.chunks_exact_mut(k).zip(leaves) {
            for (o, v) in o.iter_mut().zip(tree.values(l as usize)) {
                *o += v;
            }
        }
        return;
    }
    let out = out[class..].iter_mut().step_by(k).zip(leaves);
    match &tree.lines {
        None => out.for_each(|(o, &l)| *o += tree.values[l as usize * tree.width]),
        Some(lines) => {
            for (j, (o, &l)) in out.enumerate() {
                let l = l as usize;
                *o += tree.values[l * tree.width] + lines.add(l, x.row(first + j));
            }
        }
    }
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
                out[o as usize] += t.output(row);
            }
            return;
        }
        for round in self.trees.chunks_exact(self.outputs) {
            for (o, t) in out.iter_mut().zip(round) {
                *o += t.output(row);
            }
        }
    }

    /// Raw scores of the rows of `x` from `first` on into `out`.
    fn raw_rows(&self, x: &Matrix, first: usize, out: &mut [f64]) {
        let k = self.outputs;
        for o in out.chunks_exact_mut(k) {
            o.copy_from_slice(&self.base);
        }
        let to = first + out.len() / k;
        let class = |t: usize| match &self.groups {
            Some(g) => g[t] as usize,
            None => t % k,
        };
        if !self.vector && levels::suits(&self.trees, to - first) {
            levels::add(&self.trees, x, first, out, k, class);
            return;
        }
        each_leaf(&self.trees, x, first, to, |t, at, leaves| {
            let class = class(t);
            let out = &mut out[(at - first) * k..];
            add_leaves(&self.trees[t], self.vector, class, x, at, leaves, out, k);
        });
    }

    fn raw_into(&self, x: &Matrix, out: &mut [f64]) {
        par::rows(out, self.outputs, self.trees.len() * 8, |first, block| {
            self.raw_rows(x, first, block);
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

/// Cuts where a sample of all members' rows says, the same for every
/// member, or the sums of a bin would be of different values. A feature has missing
/// values, and as many categories, as the group's rows have.
fn shared_cuts(
    x: &Matrix,
    y: &[f64],
    max_bins: usize,
    kinds: &Kinds,
    shared: Shared<'_>,
) -> Result<(Vec<Vec<f64>>, Kinds)> {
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
    let (xs, ys) = shared.sample(x, y, super::bins::CUT_SAMPLE)?;
    let cuts = Bins::cuts(&xs, Some(&ys), max_bins, &kinds)?;
    let mut lens: Vec<f64> = cuts.iter().map(|c| c.len() as f64).collect();
    // Another kind of processor may round otherwise.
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
    Ok((out, kinds))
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

/// The `f64` statistics and buffers of the general grower, made when a
/// round first needs them.
struct General {
    stats: Vec<f64>,
    work: Option<GrowWork>,
}

/// What the general grower grows a tree on.
struct GeneralTask<'a> {
    bins: &'a Bins,
    crit: &'a BoostCrit<'a>,
    multi: Option<&'a MultiCrit>,
    config: GrowConfig,
    shared: Shared<'a>,
    rows: &'a [u32],
    features: &'a [u32],
}

impl General {
    /// Grows a tree in `f64`s. `row` writes a row's `w` statistics, its
    /// Hessian–gradient pairs.
    fn grow(
        &mut self,
        t: &GeneralTask<'_>,
        w: usize,
        row: impl Fn(usize, &mut [f64]) + Sync,
        rng: &mut Rng,
        importance: &mut [f64],
    ) -> Result<Tree> {
        let n = t.bins.n;
        // With several classes a tree, their Hessians' sum comes first.
        let lead = usize::from(t.multi.is_some());
        let dim = w + lead;
        if self.stats.is_empty() {
            let len = n
                .checked_mul(dim)
                .ok_or(StatError::InvalidParameter("allocation too large"))?;
            self.stats = try_vec(len, 0.0)?;
        }
        par::rows(&mut self.stats, dim, 2 * dim, |first, block| {
            for (j, s) in block.chunks_exact_mut(dim).enumerate() {
                row(first + j, &mut s[lead..]);
                if lead > 0 {
                    s[0] = s[1..].iter().step_by(2).sum();
                }
            }
        });
        let work = match self.work.take() {
            Some(w) => w,
            None => GrowWork::new(n, t.bins.d)?,
        };
        let work = self.work.insert(work);
        match t.multi {
            Some(crit) => Grower {
                bins: t.bins,
                stats: &self.stats,
                crit,
                raw: None,
                config: t.config,
                shared: t.shared,
            }
            .grow(t.rows, t.features, rng, importance, work),
            None => Grower {
                bins: t.bins,
                stats: &self.stats,
                crit: t.crit,
                raw: None,
                config: t.config,
                shared: t.shared,
            }
            .grow(t.rows, t.features, rng, importance, work),
        }
    }

    /// The rows of leaf `l` of the last tree.
    fn rows(&self, l: usize) -> &[u32] {
        let own = self.work.as_ref().and_then(|w| {
            let &(start, end) = w.leaf_rows.get(l)?;
            w.idx.get(start..end)
        });
        own.unwrap_or_default()
    }
}

/// Adds a tree's values to every row's scores, each row walking the tree
/// on its bin codes.
fn add_walking(t: &Tree, bins: &Bins, scores: &mut [f64], k: usize, class: usize) {
    par::rows(scores, k, 8 * t.width, |first, block| {
        for (j, row) in block.chunks_exact_mut(k).enumerate() {
            let v = t.values(t.leaf_binned(bins, first + j));
            for (o, d) in row[class..].iter_mut().zip(v) {
                *o += d;
            }
        }
    });
}

/// Refits leaf `l` to the quantile of its rows' residuals.
fn refit_leaf(
    tree: &mut Tree,
    l: usize,
    rows: &[u32],
    y: &[f64],
    scores: &[f64],
    a: f64,
    buf: &mut Vec<f64>,
) {
    buf.clear();
    buf.extend(rows.iter().map(|&i| y[i as usize] - scores[i as usize]));
    if !buf.is_empty() {
        tree.values[l] = lower_quantile(buf, a);
    }
}

/// The softmax gradients of some rows: `out` gets each row's `k` Hessian–
/// gradient pairs, from its `k` scores and its class.
///
/// Sixty-four rows at a time, class by class, so that every step is a loop
/// over rows the compiler turns into vector instructions, the exponential
/// included.
#[inline(always)]
pub(super) fn softmax_grads(scores: &[f64], y: &[f64], k: usize, out: &mut [f32]) {
    const B: usize = 64;
    // By class, then by row.
    let mut e = [[0.0f32; B]; super::quant::MAX_CLASSES];
    if k > e.len() {
        // Rarer: one row at a time.
        for (j, o) in out.chunks_exact_mut(2 * k).enumerate() {
            let f = &scores[j * k..(j + 1) * k];
            let m = f.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut sum = 0.0;
            for (o, &f) in o.as_chunks_mut::<2>().0.iter_mut().zip(f) {
                o[1] = exp_neg((f - m) as f32);
                sum += o[1];
            }
            for (c, o) in o.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let p = o[1] / sum;
                let t = if y[j] as usize == c { 1.0 } else { 0.0 };
                *o = [(p * (1.0 - p)).max(1e-16), p - t];
            }
        }
        return;
    }
    for (b, out) in out.chunks_mut(B * 2 * k).enumerate() {
        let m = out.len() / (2 * k);
        let f = &scores[b * B * k..(b * B + m) * k];
        let y = &y[b * B..b * B + m];
        let mut top = [f64::NEG_INFINITY; B];
        for (t, f) in top.iter_mut().zip(f.chunks_exact(k)) {
            for &v in f {
                *t = if v > *t { v } else { *t };
            }
        }
        let mut sum = [0.0f32; B];
        for (c, e) in e[..k].iter_mut().enumerate() {
            for ((e, f), t) in e.iter_mut().zip(f.chunks_exact(k)).zip(&top) {
                *e = (f[c] - t) as f32;
            }
            for (e, s) in e.iter_mut().zip(&mut sum) {
                *e = exp_neg(*e);
                *s += *e;
            }
        }
        for s in &mut sum {
            *s = 1.0 / *s;
        }
        for (c, e) in e[..k].iter().enumerate() {
            let c32 = c as f64;
            for (j, o) in out.chunks_exact_mut(2 * k).enumerate() {
                let p = e[j] * sum[j];
                let h = p * (1.0 - p);
                o[2 * c] = if h > 1e-16 { h } else { 1e-16 };
                o[2 * c + 1] = p - if y[j] == c32 { 1.0 } else { 0.0 };
            }
        }
    }
}

/// `e^x` for `x ≤ 0`, to about 1 part in 10⁷, in operations that vectorize:
/// `2^n · e^r` with `|r| ≤ ln 2 / 2`, `e^r` by its Taylor polynomial.
#[inline(always)]
pub(super) fn exp_neg(x: f32) -> f32 {
    // Below −87 the result leaves the normal range; it is zero to every
    // sum it enters.
    let x = if x > -87.0 { x } else { -87.0 };
    // Adding 1.5 · 2²³ rounds to a whole number, left in the low bits.
    const SHIFT: f32 = 12_582_912.0;
    let t = x * std::f32::consts::LOG2_E + SHIFT;
    let n = t - SHIFT;
    // ln 2 in two parts, so that n · ln 2 is subtracted exactly.
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let p = 1.0
        + r * (1.0
            + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r / 720.0)))));
    let two_n = f32::from_bits((t.to_bits() << 23).wrapping_add(0x3F80_0000));
    p * two_n
}

/// Rounds times learning rate from which symmetric trees, which learn a
/// little less each, have the time to learn all there is.
const LONG: f64 = 20.0;

/// The fewest rounds that a trial of the kinds of trees is worth.
const WORTH: usize = 50;
/// The most that each round of a trial learns.
const TRIAL_RATE: f64 = 0.5;
/// The rounds and the most rows of a trial, and those of one that has the last
/// word: it takes that long to tell how well symmetric trees do in the end.
const TRIAL: [usize; 2] = [20, 20_000];
const LAST: [usize; 2] = [60, 60_000];
/// The most bins of a feature in a trial: kinds of trees compare as well with these.
const TRIAL_BINS: usize = 128;
/// Tables of more rows get trees with lines whose nodes each ask their own
/// question without a trial: so many leave little noise to learn, of which a
/// trial on fewer has more.
const MANY: usize = 50_000;
/// By how much of the loss trees without lines have to do better, and by how
/// much free ones where symmetric ones are usual, in both trials.
const CLEARLY: [f64; 2] = [0.005, 0.05];

/// Chooses the kind of trees among those that the settings allow: `can` tells
/// whether trees may be symmetric and whether they may have lines.
///
/// Unless there are many rows, `total` in all, small models of each kind are tried
/// on some of them. A model of enough rounds gets symmetric trees unless free ones
/// do much better, and in a longer trial too.
fn settle(
    params: &BoostParams,
    obj: Obj,
    x: &Matrix,
    y: &[f64],
    can: [bool; 2],
    total: usize,
    shared: Shared<'_>,
) -> Result<Plan> {
    let (n, learned) = (x.rows(), params.n_rounds as f64 * params.learning_rate);
    let many = total > MANY;
    let long = learned >= LONG && !many;
    let tries = params.n_rounds >= WORTH && n >= 100 && !shared.on();
    let evens: &[bool] = match params.symmetric {
        _ if !can[0] => &[false],
        Some(true) => &[true],
        Some(false) => &[false],
        None if !tries || many => &[long],
        None => &[long, !long],
    };
    let lines: &[bool] = match params.linear {
        _ if !can[1] => &[false],
        None if !many => &[true, false],
        _ => &[true],
    };
    let mut plans = [Plan {
        even: evens[0],
        lines: lines[0],
    }; 4];
    let all = (evens.iter()).flat_map(|&even| lines.iter().map(move |&lines| Plan { even, lines }));
    plans.iter_mut().zip(all).for_each(|(p, a)| *p = a);
    let (usual, plans) = (plans[0], &plans[..evens.len() * lines.len()]);
    if plans.len() == 1 || !tries {
        return Ok(usual);
    }
    let trial = |plans: &[Plan], size| try_out(params, obj, x, y, plans, size);
    let Some(losses) = trial(plans, TRIAL)? else {
        return Ok(usual);
    };
    // The best of each kind, the usual one first.
    let best = |even: bool| {
        let all = plans.iter().zip(&losses).filter(|p| p.0.even == even);
        let all = all.map(|(p, l)| match p.lines {
            false if lines.len() > 1 => (l * (1.0 + CLEARLY[0]), *p),
            _ => (*l, *p),
        });
        all.fold((f64::INFINITY, usual), |a, b| if b.0 < a.0 { b } else { a })
    };
    let (own, other) = (best(usual.even), best(!usual.even));
    let clearly = if long { CLEARLY[1] } else { 0.0 };
    if own.0 <= other.0 * (1.0 + clearly) {
        return Ok(own.1);
    }
    if long {
        let last = trial(&[own.1, other.1], LAST)?;
        if last.is_none_or(|l| l[0] <= l[1] * (1.0 + clearly)) {
            return Ok(own.1);
        }
    }
    Ok(other.1)
}

/// The loss of a small model of each of up to 4 `plans`, of as many rounds and
/// at most as many rows as `size` says, on rows that it was not trained on. Half
/// of the rows train it and the others tell, and where they are few the other
/// way around too. Nothing if a half does not do for training.
fn try_out(
    params: &BoostParams,
    obj: Obj,
    x: &Matrix,
    y: &[f64],
    plans: &[Plan],
    [rounds, most]: [usize; 2],
) -> Result<Option<[f64; 4]>> {
    let n = x.rows();
    let m = n.min(most);
    let half = |h: usize| -> Result<(Matrix, Vec<f64>)> {
        let at = |i: usize| (i as u128 * n as u128 / m as u128) as usize;
        let len = (m - h).div_ceil(2);
        let mut rows = try_vec(len * x.cols(), 0.0)?;
        let mut to = try_vec(len, 0.0)?;
        for ((i, row), to) in (h..m)
            .step_by(2)
            .zip(rows.chunks_exact_mut(x.cols()))
            .zip(&mut to)
        {
            row.copy_from_slice(x.row(at(i)));
            *to = y[at(i)];
        }
        Ok((Matrix::from_vec(len, x.cols(), rows)?, to))
    };
    let halves = [half(0)?, half(1)?];
    let ways = if m > TRIAL[1] { 1 } else { 2 };
    // All plans' models have the same bins.
    let made = |(x, y): &(Matrix, Vec<f64>)| -> Result<(Bins, Liner)> {
        let prep = prepare(x, &params.cats)?;
        let bins = params.max_bins.min(TRIAL_BINS);
        Liner::with_bins(&prep.x, y, bins, &prep.kinds, false)
    };
    let mut made_of = [None, None];
    for (made_of, half) in made_of.iter_mut().zip(&halves).take(ways) {
        *made_of = match made(half) {
            Ok(made) => Some(made),
            Err(_) => return Ok(None),
        };
    }
    let k = obj.outputs();
    let learned = params.n_rounds as f64 * params.learning_rate;
    let loss = |plan: Plan, way: usize| -> Result<f64> {
        let ((xa, ya), (xb, yb)) = (&halves[way], &halves[1 - way]);
        let params = BoostParams {
            n_rounds: rounds,
            learning_rate: (learned / rounds as f64).min(TRIAL_RATE),
            early_stopping: None,
            device: Device::Cpu,
            plan: Some(plan),
            ..params.clone()
        };
        let mut rng = Rng::seed_from_u64(1);
        let (steps, made) = (Steps::new(rounds), made_of[way].as_ref());
        let b = boost_in(
            &steps,
            &params,
            obj,
            xa,
            ya,
            (None, made),
            &mut rng,
            Shared(None),
        )?;
        let mut raw = try_vec(yb.len() * k, 0.0)?;
        b.raw_into(xb, &mut raw);
        Ok((raw.chunks_exact(k).zip(yb))
            .map(|(f, &y)| obj.loss(f, y))
            .sum())
    };
    let here = Here::now();
    let mut parts: [Result<f64>; 8] = [const { Ok(0.0) }; 8];
    parts[..plans.len() * ways]
        .par_iter_mut()
        .enumerate()
        .for_each(|(i, part)| *part = here.run(|| loss(plans[i / ways], i % ways)));
    let mut losses = [0.0; 4];
    for (i, part) in parts.into_iter().take(plans.len() * ways).enumerate() {
        // Half of the rows may be too few, or all of one class.
        let Ok(part) = part else { return Ok(None) };
        losses[i / ways] += part;
    }
    Ok(Some(losses))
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
    let steps = Steps::new(params.n_rounds);
    boost_in(&steps, params, obj, x, y, (val, None), rng, shared)
}

/// [`boost`], each round a step of `steps`. The bins may be made already, for at most
/// [`CUT_SAMPLE`] rows.
#[allow(clippy::too_many_arguments)]
fn boost_in(
    steps: &Steps,
    params: &BoostParams,
    obj: Obj,
    x: &Matrix,
    y: &[f64],
    (val, made): (Validation<'_>, Option<&(Bins, Liner)>),
    rng: &mut Rng,
    shared: Shared<'_>,
) -> Result<Booster> {
    let given = val;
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
    // The rows of all members.
    let total = shared.rows(n)?;
    let mut buf = Vec::new();
    // A device takes the codes by columns.
    let by_rows = params.device == Device::Cpu || n <= EXACT_ROWS;
    let base = if shared.on() {
        shared_base(obj, y, shared)?
    } else {
        obj.base(y, &mut buf)?
    };
    let allowed = &prep.features;
    let da = allowed.len();
    // Members draw columns alike from a stream of their own; rows each
    // from their own share.
    let mut col_rng = shared.on().then(|| Rng::seed_from_u64(rng.next_u64()));
    let max_delta = params
        .max_delta_step
        .unwrap_or(if obj.log_link() { 0.7 } else { 0.0 });
    // Where nearly all rows are of one class the Hessian is close to 0, and
    // a Newton step for the few others many times too long.
    let classes = matches!(obj, Obj::Logistic(_) | Obj::Softmax(_));
    let multi = params.multi_output && k > 1;
    let tied = params.monotone.iter().any(|&m| m != 0);
    let fits = !multi && !tied && !matches!(obj, Obj::Quantile(_));
    let tree_features = ((params.colsample_bytree * da as f64).ceil() as usize).clamp(1, da);
    let by_level = params.colsample_bylevel < 1.0;
    let node_features =
        ((params.colsample_bynode * tree_features as f64).ceil() as usize).clamp(1, tree_features);
    let sample_rows = ((params.subsample * n as f64).round() as usize).clamp(1, n);
    let lines_fit = fits && params.linear != Some(false);
    let cap = |lines: bool| match params.max_delta_step {
        None if classes || lines && obj.log_link() => CAP,
        _ => max_delta,
    };
    let nk = n
        .checked_mul(k)
        .ok_or(StatError::InvalidParameter("allocation too large"))?;
    if multi && tied {
        return Err(StatError::InvalidParameter(
            "monotone constraints need one tree per class",
        ));
    }
    if params.linear == Some(true) && !fits {
        return Err(StatError::InvalidParameter(
            "linear leaves can't be used with quantile or absolute-error losses, monotone \
             constraints, or one tree for all classes",
        ));
    }
    let pairs = if multi { k } else { 1 };
    let watching = || match (val, params.early_stopping) {
        (Some((xv, yv)), Some(p)) => Watch::new(xv, yv, p, &base).map(Some),
        _ => Ok(None),
    };
    let mut watch = watching()?;
    // The rows that choose a tree's splits, unless all: enough for every
    // leaf it may have.
    let leaves = params.max_leaves.unwrap_or(usize::MAX).min(
        1usize
            .checked_shl(params.max_depth.min(40) as u32)
            .unwrap_or(usize::MAX),
    );
    let want = |lines: bool| {
        let usual = match obj {
            Obj::Squared if lines => 2 * SPLIT_ROWS,
            Obj::Squared => usize::MAX,
            _ if lines => SPLIT_ROWS / 4 * 3,
            _ => SPLIT_ROWS,
        };
        let rows = params.split_rows.unwrap_or(usual);
        rows.max(leaves.saturating_mul(1024))
    };
    // Symmetric trees leave out some settings.
    let free = params.max_leaves.is_some()
        || by_level
        || node_features < tree_features
        || pairs > MAX_CLASSES;
    if params.symmetric == Some(true) && free {
        return Err(StatError::InvalidParameter(
            "symmetric trees can't be used with max_leaves, colsample_bylevel, \
             colsample_bynode, or one tree for more than 8 classes",
        ));
    }
    let plan = match params.plan {
        Some(p) => p,
        None => settle(params, obj, x, y, [!free, lines_fit], total, shared)?,
    };
    let lines = plan.lines;
    // Trees with one question a level are grown by columns.
    let by_rows = by_rows && !plan.even;
    let (max_bins, kinds) = (params.max_bins, &prep.kinds);
    // What a device takes.
    let far = par::sum(y, |y| f64::from(u8::from((y - base[0]).abs() >= MOST))) > 0.0;
    let far = shared.max(usize::from(far))? > 0;
    let simple = n > EXACT_ROWS
        && !far
        && !shared.on()
        && !multi
        && params.max_leaves.is_none()
        && sample_rows == n
        && tree_features == d
        && node_features == d
        && !by_level
        && params.monotone.iter().all(|&m| m == 0)
        && prep.kinds.cats.iter().all(|&c| c == 0);
    // It sorts a large table into bins itself, those of some of its rows.
    let sorting = params.device != Device::Cpu && simple && n > CUT_SAMPLE && !params.sorts;
    let (mut raw, mut some) = (Vec::new(), None);
    let ready = made.map(|(bins, liner)| (bins.clone(), lines.then(|| liner.clone())));
    let (mut bins, mut liner) = match (shared.on(), lines) {
        _ if let Some(ready) = ready => ready,
        (true, _) => {
            let (cuts, kinds) = shared_cuts(&prep.x, y, max_bins, kinds, shared)?;
            if lines {
                let (bins, liner) = Liner::at_cuts(&prep.x, (cuts, kinds), shared)?;
                (bins, Some(liner))
            } else {
                (Bins::with_cuts(&prep.x, cuts, kinds, true)?, None)
            }
        }
        // Where all rows place the cuts, these are at the targets' jumps from the start.
        (false, false) if n <= CUT_SAMPLE => {
            let bins = Bins::for_targets(&prep.x, y, max_bins, kinds, by_rows)?;
            (bins, None)
        }
        (false, _) if sorting => {
            let (bins, liner, all) = Liner::of_some(&prep.x, max_bins, kinds, Raw::new)?;
            (raw, some) = (all, Some(sketch::targets(y)?));
            (bins, Some(liner))
        }
        (false, _) => {
            let rows = by_rows && n <= CUT_SAMPLE;
            let (mut bins, mut liner) = Liner::with_bins(&prep.x, y, max_bins, kinds, rows)?;
            if n > CUT_SAMPLE {
                liner.move_cuts(&mut bins, y)?;
            }
            (bins, lines.then_some(liner))
        }
    };
    // Settings that the CPU takes should not hide a missing device.
    params.device.check()?;
    let mut device = forged::Task {
        device: params.device,
        y,
        k,
        from: if matches!(obj, Obj::Squared) {
            base[0]
        } else {
            0.0
        },
        obj,
        depth: params.max_depth,
        draw: None,
        crit: [
            params.lambda,
            params.alpha,
            max_delta,
            params.min_child_weight,
        ],
        cap: 0.0,
        min_gain: 2.0 * params.gamma,
        learning_rate: params.learning_rate,
        even: false,
        lined: lines,
    };
    let handing = params.device != Device::Cpu && simple && device.fits(&bins);
    (device.even, device.cap) = (plan.even, cap(lines));
    let draw = match obj {
        Obj::Squared => want(lines),
        _ => want(false),
    };
    device.draw = Some(draw).filter(|&w| w < n / 2);
    let crit = BoostCrit {
        lambda: params.lambda,
        alpha: params.alpha,
        max_delta,
        cap: cap(lines),
        min_child_weight: params.min_child_weight,
        monotone: &params.monotone,
    };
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
        even: plan.even,
    };

    let multi_crit = MultiCrit {
        k,
        lambda: params.lambda,
        alpha: params.alpha,
        max_delta,
        cap: cap(lines),
        min_child_weight: params.min_child_weight,
    };
    let mut importance = try_vec(d, 0.0)?;
    let mut whole = match liner.as_ref().filter(|_| lines) {
        // A device that sorts the rows tells more of them.
        Some(liner) if !sorting => {
            let some = (liner, &bins);
            start(some, obj, y, &base, params.lambda, shared, None)?
        }
        _ => Vec::new(),
    };
    Whole::count(&whole, params.learning_rate, &mut importance);
    if handing {
        let mut first = Vec::new();
        if !sorting {
            first = try_vec(nk, 0.0f32)?;
            for (c, (first, base)) in first.chunks_exact_mut(n).zip(&base).enumerate() {
                let from = base - device.from;
                first.fill(from as f32);
                if let (Some(liner), Some(line)) = (&liner, whole.get(c)) {
                    liner.add_whole(line, &bins, first, 1, 1, |s, _, v| {
                        s[0] = (from + v) as f32;
                    });
                }
            }
        }
        let from = match &some {
            Some(y) => Start::Table {
                x: &prep.x,
                raw: &raw,
                base: &base,
                lines: &|liner, bins, told| {
                    start((liner, bins), obj, y, &base, params.lambda, shared, told)
                },
            },
            None => Start::Scores(&first, &whole),
        };
        let grown = device.grow(
            (&mut bins, liner.as_mut()),
            &from,
            params.n_rounds,
            watch.is_some(),
            &mut importance,
            |round, trees| {
                steps.reach(round + 1)?;
                match &mut watch {
                    Some(w) => {
                        w.add(trees, 0, false, obj, true);
                        w.stops(round, shared)
                    }
                    None => Ok(false),
                }
            },
        )?;
        if let Some(trees) = grown {
            return Ok(finish(trees, base, watch, d, importance, multi));
        }
    }
    if handing || sorting {
        // From the start, with all values in bins, and if they were, on the CPU: the
        // statistics are too uneven for whole numbers.
        let device = if sorting { params.device } else { Device::Cpu };
        let params = BoostParams {
            device,
            sorts: true,
            ..params.clone()
        };
        return boost_in(steps, &params, obj, x, y, (given, None), rng, shared);
    }
    let (want, cap) = (want(lines), cap(lines));
    // The fast grower takes whole-number statistics; the general one small
    // tables, whose fits it makes exact, and the settings the fast one
    // leaves.
    let counts = (total > EXACT_ROWS || plan.even)
        && !far
        && QuantGrower::<BoostCrit<'_>>::takes(&config, pairs);
    let grads_len = n
        .checked_mul(2 * pairs)
        .ok_or(StatError::InvalidParameter("allocation too large"))?;
    // Big tables choose their splits on a sample of the rows; the leaves'
    // values take all rows.
    let sampling = counts
        && sample_rows == n
        && !matches!(obj, Obj::Quantile(_))
        && k <= MAX_OUTPUTS
        && want < total / 2;
    // Trees with one question a level have a grower of their own.
    let mut columns = if counts
        && !sampling
        && !shared.on()
        && !multi
        && sample_rows == n
        && !matches!(obj, Obj::Quantile(_))
        && EvenGrower::takes(&config, &crit, d)
    {
        Some(Columns::new(&bins)?)
    } else {
        bins.by_rows()?;
        None
    };
    let mut quant = if counts && columns.is_none() {
        Some(QuantWork::new(n, pairs)?)
    } else {
        None
    };
    // This member's part of them.
    let want = (want as u128 * n as u128 / total.max(1) as u128) as usize;
    let mut rounds = if sampling {
        Some(Rounds::new(n, &base, multi)?)
    } else {
        None
    };
    // Sampled rounds keep the scores and gradients themselves.
    let kept = |len: usize| if sampling { 0 } else { len };
    let floats = if counts { grads_len } else { 0 };
    let mut scores = try_vec(kept(nk), 0.0)?;
    for row in scores.chunks_exact_mut(k) {
        row.copy_from_slice(&base);
    }
    let mut lse = try_vec(kept(if k > 1 && !multi { n } else { 0 }), 0.0)?;
    let mut grads = try_vec(kept(floats), 0.0f32)?;
    let mut sizes = Vec::new();
    // Whether the gradients are those of the scores as they are.
    let mut ready = false;
    let mut general = General {
        stats: Vec::new(),
        work: None,
    };
    let mut rows: Vec<u32> = Vec::new();
    let mut features: Vec<u32> = Vec::new();
    let mut trees: Vec<Tree> = Vec::new();
    let mut round_trees: Vec<Tree> = Vec::with_capacity(k);
    let all_rows = sample_rows == n;
    if all_rows {
        rows.extend(0..n as u32);
    }

    if let Some(liner) = &liner {
        for (class, line) in whole.iter().enumerate() {
            match &mut rounds {
                Some(r) => r.add_whole(class, line, &bins, liner),
                None => liner.add_whole(line, &bins, &mut scores, k, 1, |s, _, v| s[class] += v),
            }
        }
    }
    for round in 0..params.n_rounds {
        steps.agree(shared)?;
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
        round_trees.clear();
        if let (Some(r), Some(q)) = (rounds.as_mut(), quant.as_mut()) {
            let seed = (round as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16;
            r.start(obj, y, want, seed)?;
            for g in 0..k / pairs {
                r.gather(g)?;
                let seed = seed.wrapping_add((g as u64) << 24);
                let fit = if q.load(&bins, &features, Some(&r.rows), &r.drawn, seed, shared)? {
                    q.looks.output = g;
                    q.idx.clear();
                    q.idx.extend(0..r.rows.len() as u32);
                    let mut tree = if multi {
                        QuantGrower {
                            bins: &bins,
                            crit: &multi_crit,
                            config,
                            leaf_ranges: false,
                            shared,
                        }
                        .grow(q, &mut importance)?
                    } else {
                        QuantGrower {
                            bins: &bins,
                            crit: &crit,
                            config,
                            leaf_ranges: false,
                            shared,
                        }
                        .grow(q, &mut importance)?
                    };
                    if let Some(liner) = &mut liner {
                        liner.fit(&mut tree, &bins, params.lambda, cap, shared, |i| {
                            r.stat(g, i)
                        })?;
                        tree.scale(params.learning_rate);
                        r.add_lines(g, &tree, &bins, liner);
                        round_trees.push(tree);
                        continue;
                    }
                    let sums = r.place(g, &tree, &bins, shared)?;
                    for ((s, v), &(lo, hi)) in sums
                        .chunks_exact(2 * pairs)
                        .zip(tree.values.chunks_exact_mut(pairs))
                        .zip(&q.bounds)
                    {
                        if multi {
                            multi_crit.leaf_pairs(s, v);
                        } else {
                            crit.leaf(s, lo, hi, v);
                        }
                    }
                    tree
                } else {
                    // Too uneven for whole numbers: all rows, in `f64`s.
                    let tree = general.grow(
                        &GeneralTask {
                            bins: &bins,
                            crit: &crit,
                            multi: multi.then_some(&multi_crit),
                            config,
                            shared,
                            rows: &rows,
                            features: &features,
                        },
                        2 * pairs,
                        |i, out| r.row(obj, y, g, i, out),
                        rng,
                        &mut importance,
                    )?;
                    if let Some(liner) = &mut liner {
                        let mut tree = tree;
                        liner.fit(&mut tree, &bins, params.lambda, cap, shared, |i| {
                            r.stat(g, i)
                        })?;
                        tree.scale(params.learning_rate);
                        r.add_lines(g, &tree, &bins, liner);
                        round_trees.push(tree);
                        continue;
                    }
                    r.place(g, &tree, &bins, shared)?;
                    tree
                };
                let mut tree = fit;
                tree.scale(params.learning_rate);
                r.keep(g, &tree);
                round_trees.push(tree);
            }
        }
        if rounds.is_none() && k > 1 && !multi {
            let sc = &scores;
            par::rows(&mut lse, 1, 4 * k, |first, block| {
                for (j, o) in block.iter_mut().enumerate() {
                    let i = first + j;
                    *o = log_sum_exp(&sc[i * k..(i + 1) * k]);
                }
            });
        }
        // Validation rows hear of a symmetric tree as soon as it is grown, unless it gets
        // the lines over all rows first.
        let quick = columns.is_some() && whole.is_empty();
        // The first output whose tree it is yet to hear of.
        let mut late = if quick { k } else { 0 };
        let classes = if rounds.is_some() {
            0
        } else if multi {
            1
        } else {
            k
        };
        for class in 0..classes {
            let sc = &scores;
            let fill = |first: usize, block: &mut [f32]| {
                if multi {
                    super::simd::wide(
                        #[inline(always)]
                        || softmax_grads(&sc[first * k..], &y[first..], k, block),
                    );
                    return;
                }
                for (j, s) in block.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let i = first + j;
                    let l = if k > 1 { lse[i] } else { 0.0 };
                    let (g, h) = obj.grad(sc[i * k + class], y[i], class, l);
                    *s = [h as f32, g as f32];
                }
            };
            if columns.is_none() {
                // Empty when only the general grower runs.
                par::rows(&mut grads, 2 * pairs, 16 * pairs, fill);
            } else if k > 1 {
                scored::take(&mut grads, &mut sizes, fill)?;
            } else if !ready {
                let none = |_: usize, _: &mut [f32]| ();
                scored::go_on(obj, y, &mut scores, &mut grads, &mut sizes, none)?;
            }
            let cr = match col_rng.as_mut() {
                Some(r) => r,
                None => &mut *rng,
            };
            if let Some(c) = columns.as_mut() {
                let seed = ((round * k + class) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16;
                if c.load(&grads, &sizes, seed)? {
                    let grower = EvenGrower {
                        bins: &bins,
                        crit: &crit,
                        config,
                    };
                    let mut tree = grower.grow(c, &features, &mut importance)?;
                    let penalty = [params.lambda, cap];
                    let fitted = match &mut liner {
                        Some(l) => l.fit_even(&mut tree, &bins, &c.leaves, penalty, &grads)?,
                        None => true,
                    };
                    if let (Some(liner), false) = (&mut liner, fitted) {
                        let gr = &grads;
                        liner.know(&mut c.leaves);
                        liner.fit(&mut tree, &bins, params.lambda, cap, shared, |i| {
                            [gr[2 * i], gr[2 * i + 1]]
                        })?;
                        tree.scale(params.learning_rate);
                        liner.add_to(&tree, &bins, &mut scores, k, 1, |s, _, v| s[class] += v);
                        ready = false;
                    } else {
                        tree.scale(params.learning_rate);
                        let (leaves, values) = (&c.leaves, &tree.values);
                        let says = liner.as_mut().map(|l| l.says(&tree)).transpose()?;
                        let say = |first: usize, out: &mut [f32]| {
                            let leaves = &leaves[first..];
                            match &says {
                                Some(says) => says.of(first, leaves, out),
                                None => {
                                    for (o, &l) in out.iter_mut().zip(leaves) {
                                        *o = values[usize::from(l)] as f32;
                                    }
                                }
                            }
                        };
                        if k == 1 {
                            scored::go_on(obj, y, &mut scores, &mut grads, &mut sizes, say)?;
                            ready = true;
                        } else {
                            scored::add(&mut scores, k, class, say);
                        }
                    }
                    if let (Some(w), true) = (&mut watch, late == k) {
                        let mids = liner.as_ref().map_or(&[][..], Liner::mids);
                        w.add_even(&tree, &c.asked, &bins, mids, class, obj)?;
                    }
                    round_trees.push(tree);
                    continue;
                }
                // Too uneven for whole numbers.
                bins.by_rows()?;
                (ready, late) = (false, late.min(class));
            }
            let refit = matches!(obj, Obj::Quantile(_));
            let mut quantized = false;
            if let Some(q) = quant.as_mut() {
                let seed = ((round * k + class) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16;
                quantized = q.load(&bins, &features, None, &grads, seed, shared)?;
            }
            let tree = if let (true, Some(q)) = (quantized, quant.as_mut()) {
                q.looks.output = class;
                q.idx.clear();
                q.idx.extend_from_slice(&rows);
                let mut tree = if multi {
                    QuantGrower {
                        bins: &bins,
                        crit: &multi_crit,
                        config,
                        leaf_ranges: false,
                        shared,
                    }
                    .grow(q, &mut importance)?
                } else {
                    QuantGrower {
                        bins: &bins,
                        crit: &crit,
                        config,
                        leaf_ranges: refit,
                        shared,
                    }
                    .grow(q, &mut importance)?
                };
                if let Obj::Quantile(a) = obj {
                    for s in &q.spans {
                        let l = tree.nodes[s.node as usize].left as usize;
                        let rows = &q.idx[s.start..s.end];
                        refit_leaf(&mut tree, l, rows, y, &scores, a, &mut buf);
                    }
                }
                if let Some(liner) = &mut liner {
                    let gr = &grads;
                    liner.fit(&mut tree, &bins, params.lambda, cap, shared, |i| {
                        [gr[2 * i], gr[2 * i + 1]]
                    })?;
                    tree.scale(params.learning_rate);
                    liner.add_to(&tree, &bins, &mut scores, k, 1, |s, _, v| s[class] += v);
                    round_trees.push(tree);
                    continue;
                }
                tree.scale(params.learning_rate);
                if all_rows {
                    q.add_to(&tree, &bins, &mut scores, k, class);
                } else {
                    add_walking(&tree, &bins, &mut scores, k, class);
                }
                tree
            } else {
                let mut tree = general.grow(
                    &GeneralTask {
                        bins: &bins,
                        crit: &crit,
                        multi: multi.then_some(&multi_crit),
                        config,
                        shared,
                        rows: &rows,
                        features: &features,
                    },
                    2 * pairs,
                    |i, out| {
                        let f = &scores[i * k..(i + 1) * k];
                        // One class at a time, the others' scores may have
                        // moved on since the round began.
                        let l = if multi {
                            log_sum_exp(f)
                        } else {
                            lse.get(i).copied().unwrap_or(0.0)
                        };
                        for (c, o) in (class..).zip(out.as_chunks_mut::<2>().0) {
                            let (g, h) = obj.grad(f[c], y[i], c, l);
                            *o = [h, g];
                        }
                    },
                    cr,
                    &mut importance,
                )?;
                if let Obj::Quantile(a) = obj {
                    for l in 0..tree.values.len() {
                        refit_leaf(&mut tree, l, general.rows(l), y, &scores, a, &mut buf);
                    }
                }
                if let Some(liner) = &mut liner {
                    let st = &general.stats;
                    liner.fit(&mut tree, &bins, params.lambda, cap, shared, |i| {
                        [st[2 * i] as f32, st[2 * i + 1] as f32]
                    })?;
                    tree.scale(params.learning_rate);
                    liner.add_to(&tree, &bins, &mut scores, k, 1, |s, _, v| s[class] += v);
                    round_trees.push(tree);
                    continue;
                }
                tree.scale(params.learning_rate);
                add_walking(&tree, &bins, &mut scores, k, class);
                tree
            };
            // This class's scores changed; the other classes' gradients
            // this round read only their own scores and the log-sum-exp
            // taken at the start of the round.
            round_trees.push(tree);
        }
        for (t, line) in round_trees.iter_mut().zip(whole.drain(..)) {
            Liner::fold(t, &line);
        }
        let stop = match &mut watch {
            Some(w) => {
                if late < k {
                    w.add(&round_trees[late..], late, multi, obj, true);
                }
                w.stops(round, shared)?
            }
            None => false,
        };
        trees
            .try_reserve(round_trees.len())
            .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
        trees.append(&mut round_trees);
        steps.tell(round + 1);
        if stop {
            break;
        }
    }
    for t in &mut trees {
        tag_widths(t, &params.cats);
    }
    Ok(finish(trees, base, watch, d, importance, multi))
}

/// The booster of the trees grown, up to the best round's.
fn finish(
    mut trees: Vec<Tree>,
    base: Vec<f64>,
    watch: Option<Watch<'_>>,
    d: usize,
    mut importance: Vec<f64>,
    multi: bool,
) -> Booster {
    let k = base.len();
    let round = if multi { 1 } else { k };
    if let Some(w) = watch {
        trees.truncate((w.best_round + 1) * round);
    }
    let total: f64 = importance.iter().sum();
    if total > 0.0 {
        importance.iter_mut().for_each(|v| *v /= total);
    }
    Booster {
        best_round: (trees.len() / round).saturating_sub(1),
        trees,
        base,
        outputs: k,
        n_features: d,
        importances: importance,
        groups: None,
        vector: multi,
    }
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
        /// no split was made. A split made for the sake of those after it
        /// counts for what they gain by it.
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
/// On more than 16,384 rows the splits near the top of a tree are chosen
/// with those that would follow them, by a look at pairs of features on a
/// sample of the rows. That finds a feature that only multiplies another's
/// effect or flips its sign, which no search one feature at a time sees.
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
    /// which is as good as the one from all the rows at once.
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
        let k = classes_of(y, self.n_classes)?;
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
    /// the same model, which is as good as the one from all the rows at
    /// once. Every member must use the same settings and an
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

    /// The probabilities of the rows of `x` from `first` on.
    fn proba_rows(&self, x: &Matrix, first: usize, out: &mut [f64]) {
        if self.b.outputs > 1 {
            self.b.raw_rows(x, first, out);
            out.chunks_exact_mut(self.n_classes)
                .for_each(softmax_in_place);
            return;
        }
        // The scores take the first half, and the last rows' make room for the first's.
        let rows = out.len() / 2;
        self.b.raw_rows(x, first, &mut out[..rows]);
        for i in (0..rows).rev() {
            let p = sigmoid(out[i]);
            (out[2 * i], out[2 * i + 1]) = (1.0 - p, p);
        }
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
            let r = with_block(k, |p| {
                let rows = p.len() / k;
                for (b, out) in block.chunks_mut(rows).enumerate() {
                    let p = &mut p[..out.len() * k];
                    self.proba_rows(x, first + b * rows, p);
                    for (o, p) in out.iter_mut().zip(p.chunks_exact(k)) {
                        *o = argmax(p);
                    }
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
                self.proba_rows(x, first, block);
            },
        );
        Ok(())
    }
}
