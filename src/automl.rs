//! Automatic model search: tries boosted trees, random forests, linear
//! models, support vector machines, nearest neighbours and naive Bayes
//! with a range of settings, scores each on rows it did not learn from,
//! and fits the best to every row, as mimir's `automl`, AutoGluon and
//! FLAML do for tables. Optionally blends the best few by greedy ensemble
//! selection (Caruana et al. 2004).
//!
//! Classification is scored by log loss and regression by RMSE, lower
//! better, with k-fold cross-validation on up to 20 000 rows and a
//! held-out fifth on more.
//!
//! ```
//! use ferrostat::automl::{AutoMl, Family};
//! use ferrostat::linalg::Matrix;
//!
//! let x = Matrix::from_rows(&(0..60).map(|i| vec![i as f64, (i % 7) as f64]).collect::<Vec<_>>()).unwrap();
//! let y: Vec<usize> = (0..60).map(|i| usize::from(i >= 30)).collect();
//! let r = AutoMl::new().trials(3).families(&[Family::Linear, Family::Bayes, Family::Forest]).search_classifier(&x, &y).unwrap();
//! assert_eq!(r.model.predict_labels(&x).unwrap()[..3], [0, 0, 0]);
//! ```

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{
    FittedGaussianNb, FittedGradientBoostingClassifier, FittedGradientBoostingRegressor,
    FittedKnnClassifier, FittedKnnRegressor, FittedLinearRegression, FittedLogisticRegression,
    FittedRandomForestClassifier, FittedRandomForestRegressor, FittedSvc, FittedSvr, Gamma,
    GaussianNb, GradientBoostingClassifier, GradientBoostingRegressor, Kernel, KnnClassifier,
    KnnRegressor, LinearRegression, LogisticRegression, Predict, PredictProba,
    RandomForestClassifier, RandomForestRegressor, Svc, Svr, Weights,
};
use crate::random::Rng;
use crate::watch::Steps;
use std::time::{Duration, Instant};

/// Most rows support vector machines are tried on (a kernel machine's
/// fit grows with the square of the rows).
pub const SVM_ROWS: usize = 10_000;
/// Most rows nearest neighbours are tried on.
pub const NEIGHBOR_ROWS: usize = 50_000;
/// Most rows cross-validated; larger tables hold out a fifth.
pub const HOLDOUT_ROWS: usize = 20_000;
/// The share by which a blend must beat the best candidate to be kept.
pub const STACK_MARGIN: f64 = 0.005;
const STACK_ROUNDS: usize = 20;

/// A model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// Gradient-boosted trees with early stopping.
    Boost,
    /// A random forest of 200 trees.
    Forest,
    /// Logistic or (ridge) linear regression.
    Linear,
    /// An RBF support vector machine (Platt probabilities).
    Svm,
    /// k nearest neighbours.
    Knn,
    /// Gaussian naive Bayes (classification).
    Bayes,
    /// A blend of several candidates.
    Stacked,
}

/// A family and its settings, by name, sorted: `learning_rate`,
/// `max_depth`, `min_leaf`, `l2`, `subsample`, `colsample` for boosting;
/// `min_leaf` for forests; `l2` for linear models (default `1e-4`); `c` and `gamma` (0 for
/// `"scale"`) for SVMs; `k` and `distance` (0 or 1) for neighbours.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// The family.
    pub family: Family,
    /// The settings.
    pub settings: Vec<(&'static str, f64)>,
}

impl Candidate {
    fn new(family: Family, mut settings: Vec<(&'static str, f64)>) -> Self {
        settings.sort_by(|a, b| a.0.cmp(b.0));
        Self { family, settings }
    }

    /// The value of a setting.
    pub fn get(&self, name: &str) -> Option<f64> {
        self.settings.iter().find(|s| s.0 == name).map(|s| s.1)
    }
}

/// A candidate and how it scored.
#[derive(Debug, Clone, PartialEq)]
pub struct Trial {
    /// The candidate.
    pub candidate: Candidate,
    /// Log loss or RMSE on held-out rows; lower is better (infinite when
    /// it could not be fitted).
    pub score: f64,
    /// Accuracy (classification) or R² (regression); higher is better.
    pub plain: f64,
    /// Time taken.
    pub millis: u128,
    /// Why it could not be fitted, if it could not.
    pub error: Option<StatError>,
    oof: Option<Vec<f64>>,
}

/// One fitted model of any family.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
enum Fitted {
    BoostC(FittedGradientBoostingClassifier),
    BoostR(FittedGradientBoostingRegressor),
    ForestC(FittedRandomForestClassifier),
    ForestR(FittedRandomForestRegressor),
    Logistic(FittedLogisticRegression),
    Linear(FittedLinearRegression),
    SvmC(FittedSvc),
    SvmR(FittedSvr),
    KnnC(FittedKnnClassifier),
    KnnR(FittedKnnRegressor),
    Bayes(FittedGaussianNb),
}

impl Fitted {
    /// Probabilities (`rows × k`, columns past the model's classes 0) or
    /// values (`rows × 1`) into `out`.
    fn output(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        fn proba<M: PredictProba>(m: &M, x: &Matrix, out: &mut Matrix) -> Result<()> {
            let k = m.n_classes();
            if k == out.cols() {
                return m.predict_proba_into(x, out);
            }
            let p = m.predict_proba(x)?;
            out.as_mut_slice().iter_mut().for_each(|v| *v = 0.0);
            for i in 0..x.rows() {
                for c in 0..k.min(out.cols()) {
                    out[(i, c)] = p[(i, c)];
                }
            }
            Ok(())
        }
        fn values<M: Predict<Output = f64>>(m: &M, x: &Matrix, out: &mut Matrix) -> Result<()> {
            m.predict_into(x, out.as_mut_slice())
        }
        match self {
            Fitted::BoostC(m) => proba(m, x, out),
            Fitted::ForestC(m) => proba(m, x, out),
            Fitted::Logistic(m) => proba(m, x, out),
            Fitted::SvmC(m) => proba(m, x, out),
            Fitted::KnnC(m) => proba(m, x, out),
            Fitted::Bayes(m) => proba(m, x, out),
            Fitted::BoostR(m) => values(m, x, out),
            Fitted::ForestR(m) => values(m, x, out),
            Fitted::Linear(m) => values(m, x, out),
            Fitted::SvmR(m) => values(m, x, out),
            Fitted::KnnR(m) => values(m, x, out),
        }
    }
}

/// The model [`AutoMl`] found: one candidate, or a weighted blend of
/// several, each fitted to every row.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoModel {
    members: Vec<(Fitted, Candidate, f64)>,
    outputs: usize,
    classification: bool,
}

impl AutoModel {
    /// The blended candidates and their weights (one with weight 1 when
    /// not blended).
    pub fn members(&self) -> Vec<(&Candidate, f64)> {
        self.members.iter().map(|(_, c, w)| (c, *w)).collect()
    }

    /// Class probabilities (`rows × classes`) or predicted values (`rows ×
    /// 1`) into `out`, averaged over the members by weight.
    pub fn predict_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        crate::ml::check_out(out, x.rows(), self.outputs)?;
        if let [(m, _, _)] = self.members.as_slice() {
            return m.output(x, out);
        }
        let mut part = Matrix::try_zeros(x.rows(), self.outputs)?;
        out.as_mut_slice().iter_mut().for_each(|v| *v = 0.0);
        for (m, _, w) in &self.members {
            m.output(x, &mut part)?;
            for (o, p) in out.as_mut_slice().iter_mut().zip(part.as_slice()) {
                *o += w * p;
            }
        }
        Ok(())
    }

    /// [`predict_into`](Self::predict_into), allocating the result.
    pub fn predict(&self, x: &Matrix) -> Result<Matrix> {
        let mut out = Matrix::try_zeros(x.rows(), self.outputs)?;
        self.predict_into(x, &mut out)?;
        Ok(out)
    }

    /// The most likely class of each row (classification only).
    pub fn predict_labels(&self, x: &Matrix) -> Result<Vec<usize>> {
        if !self.classification {
            return Err(StatError::InvalidParameter(
                "a regression model has no labels",
            ));
        }
        let p = self.predict(x)?;
        Ok((0..x.rows()).map(|i| crate::ml::argmax(p.row(i))).collect())
    }
}

/// What [`AutoMl`] found.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoMlResult {
    /// The winner, fitted to every row.
    pub model: AutoModel,
    /// The winner's trial (family [`Family::Stacked`] for a blend).
    pub winner: Trial,
    /// Every candidate scored, best first.
    pub trials: Vec<Trial>,
    /// `"log loss"` or `"rmse"`.
    pub metric: &'static str,
}

/// The answers to learn.
#[derive(Clone, Copy)]
enum Target<'a> {
    Classes(&'a [usize], usize),
    Values(&'a [f64]),
}

impl Target<'_> {
    fn outputs(&self) -> usize {
        match self {
            Target::Classes(_, k) => *k,
            Target::Values(_) => 1,
        }
    }

    fn take(&self, idx: &[usize]) -> (Vec<usize>, Vec<f64>) {
        match self {
            Target::Classes(y, _) => (idx.iter().map(|&i| y[i]).collect(), Vec::new()),
            Target::Values(y) => (Vec::new(), idx.iter().map(|&i| y[i]).collect()),
        }
    }

    /// (score, plain) of predictions `p` for rows `idx`.
    fn score(&self, p: &Matrix, idx: &[usize]) -> Result<(f64, f64)> {
        let (yc, yv) = self.take(idx);
        match self {
            Target::Classes(..) => {
                let ll = crate::metrics::log_loss(&yc, p)?;
                let hits = (0..p.rows())
                    .filter(|&i| crate::ml::argmax(p.row(i)) == yc[i])
                    .count();
                Ok((ll, hits as f64 / p.rows().max(1) as f64))
            }
            Target::Values(_) => {
                let v = p.as_slice();
                Ok((
                    crate::metrics::rmse(&yv, v)?,
                    crate::metrics::r2(&yv, v).unwrap_or(f64::NAN),
                ))
            }
        }
    }
}

fn take_rows(x: &Matrix, idx: &[usize]) -> Result<Matrix> {
    let mut out = Matrix::try_zeros(idx.len(), x.cols())?;
    for (r, &i) in idx.iter().enumerate() {
        out.row_mut(r).copy_from_slice(x.row(i));
    }
    Ok(out)
}

/// Automatic model search.
#[derive(Debug, Clone, PartialEq)]
pub struct AutoMl {
    trials: usize,
    folds: usize,
    seed: u64,
    budget: Option<Duration>,
    families: Option<Vec<Family>>,
    stack: usize,
    n_classes: Option<usize>,
}

impl Default for AutoMl {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoMl {
    /// 12 trials, 3 folds, seed 1, no time limit, every family that suits
    /// the table, no stacking.
    pub fn new() -> Self {
        Self {
            trials: 12,
            folds: 3,
            seed: 1,
            budget: None,
            families: None,
            stack: 0,
            n_classes: None,
        }
    }

    /// How many candidates to score: each family's defaults first, then
    /// random settings.
    pub fn trials(mut self, n: usize) -> Self {
        self.trials = n;
        self
    }

    /// Cross-validation folds (at least 2).
    pub fn folds(mut self, k: usize) -> Self {
        self.folds = k;
        self
    }

    /// The seed of the folds and the random settings.
    pub fn seed(mut self, s: u64) -> Self {
        self.seed = s;
        self
    }

    /// Stops trying candidates after this long; the best so far wins.
    pub fn budget(mut self, d: Duration) -> Self {
        self.budget = Some(d);
        self
    }

    /// Only these families.
    pub fn families(mut self, f: &[Family]) -> Self {
        self.families = Some(f.to_vec());
        self
    }

    /// Blends up to `n` of the best candidates when that scores better by
    /// [`STACK_MARGIN`] (0 or 1: off).
    pub fn stack(mut self, n: usize) -> Self {
        self.stack = n;
        self
    }

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    /// Searches for the best classifier of labels `y` in `0..k`.
    pub fn search_classifier(&self, x: &Matrix, y: &[usize]) -> Result<AutoMlResult> {
        crate::ml::check_train(x)?;
        crate::ml::check_len(x.rows(), y.len())?;
        let k = crate::ml::classes_of(y, self.n_classes)?;
        self.search(x, Target::Classes(y, k))
    }

    /// Searches for the best regressor of targets `y`.
    pub fn search_regressor(&self, x: &Matrix, y: &[f64]) -> Result<AutoMlResult> {
        crate::ml::check_train(x)?;
        crate::ml::check_len(x.rows(), y.len())?;
        crate::ml::check_finite(y)?;
        self.search(x, Target::Values(y))
    }

    fn search(&self, x: &Matrix, target: Target) -> Result<AutoMlResult> {
        if self.trials == 0 || self.folds < 2 {
            return Err(StatError::InvalidParameter(
                "trials must be >= 1 and folds >= 2",
            ));
        }
        let n = x.rows();
        let classification = matches!(target, Target::Classes(..));
        let families = match &self.families {
            Some(f) => f.clone(),
            None => {
                let mut f = vec![Family::Boost, Family::Forest, Family::Linear];
                if n <= SVM_ROWS {
                    f.push(Family::Svm);
                }
                if n <= NEIGHBOR_ROWS {
                    f.push(Family::Knn);
                }
                if classification {
                    f.push(Family::Bayes);
                }
                f
            }
        };
        let cands = self.candidates(&families, classification)?;
        if cands.is_empty() {
            return Err(StatError::InvalidParameter(
                "no candidates for these families",
            ));
        }
        let start = Instant::now();
        let mut trials = Vec::with_capacity(cands.len());
        let steps = Steps::new(cands.len() + 1);
        for (i, cand) in cands.into_iter().enumerate() {
            if let Some(b) = self.budget {
                if i > 0 && start.elapsed() > b {
                    break;
                }
            }
            let t0 = Instant::now();
            let mut trial = Trial {
                candidate: cand,
                score: f64::INFINITY,
                plain: f64::NAN,
                millis: 0,
                error: None,
                oof: None,
            };
            match self.evaluate(x, target, &trial.candidate) {
                Ok((s, plain, oof)) => {
                    trial.score = s;
                    trial.plain = plain;
                    if self.stack > 1 {
                        trial.oof = Some(oof);
                    }
                }
                Err(StatError::Stopped) => return Err(StatError::Stopped),
                Err(e) => trial.error = Some(e),
            }
            steps.add(1)?;
            trial.millis = t0.elapsed().as_millis();
            trials.push(trial);
        }
        trials.sort_by(|a, b| a.score.total_cmp(&b.score));
        if let Some(e) = &trials[0].error {
            return Err(*e);
        }
        let best = self.fit(x, target, &trials[0].candidate, None)?;
        let outputs = target.outputs();
        let mut result = AutoMlResult {
            model: AutoModel {
                members: vec![(best, trials[0].candidate.clone(), 1.0)],
                outputs,
                classification,
            },
            winner: trials[0].clone(),
            trials,
            metric: if classification { "log loss" } else { "rmse" },
        };
        if self.stack > 1 {
            self.blend(x, target, &mut result)?;
        }
        steps.tell(usize::MAX);
        result.winner.oof = None;
        for t in &mut result.trials {
            t.oof = None;
        }
        Ok(result)
    }

    /// Each family's defaults, then random settings (mimir's schedule).
    fn candidates(&self, families: &[Family], classification: bool) -> Result<Vec<Candidate>> {
        let has = |f: Family| families.contains(&f);
        let mut out = Vec::new();
        if has(Family::Boost) {
            out.push(Candidate::new(
                Family::Boost,
                vec![
                    ("learning_rate", 0.05),
                    ("max_depth", 6.0),
                    ("min_leaf", 5.0),
                    ("l2", 1.0),
                ],
            ));
        }
        if has(Family::Forest) {
            out.push(Candidate::new(Family::Forest, vec![("min_leaf", 2.0)]));
        }
        if has(Family::Linear) {
            out.push(Candidate::new(Family::Linear, vec![("l2", 1e-4)]));
        }
        if has(Family::Svm) {
            out.push(Candidate::new(
                Family::Svm,
                vec![("c", 1.0), ("gamma", 0.0)],
            ));
        }
        if has(Family::Knn) {
            out.push(Candidate::new(
                Family::Knn,
                vec![("k", 5.0), ("distance", 1.0)],
            ));
        }
        if has(Family::Bayes) && classification {
            out.push(Candidate::new(Family::Bayes, vec![]));
        }
        let mut r = Rng::stream(self.seed, 0x6175_746f);
        let mut pick = |v: &[f64]| -> Result<f64> { Ok(v[r.below(v.len() as u64)? as usize]) };
        let mut tries = 0;
        while out.len() < self.trials && tries < 10 * self.trials {
            let svm = |p: &mut dyn FnMut(&[f64]) -> Result<f64>| -> Result<Candidate> {
                Ok(Candidate::new(
                    Family::Svm,
                    vec![
                        ("c", p(&[0.3, 3.0, 10.0, 30.0, 100.0])?),
                        ("gamma", p(&[0.0, 0.03, 0.3, 1.0])?),
                    ],
                ))
            };
            let knn = |p: &mut dyn FnMut(&[f64]) -> Result<f64>| -> Result<Candidate> {
                Ok(Candidate::new(
                    Family::Knn,
                    vec![
                        ("k", p(&[3.0, 10.0, 20.0, 40.0])?),
                        ("distance", p(&[0.0, 1.0])?),
                    ],
                ))
            };
            let cand = if has(Family::Svm) && tries % 4 == 3 {
                svm(&mut pick)?
            } else if has(Family::Knn) && tries % 7 == 5 {
                knn(&mut pick)?
            } else if has(Family::Boost) {
                Candidate::new(
                    Family::Boost,
                    vec![
                        ("learning_rate", pick(&[0.02, 0.05, 0.1, 0.2])?),
                        ("max_depth", pick(&[3.0, 4.0, 6.0, 8.0, 10.0])?),
                        ("min_leaf", pick(&[1.0, 5.0, 20.0, 50.0])?),
                        ("l2", pick(&[0.0, 1.0, 5.0, 20.0])?),
                        ("subsample", pick(&[0.7, 0.85, 1.0])?),
                        ("colsample", pick(&[0.5, 0.8, 1.0])?),
                    ],
                )
            } else if has(Family::Forest) {
                Candidate::new(
                    Family::Forest,
                    vec![("min_leaf", pick(&[1.0, 2.0, 5.0, 10.0])?)],
                )
            } else if has(Family::Linear) {
                Candidate::new(
                    Family::Linear,
                    vec![("l2", pick(&[1e-4, 1e-2, 1.0, 10.0])?)],
                )
            } else if has(Family::Svm) {
                svm(&mut pick)?
            } else if has(Family::Knn) {
                knn(&mut pick)?
            } else {
                tries += 1;
                continue;
            };
            if !out.contains(&cand) {
                out.push(cand);
            }
            tries += 1;
        }
        out.truncate(self.trials);
        Ok(out)
    }

    /// Fits a candidate to rows `idx` (all rows when `None`).
    fn fit(
        &self,
        x: &Matrix,
        target: Target,
        cand: &Candidate,
        idx: Option<&[usize]>,
    ) -> Result<Fitted> {
        let all: Vec<usize>;
        let idx = match idx {
            Some(i) => i,
            None => {
                all = (0..x.rows()).collect();
                &all
            }
        };
        let xs = take_rows(x, idx)?;
        let (yc, yv) = target.take(idx);
        let classification = matches!(target, Target::Classes(..));
        // The rows held back may be all those of a class.
        let k = target.outputs();
        let s = |name: &str| cand.get(name);
        let mut rng = Rng::seed_from_u64(self.seed);
        Ok(match cand.family {
            Family::Boost => {
                let lr = s("learning_rate").unwrap_or(0.05);
                let depth = s("max_depth").unwrap_or(6.0) as usize;
                let leaf = s("min_leaf").unwrap_or(5.0);
                let l2 = s("l2").unwrap_or(1.0);
                let sub = s("subsample").unwrap_or(1.0);
                let col = s("colsample").unwrap_or(1.0);
                // Stop adding trees once a tenth held back stops improving.
                let n = idx.len();
                let mut perm: Vec<usize> = (0..n).collect();
                Rng::seed_from_u64(self.seed.wrapping_add(7)).shuffle(&mut perm);
                let n_val = if n >= 50 { n / 10 } else { 0 };
                let (val, train) = perm.split_at(n_val);
                let xt = take_rows(&xs, train)?;
                let xv = take_rows(&xs, val)?;
                macro_rules! boost {
                    ($b:expr, $y:expr) => {{
                        let b = $b
                            .learning_rate(lr)
                            .max_depth(depth)
                            .min_child_weight(leaf)
                            .lambda(l2)
                            .subsample(sub)
                            .colsample_bytree(col)
                            .early_stopping(50);
                        let yt: Vec<_> = train.iter().map(|&i| $y[i]).collect();
                        if val.is_empty() {
                            b.fit(&xt, &yt, &mut rng)?
                        } else {
                            let yvl: Vec<_> = val.iter().map(|&i| $y[i]).collect();
                            b.fit_with_validation(&xt, &yt, &xv, &yvl, &mut rng)?
                        }
                    }};
                }
                if classification {
                    Fitted::BoostC(boost!(
                        GradientBoostingClassifier::new(1000).n_classes(k),
                        yc
                    ))
                } else {
                    Fitted::BoostR(boost!(GradientBoostingRegressor::new(1000), yv))
                }
            }
            Family::Forest => {
                let leaf = s("min_leaf").unwrap_or(2.0) as usize;
                if classification {
                    Fitted::ForestC(
                        RandomForestClassifier::new(200)
                            .n_classes(k)
                            .min_samples_leaf(leaf)
                            .fit(&xs, &yc, &mut rng)?,
                    )
                } else {
                    Fitted::ForestR(
                        RandomForestRegressor::new(200)
                            .min_samples_leaf(leaf)
                            .fit(&xs, &yv, &mut rng)?,
                    )
                }
            }
            Family::Linear => {
                let l2 = s("l2").unwrap_or(1e-4);
                if classification {
                    Fitted::Logistic(
                        LogisticRegression::new()
                            .n_classes(k)
                            .l2(l2)
                            .fit(&xs, &yc)?,
                    )
                } else {
                    Fitted::Linear(LinearRegression::new().l2(l2).fit(&xs, &yv)?)
                }
            }
            Family::Svm => {
                let g = s("gamma").unwrap_or(0.0);
                let kernel = Kernel::Rbf(if g == 0.0 {
                    Gamma::Scale
                } else {
                    Gamma::Value(g)
                });
                let c = s("c").unwrap_or(1.0);
                if classification {
                    Fitted::SvmC(
                        Svc::new()
                            .n_classes(k)
                            .c(c)
                            .kernel(kernel)
                            .probability(true)
                            .fit(&xs, &yc)?,
                    )
                } else {
                    Fitted::SvmR(Svr::new().c(c).kernel(kernel).fit(&xs, &yv)?)
                }
            }
            Family::Knn => {
                let near = s("k").unwrap_or(5.0) as usize;
                let w = if s("distance") == Some(1.0) {
                    Weights::Distance
                } else {
                    Weights::Uniform
                };
                if classification {
                    Fitted::KnnC(
                        KnnClassifier::new()
                            .n_classes(k)
                            .k(near)
                            .weights(w)
                            .fit(&xs, &yc)?,
                    )
                } else {
                    Fitted::KnnR(KnnRegressor::new().k(near).weights(w).fit(&xs, &yv)?)
                }
            }
            Family::Bayes => {
                if !classification {
                    return Err(StatError::InvalidParameter(
                        "naive Bayes is for classification",
                    ));
                }
                Fitted::Bayes(GaussianNb::new().n_classes(k).fit(&xs, &yc)?)
            }
            Family::Stacked => return Err(StatError::InvalidParameter("not a candidate family")),
        })
    }

    /// The candidate's score and plain score on held-out rows, and its
    /// out-of-fold answers (`rows × outputs`, row-major).
    fn evaluate(
        &self,
        x: &Matrix,
        target: Target,
        cand: &Candidate,
    ) -> Result<(f64, f64, Vec<f64>)> {
        let n = x.rows();
        let out = target.outputs();
        let mut perm: Vec<usize> = (0..n).collect();
        Rng::stream(self.seed, 0x6376).shuffle(&mut perm);
        if n > HOLDOUT_ROWS {
            let (held, train) = perm.split_at(n / 5);
            let m = self.fit(x, target, cand, Some(train))?;
            let xh = take_rows(x, held)?;
            let mut p = Matrix::try_zeros(held.len(), out)?;
            m.output(&xh, &mut p)?;
            let (s, plain) = target.score(&p, held)?;
            return Ok((s, plain, p.as_slice().to_vec()));
        }
        let k = self.folds.min(n);
        let mut oof = vec![0.0; n * out];
        let (mut s, mut pl) = (0.0, 0.0);
        for f in 0..k {
            let (lo, hi) = (f * n / k, (f + 1) * n / k);
            let rest: Vec<usize> = perm[..lo].iter().chain(&perm[hi..]).copied().collect();
            let held = &perm[lo..hi];
            let m = self.fit(x, target, cand, Some(&rest))?;
            let xh = take_rows(x, held)?;
            let mut p = Matrix::try_zeros(held.len(), out)?;
            m.output(&xh, &mut p)?;
            let (v, plain) = target.score(&p, held)?;
            if v.is_nan() {
                return Err(StatError::InvalidParameter("a fold scored NaN"));
            }
            s += v;
            if !plain.is_nan() {
                pl += plain;
            }
            for (r, &row) in held.iter().enumerate() {
                oof[row * out..(row + 1) * out].copy_from_slice(p.row(r));
            }
        }
        Ok((s / k as f64, pl / k as f64, oof))
    }

    /// Replaces the model with a blend of the best candidates when that
    /// scores better by [`STACK_MARGIN`] (greedy selection with
    /// replacement, from the best alone).
    fn blend(&self, x: &Matrix, target: Target, r: &mut AutoMlResult) -> Result<()> {
        let members: Vec<usize> = r
            .trials
            .iter()
            .enumerate()
            .filter(|(_, t)| t.error.is_none() && t.oof.is_some())
            .map(|(i, _)| i)
            .take(self.stack)
            .collect();
        if members.len() < 2 {
            return Ok(());
        }
        let n = x.rows();
        let out = target.outputs();
        // The rows the answers are for.
        let rows: Vec<usize> = if n > HOLDOUT_ROWS {
            let mut perm: Vec<usize> = (0..n).collect();
            Rng::stream(self.seed, 0x6376).shuffle(&mut perm);
            perm[..n / 5].to_vec()
        } else {
            (0..n).collect()
        };
        let ps: Vec<&[f64]> = members
            .iter()
            .filter_map(|&i| r.trials[i].oof.as_deref())
            .collect();
        let m = rows.len();
        let score = |v: &[f64]| -> Result<f64> {
            let p = Matrix::from_vec(m, out, v.to_vec())?;
            Ok(target.score(&p, &rows)?.0)
        };
        let mut counts = vec![0usize; ps.len()];
        let (mut best, mut best_score) = (0, f64::INFINITY);
        for (i, p) in ps.iter().enumerate() {
            let s = score(p)?;
            if s < best_score {
                best = i;
                best_score = s;
            }
        }
        counts[best] = 1;
        let mut sum = ps[best].to_vec();
        let mut cur = vec![0.0; sum.len()];
        let weights = |c: &[usize]| {
            let t: usize = c.iter().sum();
            c.iter().map(|&v| v as f64 / t as f64).collect::<Vec<f64>>()
        };
        let mut keep = weights(&counts);
        for round in 1..STACK_ROUNDS {
            let (mut pick, mut pick_score) = (0, f64::INFINITY);
            let inv = 1.0 / (round + 1) as f64;
            for (i, p) in ps.iter().enumerate() {
                for ((c, s), v) in cur.iter_mut().zip(&sum).zip(p.iter()) {
                    *c = (s + v) * inv;
                }
                let sc = score(&cur)?;
                if sc < pick_score {
                    pick = i;
                    pick_score = sc;
                }
            }
            counts[pick] += 1;
            for (s, v) in sum.iter_mut().zip(ps[pick].iter()) {
                *s += v;
            }
            if pick_score < best_score {
                best_score = pick_score;
                keep = weights(&counts);
            }
        }
        if !(best_score < r.winner.score * (1.0 - STACK_MARGIN)) {
            return Ok(());
        }
        let mut blended = Vec::new();
        for (j, &i) in members.iter().enumerate() {
            if keep[j] == 0.0 {
                continue;
            }
            let cand = r.trials[i].candidate.clone();
            let fitted = if i == 0 {
                r.model.members[0].0.clone()
            } else {
                self.fit(x, target, &cand, None)?
            };
            blended.push((fitted, cand, keep[j]));
        }
        if blended.len() < 2 {
            return Ok(());
        }
        // The plain score of the blend on the same rows.
        let mut mixed = vec![0.0; m * out];
        for (j, p) in ps.iter().enumerate() {
            for (o, v) in mixed.iter_mut().zip(p.iter()) {
                *o += keep[j] * v;
            }
        }
        let plain = target.score(&Matrix::from_vec(m, out, mixed)?, &rows)?.1;
        r.model.members = blended;
        r.winner = Trial {
            candidate: Candidate::new(Family::Stacked, vec![]),
            score: best_score,
            plain,
            millis: 0,
            error: None,
            oof: None,
        };
        Ok(())
    }
}
