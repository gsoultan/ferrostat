//! Naive Bayes classifiers: Gaussian, multinomial and Bernoulli.
//!
//! Each fits in one pass over the rows and stores `O(k·d)` numbers. A class
//! with no training rows gets prior probability 0 and is never predicted.

use super::{
    argmax, check_len, check_out, check_predict, check_train, classes_of, par, softmax_in_place,
    try_vec, with_scratch, Predict, PredictProba,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::saved::{self, log, unlog, Builder, Describe, Restore, Tables, DAMAGED, OTHER, V};
use crate::model::Model;
use mim::Opcode;

/// Rows per class and their log-priors.
fn class_counts(y: &[usize], k: usize, priors: Option<&[f64]>) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut counts = try_vec(k, 0.0)?;
    for &c in y {
        counts[c] += 1.0;
    }
    let n = y.len() as f64;
    let log_prior = match priors {
        Some(p) => {
            check_len(k, p.len())?;
            if p.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
                return Err(StatError::InvalidParameter(
                    "priors must be finite and >= 0",
                ));
            }
            let s: f64 = p.iter().sum();
            if !((s - 1.0).abs() <= 1e-9) {
                return Err(StatError::InvalidParameter("priors must sum to 1"));
            }
            p.iter().map(|v| v.ln()).collect()
        }
        None => counts.iter().map(|c| (c / n).ln()).collect(),
    };
    Ok((counts, log_prior))
}

/// Shared prediction for the three models: a joint log-likelihood per class
/// computed into a scratch row, then argmax or softmax.
trait JointLogLikelihood: Sync {
    fn features(&self) -> usize;
    fn classes(&self) -> usize;
    /// `ln P(c) + ln P(row | c)` for every class, into `out`.
    fn joint(&self, row: &[f64], out: &mut [f64]);
}

/// Rows of which some values are missing.
pub(super) trait Gaps {
    /// The class probabilities by the features that aren't NaN.
    fn with_gaps(&self, row: &[f64], out: &mut [f64]);
}

/// The sum over the present values of what `of` says of each.
fn present(row: &[f64], of: impl Fn(usize, f64) -> f64) -> f64 {
    let there = row.iter().enumerate().filter(|(_, v)| !v.is_nan());
    there.map(|(j, &v)| of(j, v)).sum()
}

/// Probabilities from log-likelihoods, some of which may be no number.
fn settle(out: &mut [f64]) {
    for o in out.iter_mut().filter(|o| o.is_nan()) {
        *o = f64::NEG_INFINITY;
    }
    softmax_in_place(out);
}

impl Gaps for FittedGaussianNb {
    fn with_gaps(&self, row: &[f64], out: &mut [f64]) {
        for (c, o) in out.iter_mut().enumerate() {
            let (mean, half) = (self.means.row(c), self.half_precision.row(c));
            let of = |j: usize, v: f64| {
                let off = v - mean[j];
                0.5 * (half[j] / std::f64::consts::PI).ln() - half[j] * off * off
            };
            *o = self.log_prior[c] + present(row, of);
        }
        settle(out);
    }
}

impl Gaps for FittedMultinomialNb {
    fn with_gaps(&self, row: &[f64], out: &mut [f64]) {
        for (c, o) in out.iter_mut().enumerate() {
            let p = self.feature_log_prob.row(c);
            let of = |j: usize, v: f64| if v == 0.0 { 0.0 } else { v * p[j] };
            *o = self.log_prior[c] + present(row, of);
        }
        settle(out);
    }
}

impl Gaps for FittedBernoulliNb {
    fn with_gaps(&self, row: &[f64], out: &mut [f64]) {
        for (c, o) in out.iter_mut().enumerate() {
            let (p, q) = (self.feature_log_prob.row(c), self.feature_log_neg.row(c));
            let of = |j: usize, v: f64| {
                let b = binary(v, self.threshold);
                if b == 1.0 {
                    p[j]
                } else if b == 0.0 {
                    q[j]
                } else {
                    b * p[j] + (1.0 - b) * q[j]
                }
            };
            *o = self.log_prior[c] + present(row, of);
        }
        settle(out);
    }
}

fn predict_joint<M: JointLogLikelihood>(m: &M, x: &Matrix, out: &mut [usize]) -> Result<()> {
    check_predict(x, m.features())?;
    check_len(x.rows(), out.len())?;
    let k = m.classes();
    let failed = std::sync::atomic::AtomicBool::new(false);
    par::rows(out, 1, k * m.features(), |first, block| {
        let done = with_scratch(k, 0.0, |scratch| {
            for (j, o) in block.iter_mut().enumerate() {
                m.joint(x.row(first + j), scratch);
                *o = argmax(scratch);
            }
        });
        if done.is_err() {
            failed.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    });
    if failed.into_inner() {
        return Err(StatError::InvalidParameter("allocation too large"));
    }
    Ok(())
}

fn proba_joint<M: JointLogLikelihood>(m: &M, x: &Matrix, out: &mut Matrix) -> Result<()> {
    check_predict(x, m.features())?;
    check_out(out, x.rows(), m.classes())?;
    let k = m.classes();
    par::rows(out.as_mut_slice(), k, k * m.features(), |first, block| {
        for (j, row) in block.chunks_exact_mut(k).enumerate() {
            m.joint(x.row(first + j), row);
            softmax_in_place(row);
        }
    });
    Ok(())
}

macro_rules! impl_predict {
    ($t:ty) => {
        impl Predict for $t {
            type Output = usize;
            fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
                predict_joint(self, x, out)
            }
        }
        impl PredictProba for $t {
            fn n_classes(&self) -> usize {
                self.classes()
            }
            fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
                proba_joint(self, x, out)
            }
        }
    };
}

// ---------------------------------------------------------------------------

/// Gaussian naive Bayes: each feature is normal within each class.
///
/// Like scikit-learn's `GaussianNB`, `var_smoothing` times the largest
/// feature variance is added to every variance, so a constant feature does
/// not divide by zero.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{GaussianNb, Predict};
///
/// let x = Matrix::from_rows(&[vec![1.0], vec![1.2], vec![0.8], vec![5.0], vec![5.3], vec![4.9]]).unwrap();
/// let m = GaussianNb::new().fit(&x, &[0, 0, 0, 1, 1, 1]).unwrap();
/// assert_eq!(m.predict(&Matrix::from_rows(&[vec![1.1], vec![4.0]]).unwrap()).unwrap(), [0, 1]);
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GaussianNb {
    var_smoothing: Option<f64>,
    priors: Option<Vec<f64>>,
    n_classes: Option<usize>,
}

impl GaussianNb {
    /// Default settings: `var_smoothing = 1e-9`, priors from the class
    /// frequencies.
    pub fn new() -> Self {
        Self::default()
    }

    /// The share of the largest variance added to every variance.
    pub fn var_smoothing(mut self, v: f64) -> Self {
        self.var_smoothing = Some(v);
        self
    }

    /// Fixed class priors, summing to 1, instead of the class frequencies.
    pub fn priors(mut self, p: &[f64]) -> Self {
        self.priors = Some(p.to_vec());
        self
    }

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    /// Fits the model in one pass (Welford's updates per class).
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedGaussianNb> {
        let smoothing = self.var_smoothing.unwrap_or(1e-9);
        if !(smoothing >= 0.0 && smoothing.is_finite()) {
            return Err(StatError::InvalidParameter(
                "var_smoothing must be finite and >= 0",
            ));
        }
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        let k = classes_of(y, self.n_classes)?;
        let d = x.cols();
        let (counts, log_prior) = class_counts(y, k, self.priors.as_deref())?;
        let mut means = Matrix::try_zeros(k, d)?;
        let mut m2 = Matrix::try_zeros(k, d)?;
        let mut seen = try_vec(k, 0.0)?;
        for (i, &c) in y.iter().enumerate() {
            seen[c] += 1.0;
            let n = seen[c];
            let (mean, sq) = (means.row_mut(c), m2.row_mut(c));
            for ((m, s), v) in mean.iter_mut().zip(sq.iter_mut()).zip(x.row(i)) {
                let delta = v - *m;
                *m += delta / n;
                *s += delta * (v - *m);
            }
        }
        // Largest variance of any feature over all rows (population form).
        let mut epsilon: f64 = 0.0;
        {
            let mut all_mean = try_vec(d, 0.0)?;
            let mut all_m2 = try_vec(d, 0.0)?;
            for i in 0..x.rows() {
                let n = (i + 1) as f64;
                for ((m, s), v) in all_mean.iter_mut().zip(all_m2.iter_mut()).zip(x.row(i)) {
                    let delta = v - *m;
                    *m += delta / n;
                    *s += delta * (v - *m);
                }
            }
            let n = x.rows() as f64;
            for s in &all_m2 {
                epsilon = epsilon.max(s / n);
            }
            epsilon *= smoothing;
        }
        let mut variances = m2;
        for c in 0..k {
            let n = counts[c];
            for v in variances.row_mut(c) {
                *v = if n > 0.0 { *v / n + epsilon } else { 1.0 };
            }
        }
        if variances.as_slice().iter().any(|v| !(*v > 0.0)) {
            return Err(StatError::InvalidParameter(
                "a feature has zero variance in a class; set var_smoothing > 0",
            ));
        }
        // Precompute what prediction needs: −½ln(2πσ²) summed, and 1/(2σ²).
        let mut log_norm = try_vec(k, 0.0)?;
        let mut half_precision = variances.clone();
        for c in 0..k {
            log_norm[c] = log_prior[c] + halve(half_precision.row_mut(c));
        }
        Ok(FittedGaussianNb {
            means,
            variances,
            class_counts: counts,
            log_prior,
            log_norm,
            half_precision,
        })
    }
}

/// Turns variances into half their inverses, and gives the logarithm of the
/// density at the mean.
fn halve(variances: &mut [f64]) -> f64 {
    let mut s = 0.0;
    for v in variances {
        s += (2.0 * std::f64::consts::PI * *v).ln();
        *v = 0.5 / *v;
    }
    -0.5 * s
}

/// A fitted [`GaussianNb`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedGaussianNb {
    /// Per-class feature means, one row per class.
    pub means: Matrix,
    /// Per-class feature variances (smoothed), one row per class.
    pub variances: Matrix,
    /// Training rows per class.
    pub class_counts: Vec<f64>,
    /// Natural log of each class prior.
    pub log_prior: Vec<f64>,
    log_norm: Vec<f64>,
    half_precision: Matrix,
}

impl JointLogLikelihood for FittedGaussianNb {
    fn features(&self) -> usize {
        self.means.cols()
    }
    fn classes(&self) -> usize {
        self.means.rows()
    }
    #[inline]
    fn joint(&self, row: &[f64], out: &mut [f64]) {
        for (c, o) in out.iter_mut().enumerate() {
            let mut s = 0.0;
            for ((v, m), h) in row
                .iter()
                .zip(self.means.row(c))
                .zip(self.half_precision.row(c))
            {
                let dlt = v - m;
                s += dlt * dlt * h;
            }
            *o = self.log_norm[c] - s;
        }
    }
}
impl_predict!(FittedGaussianNb);

// ---------------------------------------------------------------------------

/// Multinomial naive Bayes, for counts such as word frequencies. Features
/// must be non-negative.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MultinomialNb {
    alpha: Option<f64>,
    priors: Option<Vec<f64>>,
    n_classes: Option<usize>,
}

impl MultinomialNb {
    /// Default settings: Laplace smoothing `alpha = 1`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Additive (Lidstone) smoothing, `≥ 0`.
    pub fn alpha(mut self, a: f64) -> Self {
        self.alpha = Some(a);
        self
    }

    /// Fixed class priors, summing to 1.
    pub fn priors(mut self, p: &[f64]) -> Self {
        self.priors = Some(p.to_vec());
        self
    }

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    /// Fits the model in one pass.
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedMultinomialNb> {
        let alpha = self.alpha.unwrap_or(1.0);
        if !(alpha >= 0.0 && alpha.is_finite()) {
            return Err(StatError::InvalidParameter("alpha must be finite and >= 0"));
        }
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        if x.as_slice().iter().any(|v| *v < 0.0) {
            return Err(StatError::InvalidParameter(
                "multinomial naive Bayes needs non-negative features",
            ));
        }
        let k = classes_of(y, self.n_classes)?;
        let d = x.cols();
        let (counts, log_prior) = class_counts(y, k, self.priors.as_deref())?;
        let mut log_prob = Matrix::try_zeros(k, d)?;
        for (i, &c) in y.iter().enumerate() {
            for (s, v) in log_prob.row_mut(c).iter_mut().zip(x.row(i)) {
                *s += v;
            }
        }
        for c in 0..k {
            let row = log_prob.row_mut(c);
            let total: f64 = row.iter().sum::<f64>() + alpha * d as f64;
            for v in row.iter_mut() {
                *v = ((*v + alpha) / total).ln();
            }
        }
        if counts
            .iter()
            .zip(log_prob.as_slice().chunks(d))
            .any(|(n, r)| *n > 0.0 && r.iter().any(|v| v.is_nan()))
        {
            return Err(StatError::InvalidParameter(
                "a class has no counts; set alpha > 0",
            ));
        }
        Ok(FittedMultinomialNb {
            feature_log_prob: log_prob,
            class_counts: counts,
            log_prior,
        })
    }
}

/// A fitted [`MultinomialNb`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedMultinomialNb {
    /// `ln P(feature | class)`, one row per class.
    pub feature_log_prob: Matrix,
    /// Training rows per class.
    pub class_counts: Vec<f64>,
    /// Natural log of each class prior.
    pub log_prior: Vec<f64>,
}

impl JointLogLikelihood for FittedMultinomialNb {
    fn features(&self) -> usize {
        self.feature_log_prob.cols()
    }
    fn classes(&self) -> usize {
        self.feature_log_prob.rows()
    }
    #[inline]
    fn joint(&self, row: &[f64], out: &mut [f64]) {
        for (c, o) in out.iter_mut().enumerate() {
            let mut s = self.log_prior[c];
            for (v, lp) in row.iter().zip(self.feature_log_prob.row(c)) {
                if *v != 0.0 {
                    s += v * lp;
                }
            }
            *o = if s.is_nan() { f64::NEG_INFINITY } else { s };
        }
    }
}
impl_predict!(FittedMultinomialNb);

// ---------------------------------------------------------------------------

/// Bernoulli naive Bayes, for binary features such as whether a word
/// appears. Values above the `binarize` threshold (default 0) count as 1.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BernoulliNb {
    alpha: Option<f64>,
    binarize: Option<Option<f64>>,
    priors: Option<Vec<f64>>,
    n_classes: Option<usize>,
}

impl BernoulliNb {
    /// Default settings: `alpha = 1`, threshold 0.
    pub fn new() -> Self {
        Self::default()
    }

    /// Additive (Lidstone) smoothing, `≥ 0`.
    pub fn alpha(mut self, a: f64) -> Self {
        self.alpha = Some(a);
        self
    }

    /// Values above `t` count as 1; `None` means the features are already
    /// 0 or 1.
    pub fn binarize(mut self, t: Option<f64>) -> Self {
        self.binarize = Some(t);
        self
    }

    /// Fixed class priors, summing to 1.
    pub fn priors(mut self, p: &[f64]) -> Self {
        self.priors = Some(p.to_vec());
        self
    }

    /// The number of classes, labels `0..k` (at least 2), for when the last
    /// ones are missing from the training rows. By default one more than the
    /// largest label.
    pub fn n_classes(mut self, k: usize) -> Self {
        self.n_classes = Some(k);
        self
    }

    /// Fits the model in one pass.
    pub fn fit(&self, x: &Matrix, y: &[usize]) -> Result<FittedBernoulliNb> {
        let alpha = self.alpha.unwrap_or(1.0);
        if !(alpha >= 0.0 && alpha.is_finite()) {
            return Err(StatError::InvalidParameter("alpha must be finite and >= 0"));
        }
        let threshold = self.binarize.unwrap_or(Some(0.0));
        if threshold.is_some_and(|t| !t.is_finite()) {
            return Err(StatError::InvalidParameter(
                "binarize threshold must be finite",
            ));
        }
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        let k = classes_of(y, self.n_classes)?;
        let d = x.cols();
        let (counts, log_prior) = class_counts(y, k, self.priors.as_deref())?;
        let mut ones = Matrix::try_zeros(k, d)?;
        for (i, &c) in y.iter().enumerate() {
            for (s, v) in ones.row_mut(c).iter_mut().zip(x.row(i)) {
                *s += binary(*v, threshold);
            }
        }
        let mut log_p = ones.clone();
        let mut log_q = ones;
        let mut base = try_vec(k, 0.0)?;
        for c in 0..k {
            let denom = counts[c] + 2.0 * alpha;
            let mut b = log_prior[c];
            for (lp, lq) in log_p.row_mut(c).iter_mut().zip(log_q.row_mut(c).iter_mut()) {
                let p = (*lp + alpha) / denom;
                *lp = p.ln();
                *lq = (1.0 - p).ln();
                b += *lq;
            }
            base[c] = b;
        }
        Ok(FittedBernoulliNb {
            feature_log_prob: log_p,
            feature_log_neg: log_q,
            class_counts: counts,
            log_prior,
            threshold,
            base,
        })
    }
}

#[inline]
fn binary(v: f64, threshold: Option<f64>) -> f64 {
    match threshold {
        Some(t) => f64::from(u8::from(v > t)),
        None => v,
    }
}

/// A fitted [`BernoulliNb`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedBernoulliNb {
    /// `ln P(feature = 1 | class)`, one row per class.
    pub feature_log_prob: Matrix,
    /// `ln P(feature = 0 | class)`, one row per class.
    pub feature_log_neg: Matrix,
    /// Training rows per class.
    pub class_counts: Vec<f64>,
    /// Natural log of each class prior.
    pub log_prior: Vec<f64>,
    threshold: Option<f64>,
    /// `ln P(c) + Σⱼ ln P(xⱼ = 0 | c)`: the score of an all-zero row.
    base: Vec<f64>,
}

impl JointLogLikelihood for FittedBernoulliNb {
    fn features(&self) -> usize {
        self.feature_log_prob.cols()
    }
    fn classes(&self) -> usize {
        self.feature_log_prob.rows()
    }
    #[inline]
    fn joint(&self, row: &[f64], out: &mut [f64]) {
        // Start from the all-zero score and adjust for each 1, so sparse
        // rows cost only their non-zero features.
        for (c, o) in out.iter_mut().enumerate() {
            let mut s = self.base[c];
            let logs = (self.feature_log_prob.row(c).iter()).zip(self.feature_log_neg.row(c));
            if s == f64::NEG_INFINITY {
                // Some feature is always 1 in the class, or it has no rows.
                s = self.log_prior[c];
                for (v, (lp, lq)) in row.iter().zip(logs.clone()) {
                    let b = binary(*v, self.threshold);
                    s += if b == 1.0 {
                        *lp
                    } else if b == 0.0 {
                        *lq
                    } else {
                        b * lp + (1.0 - b) * lq
                    };
                }
                *o = if s.is_nan() { f64::NEG_INFINITY } else { s };
                continue;
            }
            for (v, (lp, lq)) in row.iter().zip(logs) {
                let b = binary(*v, self.threshold);
                if b != 0.0 {
                    s += b * (lp - lq);
                }
            }
            *o = if s.is_nan() { f64::NEG_INFINITY } else { s };
        }
    }
}
impl_predict!(FittedBernoulliNb);

// ---------------------------------------------------------------------------
// Files, with the tables of mimir's `bayes`.

/// Writes the shape and the counts, and gives the rows and the priors.
fn start(
    b: &mut Builder,
    kind: &str,
    (k, d): (usize, usize),
    more: &str,
    prior: &[f64],
    counts: &[f64],
) -> Result<(V, V)> {
    b.shape(format!(
        r#"{{"Kind":"{kind}","Features":{d},"Classes":{k}{more}}}"#
    ));
    b.keep("Count", &[k], counts.iter().copied());
    let x = b.input(d)?;
    let prior = b.floats("Prior", &[1, k], prior.iter().map(|&v| log(v)))?;
    Ok((x, prior))
}

/// A file of a kind.
struct Kept<'a> {
    t: Tables<'a>,
    k: usize,
    d: usize,
    log_prior: Vec<f64>,
    /// 0 of mimir's files, which don't have them.
    class_counts: Vec<f64>,
}

fn read<'a>(model: &'a Model, kind: &str) -> Result<Kept<'a>> {
    let t = Tables::of(model, "Prior")?;
    if t.text("Kind") != kind {
        return Err(OTHER);
    }
    let (k, d) = (t.size("Classes")?, t.size("Features")?);
    if k == 0 || d == 0 {
        return Err(DAMAGED);
    }
    let log_prior = t.floats("Prior", k)?.into_iter().map(unlog).collect();
    let class_counts = match t.len("Count") {
        Some(_) => t.floats("Count", k)?,
        None => try_vec(k, 0.0)?,
    };
    Ok(Kept {
        t,
        k,
        d,
        log_prior,
        class_counts,
    })
}

fn each<'a>(m: &'a Matrix, f: impl Fn(f64) -> f64 + 'a) -> impl Iterator<Item = f64> + 'a {
    m.as_slice().iter().map(move |&v| f(v))
}

fn turned(mut m: Matrix, f: impl Fn(f64) -> f64) -> Matrix {
    m.as_mut_slice().iter_mut().for_each(|v| *v = f(*v));
    m
}

impl Describe for FittedGaussianNb {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let shape @ (k, d) = self.means.shape();
        // The densities at the means go with the features, as in mimir.
        let (x, prior) = start(
            b,
            "gaussian",
            shape,
            "",
            &self.log_prior,
            &self.class_counts,
        )?;
        let table = [k, d];
        let square = b.floats("Square", &table, each(&self.half_precision, |v| -v))?;
        let both = (self.means.as_slice().iter()).zip(self.half_precision.as_slice());
        b.keep("Linear", &table, both.clone().map(|(m, h)| 2.0 * m * h));
        let top = |h: f64| 0.5 * (h / std::f64::consts::PI).ln();
        b.keep("Const", &table, both.map(|(m, h)| top(*h) - m * m * h));
        let mean = b.floats("Mean", &table, each(&self.means, |v| v))?;
        let tops = (0..k).map(|c| self.half_precision.row(c).iter().map(|&h| top(h)).sum());
        let tops = b.floats("Top", &[1, k], tops.collect::<Vec<f64>>())?;
        let y = saved::squares(b, x, mean, square, k)?;
        let y = b.two(Opcode::ADD, y, tops)?;
        let y = b.two(Opcode::ADD, y, prior)?;
        b.classes(y)
    }
}

/// Of mimir's files, `class_counts` are 0.
impl Restore for FittedGaussianNb {
    fn restore(model: &Model) -> Result<Self> {
        let Kept {
            t,
            k,
            d,
            log_prior,
            class_counts,
        } = read(model, "gaussian")?;
        let half = turned(t.matrix("Square", k, d)?, |v| -v);
        if half.as_slice().iter().any(|v| *v <= 0.0) {
            return Err(DAMAGED);
        }
        let means = if t.len("Mean").is_some() {
            t.matrix("Mean", k, d)?
        } else {
            let mut m = t.matrix("Linear", k, d)?;
            for (m, h) in m.as_mut_slice().iter_mut().zip(half.as_slice()) {
                *m /= 2.0 * h;
            }
            m
        };
        let variances = turned(half, |h| 0.5 / h);
        let mut half_precision = variances.clone();
        let mut log_norm = log_prior.clone();
        for (c, v) in log_norm.iter_mut().enumerate() {
            *v += halve(half_precision.row_mut(c));
        }
        Ok(Self {
            means,
            variances,
            class_counts,
            log_prior,
            log_norm,
            half_precision,
        })
    }
}

impl Describe for FittedMultinomialNb {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let shape @ (k, d) = self.feature_log_prob.shape();
        let counts = &self.class_counts;
        let (x, prior) = start(b, "multinomial", shape, "", &self.log_prior, counts)?;
        let table = b.floats("Linear", &[k, d], each(&self.feature_log_prob, log))?;
        b.keep("Square", &[k, d], (0..k * d).map(|_| 0.0));
        b.keep("Const", &[k, d], (0..k * d).map(|_| 0.0));
        let y = b.product_turned(x, table)?;
        let y = b.two(Opcode::ADD, y, prior)?;
        b.classes(y)
    }
}

/// Of mimir's files, `class_counts` are 0.
impl Restore for FittedMultinomialNb {
    fn restore(model: &Model) -> Result<Self> {
        let Kept {
            t,
            k,
            d,
            log_prior,
            class_counts,
        } = read(model, "multinomial")?;
        Ok(Self {
            feature_log_prob: turned(t.matrix("Linear", k, d)?, unlog),
            class_counts,
            log_prior,
        })
    }
}

impl Describe for FittedBernoulliNb {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let shape @ (k, d) = self.feature_log_prob.shape();
        // Features that are 0 or 1 already are above a half or not.
        let at = self.threshold.map_or(0.5, saved::below);
        let more = format!(r#","Binarize":{at},"Raw":{}"#, self.threshold.is_none());
        let counts = &self.class_counts;
        let (x, prior) = start(b, "bernoulli", shape, &more, &self.log_prior, counts)?;
        let set = b.floats("One", &[k, d], each(&self.feature_log_prob, log))?;
        let not = b.floats("Const", &[k, d], each(&self.feature_log_neg, log))?;
        let both = each(&self.feature_log_prob, log).zip(each(&self.feature_log_neg, log));
        b.keep("Linear", &[k, d], both.map(|(p, q)| p - q));
        b.keep("Square", &[k, d], (0..k * d).map(|_| 0.0));
        let x = if self.threshold.is_some() {
            let at = b.number(at, 2)?;
            let above = b.two(Opcode::CMPLT, at, x)?;
            b.cast(above, mim::DType::F32)?
        } else {
            x
        };
        let one = b.number(1.0, 2)?;
        let rest = b.less(one, x)?;
        let y = b.product_turned(x, set)?;
        let z = b.product_turned(rest, not)?;
        let y = b.two(Opcode::ADD, y, z)?;
        let y = b.two(Opcode::ADD, y, prior)?;
        b.classes(y)
    }
}

/// Of mimir's files, `class_counts` are 0.
impl Restore for FittedBernoulliNb {
    fn restore(model: &Model) -> Result<Self> {
        let Kept {
            t,
            k,
            d,
            log_prior,
            class_counts,
        } = read(model, "bernoulli")?;
        let not = t.matrix("Const", k, d)?;
        let set = if t.len("One").is_some() {
            t.matrix("One", k, d)?
        } else {
            let mut m = t.matrix("Linear", k, d)?;
            for (m, q) in m.as_mut_slice().iter_mut().zip(not.as_slice()) {
                *m += q;
            }
            m
        };
        let (set, not) = (turned(set, unlog), turned(not, unlog));
        let base = (log_prior.iter().enumerate())
            .map(|(c, p)| p + not.row(c).iter().sum::<f64>())
            .collect();
        let threshold = match t.is("Raw") {
            true => None,
            false => Some(t.number("Binarize").ok_or(DAMAGED)?),
        };
        Ok(Self {
            feature_log_prob: set,
            feature_log_neg: not,
            class_counts,
            log_prior,
            threshold,
            base,
        })
    }
}
