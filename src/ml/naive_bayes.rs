//! Naive Bayes classifiers: Gaussian, multinomial and Bernoulli.
//!
//! Each fits in one pass over the rows and stores `O(k·d)` numbers. A class
//! with no training rows gets prior probability 0 and is never predicted.

use super::{
    argmax, check_len, check_out, check_predict, check_train, count_classes, par, softmax_in_place,
    try_vec, with_scratch, Predict, PredictProba,
};
use crate::error::{Result, StatError};
use crate::linalg::Matrix;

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
        let k = count_classes(y)?;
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
            let mut s = 0.0;
            for v in half_precision.row_mut(c) {
                s += (2.0 * std::f64::consts::PI * *v).ln();
                *v = 0.5 / *v;
            }
            log_norm[c] = log_prior[c] - 0.5 * s;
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
        let k = count_classes(y)?;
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
        let k = count_classes(y)?;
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
            for ((v, lp), lq) in row
                .iter()
                .zip(self.feature_log_prob.row(c))
                .zip(self.feature_log_neg.row(c))
            {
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
