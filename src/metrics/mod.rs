//! Scores for classification, regression and clustering models, as in
//! scikit-learn's `metrics` module.
//!
//! Everything here runs in one pass over its inputs and allocates nothing,
//! except [`confusion_matrix`] (which returns the matrix; use
//! [`confusion_matrix_into`] to fill your own) and [`roc_auc`] (which sorts
//! a copy of the scores; use [`roc_auc_with`] to supply the scratch).
//!
//! Class labels are `usize` values `0..k`. For binary scores, class 1 is
//! the positive class.

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::check_finite;

fn check_pair(a: usize, b: usize) -> Result<()> {
    if a == 0 {
        return Err(StatError::EmptyInput);
    }
    if a != b {
        return Err(StatError::DimensionMismatch {
            expected: a,
            found: b,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Classification

/// The share of predictions equal to the true labels.
pub fn accuracy(y_true: &[usize], y_pred: &[usize]) -> Result<f64> {
    check_pair(y_true.len(), y_pred.len())?;
    let hits = y_true.iter().zip(y_pred).filter(|(a, b)| a == b).count();
    Ok(hits as f64 / y_true.len() as f64)
}

/// Fills `out`, a `k × k` table, with counts: `out[t][p]` is how many rows
/// of true class `t` were predicted as `p`. Labels must be below `k`.
/// Never allocates.
pub fn confusion_matrix_into(
    y_true: &[usize],
    y_pred: &[usize],
    k: usize,
    out: &mut [u64],
) -> Result<()> {
    check_pair(y_true.len(), y_pred.len())?;
    let cells = k
        .checked_mul(k)
        .ok_or(StatError::InvalidParameter("k too large"))?;
    if out.len() != cells {
        return Err(StatError::DimensionMismatch {
            expected: cells,
            found: out.len(),
        });
    }
    out.iter_mut().for_each(|c| *c = 0);
    for (&t, &p) in y_true.iter().zip(y_pred) {
        if t >= k || p >= k {
            return Err(StatError::InvalidParameter("label outside 0..k"));
        }
        out[t * k + p] += 1;
    }
    Ok(())
}

/// The confusion matrix for labels `0..k`, where `k` is one more than the
/// largest label seen. Row `t`, column `p` counts rows of true class `t`
/// predicted as `p`.
pub fn confusion_matrix(y_true: &[usize], y_pred: &[usize]) -> Result<Vec<Vec<u64>>> {
    check_pair(y_true.len(), y_pred.len())?;
    let k = y_true.iter().chain(y_pred).copied().max().unwrap_or(0) + 1;
    let mut flat = crate::ml::try_vec(k * k, 0u64)?;
    confusion_matrix_into(y_true, y_pred, k, &mut flat)?;
    Ok(flat.chunks(k).map(<[u64]>::to_vec).collect())
}

/// How per-class scores are combined into one number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Average {
    /// The score of class 1 only (binary problems).
    Binary,
    /// The unweighted mean of the per-class scores.
    Macro,
    /// The score of the pooled counts over all classes.
    Micro,
    /// The mean of the per-class scores weighted by each class's support.
    Weighted,
}

/// Precision, recall and F1 for one class, with the class's support (its
/// number of true rows).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClassScore {
    /// `tp / (tp + fp)`, 0 when nothing was predicted as the class.
    pub precision: f64,
    /// `tp / (tp + fn)`, 0 when the class never occurs.
    pub recall: f64,
    /// The harmonic mean of precision and recall, 0 when both are 0.
    pub f1: f64,
    /// Rows whose true label is the class.
    pub support: u64,
}

#[derive(Clone, Copy, Default)]
struct Counts {
    tp: u64,
    fp: u64,
    fn_: u64,
}

impl Counts {
    fn score(self) -> ClassScore {
        let ratio = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };
        let precision = ratio(self.tp, self.tp + self.fp);
        let recall = ratio(self.tp, self.tp + self.fn_);
        let f1 = if precision + recall == 0.0 {
            0.0
        } else {
            2.0 * precision * recall / (precision + recall)
        };
        ClassScore {
            precision,
            recall,
            f1,
            support: self.tp + self.fn_,
        }
    }
}

fn class_counts(y_true: &[usize], y_pred: &[usize], class: usize) -> Counts {
    let mut c = Counts::default();
    for (&t, &p) in y_true.iter().zip(y_pred) {
        match (t == class, p == class) {
            (true, true) => c.tp += 1,
            (false, true) => c.fp += 1,
            (true, false) => c.fn_ += 1,
            (false, false) => {}
        }
    }
    c
}

/// Precision, recall and F1 of one class. Never allocates.
pub fn class_score(y_true: &[usize], y_pred: &[usize], class: usize) -> Result<ClassScore> {
    check_pair(y_true.len(), y_pred.len())?;
    Ok(class_counts(y_true, y_pred, class).score())
}

/// Precision, recall and F1 combined over the classes by `average`.
/// Classes are `0..k` with `k` one more than the largest label in either
/// input. Never allocates.
pub fn precision_recall_f1(
    y_true: &[usize],
    y_pred: &[usize],
    average: Average,
) -> Result<ClassScore> {
    check_pair(y_true.len(), y_pred.len())?;
    let k = y_true.iter().chain(y_pred).copied().max().unwrap_or(0) + 1;
    match average {
        Average::Binary => {
            if k > 2 {
                return Err(StatError::InvalidParameter(
                    "binary average needs labels 0 and 1 only",
                ));
            }
            Ok(class_counts(y_true, y_pred, 1).score())
        }
        Average::Micro => {
            let mut total = Counts::default();
            for c in 0..k {
                let cc = class_counts(y_true, y_pred, c);
                total.tp += cc.tp;
                total.fp += cc.fp;
                total.fn_ += cc.fn_;
            }
            Ok(total.score())
        }
        Average::Macro | Average::Weighted => {
            let (mut p, mut r, mut f, mut wsum) = (0.0, 0.0, 0.0, 0.0);
            let mut support = 0;
            for c in 0..k {
                let s = class_counts(y_true, y_pred, c).score();
                let w = if average == Average::Macro {
                    1.0
                } else {
                    s.support as f64
                };
                p += w * s.precision;
                r += w * s.recall;
                f += w * s.f1;
                wsum += w;
                support += s.support;
            }
            let inv = if wsum == 0.0 { 0.0 } else { 1.0 / wsum };
            Ok(ClassScore {
                precision: p * inv,
                recall: r * inv,
                f1: f * inv,
                support,
            })
        }
    }
}

/// Precision of class 1 (binary) or averaged as `average`.
pub fn precision(y_true: &[usize], y_pred: &[usize], average: Average) -> Result<f64> {
    precision_recall_f1(y_true, y_pred, average).map(|s| s.precision)
}

/// Recall of class 1 (binary) or averaged as `average`.
pub fn recall(y_true: &[usize], y_pred: &[usize], average: Average) -> Result<f64> {
    precision_recall_f1(y_true, y_pred, average).map(|s| s.recall)
}

/// F1 of class 1 (binary) or averaged as `average`.
pub fn f1(y_true: &[usize], y_pred: &[usize], average: Average) -> Result<f64> {
    precision_recall_f1(y_true, y_pred, average).map(|s| s.f1)
}

/// Mean negative log-likelihood of the true labels under predicted class
/// probabilities (one row per sample, one column per class). Probabilities
/// are clipped to `[ε, 1 − ε]` with `ε = 1e-15`.
pub fn log_loss(y_true: &[usize], proba: &Matrix) -> Result<f64> {
    check_pair(y_true.len(), proba.rows())?;
    check_finite(proba.as_slice())?;
    let eps = 1e-15;
    let mut total = 0.0;
    for (i, &t) in y_true.iter().enumerate() {
        let row = proba.row(i);
        if t >= row.len() {
            return Err(StatError::InvalidParameter(
                "label outside the probability columns",
            ));
        }
        let sum: f64 = row.iter().sum();
        if !(sum > 0.0) {
            return Err(StatError::InvalidParameter(
                "probability rows must have a positive sum",
            ));
        }
        total -= (row[t] / sum).clamp(eps, 1.0 - eps).ln();
    }
    Ok(total / y_true.len() as f64)
}

/// Area under the ROC curve for binary labels and scores (higher score =
/// more likely class 1), with ties counted as half. Allocates one sorted
/// copy of the indices; see [`roc_auc_with`].
pub fn roc_auc(y_true: &[usize], scores: &[f64]) -> Result<f64> {
    let mut scratch = crate::ml::try_vec(y_true.len(), 0usize)?;
    roc_auc_with(y_true, scores, &mut scratch)
}

/// [`roc_auc`] with caller-provided scratch of length `y_true.len()`: no
/// allocation. Runs in `O(n log n)`.
pub fn roc_auc_with(y_true: &[usize], scores: &[f64], scratch: &mut [usize]) -> Result<f64> {
    check_pair(y_true.len(), scores.len())?;
    check_pair(y_true.len(), scratch.len())?;
    check_finite(scores)?;
    if y_true.iter().any(|&t| t > 1) {
        return Err(StatError::InvalidParameter(
            "roc_auc needs binary labels 0 and 1",
        ));
    }
    let pos = y_true.iter().filter(|&&t| t == 1).count();
    let neg = y_true.len() - pos;
    if pos == 0 || neg == 0 {
        return Err(StatError::InvalidParameter(
            "roc_auc needs both classes present",
        ));
    }
    for (i, s) in scratch.iter_mut().enumerate() {
        *s = i;
    }
    scratch.sort_unstable_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    // Mann–Whitney: sum of the (mid-)ranks of the positives.
    let mut rank_sum = 0.0;
    let mut i = 0;
    let n = scratch.len();
    while i < n {
        let mut j = i + 1;
        while j < n && scores[scratch[j]] == scores[scratch[i]] {
            j += 1;
        }
        let mid_rank = (i + j + 1) as f64 / 2.0; // ranks are 1-based
        for &idx in &scratch[i..j] {
            if y_true[idx] == 1 {
                rank_sum += mid_rank;
            }
        }
        i = j;
    }
    let (p, q) = (pos as f64, neg as f64);
    Ok((rank_sum - p * (p + 1.0) / 2.0) / (p * q))
}

// ---------------------------------------------------------------------------
// Regression

fn check_reg(y_true: &[f64], y_pred: &[f64]) -> Result<()> {
    check_pair(y_true.len(), y_pred.len())?;
    check_finite(y_true)?;
    check_finite(y_pred)
}

/// Mean absolute error.
pub fn mae(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check_reg(y_true, y_pred)?;
    let s: f64 = y_true.iter().zip(y_pred).map(|(a, b)| (a - b).abs()).sum();
    Ok(s / y_true.len() as f64)
}

/// Mean squared error.
pub fn mse(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check_reg(y_true, y_pred)?;
    let s: f64 = y_true
        .iter()
        .zip(y_pred)
        .map(|(a, b)| (a - b) * (a - b))
        .sum();
    Ok(s / y_true.len() as f64)
}

/// Root mean squared error.
pub fn rmse(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    mse(y_true, y_pred).map(f64::sqrt)
}

/// The coefficient of determination, `1 − SS_res / SS_tot`. When `y_true`
/// is constant it is 1 for a perfect prediction and 0 otherwise, as in
/// scikit-learn.
pub fn r2(y_true: &[f64], y_pred: &[f64]) -> Result<f64> {
    check_reg(y_true, y_pred)?;
    let n = y_true.len() as f64;
    let mean = y_true.iter().sum::<f64>() / n;
    let (mut ss_res, mut ss_tot) = (0.0, 0.0);
    for (a, b) in y_true.iter().zip(y_pred) {
        ss_res += (a - b) * (a - b);
        ss_tot += (a - mean) * (a - mean);
    }
    Ok(if ss_tot == 0.0 {
        if ss_res == 0.0 {
            1.0
        } else {
            0.0
        }
    } else {
        1.0 - ss_res / ss_tot
    })
}

// ---------------------------------------------------------------------------
// Clustering

/// The number of clusters in `labels` (largest label plus one), checking
/// that between 2 and `n − 1` of them are used, as scikit-learn requires.
fn cluster_count(x: &Matrix, labels: &[usize]) -> Result<usize> {
    check_pair(x.rows(), labels.len())?;
    check_finite(x.as_slice())?;
    let k = labels.iter().copied().max().unwrap_or(0).saturating_add(1);
    let mut used = 0;
    crate::ml::with_scratch(k, false, |seen| {
        for &l in labels {
            if !seen[l] {
                seen[l] = true;
                used += 1;
            }
        }
    })?;
    if used < 2 || used > x.rows() - 1 {
        return Err(StatError::InvalidParameter(
            "need between 2 and n - 1 distinct cluster labels",
        ));
    }
    Ok(k)
}

/// Writes each row's silhouette coefficient `(b − a)/max(a, b)` into
/// `out`, where `a` is the row's mean Euclidean distance to the rest of its
/// cluster and `b` the smallest mean distance to another cluster; rows
/// alone in their cluster score 0 (scikit-learn's `silhouette_samples`).
///
/// Takes `O(n²·d)` time on all cores and allocates nothing for up to 32
/// clusters.
pub fn silhouette_samples_into(x: &Matrix, labels: &[usize], out: &mut [f64]) -> Result<()> {
    let k = cluster_count(x, labels)?;
    check_pair(x.rows(), out.len())?;
    crate::ml::with_scratch(k, 0usize, |sizes| -> Result<()> {
        for &l in labels {
            sizes[l] += 1;
        }
        let sizes = &*sizes;
        let failed = std::sync::atomic::AtomicBool::new(false);
        crate::ml::par::rows(out, 1, x.rows() * x.cols(), |first, block| {
            let r = crate::ml::with_scratch(k, 0.0, |sums| {
                for (j, o) in block.iter_mut().enumerate() {
                    let i = first + j;
                    let own = labels[i];
                    if sizes[own] <= 1 {
                        *o = 0.0;
                        continue;
                    }
                    sums.iter_mut().for_each(|v| *v = 0.0);
                    let row = x.row(i);
                    for (m, &l) in labels.iter().enumerate() {
                        sums[l] += crate::ml::sq_dist(row, x.row(m)).sqrt();
                    }
                    let a = sums[own] / (sizes[own] - 1) as f64;
                    let mut b = f64::INFINITY;
                    for (c, (&s, &size)) in sums.iter().zip(sizes).enumerate() {
                        if c != own && size > 0 {
                            b = b.min(s / size as f64);
                        }
                    }
                    let m = a.max(b);
                    *o = if m > 0.0 { (b - a) / m } else { 0.0 };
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
    })?
}

/// The mean silhouette coefficient of all rows (scikit-learn's
/// `silhouette_score`): near 1 for dense, well separated clusters, near 0
/// for overlapping ones. Allocates the per-row scores.
pub fn silhouette_score(x: &Matrix, labels: &[usize]) -> Result<f64> {
    let mut s = crate::ml::try_vec(x.rows(), 0.0)?;
    silhouette_samples_into(x, labels, &mut s)?;
    Ok(s.iter().sum::<f64>() / s.len() as f64)
}

/// Cluster centroids (`k × d`) and sizes.
fn centroids(x: &Matrix, labels: &[usize], k: usize) -> Result<(Matrix, Vec<f64>)> {
    let d = x.cols();
    let mut c = Matrix::try_zeros(k, d)?;
    let mut size = crate::ml::try_vec(k, 0.0)?;
    for (i, &l) in labels.iter().enumerate() {
        size[l] += 1.0;
        for (a, v) in c.row_mut(l).iter_mut().zip(x.row(i)) {
            *a += v;
        }
    }
    for (l, &s) in size.iter().enumerate() {
        if s > 0.0 {
            c.row_mut(l).iter_mut().for_each(|v| *v /= s);
        }
    }
    Ok((c, size))
}

/// The Calinski–Harabasz index (variance ratio criterion): between-cluster
/// dispersion over within-cluster dispersion, each divided by its degrees
/// of freedom. Higher is better. Allocates `O(k·d)`.
pub fn calinski_harabasz(x: &Matrix, labels: &[usize]) -> Result<f64> {
    let k = cluster_count(x, labels)?;
    let (c, size) = centroids(x, labels, k)?;
    let n = x.rows();
    let mut overall = crate::ml::try_vec(x.cols(), 0.0)?;
    for (l, &s) in size.iter().enumerate() {
        for (o, v) in overall.iter_mut().zip(c.row(l)) {
            *o += s * v;
        }
    }
    overall.iter_mut().for_each(|v| *v /= n as f64);
    let used = size.iter().filter(|&&s| s > 0.0).count();
    let mut between = 0.0;
    for (l, &s) in size.iter().enumerate() {
        if s > 0.0 {
            between += s * crate::ml::sq_dist(c.row(l), &overall);
        }
    }
    let within: f64 = (0..n)
        .map(|i| crate::ml::sq_dist(x.row(i), c.row(labels[i])))
        .sum();
    if within == 0.0 {
        return Ok(1.0);
    }
    Ok(between * (n - used) as f64 / (within * (used - 1) as f64))
}

/// The Davies–Bouldin index: the mean, over clusters, of the worst ratio of
/// summed within-cluster scatter to centroid separation. Lower is better;
/// 0 is the minimum. Allocates `O(k·d)`.
pub fn davies_bouldin(x: &Matrix, labels: &[usize]) -> Result<f64> {
    let k = cluster_count(x, labels)?;
    let (c, size) = centroids(x, labels, k)?;
    let mut scatter = crate::ml::try_vec(k, 0.0)?;
    for (i, &l) in labels.iter().enumerate() {
        scatter[l] += crate::ml::sq_dist(x.row(i), c.row(l)).sqrt();
    }
    for (s, &n) in scatter.iter_mut().zip(&size) {
        if n > 0.0 {
            *s /= n;
        }
    }
    let used: Vec<usize> = (0..k).filter(|&l| size[l] > 0.0).collect();
    let mut total = 0.0;
    for &a in &used {
        let mut worst: f64 = 0.0;
        for &b in &used {
            if a == b {
                continue;
            }
            let sep = crate::ml::sq_dist(c.row(a), c.row(b)).sqrt();
            // Coincident centroids count as infinitely far apart, as in
            // scikit-learn.
            let r = if sep > 0.0 {
                (scatter[a] + scatter[b]) / sep
            } else {
                0.0
            };
            worst = worst.max(r);
        }
        total += worst;
    }
    Ok(total / used.len() as f64)
}
