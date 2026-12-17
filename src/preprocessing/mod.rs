//! Preparing tables for models: scalers, train/test splits and
//! cross-validation folds, as in scikit-learn's `preprocessing` and
//! `model_selection`.
//!
//! Splits and folds work on row *indices*, so no rows are copied; use
//! [`take_rows`] (or [`take_rows_into`], which reuses a buffer) when a
//! model needs the rows themselves.

use crate::error::{Result, StatError};
use crate::linalg::Matrix;
use crate::ml::{check_out, check_predict, check_train, try_vec, Transform};
use crate::random::Rng;

/// Standardizes each column to mean 0 and standard deviation 1
/// (population form), like scikit-learn's `StandardScaler`. A constant
/// column keeps scale 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StandardScaler {
    with_mean: bool,
    with_std: bool,
}

impl Default for StandardScaler {
    fn default() -> Self {
        Self::new()
    }
}

impl StandardScaler {
    /// Centers and scales.
    pub fn new() -> Self {
        Self {
            with_mean: true,
            with_std: true,
        }
    }

    /// Whether to subtract the mean (default `true`).
    pub fn with_mean(mut self, yes: bool) -> Self {
        self.with_mean = yes;
        self
    }

    /// Whether to divide by the standard deviation (default `true`).
    pub fn with_std(mut self, yes: bool) -> Self {
        self.with_std = yes;
        self
    }

    /// Learns each column's mean and standard deviation in one pass
    /// (Welford's updates).
    pub fn fit(&self, x: &Matrix) -> Result<FittedStandardScaler> {
        check_train(x)?;
        let d = x.cols();
        let mut mean = try_vec(d, 0.0)?;
        let mut m2 = try_vec(d, 0.0)?;
        for i in 0..x.rows() {
            let n = (i + 1) as f64;
            for ((m, s), v) in mean.iter_mut().zip(m2.iter_mut()).zip(x.row(i)) {
                let delta = v - *m;
                *m += delta / n;
                *s += delta * (v - *m);
            }
        }
        let n = x.rows() as f64;
        let scale = m2
            .iter()
            .map(|s| {
                let sd = (s / n).sqrt();
                if sd > 0.0 && self.with_std {
                    sd
                } else {
                    1.0
                }
            })
            .collect();
        if !self.with_mean {
            mean.iter_mut().for_each(|m| *m = 0.0);
        }
        Ok(FittedStandardScaler { mean, scale })
    }
}

/// A fitted [`StandardScaler`]: `(x − mean) / scale`.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedStandardScaler {
    /// Subtracted from each column (0 when fitted without centering).
    pub mean: Vec<f64>,
    /// Each column is divided by this (1 for constant columns).
    pub scale: Vec<f64>,
}

impl FittedStandardScaler {
    /// Scales `x` in place. Never allocates.
    pub fn transform_in_place(&self, x: &mut Matrix) -> Result<()> {
        check_predict(x, self.mean.len())?;
        for i in 0..x.rows() {
            for ((v, m), s) in x.row_mut(i).iter_mut().zip(&self.mean).zip(&self.scale) {
                *v = (*v - m) / s;
            }
        }
        Ok(())
    }

    /// Undoes [`transform_in_place`](Self::transform_in_place). Never allocates.
    pub fn inverse_transform_in_place(&self, x: &mut Matrix) -> Result<()> {
        check_predict(x, self.mean.len())?;
        for i in 0..x.rows() {
            for ((v, m), s) in x.row_mut(i).iter_mut().zip(&self.mean).zip(&self.scale) {
                *v = *v * s + m;
            }
        }
        Ok(())
    }
}

impl Transform for FittedStandardScaler {
    fn output_cols(&self) -> usize {
        self.mean.len()
    }

    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.mean.len())?;
        check_out(out, x.rows(), self.mean.len())?;
        out.as_mut_slice().copy_from_slice(x.as_slice());
        self.transform_in_place(out)
    }
}

/// Rescales each column to `[0, 1]` from its training minimum and maximum,
/// like scikit-learn's `MinMaxScaler`. A constant column maps to 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MinMaxScaler;

impl MinMaxScaler {
    /// A new scaler.
    pub fn new() -> Self {
        Self
    }

    /// Learns each column's minimum and range.
    pub fn fit(&self, x: &Matrix) -> Result<FittedMinMaxScaler> {
        check_train(x)?;
        let mut min = x.row(0).to_vec();
        let mut max = min.clone();
        for i in 1..x.rows() {
            for ((lo, hi), v) in min.iter_mut().zip(max.iter_mut()).zip(x.row(i)) {
                *lo = lo.min(*v);
                *hi = hi.max(*v);
            }
        }
        let scale = min
            .iter()
            .zip(&max)
            .map(|(lo, hi)| if hi > lo { 1.0 / (hi - lo) } else { 0.0 })
            .collect();
        Ok(FittedMinMaxScaler { min, scale })
    }
}

/// A fitted [`MinMaxScaler`]: `(x − min) · scale`.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedMinMaxScaler {
    /// Each column's training minimum.
    pub min: Vec<f64>,
    /// `1 / (max − min)`, or 0 for a constant column.
    pub scale: Vec<f64>,
}

impl FittedMinMaxScaler {
    /// Scales `x` in place. Never allocates.
    pub fn transform_in_place(&self, x: &mut Matrix) -> Result<()> {
        check_predict(x, self.min.len())?;
        for i in 0..x.rows() {
            for ((v, m), s) in x.row_mut(i).iter_mut().zip(&self.min).zip(&self.scale) {
                *v = (*v - m) * s;
            }
        }
        Ok(())
    }
}

impl Transform for FittedMinMaxScaler {
    fn output_cols(&self) -> usize {
        self.min.len()
    }

    fn transform_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.min.len())?;
        check_out(out, x.rows(), self.min.len())?;
        out.as_mut_slice().copy_from_slice(x.as_slice());
        self.transform_in_place(out)
    }
}

// ---------------------------------------------------------------------------
// Splitting

/// Shuffled row indices split into `(train, test)`, with
/// `⌈test_fraction · n⌉` test rows (at least one of each when `n ≥ 2`).
pub fn train_test_split(
    n: usize,
    test_fraction: f64,
    rng: &mut Rng,
) -> Result<(Vec<usize>, Vec<usize>)> {
    if !(test_fraction > 0.0 && test_fraction < 1.0) {
        return Err(StatError::InvalidParameter(
            "test_fraction must be in (0, 1)",
        ));
    }
    if n < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: n });
    }
    let test = ((test_fraction * n as f64).ceil() as usize).clamp(1, n - 1);
    let mut idx = rng.permutation(n);
    let train = idx.split_off(test);
    Ok((train, idx))
}

/// `k` cross-validation folds over `n` rows as `(train, test)` index
/// pairs. Each row is in exactly one test fold; fold sizes differ by at
/// most one. Rows are shuffled first when `rng` is given.
pub fn k_fold(n: usize, k: usize, rng: Option<&mut Rng>) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    if k < 2 {
        return Err(StatError::InvalidParameter("k must be >= 2"));
    }
    if n < k {
        return Err(StatError::NotEnoughData { needed: k, got: n });
    }
    let order = match rng {
        Some(r) => r.permutation(n),
        None => (0..n).collect(),
    };
    let mut folds = Vec::with_capacity(k);
    let (base, extra) = (n / k, n % k);
    let mut start = 0;
    for f in 0..k {
        let size = base + usize::from(f < extra);
        let test = order[start..start + size].to_vec();
        let mut train = Vec::with_capacity(n - size);
        train.extend_from_slice(&order[..start]);
        train.extend_from_slice(&order[start + size..]);
        folds.push((train, test));
        start += size;
    }
    Ok(folds)
}

/// Like [`k_fold`], but each fold keeps every class's share of rows: the
/// rows of each class are dealt round-robin across the folds.
pub fn stratified_k_fold(
    y: &[usize],
    k: usize,
    rng: Option<&mut Rng>,
) -> Result<Vec<(Vec<usize>, Vec<usize>)>> {
    let n = y.len();
    if k < 2 {
        return Err(StatError::InvalidParameter("k must be >= 2"));
    }
    if n < k {
        return Err(StatError::NotEnoughData { needed: k, got: n });
    }
    let mut order: Vec<usize> = match rng {
        Some(r) => r.permutation(n),
        None => (0..n).collect(),
    };
    // Stable sort by class keeps the (shuffled) order within each class.
    order.sort_by_key(|&i| y[i]);
    let mut fold_of = try_vec(n, 0usize)?;
    for (pos, &i) in order.iter().enumerate() {
        fold_of[i] = pos % k;
    }
    let mut folds: Vec<(Vec<usize>, Vec<usize>)> =
        (0..k).map(|_| (Vec::new(), Vec::new())).collect();
    for &i in &order {
        let f = fold_of[i];
        for (g, fold) in folds.iter_mut().enumerate() {
            if g == f {
                fold.1.push(i);
            } else {
                fold.0.push(i);
            }
        }
    }
    Ok(folds)
}

/// The rows of `x` at `indices`, in that order.
pub fn take_rows(x: &Matrix, indices: &[usize]) -> Result<Matrix> {
    let mut out = Matrix::try_zeros(indices.len(), x.cols())?;
    take_rows_into(x, indices, &mut out)?;
    Ok(out)
}

/// Copies the rows of `x` at `indices` into `out` (`indices.len() ×
/// x.cols()`). Never allocates.
pub fn take_rows_into(x: &Matrix, indices: &[usize], out: &mut Matrix) -> Result<()> {
    check_out(out, indices.len(), x.cols())?;
    for (r, &i) in indices.iter().enumerate() {
        if i >= x.rows() {
            return Err(StatError::InvalidParameter("row index out of range"));
        }
        out.row_mut(r).copy_from_slice(x.row(i));
    }
    Ok(())
}

/// The entries of `values` at `indices`, in that order.
pub fn take<T: Copy>(values: &[T], indices: &[usize]) -> Result<Vec<T>> {
    let mut out = Vec::with_capacity(indices.len());
    for &i in indices {
        out.push(
            *values
                .get(i)
                .ok_or(StatError::InvalidParameter("index out of range"))?,
        );
    }
    Ok(out)
}
