//! Linear regression with optional L1 and L2 penalties.

use super::{check_finite, check_len, check_predict, check_train, par, try_vec, Predict};
use crate::error::{Result, StatError};
use crate::linalg::{dot, Cholesky, Matrix, Qr};
use crate::ml::saved::{self, Builder, Describe, Restore, OTHER};
use crate::model::Model;

/// Linear regression: ordinary least squares, Ridge, Lasso or Elastic Net,
/// depending on the penalties.
///
/// It minimizes
///
/// ```text
/// 1/(2n) · ‖y − X w − b‖² + l1 · ‖w‖₁ + l2/2 · ‖w‖²
/// ```
///
/// which is scikit-learn's `ElasticNet` objective with `alpha = l1 + l2` and
/// `l1_ratio = l1 / (l1 + l2)`. The intercept `b` is never penalized.
///
/// - `l1 = 0, l2 = 0`: ordinary least squares, by the corrected
///   semi-normal equations: Cholesky on `XᵀX/n`, then refinement steps that
///   recompute residuals from the rows, for QR-level accuracy at the cost
///   of two parallel passes. Ill-conditioned problems (`cond(XᵀX) > 1e8`)
///   switch to Householder QR.
/// - `l1 = 0, l2 > 0`: Ridge, the same way on `XᵀX/n + l2·I`. scikit-learn's
///   `Ridge(alpha=a)` minimizes `‖y − Xw‖² + a‖w‖²`, so it is `l2 = a / n`.
/// - `l1 > 0`: Lasso or Elastic Net, by cyclic coordinate descent with
///   soft-thresholding on the Gram matrix, which allocates nothing per
///   iteration and whose sweeps cost `O(d²)` however many rows there are.
///
/// The penalized fits read the rows once, never copy them, and keep only
/// `O(d²)` memory, so they suit tall data with millions of rows.
///
/// Penalties weigh every coefficient alike, so standardize features of
/// different units first (see [`StandardScaler`](crate::preprocessing::StandardScaler)).
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{LinearRegression, Predict};
///
/// let x = Matrix::from_rows(&[vec![1.0], vec![2.0], vec![3.0], vec![4.0]]).unwrap();
/// let y = [3.0, 5.0, 7.0, 9.0]; // y = 2x + 1
/// let m = LinearRegression::new().fit(&x, &y).unwrap();
/// assert!((m.coefficients[0] - 2.0).abs() < 1e-12);
/// assert!((m.intercept - 1.0).abs() < 1e-12);
/// let p = m.predict(&Matrix::from_rows(&[vec![10.0]]).unwrap()).unwrap();
/// assert!((p[0] - 21.0).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearRegression {
    l1: f64,
    l2: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearRegression {
    /// Ordinary least squares with an intercept.
    pub fn new() -> Self {
        Self {
            l1: 0.0,
            l2: 0.0,
            fit_intercept: true,
            max_iter: 10_000,
            tol: 1e-10,
        }
    }

    /// The L1 (Lasso) penalty strength, `≥ 0`.
    pub fn l1(mut self, l1: f64) -> Self {
        self.l1 = l1;
        self
    }

    /// The L2 (Ridge) penalty strength, `≥ 0`.
    pub fn l2(mut self, l2: f64) -> Self {
        self.l2 = l2;
        self
    }

    /// Whether to fit an intercept (default `true`). Without one the line
    /// passes through the origin.
    pub fn fit_intercept(mut self, yes: bool) -> Self {
        self.fit_intercept = yes;
        self
    }

    /// The most coordinate-descent sweeps (default 10 000). Only used when
    /// `l1 > 0`.
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// Coordinate descent stops once no coefficient moves by more than
    /// `tol` times the largest coefficient in a sweep (default `1e-10`).
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Fits the model to the rows of `x` and the targets `y`.
    pub fn fit(&self, x: &Matrix, y: &[f64]) -> Result<FittedLinearRegression> {
        if !(self.l1 >= 0.0 && self.l1.is_finite()) || !(self.l2 >= 0.0 && self.l2.is_finite()) {
            return Err(StatError::InvalidParameter(
                "penalties must be finite and >= 0",
            ));
        }
        if !(self.tol > 0.0) || self.max_iter == 0 {
            return Err(StatError::InvalidParameter(
                "tol must be > 0 and max_iter >= 1",
            ));
        }
        check_train(x)?;
        check_len(x.rows(), y.len())?;
        check_finite(y)?;
        let (n, d) = x.shape();
        let nf = n as f64;

        // Center the columns and the target so the intercept drops out.
        let mut x_mean = try_vec(d, 0.0)?;
        let mut y_mean = 0.0;
        if self.fit_intercept {
            for i in 0..n {
                for (m, v) in x_mean.iter_mut().zip(x.row(i)) {
                    *m += v;
                }
            }
            x_mean.iter_mut().for_each(|m| *m /= nf);
            y_mean = y.iter().sum::<f64>() / nf;
        }

        if self.l1 == 0.0 && self.l2 == 0.0 && n < d {
            return Err(StatError::NotEnoughData { needed: d, got: n });
        }
        // Every fit starts from the d×d Gram matrix and Xᵀy, built in one
        // parallel streaming pass: memory O(d²) whatever the number of rows.
        let (gram, xty) = centered_gram(x, y, &x_mean, y_mean)?;
        let (coefficients, iterations) = if self.l1 > 0.0 {
            // Coordinate-descent sweeps cost O(d²), not O(n·d).
            self.coordinate_descent(&gram, &xty)?
        } else {
            let mut a = gram;
            for i in 0..d {
                a[(i, i)] += self.l2;
            }
            match least_squares_csne(x, y, &x_mean, y_mean, &a, self.l2)? {
                Some(w) => (w, 0),
                None => {
                    // Too ill-conditioned for the normal equations: fall
                    // back to Householder QR on a centered copy (Ridge
                    // never gets here: its l2 shift keeps `a` well
                    // conditioned unless l2 is tiny, and then QR on the
                    // augmented system would be needed; we report it).
                    if self.l2 > 0.0 {
                        return Err(StatError::SingularMatrix);
                    }
                    let mut xc = x.clone();
                    for i in 0..n {
                        for (v, m) in xc.row_mut(i).iter_mut().zip(&x_mean) {
                            *v -= m;
                        }
                    }
                    let mut yc = try_vec(n, 0.0)?;
                    for (c, v) in yc.iter_mut().zip(y) {
                        *c = v - y_mean;
                    }
                    (Qr::new(&xc)?.solve_least_squares(&yc)?, 0)
                }
            }
        };
        let intercept = if self.fit_intercept {
            y_mean - dot(&coefficients, &x_mean)
        } else {
            0.0
        };
        Ok(FittedLinearRegression {
            coefficients,
            intercept,
            iterations,
        })
    }

    /// Cyclic coordinate descent on the Gram form of the problem:
    /// `ρⱼ = (Xᵀy)ⱼ − (G w)ⱼ + Gⱼⱼ wⱼ`, keeping `G w` up to date as each
    /// coefficient moves. Allocates two length-`d` vectors, then nothing.
    fn coordinate_descent(&self, gram: &Matrix, xty: &[f64]) -> Result<(Vec<f64>, usize)> {
        let d = xty.len();
        let mut w = try_vec(d, 0.0)?;
        let mut gw = try_vec(d, 0.0)?;
        for iter in 1..=self.max_iter {
            let mut max_step: f64 = 0.0;
            let mut max_w: f64 = 0.0;
            for j in 0..d {
                let gjj = gram[(j, j)];
                if gjj == 0.0 {
                    continue;
                }
                let old = w[j];
                let rho = xty[j] - gw[j] + gjj * old;
                let new = soft_threshold(rho, self.l1) / (gjj + self.l2);
                let step = new - old;
                if step != 0.0 {
                    // G is symmetric, so its row j is its column j.
                    for (g, gk) in gw.iter_mut().zip(gram.row(j)) {
                        *g += step * gk;
                    }
                    w[j] = new;
                }
                max_step = max_step.max(step.abs());
                max_w = max_w.max(new.abs());
            }
            if max_step <= self.tol * max_w || max_w == 0.0 {
                return Ok((w, iter));
            }
        }
        Err(StatError::NoConvergence {
            algorithm: "coordinate descent",
            iterations: self.max_iter,
        })
    }
}

/// Least squares (or Ridge, when `a` already holds `G + l2·I`) by the
/// corrected semi-normal equations: a Cholesky solve of `a w = Xᵀy/n`,
/// then refinement steps that recompute the residuals from the rows
/// themselves, which restores the accuracy QR would give. Returns `None`
/// when `a` is too ill-conditioned for this to be safe, so the caller can
/// use QR instead.
fn least_squares_csne(
    x: &Matrix,
    y: &[f64],
    x_mean: &[f64],
    y_mean: f64,
    a: &Matrix,
    l2: f64,
) -> Result<Option<Vec<f64>>> {
    let d = a.rows();
    let Ok(chol) = Cholesky::new(a) else {
        return Ok(None);
    };
    let diag = chol.l().diag();
    let (lo, hi) = diag.iter().fold((f64::INFINITY, 0.0_f64), |(lo, hi), v| {
        (lo.min(*v), hi.max(*v))
    });
    // (max/min of L's diagonal)² bounds cond(a) from below; beyond 1e8 the
    // squared conditioning of the normal equations would cost digits.
    if !(lo > 0.0) || (hi / lo) * (hi / lo) > 1e8 {
        return Ok(None);
    }
    let (n, _) = x.shape();
    let mut w = try_vec(d, 0.0)?;
    let mut correlation = try_vec(d, 0.0)?;
    let count = par::block_count(n, d);
    let mut states = Vec::new();
    states
        .try_reserve_exact(count)
        .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
    for _ in 0..count {
        states.push(try_vec(d, 0.0)?);
    }
    for _ in 0..4 {
        // c = Xcᵀ (yc − Xc w) / n − l2·w: the residual of the (possibly
        // ridge-shifted) normal equations, computed from the rows.
        par::blocks(&mut states, n, 2 * d, |range, acc| {
            acc.iter_mut().for_each(|v| *v = 0.0);
            for i in range {
                let row = x.row(i);
                let mut pred = 0.0;
                for ((v, m), wj) in row.iter().zip(x_mean).zip(&w) {
                    pred += (v - m) * wj;
                }
                let r = (y[i] - y_mean) - pred;
                for ((c, v), m) in acc.iter_mut().zip(row).zip(x_mean) {
                    *c += (v - m) * r;
                }
            }
        });
        correlation.iter_mut().for_each(|c| *c = 0.0);
        for acc in &states {
            for (c, v) in correlation.iter_mut().zip(acc) {
                *c += v;
            }
        }
        let inv = 1.0 / n as f64;
        correlation.iter_mut().for_each(|c| *c *= inv);
        for (c, wj) in correlation.iter_mut().zip(&w) {
            *c -= l2 * wj;
        }
        let delta = chol.solve(&correlation)?;
        let mut max_delta: f64 = 0.0;
        let mut max_w: f64 = 0.0;
        for (wj, dj) in w.iter_mut().zip(&delta) {
            *wj += dj;
            max_delta = max_delta.max(dj.abs());
            max_w = max_w.max(wj.abs());
        }
        if max_delta <= 1e-15 * max_w {
            break;
        }
    }
    Ok(Some(w))
}

/// `G = Xcᵀ Xc / n` and `Xcᵀ yc / n` for the centered data, in one pass over
/// the rows without copying them.
fn centered_gram(x: &Matrix, y: &[f64], x_mean: &[f64], y_mean: f64) -> Result<(Matrix, Vec<f64>)> {
    let (n, d) = x.shape();
    // One (upper-triangle Gram, Xᵀy, centered-row scratch) per block of
    // rows, summed in block order: parallel and deterministic.
    let state_len = d.saturating_mul(d).saturating_add(2 * d);
    let count = par::block_count(n, state_len);
    let mut states = Vec::new();
    states
        .try_reserve_exact(count)
        .map_err(|_| StatError::InvalidParameter("allocation too large"))?;
    for _ in 0..count {
        states.push((Matrix::try_zeros(d, d)?, try_vec(d, 0.0)?, try_vec(d, 0.0)?));
    }
    par::blocks(
        &mut states,
        n,
        d * d / 2 + d,
        |range, (g, xty, centered)| {
            for i in range {
                for ((c, v), m) in centered.iter_mut().zip(x.row(i)).zip(x_mean) {
                    *c = v - m;
                }
                let yc = y[i] - y_mean;
                for a in 0..d {
                    let ca = centered[a];
                    xty[a] += ca * yc;
                    if ca == 0.0 {
                        continue;
                    }
                    let row = &mut g.row_mut(a)[a..];
                    for (gab, cb) in row.iter_mut().zip(&centered[a..]) {
                        *gab += ca * cb;
                    }
                }
            }
        },
    );
    let mut blocks = states.into_iter();
    let (mut g, mut xty, _) = blocks.next().ok_or(StatError::EmptyInput)?;
    for (gb, xb, _) in blocks {
        for a in 0..d {
            xty[a] += xb[a];
            for (t, v) in g.row_mut(a)[a..].iter_mut().zip(&gb.row(a)[a..]) {
                *t += v;
            }
        }
    }
    let inv = 1.0 / n as f64;
    for a in 0..d {
        for b in a..d {
            let v = g[(a, b)] * inv;
            g[(a, b)] = v;
            g[(b, a)] = v;
        }
        xty[a] *= inv;
    }
    Ok((g, xty))
}

#[inline]
pub(crate) fn soft_threshold(v: f64, t: f64) -> f64 {
    if v > t {
        v - t
    } else if v < -t {
        v + t
    } else {
        0.0
    }
}

/// A fitted [`LinearRegression`]: `ŷ = x·w + b`.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedLinearRegression {
    /// One coefficient per feature, `w`.
    pub coefficients: Vec<f64>,
    /// The intercept, `b` (0 when fitted without one).
    pub intercept: f64,
    /// Coordinate-descent sweeps used (0 for the closed-form fits).
    pub iterations: usize,
}

impl FittedLinearRegression {
    /// The model whose coefficients and intercept are the weighted means
    /// of `models`' (alike when `weights` is `None`; they need not sum to
    /// 1): how linear models fit on separate shares of the rows, as on
    /// several machines, become one. The models must have the same
    /// features.
    pub fn merge(models: &[&Self], weights: Option<&[f64]>) -> Result<Self> {
        let w = super::tree::merge_weights(models.len(), weights)?;
        let d = models[0].coefficients.len();
        let mut coefficients = try_vec(d, 0.0)?;
        let mut intercept = 0.0;
        for (m, &wi) in models.iter().zip(&w) {
            check_len(d, m.coefficients.len())?;
            for (c, v) in coefficients.iter_mut().zip(&m.coefficients) {
                *c += wi * v;
            }
            intercept += wi * m.intercept;
        }
        Ok(Self {
            coefficients,
            intercept,
            iterations: models.iter().map(|m| m.iterations).max().unwrap_or(0),
        })
    }

    /// The prediction for one row. Never allocates.
    pub fn predict_one(&self, row: &[f64]) -> Result<f64> {
        check_len(self.coefficients.len(), row.len())?;
        check_finite(row)?;
        Ok(dot(&self.coefficients, row) + self.intercept)
    }
}

impl Describe for FittedLinearRegression {
    fn describe(&self, b: &mut Builder) -> Result<()> {
        let w = Matrix::from_vec(1, self.coefficients.len(), self.coefficients.clone())?;
        let y = saved::linear(b, &w, &[self.intercept], "identity")?;
        b.output("output", y)
    }
}

impl Restore for FittedLinearRegression {
    fn restore(model: &Model) -> Result<Self> {
        let (w, bias, classes) = saved::read_linear(model)?;
        match bias.as_slice() {
            &[intercept] if classes == 0 => Ok(Self {
                coefficients: w.as_slice().to_vec(),
                intercept,
                iterations: 0,
            }),
            _ => Err(OTHER),
        }
    }
}

impl Predict for FittedLinearRegression {
    type Output = f64;

    fn predict_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.coefficients.len())?;
        check_len(x.rows(), out.len())?;
        par::rows(out, 1, x.cols(), |first, block| {
            for (j, o) in block.iter_mut().enumerate() {
                *o = dot(&self.coefficients, x.row(first + j)) + self.intercept;
            }
        });
        Ok(())
    }
}
