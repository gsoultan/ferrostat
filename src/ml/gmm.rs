//! Gaussian mixture models fitted by expectation–maximization.

use super::{
    argmax, check_len, check_out, check_predict, check_train, par, try_vec, with_scratch, KMeans,
    Predict, PredictProba,
};
use crate::error::{Result, StatError};
use crate::linalg::{Cholesky, Matrix};
use crate::random::Rng;
use std::sync::atomic::{AtomicBool, Ordering};

const LN_2PI: f64 = 1.837_877_066_409_345_5;

/// The shape of each component's covariance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CovarianceType {
    /// Each component has its own full covariance matrix (the default).
    #[default]
    Full,
    /// All components share one full covariance matrix.
    Tied,
    /// Each component has its own diagonal covariance.
    Diag,
    /// Each component has a single variance.
    Spherical,
}

/// A Gaussian mixture model, like scikit-learn's `GaussianMixture`: `k`
/// weighted normal components fitted by EM, started from a k-means
/// clustering. `reg_covar` is added to every variance, which keeps the
/// covariances positive definite.
///
/// EM stops when the mean log-likelihood changes by less than `tol`, or
/// after `max_iter` iterations ([`FittedGaussianMixture::converged`] tells
/// which). Each iteration is `O(n·k·d²)` for full covariances and
/// `O(n·k·d)` for diagonal ones, runs on all cores, and allocates nothing.
///
/// ```
/// use ferrostat::linalg::Matrix;
/// use ferrostat::ml::{GaussianMixture, Predict};
/// use ferrostat::random::Rng;
///
/// let x = Matrix::from_rows(&[
///     vec![0.0, 0.1], vec![0.2, -0.1], vec![-0.1, 0.0], vec![0.1, 0.2],
///     vec![5.0, 5.1], vec![5.2, 4.9], vec![4.9, 5.0], vec![5.1, 5.2],
/// ]).unwrap();
/// let m = GaussianMixture::new(2).fit(&x, &mut Rng::seed_from_u64(0)).unwrap();
/// let labels = m.predict(&x).unwrap();
/// assert!(labels[..4].iter().all(|&l| l == labels[0]));
/// assert!(labels[4..].iter().all(|&l| l == labels[4] && l != labels[0]));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianMixture {
    k: usize,
    cov: CovarianceType,
    max_iter: usize,
    tol: f64,
    reg_covar: f64,
    n_init: usize,
}

impl GaussianMixture {
    /// `k` components with full covariances, `tol = 1e-3`, at most 100
    /// iterations, `reg_covar = 1e-6`.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            cov: CovarianceType::Full,
            max_iter: 100,
            tol: 1e-3,
            reg_covar: 1e-6,
            n_init: 1,
        }
    }

    /// The covariance shape.
    pub fn covariance_type(mut self, c: CovarianceType) -> Self {
        self.cov = c;
        self
    }

    /// The most EM iterations per run.
    pub fn max_iter(mut self, n: usize) -> Self {
        self.max_iter = n;
        self
    }

    /// Convergence threshold on the change of the mean log-likelihood.
    pub fn tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    /// Added to every variance (default `1e-6`).
    pub fn reg_covar(mut self, r: f64) -> Self {
        self.reg_covar = r;
        self
    }

    /// Runs this many initializations and keeps the best likelihood.
    pub fn n_init(mut self, n: usize) -> Self {
        self.n_init = n;
        self
    }

    /// Fits the mixture to the rows of `x`.
    pub fn fit(&self, x: &Matrix, rng: &mut Rng) -> Result<FittedGaussianMixture> {
        if self.k == 0 || self.n_init == 0 || self.max_iter == 0 {
            return Err(StatError::InvalidParameter(
                "k, n_init and max_iter must be >= 1",
            ));
        }
        if !(self.tol >= 0.0 && self.tol.is_finite())
            || !(self.reg_covar >= 0.0 && self.reg_covar.is_finite())
        {
            return Err(StatError::InvalidParameter(
                "tol and reg_covar must be finite and >= 0",
            ));
        }
        check_train(x)?;
        let (n, d) = x.shape();
        if n < self.k {
            return Err(StatError::NotEnoughData {
                needed: self.k,
                got: n,
            });
        }
        let k = self.k;
        let mut resp = Matrix::try_zeros(n, k + 1)?;
        let mut best: Option<FittedGaussianMixture> = None;
        for _ in 0..self.n_init {
            let km = KMeans::new(k).fit(x, rng)?;
            let mut labels = try_vec(n, 0usize)?;
            km.predict_into(x, &mut labels)?;
            resp.as_mut_slice().iter_mut().for_each(|v| *v = 0.0);
            for (i, &l) in labels.iter().enumerate() {
                resp[(i, l)] = 1.0;
            }
            let mut m = FittedGaussianMixture {
                weights: try_vec(k, 0.0)?,
                means: Matrix::try_zeros(k, d)?,
                chol: try_vec(chol_len(self.cov, k, d), 0.0)?,
                log_det: try_vec(k, 0.0)?,
                cov: self.cov,
                d,
                converged: false,
                n_iter: 0,
                lower_bound: f64::NEG_INFINITY,
            };
            m.m_step(x, &resp, self.reg_covar)?;
            let mut prev = f64::NEG_INFINITY;
            for it in 1..=self.max_iter {
                let lb = m.e_step(x, &mut resp)?;
                m.m_step(x, &resp, self.reg_covar)?;
                m.n_iter = it;
                m.lower_bound = lb;
                if (lb - prev).abs() < self.tol {
                    m.converged = true;
                    break;
                }
                prev = lb;
            }
            // The bound of the final parameters.
            m.lower_bound = m.e_step(x, &mut resp)?;
            if best.as_ref().is_none_or(|b| m.lower_bound > b.lower_bound) {
                best = Some(m);
            }
        }
        best.ok_or(StatError::InvalidParameter("no initialization ran"))
    }
}

fn chol_len(cov: CovarianceType, k: usize, d: usize) -> usize {
    match cov {
        CovarianceType::Full => k * d * d,
        CovarianceType::Tied => d * d,
        CovarianceType::Diag => k * d,
        CovarianceType::Spherical => k,
    }
}

/// A fitted [`GaussianMixture`].
#[derive(Debug, Clone, PartialEq)]
pub struct FittedGaussianMixture {
    weights: Vec<f64>,
    means: Matrix,
    /// Cholesky factors (full, tied) or standard deviations (diag,
    /// spherical).
    chol: Vec<f64>,
    /// `ln det L` per component (half the log-determinant of Σ).
    log_det: Vec<f64>,
    cov: CovarianceType,
    d: usize,
    converged: bool,
    n_iter: usize,
    lower_bound: f64,
}

impl FittedGaussianMixture {
    /// The mixing weights, summing to 1.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The component means, one per row.
    pub fn means(&self) -> &Matrix {
        &self.means
    }

    /// Component `c`'s covariance matrix (for every covariance type).
    pub fn covariance(&self, c: usize) -> Result<Matrix> {
        let (k, d) = self.means.shape();
        if c >= k {
            return Err(StatError::InvalidParameter("component index out of range"));
        }
        let mut s = Matrix::try_zeros(d, d)?;
        match self.cov {
            CovarianceType::Full | CovarianceType::Tied => {
                let base = if self.cov == CovarianceType::Full {
                    c * d * d
                } else {
                    0
                };
                let l = &self.chol[base..base + d * d];
                for a in 0..d {
                    for b in 0..=a {
                        let v: f64 = (0..=b).map(|t| l[a * d + t] * l[b * d + t]).sum();
                        s[(a, b)] = v;
                        s[(b, a)] = v;
                    }
                }
            }
            CovarianceType::Diag => {
                for a in 0..d {
                    s[(a, a)] = self.chol[c * d + a] * self.chol[c * d + a];
                }
            }
            CovarianceType::Spherical => {
                for a in 0..d {
                    s[(a, a)] = self.chol[c] * self.chol[c];
                }
            }
        }
        Ok(s)
    }

    /// Whether EM converged before `max_iter`.
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// EM iterations run (in the best initialization).
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// The mean log-likelihood of the training rows.
    pub fn lower_bound(&self) -> f64 {
        self.lower_bound
    }

    fn n_parameters(&self) -> usize {
        let (k, d) = self.means.shape();
        let cov = match self.cov {
            CovarianceType::Full => k * d * (d + 1) / 2,
            CovarianceType::Tied => d * (d + 1) / 2,
            CovarianceType::Diag => k * d,
            CovarianceType::Spherical => k,
        };
        cov + k * d + k - 1
    }

    /// The Bayesian information criterion on `x` (lower is better).
    pub fn bic(&self, x: &Matrix) -> Result<f64> {
        let n = x.rows() as f64;
        Ok(-2.0 * self.score(x)? * n + self.n_parameters() as f64 * n.ln())
    }

    /// The Akaike information criterion on `x` (lower is better).
    pub fn aic(&self, x: &Matrix) -> Result<f64> {
        Ok(-2.0 * self.score(x)? * x.rows() as f64 + 2.0 * self.n_parameters() as f64)
    }

    /// The mean log-density of the rows of `x`.
    pub fn score(&self, x: &Matrix) -> Result<f64> {
        let mut s = try_vec(x.rows(), 0.0)?;
        self.score_samples_into(x, &mut s)?;
        Ok(s.iter().sum::<f64>() / x.rows().max(1) as f64)
    }

    /// Writes the log-density of each row of `x` into `out`. Never
    /// allocates for up to 64 components and 64 features.
    pub fn score_samples_into(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_predict(x, self.d)?;
        check_len(x.rows(), out.len())?;
        let k = self.weights.len();
        let failed = AtomicBool::new(false);
        par::rows(out, 1, k * self.d * self.d, |first, block| {
            let r = with_scratch(k + self.d, 0.0, |buf| {
                let (lp, z) = buf.split_at_mut(k);
                for (j, o) in block.iter_mut().enumerate() {
                    *o = self.log_joint(x.row(first + j), lp, z);
                }
            });
            if r.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }

    /// Fills `lp` with `ln wₖ + ln N(x | μₖ, Σₖ)` and returns their
    /// log-sum-exp (the log-density). `z` is scratch of `d` values.
    #[inline]
    fn log_joint(&self, row: &[f64], lp: &mut [f64], z: &mut [f64]) -> f64 {
        let d = self.d;
        for (c, out) in lp.iter_mut().enumerate() {
            let mu = self.means.row(c);
            let q = match self.cov {
                CovarianceType::Full | CovarianceType::Tied => {
                    let base = if self.cov == CovarianceType::Full {
                        c * d * d
                    } else {
                        0
                    };
                    let l = &self.chol[base..base + d * d];
                    // Forward substitution: L z = x − μ.
                    let mut q = 0.0;
                    for a in 0..d {
                        let mut s = row[a] - mu[a];
                        for t in 0..a {
                            s -= l[a * d + t] * z[t];
                        }
                        z[a] = s / l[a * d + a];
                        q += z[a] * z[a];
                    }
                    q
                }
                CovarianceType::Diag => {
                    let sd = &self.chol[c * d..(c + 1) * d];
                    row.iter()
                        .zip(mu)
                        .zip(sd)
                        .map(|((v, m), s)| {
                            let t = (v - m) / s;
                            t * t
                        })
                        .sum()
                }
                CovarianceType::Spherical => {
                    let s = self.chol[c];
                    super::sq_dist(row, mu) / (s * s)
                }
            };
            *out = self.weights[c].ln() - 0.5 * (d as f64 * LN_2PI + q) - self.log_det[c];
        }
        let max = lp.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max == f64::NEG_INFINITY {
            return max;
        }
        max + lp.iter().map(|v| (v - max).exp()).sum::<f64>().ln()
    }

    /// Responsibilities into the first `k` columns of `resp`; returns the
    /// mean log-likelihood.
    fn e_step(&self, x: &Matrix, resp: &mut Matrix) -> Result<f64> {
        let k = self.weights.len();
        let failed = AtomicBool::new(false);
        par::rows(
            resp.as_mut_slice(),
            k + 1,
            k * self.d * self.d,
            |first, block| {
                let r = with_scratch(self.d, 0.0, |z| {
                    for (j, row) in block.chunks_exact_mut(k + 1).enumerate() {
                        let (lp, lse) = row.split_at_mut(k);
                        let l = self.log_joint(x.row(first + j), lp, z);
                        lse[0] = l;
                        lp.iter_mut().for_each(|v| *v = (*v - l).exp());
                    }
                });
                if r.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
            },
        );
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        let n = x.rows();
        let total: f64 = (0..n).map(|i| resp[(i, k)]).sum();
        let lb = total / n as f64;
        if !lb.is_finite() {
            return Err(StatError::InvalidParameter(
                "likelihood is not finite; raise reg_covar",
            ));
        }
        Ok(lb)
    }

    /// Weights, means and covariances from the responsibilities.
    fn m_step(&mut self, x: &Matrix, resp: &Matrix, reg: f64) -> Result<()> {
        let (n, d) = x.shape();
        let k = self.weights.len();
        let w = k + 1;
        // Pass 1: Σ r and Σ r x per component.
        let count = par::block_count(n, k * (d + 1));
        let mut states = Vec::with_capacity(count);
        for _ in 0..count {
            states.push(try_vec(k * (d + 1), 0.0)?);
        }
        par::blocks(&mut states, n, k * d, |range, s| {
            for i in range {
                let row = x.row(i);
                for c in 0..k {
                    let r = resp.as_slice()[i * w + c];
                    if r == 0.0 {
                        continue;
                    }
                    s[c] += r;
                    for (a, v) in s[k + c * d..k + (c + 1) * d].iter_mut().zip(row) {
                        *a += r * v;
                    }
                }
            }
        });
        let mut nk = try_vec(k, 0.0)?;
        let mut sums = try_vec(k * d, 0.0)?;
        for s in &states {
            for (a, v) in nk.iter_mut().zip(&s[..k]) {
                *a += v;
            }
            for (a, v) in sums.iter_mut().zip(&s[k..]) {
                *a += v;
            }
        }
        // scikit-learn's guard against empty components.
        nk.iter_mut().for_each(|v| *v += 10.0 * f64::EPSILON);
        for c in 0..k {
            self.weights[c] = nk[c] / n as f64;
            for a in 0..d {
                self.means[(c, a)] = sums[c * d + a] / nk[c];
            }
        }
        // Pass 2: scatter around the new means.
        let per = match self.cov {
            CovarianceType::Full => k * d * d,
            CovarianceType::Tied => d * d,
            CovarianceType::Diag | CovarianceType::Spherical => k * d,
        };
        let count = par::block_count(n, per + d);
        let mut states = Vec::with_capacity(count);
        for _ in 0..count {
            states.push(try_vec(per + d, 0.0)?);
        }
        let (means, cov) = (&self.means, self.cov);
        par::blocks(&mut states, n, k * d * d, |range, s| {
            let (acc, dev) = s.split_at_mut(per);
            for i in range {
                let row = x.row(i);
                for c in 0..k {
                    let r = resp.as_slice()[i * w + c];
                    if r == 0.0 {
                        continue;
                    }
                    for ((e, v), m) in dev.iter_mut().zip(row).zip(means.row(c)) {
                        *e = v - m;
                    }
                    match cov {
                        CovarianceType::Full | CovarianceType::Tied => {
                            let base = if cov == CovarianceType::Full {
                                c * d * d
                            } else {
                                0
                            };
                            for a in 0..d {
                                let ra = r * dev[a];
                                for (t, e) in acc[base + a * d..base + a * d + a + 1]
                                    .iter_mut()
                                    .zip(&dev[..=a])
                                {
                                    *t += ra * e;
                                }
                            }
                        }
                        CovarianceType::Diag | CovarianceType::Spherical => {
                            for (t, e) in acc[c * d..(c + 1) * d].iter_mut().zip(dev.iter()) {
                                *t += r * e * e;
                            }
                        }
                    }
                }
            }
        });
        let mut acc = try_vec(per, 0.0)?;
        for s in &states {
            for (a, v) in acc.iter_mut().zip(&s[..per]) {
                *a += v;
            }
        }
        match cov {
            CovarianceType::Full | CovarianceType::Tied => {
                let comps = if cov == CovarianceType::Full { k } else { 1 };
                let mut m = Matrix::try_zeros(d, d)?;
                for c in 0..comps {
                    let div = if cov == CovarianceType::Full {
                        nk[c]
                    } else {
                        n as f64
                    };
                    let base = c * d * d;
                    for a in 0..d {
                        for b in 0..=a {
                            let v = acc[base + a * d + b] / div;
                            m[(a, b)] = v;
                            m[(b, a)] = v;
                        }
                        m[(a, a)] += reg;
                    }
                    let ch = Cholesky::new(&m).map_err(|_| {
                        StatError::InvalidParameter(
                            "a component covariance is not positive definite; raise reg_covar",
                        )
                    })?;
                    let l = ch.l();
                    let mut ld = 0.0;
                    for a in 0..d {
                        for b in 0..d {
                            self.chol[base + a * d + b] = if b <= a { l[(a, b)] } else { 0.0 };
                        }
                        ld += l[(a, a)].ln();
                    }
                    if cov == CovarianceType::Full {
                        self.log_det[c] = ld;
                    } else {
                        self.log_det.iter_mut().for_each(|v| *v = ld);
                    }
                }
            }
            CovarianceType::Diag => {
                for c in 0..k {
                    let mut ld = 0.0;
                    for a in 0..d {
                        let var = acc[c * d + a] / nk[c] + reg;
                        if !(var > 0.0) {
                            return Err(StatError::InvalidParameter(
                                "a component variance is zero; raise reg_covar",
                            ));
                        }
                        let sd = var.sqrt();
                        self.chol[c * d + a] = sd;
                        ld += sd.ln();
                    }
                    self.log_det[c] = ld;
                }
            }
            CovarianceType::Spherical => {
                for c in 0..k {
                    let var =
                        acc[c * d..(c + 1) * d].iter().sum::<f64>() / (nk[c] * d as f64) + reg;
                    if !(var > 0.0) {
                        return Err(StatError::InvalidParameter(
                            "a component variance is zero; raise reg_covar",
                        ));
                    }
                    let sd = var.sqrt();
                    self.chol[c] = sd;
                    self.log_det[c] = d as f64 * sd.ln();
                }
            }
        }
        Ok(())
    }
}

impl Predict for FittedGaussianMixture {
    type Output = usize;
    fn predict_into(&self, x: &Matrix, out: &mut [usize]) -> Result<()> {
        check_predict(x, self.d)?;
        check_len(x.rows(), out.len())?;
        let k = self.weights.len();
        let failed = AtomicBool::new(false);
        par::rows(out, 1, k * self.d * self.d, |first, block| {
            let r = with_scratch(k + self.d, 0.0, |buf| {
                let (lp, z) = buf.split_at_mut(k);
                for (j, o) in block.iter_mut().enumerate() {
                    self.log_joint(x.row(first + j), lp, z);
                    *o = argmax(lp);
                }
            });
            if r.is_err() {
                failed.store(true, Ordering::Relaxed);
            }
        });
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }
}

impl PredictProba for FittedGaussianMixture {
    fn n_classes(&self) -> usize {
        self.weights.len()
    }
    fn predict_proba_into(&self, x: &Matrix, out: &mut Matrix) -> Result<()> {
        check_predict(x, self.d)?;
        let k = self.weights.len();
        check_out(out, x.rows(), k)?;
        let failed = AtomicBool::new(false);
        par::rows(
            out.as_mut_slice(),
            k,
            k * self.d * self.d,
            |first, block| {
                let r = with_scratch(self.d, 0.0, |z| {
                    for (j, row) in block.chunks_exact_mut(k).enumerate() {
                        let l = self.log_joint(x.row(first + j), row, z);
                        row.iter_mut().for_each(|v| *v = (*v - l).exp());
                    }
                });
                if r.is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
            },
        );
        if failed.into_inner() {
            return Err(StatError::InvalidParameter("allocation too large"));
        }
        Ok(())
    }
}
