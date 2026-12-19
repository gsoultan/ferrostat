//! The multivariate normal distribution.

use super::LN_SQRT_2PI;
use crate::error::{invalid, Result, StatError};
use crate::linalg::{Cholesky, Matrix};
use crate::ml::{check_len, par, with_scratch};
use crate::random::Rng;

/// The multivariate normal distribution `N(μ, Σ)` in `d` dimensions,
/// held as `μ` and the Cholesky factor `L` of `Σ = L Lᵀ`. SciPy's
/// `multivariate_normal(μ, Σ)` and `torch.distributions.
/// MultivariateNormal`. Densities and draws never allocate for `d <= 64`.
#[derive(Debug, Clone, PartialEq)]
pub struct MultivariateNormal {
    mean: Vec<f64>,
    /// Lower triangular, positive diagonal.
    l: Matrix,
    /// `Σ ln L_ii = ½ ln det Σ`.
    half_ln_det: f64,
}

impl MultivariateNormal {
    /// `N(mean, cov)`; `cov` must be `d × d` and positive definite (only
    /// its lower triangle is read).
    pub fn new(mean: &[f64], cov: &Matrix) -> Result<Self> {
        if mean.is_empty() {
            return Err(StatError::EmptyInput);
        }
        check_len(mean.len(), cov.rows())?;
        crate::ml::check_finite(mean)?;
        crate::ml::check_finite(cov.as_slice())?;
        let l = Cholesky::new(cov)?.l().clone();
        Ok(Self::build(mean.to_vec(), l))
    }

    /// `N(mean, L Lᵀ)` from a lower-triangular `scale_tril` with a
    /// positive diagonal (entries above the diagonal are ignored).
    pub fn from_cholesky(mean: &[f64], scale_tril: &Matrix) -> Result<Self> {
        if mean.is_empty() {
            return Err(StatError::EmptyInput);
        }
        let d = mean.len();
        if scale_tril.rows() != scale_tril.cols() {
            return Err(StatError::NotSquare {
                rows: scale_tril.rows(),
                cols: scale_tril.cols(),
            });
        }
        check_len(d, scale_tril.rows())?;
        crate::ml::check_finite(mean)?;
        crate::ml::check_finite(scale_tril.as_slice())?;
        let mut l = Matrix::try_zeros(d, d)?;
        for i in 0..d {
            let src = scale_tril.row(i);
            let dst = l.row_mut(i);
            for (o, v) in dst.iter_mut().zip(src).take(i + 1) {
                *o = *v;
            }
            if !(src.get(i).copied().unwrap_or(0.0) > 0.0) {
                return Err(invalid("the Cholesky factor needs a positive diagonal"));
            }
        }
        Ok(Self::build(mean.to_vec(), l))
    }

    fn build(mean: Vec<f64>, l: Matrix) -> Self {
        let half_ln_det = (0..mean.len())
            .map(|i| l.row(i).get(i).copied().unwrap_or(1.0).ln())
            .sum();
        Self {
            mean,
            l,
            half_ln_det,
        }
    }

    /// The maximum-likelihood fit to the rows of `data`: the sample mean
    /// and the covariance divided by `n` (two passes).
    pub fn fit(data: &Matrix) -> Result<Self> {
        crate::ml::check_train(data)?;
        let (n, d) = data.shape();
        if n < 2 {
            return Err(StatError::NotEnoughData { needed: 2, got: n });
        }
        let mut mean = crate::ml::try_vec(d, 0.0)?;
        for i in 0..n {
            for (m, v) in mean.iter_mut().zip(data.row(i)) {
                *m += v;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }
        let mut cov = Matrix::try_zeros(d, d)?;
        let mut c = crate::ml::try_vec(d, 0.0)?;
        for i in 0..n {
            for ((o, v), m) in c.iter_mut().zip(data.row(i)).zip(&mean) {
                *o = v - m;
            }
            for (a, &ca) in c.iter().enumerate() {
                for (o, cb) in cov.row_mut(a).iter_mut().zip(&c).take(a + 1) {
                    *o += ca * cb;
                }
            }
        }
        for v in cov.as_mut_slice() {
            *v /= n as f64;
        }
        mirror_lower(&mut cov);
        Self::new(&mean, &cov)
    }

    /// The dimension `d`.
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// The mean `μ`.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The Cholesky factor `L` of the covariance.
    pub fn scale_tril(&self) -> &Matrix {
        &self.l
    }

    /// The covariance `Σ = L Lᵀ`.
    pub fn covariance(&self) -> Result<Matrix> {
        let d = self.dim();
        let mut c = Matrix::try_zeros(d, d)?;
        for i in 0..d {
            let li = self.l.row(i);
            for (j, o) in c.row_mut(i).iter_mut().enumerate().take(i + 1) {
                *o = li
                    .iter()
                    .zip(self.l.row(j))
                    .take(j + 1)
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }
        mirror_lower(&mut c);
        Ok(c)
    }

    /// `ln det Σ`.
    pub fn ln_det(&self) -> f64 {
        2.0 * self.half_ln_det
    }

    /// `|L⁻¹ (x − μ)|²` with `z` as scratch.
    fn maha(&self, x: &[f64], z: &mut [f64]) -> f64 {
        for (o, (v, m)) in z.iter_mut().zip(x.iter().zip(&self.mean)) {
            *o = v - m;
        }
        let mut s = 0.0;
        for i in 0..z.len() {
            let row = self.l.row(i);
            let (head, tail) = z.split_at_mut(i);
            let (left, diag) = row.split_at(i);
            if let (Some(t), Some(&dg)) = (tail.first_mut(), diag.first()) {
                let dot: f64 = left.iter().zip(head.iter()).map(|(a, b)| a * b).sum();
                *t = (*t - dot) / dg;
                s += *t * *t;
            }
        }
        s
    }

    /// The squared Mahalanobis distance `(x − μ)ᵀ Σ⁻¹ (x − μ)`.
    pub fn mahalanobis(&self, x: &[f64]) -> Result<f64> {
        check_len(self.dim(), x.len())?;
        crate::ml::check_finite(x)?;
        with_scratch(self.dim(), 0.0, |z| self.maha(x, z))
    }

    /// The log density at `x`.
    pub fn ln_pdf(&self, x: &[f64]) -> Result<f64> {
        let m = self.mahalanobis(x)?;
        Ok(-(self.dim() as f64) * LN_SQRT_2PI - self.half_ln_det - 0.5 * m)
    }

    /// The density at `x`.
    pub fn pdf(&self, x: &[f64]) -> Result<f64> {
        self.ln_pdf(x).map(f64::exp)
    }

    /// The log density of each row of `x` into `out`, on all cores.
    pub fn ln_pdf_rows(&self, x: &Matrix, out: &mut [f64]) -> Result<()> {
        check_len(self.dim(), x.cols())?;
        check_len(x.rows(), out.len())?;
        crate::ml::check_finite(x.as_slice())?;
        let d = self.dim();
        let c = -(d as f64) * LN_SQRT_2PI - self.half_ln_det;
        let fail = std::sync::atomic::AtomicBool::new(false);
        par::rows(out, 1, d * d, |first, block| {
            let r = with_scratch(d, 0.0, |z| {
                for (k, o) in block.iter_mut().enumerate() {
                    *o = c - 0.5 * self.maha(x.row(first + k), z);
                }
            });
            if r.is_err() {
                fail.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        });
        if fail.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(invalid("allocation too large"));
        }
        Ok(())
    }

    /// The differential entropy `½ d (1 + ln 2π) + ½ ln det Σ`, in nats.
    pub fn entropy(&self) -> f64 {
        let d = self.dim() as f64;
        d * (0.5 + LN_SQRT_2PI) + self.half_ln_det
    }

    /// One draw `μ + L z` into `out`, without allocating.
    pub fn sample_into(&self, rng: &mut Rng, out: &mut [f64]) -> Result<()> {
        check_len(self.dim(), out.len())?;
        rng.fill_standard_normal(out);
        // From the bottom up, so each z_j is read before it is replaced.
        for i in (0..out.len()).rev() {
            let row = self.l.row(i);
            let s: f64 = row
                .iter()
                .zip(out.iter())
                .take(i + 1)
                .map(|(a, b)| a * b)
                .sum();
            if let (Some(o), Some(m)) = (out.get_mut(i), self.mean.get(i)) {
                *o = m + s;
            }
        }
        Ok(())
    }

    /// One draw in a new vector.
    pub fn sample(&self, rng: &mut Rng) -> Result<Vec<f64>> {
        let mut v = crate::ml::try_vec(self.dim(), 0.0)?;
        self.sample_into(rng, &mut v)?;
        Ok(v)
    }
}

/// Copies the lower triangle of a square matrix onto its upper triangle.
fn mirror_lower(m: &mut Matrix) {
    let d = m.cols();
    let s = m.as_mut_slice();
    for a in 0..d {
        for b in 0..a {
            if let Some(v) = s.get(a * d + b).copied() {
                if let Some(o) = s.get_mut(b * d + a) {
                    *o = v;
                }
            }
        }
    }
}
