//! Householder QR decomposition and least squares.

use super::{norm2, Matrix};
use crate::error::{Result, StatError};

/// `A = Q R` via Householder reflections, for an `m x n` matrix with `m >= n`.
///
/// This is the numerically stable way to solve least-squares problems: it
/// never forms `AᵀA`, whose condition number is the square of `A`'s.
#[derive(Debug, Clone)]
pub struct Qr {
    /// Householder vectors below the diagonal, `R` on and above it.
    qr: Matrix,
    /// The scalar `beta` of each reflector `H = I - beta v vᵀ`.
    betas: Vec<f64>,
    /// The diagonal of `R`.
    r_diag: Vec<f64>,
}

impl Qr {
    /// Factorizes `a`. Requires `rows >= cols`; otherwise fails with
    /// [`StatError::NotEnoughData`] (`needed` = cols, `got` = rows).
    pub fn new(a: &Matrix) -> Result<Self> {
        let (m, n) = a.shape();
        if m < n {
            return Err(StatError::NotEnoughData { needed: n, got: m });
        }
        if a.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(StatError::NaNInput);
        }
        let mut qr = a.clone();
        let mut betas = vec![0.0; n];
        let mut r_diag = vec![0.0; n];
        let mut v = vec![0.0; m];
        for k in 0..n {
            let x: Vec<f64> = (k..m).map(|i| qr[(i, k)]).collect();
            let alpha = norm2(&x);
            if alpha == 0.0 {
                betas[k] = 0.0;
                r_diag[k] = 0.0;
                continue;
            }
            // Choose the sign that avoids cancellation.
            let r = if x[0] > 0.0 { -alpha } else { alpha };
            for (vi, xi) in v[k..m].iter_mut().zip(&x) {
                *vi = *xi;
            }
            v[k] -= r;
            let vnorm2: f64 = v[k..m].iter().map(|t| t * t).sum();
            let beta = 2.0 / vnorm2;
            // Apply H to the remaining columns.
            for j in (k + 1)..n {
                let s: f64 = (k..m).map(|i| v[i] * qr[(i, j)]).sum();
                let f = beta * s;
                for i in k..m {
                    qr[(i, j)] -= f * v[i];
                }
            }
            // Store v (normalized so v[k] = 1) below the diagonal.
            let v0 = v[k];
            for i in (k + 1)..m {
                qr[(i, k)] = v[i] / v0;
            }
            qr[(k, k)] = r;
            betas[k] = beta * v0 * v0;
            r_diag[k] = r;
        }
        Ok(Self { qr, betas, r_diag })
    }

    /// True if any diagonal element of `R` is negligible, meaning `A` does
    /// not have full column rank.
    pub fn is_rank_deficient(&self) -> bool {
        let scale = self.r_diag.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let tol = scale * self.qr.rows().max(self.qr.cols()) as f64 * f64::EPSILON;
        self.r_diag.iter().any(|d| d.abs() <= tol)
    }

    /// The upper-triangular `n x n` factor `R`.
    pub fn r(&self) -> Matrix {
        let n = self.qr.cols();
        let mut r = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                r[(i, j)] = self.qr[(i, j)];
            }
        }
        r
    }

    /// The thin `m x n` orthonormal factor `Q`.
    pub fn q(&self) -> Matrix {
        let (m, n) = self.qr.shape();
        let mut q = Matrix::zeros(m, n);
        for j in 0..n {
            let mut e = vec![0.0; m];
            e[j] = 1.0;
            self.apply_q(&mut e);
            for i in 0..m {
                q[(i, j)] = e[i];
            }
        }
        q
    }

    /// Overwrites `y` with `Qᵀ y`.
    fn apply_qt(&self, y: &mut [f64]) {
        let (m, n) = self.qr.shape();
        for k in 0..n {
            if self.betas[k] == 0.0 {
                continue;
            }
            let mut s = y[k];
            for i in (k + 1)..m {
                s += self.qr[(i, k)] * y[i];
            }
            let f = self.betas[k] * s;
            y[k] -= f;
            for i in (k + 1)..m {
                y[i] -= f * self.qr[(i, k)];
            }
        }
    }

    /// Overwrites `y` with `Q y`.
    fn apply_q(&self, y: &mut [f64]) {
        let (m, n) = self.qr.shape();
        for k in (0..n).rev() {
            if self.betas[k] == 0.0 {
                continue;
            }
            let mut s = y[k];
            for i in (k + 1)..m {
                s += self.qr[(i, k)] * y[i];
            }
            let f = self.betas[k] * s;
            y[k] -= f;
            for i in (k + 1)..m {
                y[i] -= f * self.qr[(i, k)];
            }
        }
    }

    /// The least-squares solution `x` minimizing `‖A x − b‖₂`.
    ///
    /// Fails with `SingularMatrix` if `A` is rank deficient.
    pub fn solve_least_squares(&self, b: &[f64]) -> Result<Vec<f64>> {
        let (m, n) = self.qr.shape();
        if b.len() != m {
            return Err(StatError::DimensionMismatch {
                expected: m,
                found: b.len(),
            });
        }
        if self.is_rank_deficient() {
            return Err(StatError::SingularMatrix);
        }
        let mut y = b.to_vec();
        self.apply_qt(&mut y);
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let s: f64 = ((i + 1)..n).map(|j| self.qr[(i, j)] * x[j]).sum();
            x[i] = (y[i] - s) / self.qr[(i, i)];
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reconstructs_a() {
        let a = Matrix::from_rows(&[
            vec![12.0, -51.0, 4.0],
            vec![6.0, 167.0, -68.0],
            vec![-4.0, 24.0, -41.0],
            vec![1.0, 2.0, 3.0],
        ])
        .unwrap();
        let qr = Qr::new(&a).unwrap();
        let q = qr.q();
        let r = qr.r();
        assert!(q.matmul(&r).unwrap().approx_eq(&a, 1e-10));
        assert!(q.gram().approx_eq(&Matrix::identity(3), 1e-12));
    }

    #[test]
    fn least_squares_line_fit() {
        // y = 1 + 2x exactly.
        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let a = Matrix::from_cols(&[vec![1.0; 5], x.to_vec()]).unwrap();
        let y: Vec<f64> = x.iter().map(|v| 1.0 + 2.0 * v).collect();
        let beta = Qr::new(&a).unwrap().solve_least_squares(&y).unwrap();
        assert!((beta[0] - 1.0).abs() < 1e-12 && (beta[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn rank_deficient_is_an_error() {
        let a = Matrix::from_cols(&[vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 6.0]]).unwrap();
        let qr = Qr::new(&a).unwrap();
        assert!(qr.is_rank_deficient());
        assert_eq!(
            qr.solve_least_squares(&[1.0, 2.0, 3.0]).unwrap_err(),
            StatError::SingularMatrix
        );
    }
}
