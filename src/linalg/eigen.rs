//! Eigendecomposition of symmetric matrices with the cyclic Jacobi method.

use super::Matrix;
use crate::error::{Result, StatError};

/// `A = V Λ Vᵀ` for a symmetric `A`, computed with the cyclic Jacobi
/// eigenvalue algorithm.
///
/// Eigenvalues are sorted in descending order, and column `k` of
/// [`eigenvectors`](Self::eigenvectors) belongs to `eigenvalues[k]`. Jacobi is
/// slower than QR-based solvers for large matrices but is simple, very
/// accurate, and well suited to covariance matrices (PCA).
#[derive(Debug, Clone)]
pub struct SymmetricEigen {
    /// Eigenvalues, largest first.
    pub eigenvalues: Vec<f64>,
    /// Orthonormal eigenvectors, one per column.
    pub eigenvectors: Matrix,
}

impl SymmetricEigen {
    /// Maximum number of full sweeps before giving up.
    const MAX_SWEEPS: usize = 100;

    /// Decomposes a symmetric matrix. Fails if `a` is not square or not
    /// symmetric (to a relative tolerance of `1e-10`).
    pub fn new(a: &Matrix) -> Result<Self> {
        let (n, c) = a.shape();
        if n != c {
            return Err(StatError::NotSquare { rows: n, cols: c });
        }
        if a.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(StatError::NaNInput);
        }
        if !a.is_symmetric(1e-10 * a.max_abs().max(1.0)) {
            return Err(StatError::InvalidParameter(
                "matrix is not symmetric".into(),
            ));
        }
        let mut m = a.clone();
        let mut v = Matrix::identity(n);
        let total = a.frobenius_norm();

        let mut converged = n <= 1;
        for _ in 0..Self::MAX_SWEEPS {
            let off: f64 = (0..n)
                .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
                .map(|(i, j)| m[(i, j)] * m[(i, j)])
                .sum::<f64>()
                .sqrt();
            if off <= f64::EPSILON * total || off == 0.0 {
                converged = true;
                break;
            }
            for p in 0..n {
                for q in (p + 1)..n {
                    let apq = m[(p, q)];
                    if apq == 0.0 {
                        continue;
                    }
                    let app = m[(p, p)];
                    let aqq = m[(q, q)];
                    // Rotation angle that zeroes m[p][q].
                    let theta = (aqq - app) / (2.0 * apq);
                    let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                    let t = if theta == 0.0 { 1.0 } else { t };
                    let cs = 1.0 / (t * t + 1.0).sqrt();
                    let sn = t * cs;
                    for k in 0..n {
                        let mkp = m[(k, p)];
                        let mkq = m[(k, q)];
                        m[(k, p)] = cs * mkp - sn * mkq;
                        m[(k, q)] = sn * mkp + cs * mkq;
                    }
                    for k in 0..n {
                        let mpk = m[(p, k)];
                        let mqk = m[(q, k)];
                        m[(p, k)] = cs * mpk - sn * mqk;
                        m[(q, k)] = sn * mpk + cs * mqk;
                    }
                    m[(p, q)] = 0.0;
                    m[(q, p)] = 0.0;
                    for k in 0..n {
                        let vkp = v[(k, p)];
                        let vkq = v[(k, q)];
                        v[(k, p)] = cs * vkp - sn * vkq;
                        v[(k, q)] = sn * vkp + cs * vkq;
                    }
                }
            }
        }
        if !converged {
            return Err(StatError::NoConvergence {
                algorithm: "Jacobi eigenvalue",
                iterations: Self::MAX_SWEEPS,
            });
        }

        let mut order: Vec<usize> = (0..n).collect();
        let diag = m.diag();
        order.sort_by(|&i, &j| diag[j].total_cmp(&diag[i]));
        let eigenvalues = order.iter().map(|&i| diag[i]).collect();
        let mut eigenvectors = Matrix::zeros(n, n);
        for (new_j, &old_j) in order.iter().enumerate() {
            // Fix the sign so the largest-magnitude component is positive,
            // which makes results deterministic.
            let col = v.col(old_j);
            let big = col
                .iter()
                .copied()
                .fold(0.0_f64, |b, x| if x.abs() > b.abs() { x } else { b });
            let s = if big < 0.0 { -1.0 } else { 1.0 };
            for i in 0..n {
                eigenvectors[(i, new_j)] = s * col[i];
            }
        }
        Ok(Self {
            eigenvalues,
            eigenvectors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decomposes_symmetric() {
        let a = Matrix::from_rows(&[
            vec![4.0, 1.0, 2.0],
            vec![1.0, 3.0, 0.5],
            vec![2.0, 0.5, 5.0],
        ])
        .unwrap();
        let e = SymmetricEigen::new(&a).unwrap();
        // Reference: numpy.linalg.eigvalsh
        let expected = [
            6.831_254_430_698_204,
            3.072_223_952_005_075_4,
            2.096_521_617_296_718,
        ];
        for (got, want) in e.eigenvalues.iter().zip(expected) {
            assert!((got - want).abs() < 1e-10, "{got} vs {want}");
        }
        let v = &e.eigenvectors;
        let recon = v
            .matmul(&Matrix::from_diag(&e.eigenvalues))
            .unwrap()
            .matmul(&v.transpose())
            .unwrap();
        assert!(recon.approx_eq(&a, 1e-10));
        assert!(v.gram().approx_eq(&Matrix::identity(3), 1e-12));
    }

    #[test]
    fn rejects_non_symmetric() {
        let a = Matrix::from_rows(&[vec![1.0, 2.0], vec![0.0, 1.0]]).unwrap();
        assert!(SymmetricEigen::new(&a).is_err());
    }
}
