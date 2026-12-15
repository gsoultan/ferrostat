//! Cholesky decomposition for symmetric positive-definite matrices.

use super::{dot, Matrix};
use crate::error::{Result, StatError};

/// `A = L Lᵀ` for a symmetric positive-definite `A`.
#[derive(Debug, Clone)]
pub struct Cholesky {
    l: Matrix,
}

impl Cholesky {
    /// Factorizes `a`. Only the lower triangle of `a` is read. Fails with
    /// `NotPositiveDefinite` if a diagonal pivot is not positive.
    pub fn new(a: &Matrix) -> Result<Self> {
        let (n, c) = a.shape();
        if n != c {
            return Err(StatError::NotSquare { rows: n, cols: c });
        }
        let mut l = Matrix::zeros(n, n);
        let ad = a.as_slice();
        let ld = l.as_mut_slice();
        // Row-by-row (Cholesky–Banachiewicz): every inner product runs over
        // two contiguous row prefixes.
        for i in 0..n {
            let (done, rest) = ld.split_at_mut(i * n);
            let row_i = &mut rest[..n];
            let a_row = &ad[i * n..(i + 1) * n];
            for (j, row_j) in done.chunks_exact(n).enumerate() {
                let s = a_row[j] - dot(&row_i[..j], &row_j[..j]);
                row_i[j] = s / row_j[j];
            }
            let d = a_row[i] - dot(&row_i[..i], &row_i[..i]);
            if d.is_nan() {
                return Err(StatError::NaNInput);
            }
            if d <= 0.0 {
                return Err(StatError::NotPositiveDefinite);
            }
            row_i[i] = d.sqrt();
        }
        Ok(Self { l })
    }

    /// The lower-triangular factor `L`.
    pub fn l(&self) -> &Matrix {
        &self.l
    }

    /// Solves `A x = b` by forward then back substitution.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.l.rows();
        if b.len() != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: b.len(),
            });
        }
        let mut y = b.to_vec();
        // Forward substitution, L y = b.
        for i in 0..n {
            let row = self.l.row(i);
            y[i] = (y[i] - dot(&row[..i], &y[..i])) / row[i];
        }
        // Back substitution, Lᵀ x = y, reading L by rows: once x_i is known,
        // remove its contribution from the equations above it.
        for i in (0..n).rev() {
            let row = self.l.row(i);
            let xi = y[i] / row[i];
            y[i] = xi;
            for (yk, &lik) in y[..i].iter_mut().zip(&row[..i]) {
                *yk -= lik * xi;
            }
        }
        Ok(y)
    }

    /// The inverse of `A`.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.l.rows();
        let mut inv = Matrix::zeros(n, n);
        let mut e = vec![0.0; n];
        for j in 0..n {
            e.iter_mut().for_each(|x| *x = 0.0);
            e[j] = 1.0;
            for (i, v) in self.solve(&e)?.into_iter().enumerate() {
                inv[(i, j)] = v;
            }
        }
        Ok(inv)
    }

    /// The determinant of `A`.
    pub fn determinant(&self) -> f64 {
        self.l.diag().iter().map(|d| d * d).product()
    }

    /// `ln det A`, which does not overflow for large matrices.
    pub fn ln_determinant(&self) -> f64 {
        2.0 * self.l.diag().iter().map(|d| d.ln()).sum::<f64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factorizes_spd() {
        let a = Matrix::from_rows(&[
            vec![4.0, 12.0, -16.0],
            vec![12.0, 37.0, -43.0],
            vec![-16.0, -43.0, 98.0],
        ])
        .unwrap();
        let c = Cholesky::new(&a).unwrap();
        let expected = Matrix::from_rows(&[
            vec![2.0, 0.0, 0.0],
            vec![6.0, 1.0, 0.0],
            vec![-8.0, 5.0, 3.0],
        ])
        .unwrap();
        assert!(c.l().approx_eq(&expected, 1e-12));
        assert!((c.determinant() - 36.0).abs() < 1e-9);
        let x = c.solve(&[1.0, 2.0, 3.0]).unwrap();
        let ax = a.matvec(&x).unwrap();
        for (v, e) in ax.iter().zip([1.0, 2.0, 3.0]) {
            assert!((v - e).abs() < 1e-9);
        }
    }

    #[test]
    fn rejects_indefinite() {
        let a = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 1.0]]).unwrap();
        assert_eq!(
            Cholesky::new(&a).unwrap_err(),
            StatError::NotPositiveDefinite
        );
    }
}
