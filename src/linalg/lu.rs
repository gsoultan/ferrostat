//! LU decomposition with partial pivoting.

use super::{dot, Matrix};
use crate::error::{Result, StatError};

/// `P A = L U` with partial (row) pivoting, for general square systems.
///
/// `L` (unit lower triangular) and `U` are packed into one matrix.
#[derive(Debug, Clone)]
pub struct Lu {
    lu: Matrix,
    perm: Vec<usize>,
    sign: f64,
}

impl Lu {
    /// Factorizes a square matrix. Fails with `SingularMatrix` if a pivot is
    /// zero or negligibly small relative to the matrix scale.
    pub fn new(a: &Matrix) -> Result<Self> {
        let (n, c) = a.shape();
        if n != c {
            return Err(StatError::NotSquare { rows: n, cols: c });
        }
        if a.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(StatError::NaNInput);
        }
        let mut lu = a.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut sign = 1.0;
        let tol = a.max_abs() * n as f64 * f64::EPSILON;
        let data = lu.as_mut_slice();

        for k in 0..n {
            // Find the pivot row (largest |value| in column k, rows k..n).
            let (p, best) = data[k * n..]
                .chunks_exact(n)
                .map(|row| row[k].abs())
                .enumerate()
                .fold((0, f64::NEG_INFINITY), |(bi, bv), (i, v)| {
                    if v > bv {
                        (i, v)
                    } else {
                        (bi, bv)
                    }
                });
            let p = p + k;
            if best <= tol || best == 0.0 {
                return Err(StatError::SingularMatrix);
            }
            if p != k {
                let (upper, lower) = data.split_at_mut(p * n);
                upper[k * n..(k + 1) * n].swap_with_slice(&mut lower[..n]);
                perm.swap(k, p);
                sign = -sign;
            }
            // Eliminate below the pivot, one contiguous row at a time.
            let (upper, lower) = data.split_at_mut((k + 1) * n);
            let pivot_row = &upper[k * n..];
            let pivot = pivot_row[k];
            let pivot_tail = &pivot_row[k + 1..];
            for row in lower.chunks_exact_mut(n) {
                let f = row[k] / pivot;
                row[k] = f;
                if f != 0.0 {
                    for (x, &u) in row[k + 1..].iter_mut().zip(pivot_tail) {
                        *x -= f * u;
                    }
                }
            }
        }
        Ok(Self { lu, perm, sign })
    }

    /// Solves `A x = b`.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lu.rows();
        if b.len() != n {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: b.len(),
            });
        }
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        // Forward substitution with unit-diagonal L.
        for i in 0..n {
            let row = self.lu.row(i);
            x[i] -= dot(&row[..i], &x[..i]);
        }
        // Back substitution with U.
        for i in (0..n).rev() {
            let row = self.lu.row(i);
            x[i] = (x[i] - dot(&row[i + 1..], &x[i + 1..])) / row[i];
        }
        Ok(x)
    }

    /// The inverse of `A`.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.lu.rows();
        let mut inv = Matrix::zeros(n, n);
        let mut e = vec![0.0; n];
        for j in 0..n {
            e.iter_mut().for_each(|x| *x = 0.0);
            e[j] = 1.0;
            let col = self.solve(&e)?;
            for (i, v) in col.into_iter().enumerate() {
                inv[(i, j)] = v;
            }
        }
        Ok(inv)
    }

    /// The determinant of `A`.
    pub fn determinant(&self) -> f64 {
        self.sign * self.lu.diag().iter().product::<f64>()
    }

    /// The natural log of `|det A|`, which does not overflow for large matrices.
    pub fn ln_abs_determinant(&self) -> f64 {
        self.lu.diag().iter().map(|d| d.abs().ln()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_and_inverts() {
        let a = Matrix::from_rows(&[
            vec![2.0, 1.0, 1.0],
            vec![4.0, -6.0, 0.0],
            vec![-2.0, 7.0, 2.0],
        ])
        .unwrap();
        let lu = Lu::new(&a).unwrap();
        let x = lu.solve(&[5.0, -2.0, 9.0]).unwrap();
        for (xi, ei) in x.iter().zip([1.0, 1.0, 2.0]) {
            assert!((xi - ei).abs() < 1e-12);
        }
        assert!((lu.determinant() - (-16.0)).abs() < 1e-12);
        let inv = lu.inverse().unwrap();
        assert!(a
            .matmul(&inv)
            .unwrap()
            .approx_eq(&Matrix::identity(3), 1e-12));
    }

    #[test]
    fn singular_is_an_error() {
        let a = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 4.0]]).unwrap();
        assert_eq!(Lu::new(&a).unwrap_err(), StatError::SingularMatrix);
        assert_eq!(a.determinant().unwrap(), 0.0);
    }
}
