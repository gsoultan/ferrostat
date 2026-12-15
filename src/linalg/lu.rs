//! LU decomposition with partial pivoting.

use super::{dot, Matrix};
use crate::eft::residual;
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

    /// Solves `A x = b` by forward and back substitution. The result can
    /// lose digits in proportion to the condition number of `A`; see
    /// [`Lu::solve_refined`] for a solution accurate to the last bit.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        self.check(b.len())?;
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        self.substitute(&mut x);
        Ok(x)
    }

    /// Solves `A x = b`, where `a` is the matrix this factorization was made
    /// from, to about half a unit in the last place.
    ///
    /// After [`Lu::solve`] the solution is iteratively refined: the residual
    /// `b − A x` is computed in twice the working precision and a correction
    /// solved for with the same factors, usually twice. This costs `O(n²)`,
    /// next to the `O(n³)` of the factorization, and keeps every digit unless
    /// `A` is singular to working precision. [`Matrix::solve`] does this.
    pub fn solve_refined(&self, a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.check(b.len())?;
        if a.shape() != (n, n) {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: a.rows(),
            });
        }
        let mut x: Vec<f64> = self.perm.iter().map(|&p| b[p]).collect();
        self.substitute(&mut x);
        let mut tmp = vec![0.0; n];
        super::refine(
            |i, x| residual(b[i], a.row(i), x),
            b,
            &mut x,
            |d| {
                for (t, &p) in tmp.iter_mut().zip(&self.perm) {
                    *t = d[p];
                }
                d.copy_from_slice(&tmp);
                self.substitute(d);
            },
        );
        Ok(x)
    }

    fn check(&self, len: usize) -> Result<usize> {
        let n = self.lu.rows();
        if len == n {
            Ok(n)
        } else {
            Err(StatError::DimensionMismatch {
                expected: n,
                found: len,
            })
        }
    }

    /// Overwrites `x` (holding `P b`, the permuted right-hand side) with
    /// the solution of `L U x = P b`.
    fn substitute(&self, x: &mut [f64]) {
        let n = self.lu.rows();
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

    /// The 8×8 Hilbert matrix scaled by lcm(1..15) = 360360, so every
    /// entry is an exact integer (condition number ≈ 1.5e10). The solution
    /// of `H x = e₁` is the integer first column of the Hilbert inverse
    /// over 360360. Plain substitution loses about ten digits; refinement
    /// recovers them.
    #[test]
    fn refinement_recovers_lost_digits() {
        let n = 8;
        let h = Matrix::from_vec(
            n,
            n,
            (0..n * n)
                .map(|k| 360_360.0 / ((k / n + k % n + 1) as f64))
                .collect(),
        )
        .unwrap();
        let mut e1 = vec![0.0; n];
        e1[0] = 1.0;
        let exact = [
            64.0, -2016.0, 20160.0, -92400.0, 221_760.0, -288_288.0, 192_192.0, -51480.0,
        ]
        .map(|v| v / 360_360.0);
        let lu = Lu::new(&h).unwrap();
        let worst = |x: &[f64]| {
            x.iter()
                .zip(exact)
                .map(|(a, b)| ((a - b) / b).abs())
                .fold(0.0, f64::max)
        };
        let plain = worst(&lu.solve(&e1).unwrap());
        let refined = lu.solve_refined(&h, &e1).unwrap();
        assert!(plain > 1e-10, "plain error {plain}");
        assert!(worst(&refined) < 4.0 * f64::EPSILON, "{}", worst(&refined));
        assert_eq!(h.solve(&e1).unwrap(), refined);
    }

    #[test]
    fn singular_is_an_error() {
        let a = Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 4.0]]).unwrap();
        assert_eq!(Lu::new(&a).unwrap_err(), StatError::SingularMatrix);
        assert_eq!(a.determinant().unwrap(), 0.0);
    }
}
