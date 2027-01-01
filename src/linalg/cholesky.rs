//! Cholesky decomposition for symmetric positive-definite matrices.

use super::{dot, Matrix};
use crate::eft::residual;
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
        Self::factor(a.as_slice(), l.as_mut_slice(), n)?;
        Ok(Self { l })
    }

    /// Writes the factor of the `n` by `n` matrix `ad` to `ld`, whose upper triangle
    /// it leaves as it is.
    pub(crate) fn factor(ad: &[f64], ld: &mut [f64], n: usize) -> Result<()> {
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
        Ok(())
    }

    /// The lower-triangular factor `L`.
    pub fn l(&self) -> &Matrix {
        &self.l
    }

    /// Solves `A x = b` by forward then back substitution. The result can
    /// lose digits in proportion to the condition number of `A`; see
    /// [`Cholesky::solve_refined`] for a solution accurate to the last bit.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        self.check(b.len())?;
        let mut x = b.to_vec();
        self.substitute(&mut x);
        Ok(x)
    }

    /// Solves `A x = b`, where `a` is the matrix this factorization was made
    /// from (only its lower triangle is read), to about half a unit in the
    /// last place.
    ///
    /// After [`Cholesky::solve`] the solution is iteratively refined: the
    /// residual `b − A x` is computed in twice the working precision and a
    /// correction solved for with the same factor, usually twice. This costs
    /// `O(n²)`, next to the `O(n³)` of the factorization, and keeps every
    /// digit unless `A` is singular to working precision.
    pub fn solve_refined(&self, a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.check(b.len())?;
        if a.shape() != (n, n) {
            return Err(StatError::DimensionMismatch {
                expected: n,
                found: a.rows(),
            });
        }
        let mut x = b.to_vec();
        self.substitute(&mut x);
        // Row i of the symmetric matrix, gathered from the lower triangle.
        let ad = a.as_slice();
        let mut row = vec![0.0; n];
        let res = |i: usize, x: &[f64]| {
            row[..=i].copy_from_slice(&ad[i * n..=i * n + i]);
            for (j, r) in row.iter_mut().enumerate().skip(i + 1) {
                *r = ad[j * n + i];
            }
            residual(b[i], &row, x)
        };
        super::refine(res, b, &mut x, |d| self.substitute(d));
        Ok(x)
    }

    fn check(&self, len: usize) -> Result<usize> {
        let n = self.l.rows();
        if len == n {
            Ok(n)
        } else {
            Err(StatError::DimensionMismatch {
                expected: n,
                found: len,
            })
        }
    }

    /// Overwrites `y` (holding `b`) with the solution of `L Lᵀ x = b`.
    fn substitute(&self, y: &mut [f64]) {
        Self::solve_in(self.l.as_slice(), y);
    }

    /// [`substitute`](Self::substitute) for the factor `l`, as
    /// [`factor`](Self::factor) writes it.
    pub(crate) fn solve_in(l: &[f64], y: &mut [f64]) {
        let n = y.len();
        // Forward substitution, L y = b.
        for i in 0..n {
            let row = &l[i * n..(i + 1) * n];
            y[i] = (y[i] - dot(&row[..i], &y[..i])) / row[i];
        }
        // Back substitution, Lᵀ x = y, reading L by rows: once x_i is known,
        // remove its contribution from the equations above it.
        for i in (0..n).rev() {
            let row = &l[i * n..(i + 1) * n];
            let xi = y[i] / row[i];
            y[i] = xi;
            for (yk, &lik) in y[..i].iter_mut().zip(&row[..i]) {
                *yk -= lik * xi;
            }
        }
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

    /// Same scaled Hilbert system as the LU refinement test, with only the
    /// lower triangle of `A` filled in.
    #[test]
    fn refinement_recovers_lost_digits() {
        let n = 8;
        let h = Matrix::from_vec(
            n,
            n,
            (0..n * n)
                .map(|k| {
                    let (i, j) = (k / n, k % n);
                    if j > i {
                        f64::NAN
                    } else {
                        360_360.0 / ((i + j + 1) as f64)
                    }
                })
                .collect(),
        )
        .unwrap();
        let mut e1 = vec![0.0; n];
        e1[0] = 1.0;
        let exact = [
            64.0, -2016.0, 20160.0, -92400.0, 221_760.0, -288_288.0, 192_192.0, -51480.0,
        ]
        .map(|v| v / 360_360.0);
        let worst = |x: &[f64]| {
            x.iter()
                .zip(exact)
                .map(|(a, b)| ((a - b) / b).abs())
                .fold(0.0, f64::max)
        };
        let ch = Cholesky::new(&h).unwrap();
        assert!(worst(&ch.solve(&e1).unwrap()) > 1e-10);
        let refined = ch.solve_refined(&h, &e1).unwrap();
        assert!(worst(&refined) < 4.0 * f64::EPSILON, "{}", worst(&refined));
    }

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
