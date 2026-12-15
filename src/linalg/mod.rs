//! Linear algebra written from scratch: a dense [`Matrix`] type and the
//! LU, Cholesky, QR and symmetric eigen decompositions.
//!
//! These power the rest of the library (least squares, Ridge, PCA, the
//! multivariate normal) but are public so applications can use them directly.

mod cholesky;
mod eigen;
mod lu;
mod matrix;
mod qr;

pub use cholesky::Cholesky;
pub use eigen::SymmetricEigen;
pub use lu::Lu;
pub use matrix::{dot, norm2, Matrix};
pub use qr::Qr;

/// Iterative refinement of a solution `x` of `A x = b`: residuals
/// `b − A x` computed in twice the working precision, corrections solved
/// with the existing factorization by `correct` (which overwrites a
/// residual with its correction). Stops once a correction no longer
/// changes `x` noticeably, or stops shrinking, after at most a few steps.
///
/// `residual(i, x)` gives `bᵢ − (A x)ᵢ` in twice the working precision.
fn refine(
    mut residual: impl FnMut(usize, &[f64]) -> f64,
    b: &[f64],
    x: &mut [f64],
    mut correct: impl FnMut(&mut [f64]),
) {
    const MAX_STEPS: usize = 4;
    if !b.iter().chain(x.iter()).all(|v| v.is_finite()) {
        return;
    }
    let mut d = vec![0.0; x.len()];
    let mut last = f64::INFINITY;
    for _ in 0..MAX_STEPS {
        for (i, di) in d.iter_mut().enumerate() {
            *di = residual(i, x);
        }
        correct(&mut d);
        let size = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if !size.is_finite() || size >= 0.5 * last {
            // Diverging or stagnating: the matrix is too ill-conditioned
            // for refinement to help, so keep what we have.
            return;
        }
        x.iter_mut().zip(&d).for_each(|(xi, di)| *xi += di);
        let scale = x.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        if size <= f64::EPSILON * scale {
            return;
        }
        last = size;
    }
}
