//! Numerical methods: root finding, integration, optimization and
//! numerical differentiation.
//!
//! These power maximum-likelihood fitting and the inverse CDFs elsewhere in
//! the library, and are public for direct use.

mod diff;
mod integrate;
mod optimize;
mod roots;

pub use diff::{gradient, hessian};
pub use integrate::{integrate, integrate_infinite, integrate_semi_infinite, GaussLegendre};
pub use optimize::{bfgs, minimize_scalar, nelder_mead, newton, Minimum, OptimizeOptions};
pub use roots::{bisection, brent, newton_raphson};

use crate::error::{Result, StatError};

/// Solves `f(x) = target` for an increasing `f` on `[lo, hi]`, using Newton
/// steps safeguarded by bisection. `f` returns `(value, derivative)`.
///
/// When `scale_free` is true and the bracket starts at zero, bisection
/// shrinks the upper end geometrically, which finds roots spanning many
/// orders of magnitude quickly.
#[allow(dead_code)] // The special functions now use dedicated Halley solvers.
pub(crate) fn invert_monotone<F>(
    mut f: F,
    target: f64,
    mut lo: f64,
    mut hi: f64,
    x0: f64,
    scale_free: bool,
) -> Result<f64>
where
    F: FnMut(f64) -> Result<(f64, f64)>,
{
    let bisect = |lo: f64, hi: f64| {
        if scale_free && lo <= 0.0 {
            hi / 16.0
        } else if scale_free && lo > 0.0 && hi / lo > 16.0 {
            (lo * hi).sqrt()
        } else {
            0.5 * (lo + hi)
        }
    };
    let mut x = if x0 > lo && x0 < hi {
        x0
    } else {
        bisect(lo, hi)
    };
    const MAX: usize = 500;
    for _ in 0..MAX {
        let (v, d) = f(x)?;
        let err = v - target;
        if err == 0.0 {
            return Ok(x);
        }
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let newton = if d > 0.0 && d.is_finite() {
            x - err / d
        } else {
            f64::NAN
        };
        let next = if newton > lo && newton < hi {
            newton
        } else {
            bisect(lo, hi)
        };
        let width_done =
            hi - lo <= 4.0 * f64::EPSILON * hi.abs().max(lo.abs()) || hi - lo <= f64::MIN_POSITIVE;
        if (next - x).abs() <= 2.0 * f64::EPSILON * next.abs() || width_done {
            return Ok(next);
        }
        x = next;
    }
    Err(StatError::NoConvergence {
        algorithm: "monotone inversion",
        iterations: MAX,
    })
}
