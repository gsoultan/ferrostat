//! The regularized incomplete beta function `I_x(a, b)` and its inverse.
//!
//! `I_x(a, b) = xᵃ yᵇ / (a B(a, b)) · K`, where `y = 1 − x` and `K` is the
//! classical continued fraction, used on the side of the mean where it
//! converges fast (the other side follows from `I_x(a, b) = 1 − I_y(b, a)`).
//!
//! * The continued fraction is evaluated with the forward (Wallis)
//!   recurrence, so its divisions do not sit in the loop-carried chain.
//! * The prefactor `xᵃ yᵇ / B(a, b)` comes from Stirling's formula, written
//!   so that the large terms cancel analytically:
//!   `√(ab/(2πc)) · exp(a·log1pmx(d₁) + b·log1pmx(d₂) + μ(c) − μ(a) − μ(b))`
//!   with `c = a + b`, `d₁ = (xb − ya)/a`, `d₂ = −(xb − ya)/b`. Shapes below
//!   10 are first shifted up with `B(a+1, b) = B(a, b)·a/c`. This replaces
//!   three `ln Γ` calls and the cancellation between them.
//! * The inverse runs Halley's method (the second derivative is free) in a
//!   shrinking bracket.
//!
//! Nothing here allocates or panics.

use super::gamma_inc::{abs_ln_estimate, log1pmx};
use super::{ln_beta, stirling_mu};
use crate::error::{invalid, Result, StatError};

/// `1/√(2π)`.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
/// Iteration limit for the continued fraction.
const MAX_ITER: usize = 100_000;
/// Shapes are shifted up to at least this before Stirling's formula.
const SHIFT_TO: f64 = 10.0;

pub(super) fn check_beta_args(a: f64, b: f64) -> Result<()> {
    if a.is_nan() || b.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) {
        return Err(invalid("incomplete beta needs finite a > 0 and b > 0"));
    }
    Ok(())
}

/// `a·ln(r) − a·d`, where `r = 1 + d` is also passed directly so that the
/// far-from-1 case does not lose `r`'s low bits through `d`.
#[inline]
fn power_term(a: f64, d: f64, r: f64, ln_r_fallback: impl Fn() -> f64) -> f64 {
    if d.abs() < 0.5 {
        a * log1pmx(d)
    } else {
        let ln_r = if r >= f64::MIN_POSITIVE {
            r.ln()
        } else {
            ln_r_fallback()
        };
        a * (ln_r - d)
    }
}

/// `xᵃ yᵇ / B(a, b)` for `a, b >= 10` (Stirling's formula).
#[inline]
fn beta_prefactor_large(a: f64, b: f64, x: f64, y: f64) -> f64 {
    let c = a + b;
    // x·c − a = x·b − y·a (and y·c − b = −(x·b − y·a)), with no
    // cancellation against the large a or b.
    let delta = x * b - y * a;
    let d1 = delta / a;
    let d2 = -delta / b;
    let ca = c / a;
    let cb = c / b;
    let t1 = power_term(a, d1, x * ca, || x.ln() + ca.ln());
    let t2 = power_term(b, d2, y * cb, || y.ln() + cb.ln());
    // The linear parts a·d₁ + b·d₂ cancel exactly, so t1 + t2 is the whole
    // exponent of (xc/a)ᵃ (yc/b)ᵇ.
    let exponent = t1 + t2 + stirling_mu(c) - stirling_mu(a) - stirling_mu(b);
    exponent.exp() * ((a / c).sqrt() * b.sqrt() * INV_SQRT_2PI)
}

/// `xᵃ yᵇ / B(a, b)` for valid shapes and `x, y` in `(0, 1)`.
#[inline]
pub(super) fn beta_prefactor(a: f64, b: f64, x: f64, y: f64) -> f64 {
    if a >= SHIFT_TO && b >= SHIFT_TO {
        return beta_prefactor_large(a, b, x, y);
    }
    // Shifting by n and m steps adds about n·|ln x| + m·|ln y| ulps of
    // absolute error to the exponent, so it only pays off when that is
    // smaller than the error of three ln Γ evaluations.
    let n = if a < SHIFT_TO {
        (SHIFT_TO - a).ceil()
    } else {
        0.0
    };
    let m = if b < SHIFT_TO {
        (SHIFT_TO - b).ceil()
    } else {
        0.0
    };
    let shift_cost = n * abs_ln_estimate(x) + m * abs_ln_estimate(y);
    if x >= 1e-30 && y >= 1e-30 && a + b < 1e15 && shift_cost <= 24.0 {
        // Shift the small shapes up by whole steps:
        // xᵃyᵇ/B(a,b) = x^A y^B/B(A,B) · (a)ₙ (b)ₘ / ((a+b)ₙ₊ₘ xⁿ yᵐ).
        // At most 10 steps each, so nothing below can overflow.
        let mut big_a = a;
        let mut big_b = b;
        let mut c = a + b;
        let mut num = 1.0;
        let mut den = 1.0;
        while big_a < SHIFT_TO {
            num *= big_a;
            den *= c * x;
            big_a += 1.0;
            c += 1.0;
        }
        while big_b < SHIFT_TO {
            num *= big_b;
            den *= c * y;
            big_b += 1.0;
            c += 1.0;
        }
        return beta_prefactor_large(big_a, big_b, x, y) * (num / den);
    }
    // Extreme arguments: plain logarithms (the conditioning is poor there
    // anyway).
    let ln_b = ln_beta(a, b).unwrap_or(f64::NAN);
    (a * x.ln() + b * y.ln() - ln_b).exp()
}

/// The continued fraction `K` with `I_x(a, b) = xᵃyᵇ/(a B(a,b)) · K`:
/// `K = 1/(1 + d₁/(1 + d₂/(1 + …)))`, with
/// `d₂ₘ₊₁ = −(a+m)(a+b+m)x / ((a+2m)(a+2m+1))` and
/// `d₂ₘ = m(b−m)x / ((a+2m−1)(a+2m))`.
#[inline]
fn continued_fraction(a: f64, b: f64, x: f64) -> Result<f64> {
    const BIG: f64 = 1e100;
    let c = a + b;
    // Convergents A/B of f = 1 + d₁/(1 + d₂/(1 + …)); K = 1/f.
    let d1 = -c * x / (a + 1.0);
    let (mut a_prev, mut a_cur) = (1.0, 1.0 + d1);
    let (mut b_prev, mut b_cur) = (1.0, 1.0);
    let mut f = a_cur;
    for m in 1..MAX_ITER {
        let fm = m as f64;
        let m2 = 2.0 * fm;
        let even = fm * (b - fm) * x / ((a + m2 - 1.0) * (a + m2));
        let odd = -(a + fm) * (c + fm) * x / ((a + m2) * (a + m2 + 1.0));
        // Two steps of Aₙ = Aₙ₋₁ + dₙ·Aₙ₋₂.
        let a_mid = a_cur + even * a_prev;
        let b_mid = b_cur + even * b_prev;
        let a_next = a_mid + odd * a_cur;
        let b_next = b_mid + odd * b_cur;
        a_prev = a_mid;
        b_prev = b_mid;
        a_cur = a_next;
        b_cur = b_next;
        // Keep the convergents in range (they can grow or decay
        // geometrically); dividing by |Bₙ| leaves every ratio unchanged.
        let mag = b_cur.abs();
        if !(1.0 / BIG..=BIG).contains(&mag) && mag > 0.0 {
            let s = 1.0 / mag;
            a_prev *= s;
            a_cur *= s;
            b_prev *= s;
            b_cur *= s;
        }
        if b_cur != 0.0 {
            let f_new = a_cur / b_cur;
            if (f_new - f).abs() <= f64::EPSILON * 0.5 * f_new.abs() {
                return Ok(1.0 / f_new);
            }
            f = f_new;
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "incomplete beta continued fraction",
        iterations: MAX_ITER,
    })
}

/// `I_x(a, b)` and the prefactor `xᵃyᵇ/B(a, b)`, for valid shapes and
/// `x` in `(0, 1)`.
pub(super) fn beta_eval(a: f64, b: f64, x: f64) -> Result<(f64, f64)> {
    let y = 1.0 - x;
    let prefactor = beta_prefactor(a, b, x, y);
    let value = if x < (a + 1.0) / (a + b + 2.0) {
        prefactor / a * continued_fraction(a, b, x)?
    } else {
        1.0 - prefactor / b * continued_fraction(b, a, y)?
    };
    Ok((value, prefactor))
}

/// The regularized incomplete beta function `I_x(a, b)`, for `a, b > 0`
/// and `x` in `[0, 1]`.
///
/// This is the CDF of the Beta(a, b) distribution.
pub fn beta_inc(a: f64, b: f64, x: f64) -> Result<f64> {
    check_beta_args(a, b)?;
    if x.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(0.0..=1.0).contains(&x) {
        return Err(invalid("incomplete beta needs x in [0, 1]"));
    }
    if x == 0.0 || x == 1.0 {
        return Ok(x);
    }
    Ok(beta_eval(a, b, x)?.0)
}

/// Initial guess for the inverse (Numerical Recipes, 3rd ed.), for p <= ½.
fn beta_inv_guess(a: f64, b: f64, p: f64) -> f64 {
    let x0 = if a >= 1.0 && b >= 1.0 {
        let t = (-2.0 * p.ln()).sqrt();
        let x = -((2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t);
        let al = (x * x - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = x * (al + h).sqrt() / h
            - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * (2.0 * w).exp())
    } else {
        let lna = (a / (a + b)).ln();
        let lnb = (b / (a + b)).ln();
        let t = (a * lna).exp() / a;
        let u = (b * lnb).exp() / b;
        let w = t + u;
        if p < t / w {
            (a * w * p).powf(1.0 / a)
        } else {
            1.0 - (b * w * (1.0 - p)).powf(1.0 / b)
        }
    };
    if x0.is_finite() && x0 > 0.0 && x0 < 1.0 {
        x0
    } else {
        0.5
    }
}

/// The inverse of `I_·(a, b)`: the `x` in `[0, 1]` with `I_x(a, b) = p`.
pub fn beta_inc_inv(a: f64, b: f64, p: f64) -> Result<f64> {
    check_beta_args(a, b)?;
    if !(0.0..=1.0).contains(&p) {
        return Err(invalid("beta_inc_inv needs p in [0, 1]"));
    }
    if p == 0.0 || p == 1.0 {
        return Ok(p);
    }
    // For upper-half probabilities, use the symmetry I_x(a, b) = 1 − I_{1−x}(b, a)
    // so that the target stays small and precise.
    if p > 0.5 {
        return Ok(1.0 - beta_inc_inv(b, a, 1.0 - p)?);
    }
    const MAX: usize = 300;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut x = beta_inv_guess(a, b, p);
    for _ in 0..MAX {
        let (value, prefactor) = beta_eval(a, b, x)?;
        let f = value - p;
        if f == 0.0 {
            return Ok(x);
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let y = 1.0 - x;
        // f' = x^(a−1) y^(b−1) / B(a, b); f''/f' = (a−1)/x − (b−1)/y.
        let density = prefactor / (x * y);
        let mut next = f64::NAN;
        if density > 0.0 && density.is_finite() {
            let t = f / density;
            if t.abs() <= 2.0 * f64::EPSILON * x.abs() {
                // Converged to within rounding.
                return Ok(x);
            }
            let curv = (a - 1.0) / x - (b - 1.0) / y;
            let denom = 1.0 - 0.5 * t * curv;
            next = if denom > 0.5 && denom < 2.0 {
                x - t / denom
            } else {
                x - t
            };
            // Halley converges cubically: once a step is below 1e-7 of x
            // (and curvature is mild), the next error is ~1e-21 relative,
            // far below one ulp, so the step can be taken without another
            // evaluation to confirm it.
            if t.abs() <= 1e-7 * x.abs() && (denom - 1.0).abs() < 1e-3 && next > lo && next < hi {
                return Ok(next);
            }
        }
        if !(next > lo && next < hi) {
            // Geometric bisection toward 0: for small shapes the root can be
            // astronomically small (Beta(0.001, 0.001) at p = 0.025 is below
            // the smallest f64), and halving linearly would take over 1000
            // steps.
            next = if lo <= 0.0 {
                hi / 16.0
            } else if hi / lo > 16.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            };
        }
        let width_done = hi - lo <= 4.0 * f64::EPSILON * hi || hi <= f64::MIN_POSITIVE;
        if (next - x).abs() <= 2.0 * f64::EPSILON * next.abs() || width_done {
            return Ok(next);
        }
        x = next;
    }
    Err(StatError::NoConvergence {
        algorithm: "incomplete beta inversion",
        iterations: MAX,
    })
}
