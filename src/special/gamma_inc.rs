//! The regularized incomplete gamma functions `P(a, x)`, `Q(a, x)` and
//! their inverses.
//!
//! Method, in order of preference:
//!
//! * `a = ½`: `P = erf(√x)`, `Q = erfc(√x)` (the χ²₁ distribution).
//! * Integer or half-integer `a < 30` with `x ≥ a`: the finite sums
//!   `Q(n, x) = e^(−x) Σ xᵏ/k!` and its half-integer analogue. These cover
//!   every Poisson CDF and every χ² CDF with fewer than 60 degrees of
//!   freedom in at most 30 multiply-adds.
//! * `x < a + 1`: the power series for `P`.
//! * otherwise: the Legendre continued fraction for `Q`, evaluated with the
//!   forward (Wallis) recurrence, which keeps divisions off the critical path.
//!
//! The common factor `xᵃ e^(−x) / Γ(a)` is computed from the Lanczos
//! approximation as `exp(a·log1pmx(d) − (g − ½)·d) · √(t/2π) / L(a)` with
//! `t = a + g − ½` and `d = (x − t)/t`, which avoids the catastrophic
//! cancellation of `a ln x − x − ln Γ(a)` when `a` is large and `x ≈ a`.
//!
//! The inverses use Halley's method (the second derivative of `P` is free)
//! inside a bracket that is narrowed at every step, so they cannot diverge.
//! Nothing here allocates or panics.

use super::{ln_gamma, stirling_mu};
use crate::error::{invalid, Result, StatError};
use core::f64::consts::FRAC_2_SQRT_PI as TWO_OVER_SQRT_PI;

use crate::special::erf::{erf, erfc};

/// `1/√(2π)`.
const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
/// Iteration limit for the series and the continued fraction.
const MAX_ITER: usize = 100_000;
/// The finite sums are used for integer and half-integer `a` below this.
const FINITE_SUM_LIMIT: f64 = 30.0;

pub(super) fn check_gamma_args(a: f64, x: f64) -> Result<()> {
    if a.is_nan() || x.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(a > 0.0) || !a.is_finite() {
        return Err(invalid("incomplete gamma needs finite a > 0"));
    }
    if x < 0.0 {
        return Err(invalid("incomplete gamma needs x >= 0"));
    }
    Ok(())
}

/// `ln(1 + d) − d`, accurate for small `|d|` too. Needs `d > −1`.
#[inline]
pub(crate) fn log1pmx(d: f64) -> f64 {
    if d.abs() > 0.25 {
        return d.ln_1p() - d;
    }
    // ln(1 + d) = 2 atanh(s) with s = d/(2 + d), so
    // ln(1 + d) − d = s · (2(s²/3 + s⁴/5 + …) − d), with no cancellation.
    // |s| ≤ 1/7, so eleven terms reach full precision.
    let s = d / (2.0 + d);
    let s2 = s * s;
    let series = s2
        * (1.0 / 3.0
            + s2 * (1.0 / 5.0
                + s2 * (1.0 / 7.0
                    + s2 * (1.0 / 9.0
                        + s2 * (1.0 / 11.0
                            + s2 * (1.0 / 13.0
                                + s2 * (1.0 / 15.0
                                    + s2 * (1.0 / 17.0
                                        + s2 * (1.0 / 19.0 + s2 * (1.0 / 21.0 + s2 / 23.0))))))))));
    s * (2.0 * series - d)
}

/// `|ln x|` to within about 0.7, from the exponent bits alone.
#[inline(always)]
pub(super) fn abs_ln_estimate(x: f64) -> f64 {
    let biased = ((x.to_bits() >> 52) as u16) & 0x7ff;
    (i64::from(biased) - 1023).abs() as f64 * core::f64::consts::LN_2
}

/// `xᵃ e^(−x) / Γ(a)` for `a ≥ 10`, from Stirling's formula:
/// `√(a/2π) · exp(a·log1pmx((x − a)/a) − μ(a))`.
#[inline]
fn gamma_prefactor_large(a: f64, x: f64) -> f64 {
    let d = (x - a) / a;
    let exponent = if d.abs() < 0.5 {
        a * log1pmx(d)
    } else {
        // Far from the peak nothing cancels. ln(x/a) rounds once; only when
        // x/a would lose bits to underflow is it split into ln x − ln a.
        let r = x / a;
        let ln_r = if r >= f64::MIN_POSITIVE {
            r.ln()
        } else {
            x.ln() - a.ln()
        };
        a * ln_r + (a - x)
    };
    (exponent - stirling_mu(a)).exp() * (a.sqrt() * INV_SQRT_2PI)
}

/// `xᵃ e^(−x) / Γ(a)` for `a > 0`, `x > 0`.
///
/// Computing this as `exp(a ln x − x − ln Γ(a))` loses about `a ln x` ulps
/// to cancellation when `x ≈ a`; instead small `a` is shifted up to
/// `A = a + n ≥ 10` with `xᵃe^(−x)/Γ(a) = x^A e^(−x)/Γ(A) · Π (a+k)/x`.
#[inline]
pub(super) fn gamma_prefactor(a: f64, x: f64) -> f64 {
    if a >= 10.0 {
        return gamma_prefactor_large(a, x);
    }
    // Shifting by n steps adds about n·|ln x| ulps of absolute error to the
    // exponent, so it only pays off near the peak; for a < 1 the plain form
    // has nothing large to cancel.
    let steps = (10.0 - a).ceil();
    if a < 1.0 || !(1e-20..=1e20).contains(&x) || steps * abs_ln_estimate(x) > 24.0 {
        return (a * x.ln() - x - ln_gamma(a)).exp();
    }
    // Π (a+k) and xⁿ separately, so the loop has no division; with
    // 1 <= a < 10 and 1e-20 <= x <= 1e20 neither can overflow (n <= 9).
    let mut big_a = a;
    let mut num = 1.0;
    let mut xn = 1.0;
    while big_a < 10.0 {
        num *= big_a;
        xn *= x;
        big_a += 1.0;
    }
    gamma_prefactor_large(big_a, x) * (num / xn)
}

/// Result of one evaluation: both tails and the prefactor `xᵃe^(−x)/Γ(a)`
/// (so the density, `prefactor / x`, is free for Newton steps).
#[derive(Clone, Copy)]
pub(super) struct GammaEval {
    pub(super) p: f64,
    pub(super) q: f64,
    pub(super) prefactor: f64,
}

/// Series for P(a, x) / prefactor; converges quickly for x < a + 1.
#[inline]
fn series_sum(a: f64, x: f64) -> Result<f64> {
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del <= sum * (f64::EPSILON * 0.5) {
            return Ok(sum);
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "incomplete gamma series",
        iterations: MAX_ITER,
    })
}

/// Continued fraction for Q(a, x) / prefactor, for x ≥ a + 1:
/// `1/(x+1−a − 1(1−a)/(x+3−a − 2(2−a)/(x+5−a − …)))`.
///
/// Evaluated with the forward recurrence `Aₙ = bₙAₙ₋₁ + aₙAₙ₋₂` (likewise
/// `B`), rescaled when it grows; the convergents' division is off the
/// recurrence's critical path, unlike Lentz's method which divides twice
/// per step in the loop-carried chain.
#[inline]
fn continued_fraction(a: f64, x: f64) -> Result<f64> {
    const BIG: f64 = 1e100;
    let mut b = x + 1.0 - a;
    // Convergents of f = b0 + a1/(b1 + …); the result is 1/f.
    // Start normalized (divided by b), so that huge x cannot overflow.
    let (mut a_prev, mut a_cur) = (1.0 / b, 1.0);
    let (mut b_prev, mut b_cur) = (0.0, 1.0 / b);
    let mut f = b;
    for i in 1..MAX_ITER {
        let fi = i as f64;
        let an = fi * (a - fi);
        b += 2.0;
        let a_next = b * a_cur + an * a_prev;
        let b_next = b * b_cur + an * b_prev;
        a_prev = a_cur;
        a_cur = a_next;
        b_prev = b_cur;
        b_cur = b_next;
        // Keep the convergents in range; rescaling leaves every ratio
        // unchanged. Here every bₙ >= 2, so the convergents only grow.
        let mag = a_cur.abs();
        if mag > BIG {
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
        algorithm: "incomplete gamma continued fraction",
        iterations: MAX_ITER,
    })
}

/// `Q(n, x) = e^(−x) Σ_{k<n} xᵏ/k!` for integer `n ≥ 1`, `x < 700`.
#[inline]
fn finite_q_integer(n: f64, x: f64, e: f64) -> f64 {
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    while k < n {
        term *= x / k;
        sum += term;
        k += 1.0;
    }
    sum * e
}

/// `Q(n + ½, x) = erfc(√x) + e^(−x) Σ_{k=1}^{n} x^(k−½)/Γ(k+½)`.
#[inline]
fn finite_q_half(a: f64, x: f64, e: f64) -> f64 {
    let rx = x.sqrt();
    let mut term = TWO_OVER_SQRT_PI * rx;
    let mut sum = 0.0;
    let mut k = 1.5;
    while k <= a {
        sum += term;
        term *= x / k;
        k += 1.0;
    }
    erfc(rx) + sum * e
}

/// P, Q and the prefactor for valid `a > 0`, finite `x > 0`.
pub(super) fn gamma_pq(a: f64, x: f64) -> Result<GammaEval> {
    if a == 0.5 {
        // xᵃe^(−x)/Γ(½) = √x e^(−x) / √π.
        let r = x.sqrt();
        return Ok(GammaEval {
            p: erf(r),
            q: erfc(r),
            prefactor: 0.5 * TWO_OVER_SQRT_PI * r * (-x).exp(),
        });
    }
    // With x >= a, P is at least about ½, so neither P = 1 − Q nor Q
    // itself loses precision.
    if a < FINITE_SUM_LIMIT && x >= a && x < 700.0 {
        let twice = 2.0 * a;
        if twice == twice.floor() {
            let e = (-x).exp();
            let q = if a == a.floor() {
                finite_q_integer(a, x, e)
            } else {
                finite_q_half(a, x, e)
            };
            return Ok(GammaEval {
                p: 1.0 - q,
                q,
                prefactor: gamma_prefactor(a, x),
            });
        }
    }
    let prefactor = gamma_prefactor(a, x);
    if x < a + 1.0 {
        let p = series_sum(a, x)? * prefactor;
        Ok(GammaEval {
            p,
            q: 1.0 - p,
            prefactor,
        })
    } else {
        // The fraction is below 1 here, so a vanishing prefactor means Q
        // underflows; skip the iteration.
        let q = if prefactor == 0.0 {
            0.0
        } else {
            continued_fraction(a, x)? * prefactor
        };
        Ok(GammaEval {
            p: 1.0 - q,
            q,
            prefactor,
        })
    }
}

/// The regularized lower incomplete gamma function
/// `P(a, x) = γ(a, x) / Γ(a)`, for `a > 0`, `x >= 0`.
///
/// This is the CDF of the Gamma(a, 1) distribution.
pub fn gamma_p(a: f64, x: f64) -> Result<f64> {
    check_gamma_args(a, x)?;
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == f64::INFINITY {
        return Ok(1.0);
    }
    Ok(gamma_pq(a, x)?.p)
}

/// The regularized upper incomplete gamma function
/// `Q(a, x) = 1 − P(a, x)`, computed directly so small tails keep their
/// precision.
pub fn gamma_q(a: f64, x: f64) -> Result<f64> {
    check_gamma_args(a, x)?;
    if x == 0.0 {
        return Ok(1.0);
    }
    if x == f64::INFINITY {
        return Ok(0.0);
    }
    Ok(gamma_pq(a, x)?.q)
}

/// Initial guess for the inverse of P(a, ·) (Numerical Recipes, 3rd ed.),
/// given both `p` and `q = 1 − p` so that tiny upper tails keep their
/// precision.
fn gamma_inv_guess(a: f64, p: f64, q: f64) -> f64 {
    if a > 1.0 {
        let pp = if p < 0.5 { p } else { q };
        let t = (-2.0 * pp.ln()).sqrt();
        let mut x = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if p < 0.5 {
            x = -x;
        }
        (a * (1.0 - 1.0 / (9.0 * a) - x / (3.0 * a.sqrt())).powi(3)).max(1e-3)
    } else {
        let t = 1.0 - a * (0.253 + a * 0.12);
        if p < t {
            (p / t).powf(1.0 / a)
        } else {
            // 1 − (p − t)/(1 − t) = q/(1 − t).
            1.0 - (q / (1.0 - t)).ln()
        }
    }
}

/// Solves `P(a, x) = target` (or `Q(a, x) = target` when `upper`) by
/// Halley's method, safeguarded by a bracket `[lo, hi]` that shrinks with
/// every evaluation.
fn gamma_inv_halley(a: f64, target: f64, upper: bool, x0: f64) -> Result<f64> {
    const MAX: usize = 300;
    let mut lo = 0.0_f64;
    let mut hi = f64::INFINITY;
    let mut x = if x0.is_finite() && x0 > 0.0 {
        x0
    } else {
        a.max(1.0)
    };
    for _ in 0..MAX {
        let e = gamma_pq(a, x)?;
        // f is increasing in x in both cases.
        let f = if upper { target - e.q } else { e.p - target };
        if f == 0.0 {
            return Ok(x);
        }
        if f < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let density = e.prefactor / x;
        let mut next = f64::NAN;
        if density > 0.0 && density.is_finite() {
            let t = f / density;
            if t.abs() <= 2.0 * f64::EPSILON * x.abs() {
                // Converged to within rounding.
                return Ok(x);
            }
            // f''/f' = (a − 1)/x − 1 for the gamma density.
            let curv = (a - 1.0) / x - 1.0;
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
            // Fall back to (geometric) bisection of the bracket.
            next = if hi == f64::INFINITY {
                x * 4.0
            } else if lo <= 0.0 {
                hi / 16.0
            } else if hi / lo > 16.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * (lo + hi)
            };
        }
        let width_done =
            hi.is_finite() && (hi - lo <= 4.0 * f64::EPSILON * hi || hi <= f64::MIN_POSITIVE);
        if (next - x).abs() <= 2.0 * f64::EPSILON * next.abs() || width_done {
            return Ok(next);
        }
        x = next;
    }
    Err(StatError::NoConvergence {
        algorithm: "incomplete gamma inversion",
        iterations: MAX,
    })
}

/// The inverse of `P(a, ·)`: the `x` with `P(a, x) = p`, for `p` in `[0, 1]`.
pub fn gamma_p_inv(a: f64, p: f64) -> Result<f64> {
    check_gamma_args(a, 0.0)?;
    if !(0.0..=1.0).contains(&p) {
        return Err(invalid("gamma_p_inv needs p in [0, 1]"));
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if p == 1.0 {
        return Ok(f64::INFINITY);
    }
    // For upper-half probabilities, inverting Q keeps more precision.
    if p > 0.9 {
        return gamma_q_inv(a, 1.0 - p);
    }
    gamma_inv_halley(a, p, false, gamma_inv_guess(a, p, 1.0 - p))
}

/// The inverse of `Q(a, ·)`: the `x` with `Q(a, x) = q`, for `q` in `[0, 1]`.
pub fn gamma_q_inv(a: f64, q: f64) -> Result<f64> {
    check_gamma_args(a, 0.0)?;
    if !(0.0..=1.0).contains(&q) {
        return Err(invalid("gamma_q_inv needs q in [0, 1]"));
    }
    if q == 0.0 {
        return Ok(f64::INFINITY);
    }
    if q == 1.0 {
        return Ok(0.0);
    }
    if q > 0.1 {
        return gamma_p_inv(a, 1.0 - q);
    }
    gamma_inv_halley(a, q, true, gamma_inv_guess(a, 1.0 - q, q))
}
