//! Special functions: the gamma and beta families, the error function and
//! their inverses.
//!
//! These are the hidden backbone of every p-value: the χ², Poisson and
//! gamma CDFs are regularized incomplete gamma functions, and the Student-t,
//! F and binomial CDFs are regularized incomplete beta functions.
//!
//! Functions defined on the whole real line (or with only isolated poles)
//! return `f64` and give `NaN` outside their domain, like `f64::ln`.
//! Functions with a restricted parameter domain return [`Result`].

use std::f64::consts::PI;

use crate::error::{invalid, Result, StatError};
use crate::numeric::invert_monotone;

/// `ln(√(2π))`.
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;
/// Tiny number used by Lentz's method to avoid division by zero.
const FPMIN: f64 = 1e-300;
/// Iteration limit for series and continued fractions.
const MAX_ITER: usize = 100_000;

/// Lanczos approximation coefficients, g = 7, n = 9.
const LANCZOS_G: f64 = 7.0;
const LANCZOS: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

fn lanczos_sum(x: f64) -> f64 {
    // x here is (z - 1).
    let mut a = LANCZOS[0];
    for (i, c) in LANCZOS.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    a
}

/// The gamma function Γ(x).
///
/// Exact for positive integers up to 171 (where it is `(x-1)!`). Returns
/// `NaN` at the poles (zero and negative integers) and for NaN input, and
/// `+inf` when the result overflows.
pub fn gamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x <= 0.0 && x == x.floor() {
        return f64::NAN;
    }
    if x == x.floor() && x <= 171.0 {
        return factorial(x as u64 - 1);
    }
    if x < 0.5 {
        // Reflection formula.
        return PI / ((PI * x).sin() * gamma(1.0 - x));
    }
    if x > 171.7 {
        return f64::INFINITY;
    }
    let z = x - 1.0;
    let t = z + LANCZOS_G + 0.5;
    // Split the power to avoid intermediate overflow near the upper limit.
    let half = t.powf((z + 0.5) / 2.0);
    (2.0 * PI).sqrt() * half * (-t).exp() * half * lanczos_sum(z)
}

/// The natural log of `|Γ(x)|`.
///
/// Returns `+inf` at the poles (zero and negative integers) and `NaN` for
/// NaN input.
pub fn ln_gamma(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x <= 0.0 && x == x.floor() {
        return f64::INFINITY;
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    if x.abs() < 1e-8 {
        // Γ(x) = 1/x − γ + O(x), so ln|Γ(x)| = −ln|x| − γx + O(x²). Needed
        // for subnormal x, where π / sin(πx) below would overflow.
        return -x.abs().ln() - 0.577_215_664_901_532_9 * x;
    }
    if x < 0.5 {
        // Reflection: ln|Γ(x)| = ln(π / |sin(πx)|) − ln|Γ(1 − x)|.
        return (PI / (PI * x).sin().abs()).ln() - ln_gamma(1.0 - x);
    }
    if x > 1e15 {
        // Stirling's series; Lanczos loses accuracy at astronomically large x.
        return (x - 0.5) * x.ln() - x + LN_SQRT_2PI + 1.0 / (12.0 * x);
    }
    let z = x - 1.0;
    let t = z + LANCZOS_G + 0.5;
    LN_SQRT_2PI + (z + 0.5) * t.ln() - t + lanczos_sum(z).ln()
}

/// The digamma function ψ(x) = d/dx ln Γ(x).
///
/// Returns `NaN` at the poles (zero and negative integers).
pub fn digamma(x: f64) -> f64 {
    if x.is_nan() || (x <= 0.0 && x == x.floor()) {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x < 0.0 {
        // Reflection: ψ(1 − x) − ψ(x) = π cot(πx).
        return digamma(1.0 - x) - PI / (PI * x).tan();
    }
    let mut x = x;
    let mut result = 0.0;
    // Recurrence ψ(x) = ψ(x + 1) − 1/x moves x into the asymptotic range.
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // Asymptotic series with Bernoulli-number coefficients.
    let series = inv2
        * (1.0 / 12.0
            - inv2
                * (1.0 / 120.0
                    - inv2
                        * (1.0 / 252.0
                            - inv2
                                * (1.0 / 240.0 - inv2 * (1.0 / 132.0 - inv2 * 691.0 / 32760.0)))));
    result + x.ln() - 0.5 * inv - series
}

/// `n!` as `f64`. Exact (correctly rounded) up to `170!`, `+inf` beyond.
pub fn factorial(n: u64) -> f64 {
    if n > 170 {
        return f64::INFINITY;
    }
    (1..=n).fold(1.0, |acc, k| acc * k as f64)
}

/// `ln(n!)`.
pub fn ln_factorial(n: u64) -> f64 {
    if n <= 170 {
        factorial(n).ln()
    } else {
        ln_gamma(n as f64 + 1.0)
    }
}

/// The binomial coefficient `C(n, k)` as `f64` (0 when `k > n`).
///
/// Exact while the result fits in 53 bits; beyond that it is computed in log
/// space and accurate to about 1e-13 relative.
pub fn binomial(n: u64, k: u64) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    // Multiplicative formula stays exact while intermediate values fit.
    let mut acc: u128 = 1;
    for i in 0..k {
        acc = acc * (n - i) as u128 / (i + 1) as u128;
        if acc > (1u128 << 100) {
            return ln_binomial(n, k).exp().round();
        }
    }
    acc as f64
}

/// `ln C(n, k)`. Returns `-inf` when `k > n`.
pub fn ln_binomial(n: u64, k: u64) -> f64 {
    if k > n {
        return f64::NEG_INFINITY;
    }
    ln_factorial(n) - ln_factorial(k) - ln_factorial(n - k)
}

/// The beta function B(a, b) = Γ(a)Γ(b)/Γ(a+b), for `a, b > 0`.
pub fn beta(a: f64, b: f64) -> Result<f64> {
    Ok(ln_beta(a, b)?.exp())
}

/// `ln B(a, b)`, for `a, b > 0`.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    if !(a > 0.0 && b > 0.0) {
        return Err(invalid("beta needs a > 0 and b > 0"));
    }
    let (small, large) = if a < b { (a, b) } else { (b, a) };
    if large < 30.0 {
        return Ok(ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b));
    }
    // ln Γ(large) − ln Γ(small + large) suffers cancellation when computed
    // directly; expand both with Stirling's series and subtract analytically.
    let sum = small + large;
    let diff = -(large - 0.5) * (small / large).ln_1p() - small * sum.ln()
        + small
        + stirling_correction(large)
        - stirling_correction(sum);
    Ok(ln_gamma(small) + diff)
}

/// `ln Γ(x) − [(x − ½) ln x − x + ln √(2π)]`, accurate for `x >= 30`.
fn stirling_correction(x: f64) -> f64 {
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
}

// ---------------------------------------------------------------------------
// Incomplete gamma
// ---------------------------------------------------------------------------

fn check_gamma_args(a: f64, x: f64) -> Result<()> {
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

/// `x^a e^(−x) / Γ(a)`, computed in log space.
fn gamma_prefactor(a: f64, x: f64) -> f64 {
    (a * x.ln() - x - ln_gamma(a)).exp()
}

/// Series for P(a, x); converges quickly for x < a + 1.
fn gamma_p_series(a: f64, x: f64) -> Result<f64> {
    let mut ap = a;
    let mut del = 1.0 / a;
    let mut sum = del;
    for _ in 0..MAX_ITER {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if del.abs() < sum.abs() * f64::EPSILON {
            return Ok(sum * gamma_prefactor(a, x));
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "incomplete gamma series",
        iterations: MAX_ITER,
    })
}

/// Continued fraction for Q(a, x) (modified Lentz); converges for x >= a + 1.
fn gamma_q_cf(a: f64, x: f64) -> Result<f64> {
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..MAX_ITER {
        let an = -(i as f64) * (i as f64 - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < f64::EPSILON {
            return Ok(gamma_prefactor(a, x) * h);
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "incomplete gamma continued fraction",
        iterations: MAX_ITER,
    })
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
    if x < a + 1.0 {
        gamma_p_series(a, x)
    } else {
        Ok(1.0 - gamma_q_cf(a, x)?)
    }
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
    if x < a + 1.0 {
        Ok(1.0 - gamma_p_series(a, x)?)
    } else {
        gamma_q_cf(a, x)
    }
}

/// Initial guess for the inverse of P(a, ·) (Numerical Recipes, 3rd ed.).
fn gamma_inv_guess(a: f64, p: f64) -> f64 {
    if a > 1.0 {
        let pp = if p < 0.5 { p } else { 1.0 - p };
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
            1.0 - (1.0 - (p - t) / (1.0 - t)).ln()
        }
    }
}

/// An upper bound `hi` with `P(a, hi) >= p`, found by doubling.
fn gamma_upper_bracket(a: f64, start: f64, upper_tail: bool, target: f64) -> Result<f64> {
    let mut hi = start.max(a).max(1.0);
    for _ in 0..2000 {
        let reached = if upper_tail {
            gamma_q(a, hi)? <= target
        } else {
            gamma_p(a, hi)? >= target
        };
        if reached {
            return Ok(hi);
        }
        hi *= 2.0;
    }
    Ok(hi)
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
    let x0 = gamma_inv_guess(a, p);
    let hi = gamma_upper_bracket(a, x0, false, p)?;
    invert_monotone(
        |x| Ok((gamma_p(a, x)?, gamma_density(a, x))),
        p,
        0.0,
        hi,
        x0,
        true,
    )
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
    let x0 = gamma_inv_guess(a, 1.0 - q);
    let hi = gamma_upper_bracket(a, x0, true, q)?;
    // Q is decreasing: invert the increasing function −Q.
    invert_monotone(
        |x| Ok((-gamma_q(a, x)?, gamma_density(a, x))),
        -q,
        0.0,
        hi,
        x0,
        true,
    )
}

/// The Gamma(a, 1) density, the derivative of P(a, x).
fn gamma_density(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return if a < 1.0 {
            f64::INFINITY
        } else if a == 1.0 {
            1.0
        } else {
            0.0
        };
    }
    ((a - 1.0) * x.ln() - x - ln_gamma(a)).exp()
}

// ---------------------------------------------------------------------------
// Incomplete beta
// ---------------------------------------------------------------------------

fn check_beta_args(a: f64, b: f64) -> Result<()> {
    if a.is_nan() || b.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) {
        return Err(invalid("incomplete beta needs finite a > 0 and b > 0"));
    }
    Ok(())
}

/// Continued fraction for the incomplete beta function (modified Lentz).
fn beta_cf(a: f64, b: f64, x: f64) -> Result<f64> {
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..MAX_ITER {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < f64::EPSILON {
            return Ok(h);
        }
    }
    Err(StatError::NoConvergence {
        algorithm: "incomplete beta continued fraction",
        iterations: MAX_ITER,
    })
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
    let ln_front = a * x.ln() + b * (-x).ln_1p() - ln_beta(a, b)?;
    // Divide by a (or b) in log space: for tiny shapes both the prefactor
    // and the shape can be subnormal, and dividing them directly loses all
    // precision.
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((ln_front - a.ln()).exp() * beta_cf(a, b, x)?)
    } else {
        Ok(1.0 - (ln_front - b.ln()).exp() * beta_cf(b, a, 1.0 - x)?)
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
    // Initial guess (Numerical Recipes, 3rd ed.).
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
    let lb = ln_beta(a, b)?;
    let density = move |x: f64| -> f64 {
        if x <= 0.0 || x >= 1.0 {
            return 0.0;
        }
        ((a - 1.0) * x.ln() + (b - 1.0) * (-x).ln_1p() - lb).exp()
    };
    let x0 = if x0.is_finite() && x0 > 0.0 && x0 < 1.0 {
        x0
    } else {
        0.5
    };
    invert_monotone(
        |x| Ok((beta_inc(a, b, x)?, density(x))),
        p,
        0.0,
        1.0,
        x0,
        // Geometric bisection toward 0: for small shapes the root can be
        // astronomically small (Beta(0.001, 0.001) at p = 0.025 is below
        // the smallest f64), and halving linearly would need over 1000 steps.
        true,
    )
}

// ---------------------------------------------------------------------------
// Error function
// ---------------------------------------------------------------------------

/// The error function `erf(x) = 2/√π ∫₀ˣ e^(−t²) dt`.
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.abs() < 1e-10 {
        return 2.0 / PI.sqrt() * x;
    }
    // erf(x) = sign(x) · P(1/2, x²). Arguments are always valid here.
    let p = gamma_p(0.5, x * x).unwrap_or(1.0);
    if x < 0.0 {
        -p
    } else {
        p
    }
}

/// The complementary error function `erfc(x) = 1 − erf(x)`, accurate in
/// the far tail where `1 − erf(x)` would round to zero.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 1e-10 {
        return 1.0 - 2.0 / PI.sqrt() * x;
    }
    gamma_q(0.5, x * x).unwrap_or(0.0)
}

/// Winitzki's approximation to the inverse error function, used as a
/// starting point. `ln_1m_y2` is `ln(1 − y²)`.
fn erf_inv_guess(ln_1m_y2: f64) -> f64 {
    const A: f64 = 0.147;
    let t = 2.0 / (PI * A) + ln_1m_y2 / 2.0;
    ((t * t - ln_1m_y2 / A).sqrt() - t).sqrt()
}

/// The inverse error function: the `x` with `erf(x) = y`, for `y` in `[−1, 1]`.
pub fn erf_inv(y: f64) -> Result<f64> {
    if y.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(-1.0..=1.0).contains(&y) {
        return Err(invalid("erf_inv needs y in [-1, 1]"));
    }
    if y == 0.0 {
        return Ok(0.0);
    }
    if y.abs() > 0.5 {
        // Near ±1, work with erfc for precision.
        let x = erfc_inv(1.0 - y.abs())?;
        return Ok(x.copysign(y));
    }
    let target = y.abs();
    let mut x = erf_inv_guess((1.0 - target * target).ln());
    // Halley iterations: f = erf(x) − y, f' = 2/√π e^(−x²), f''/f' = −2x.
    for _ in 0..50 {
        let f = erf(x) - target;
        let fp = 2.0 / PI.sqrt() * (-x * x).exp();
        let step = f / (fp * (1.0 + x * f / fp));
        x -= step;
        if step.abs() <= 4.0 * f64::EPSILON * x.abs() {
            break;
        }
    }
    Ok(x.copysign(y))
}

/// The inverse complementary error function: the `x` with `erfc(x) = z`,
/// for `z` in `[0, 2]`.
pub fn erfc_inv(z: f64) -> Result<f64> {
    if z.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(0.0..=2.0).contains(&z) {
        return Err(invalid("erfc_inv needs z in [0, 2]"));
    }
    if z == 0.0 {
        return Ok(f64::INFINITY);
    }
    if z == 2.0 {
        return Ok(f64::NEG_INFINITY);
    }
    if z > 1.0 {
        return Ok(-erfc_inv(2.0 - z)?);
    }
    if z > 0.5 {
        return erf_inv(1.0 - z);
    }
    // ln(1 − y²) with y = 1 − z, i.e. ln(z (2 − z)), without cancellation.
    let mut x = erf_inv_guess(z.ln() + (2.0 - z).ln());
    // Halley on f = erfc(x) − z, with f' = −2/√π e^(−x²).
    for _ in 0..100 {
        let f = erfc(x) - z;
        let fp = -2.0 / PI.sqrt() * (-x * x).exp();
        if fp == 0.0 {
            break;
        }
        let step = f / (fp * (1.0 + x * f / fp));
        x -= step;
        if step.abs() <= 4.0 * f64::EPSILON * x.abs() {
            break;
        }
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-300) || (a - b).abs() < 1e-300
    }

    #[test]
    fn gamma_known_values() {
        assert_eq!(gamma(5.0), 24.0);
        assert!(close(gamma(0.5), PI.sqrt(), 1e-15));
        assert!(close(gamma(-0.5), -2.0 * PI.sqrt(), 1e-14));
        assert!(gamma(0.0).is_nan() && gamma(-3.0).is_nan());
        assert!(close(ln_gamma(0.5), PI.sqrt().ln(), 1e-15));
        assert_eq!(ln_gamma(1.0), 0.0);
    }

    #[test]
    fn binomials() {
        assert_eq!(binomial(5, 2), 10.0);
        assert_eq!(binomial(52, 5), 2_598_960.0);
        assert_eq!(binomial(3, 5), 0.0);
        assert_eq!(binomial(60, 30), 118_264_581_564_861_424.0);
    }

    #[test]
    fn domain_errors() {
        assert!(gamma_p(-1.0, 1.0).is_err());
        assert!(gamma_p(1.0, -1.0).is_err());
        assert!(beta_inc(1.0, 1.0, 1.5).is_err());
        assert!(erf_inv(1.5).is_err());
        assert!(beta(0.0, 1.0).is_err());
    }

    #[test]
    fn edge_values() {
        assert_eq!(gamma_p(2.0, 0.0).unwrap(), 0.0);
        assert_eq!(gamma_q(2.0, f64::INFINITY).unwrap(), 0.0);
        assert_eq!(erf_inv(1.0).unwrap(), f64::INFINITY);
        assert_eq!(erf_inv(-1.0).unwrap(), f64::NEG_INFINITY);
        assert_eq!(erf(0.0), 0.0);
        assert_eq!(erfc(0.0), 1.0);
    }
}
