//! Special functions in arbitrary precision: the gamma family, the error
//! function, the regularized incomplete gamma and beta functions, and
//! their inverses.
//!
//! These mirror [`crate::special`] but compute in [`BigFloat`]. With
//! `F512` the results carry hundreds of correct bits, so they make exact
//! oracles for testing `f64` code, and they serve calculations where
//! `f64` simply runs out of digits (far tails, huge parameters).
//!
//! Methods (all series and continued fractions sum positive or
//! well-conditioned terms, evaluated at the full working precision):
//!
//! * `ln Γ`, `ψ`, `ψ₁`: shift the argument up, then Stirling's series with
//!   Bernoulli numbers computed exactly from tangent numbers.
//! * `P(a, x)`: the positive series `x^a e^−x/Γ(a+1) Σ xⁿ/((a+1)…(a+n))`
//!   for `x < a + 1`; otherwise `Q(a, x)` by Legendre's continued fraction.
//!   The smaller of `P` and `Q` is always computed directly.
//! * `I_x(a, b)`: the continued fraction on the side of the mean where it
//!   converges fastest.
//! * Inverses: safeguarded Newton iteration seeded from the `f64` inverse.

use std::sync::OnceLock;

use super::{BigFloat, MAX_LIMBS};
use crate::error::{invalid, Result, StatError};

type Wide = BigFloat<MAX_LIMBS>;

/// Number of Bernoulli numbers `B_2 … B_2N` kept.
const N_BERNOULLI: usize = 120;

fn bernoulli_table() -> &'static [Wide; N_BERNOULLI] {
    static TABLE: OnceLock<[Wide; N_BERNOULLI]> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Tangent numbers T_1..T_N by Brent and Harvey's in-place
        // recurrence: only additions of positive terms, so the 2048-bit
        // values carry almost no rounding error.
        let n = N_BERNOULLI;
        let mut t = [Wide::ZERO; N_BERNOULLI + 1];
        t[1] = Wide::ONE;
        for k in 2..=n {
            t[k] = t[k - 1].mul_u64((k - 1) as u64);
        }
        for k in 2..=n {
            for j in k..=n {
                t[j] = t[j - 1].mul_u64((j - k) as u64) + t[j].mul_u64((j - k + 2) as u64);
            }
        }
        // B_2k = (−1)^(k−1) 2k T_k / (2^2k (2^2k − 1)).
        let mut b = [Wide::ZERO; N_BERNOULLI];
        for k in 1..=n {
            let four_k = Wide::exp2i(2 * k as i64);
            let v = t[k].mul_u64(2 * k as u64) / (four_k * (four_k - Wide::ONE));
            b[k - 1] = if k % 2 == 1 { v } else { -v };
        }
        b
    })
}

/// The Bernoulli number `B_2k`, for `k` in `1..=120`; NaN otherwise.
pub fn bernoulli_2k<const L: usize>(k: usize) -> BigFloat<L> {
    match k.checked_sub(1).and_then(|i| bernoulli_table().get(i)) {
        Some(b) => b.convert(),
        None => BigFloat::NAN,
    }
}

/// The argument above which Stirling's series with `N_BERNOULLI` terms
/// reaches the working precision.
fn stirling_threshold<const L: usize>() -> f64 {
    let bits = f64::from(BigFloat::<L>::PRECISION) + 16.0;
    let terms = 2.0 * N_BERNOULLI as f64;
    // (2N)! / (2π y)^(2N) < 2^−bits, with ln((2N)!) from Stirling in f64.
    let ln_fact = crate::special::ln_gamma(terms + 1.0);
    let by_terms =
        ((ln_fact + bits * std::f64::consts::LN_2) / terms).exp() / (2.0 * std::f64::consts::PI);
    by_terms.max(0.12 * bits + 10.0)
}

fn negligible<const L: usize>(term: &BigFloat<L>, sum: &BigFloat<L>) -> bool {
    match (term.exponent(), sum.exponent()) {
        (None, _) => true,
        (Some(t), Some(s)) => t < s - 64 * L as i64 - 4,
        (Some(_), None) => false,
    }
}

/// Shifts `x > 0` up to at least the Stirling threshold. Returns the
/// shifted argument `y = x + n` and the product `x (x+1) … (x+n−1)` as
/// a list folded into a log on the fly: `(y, ln Π)`.
fn shift_up<const L: usize>(x: BigFloat<L>) -> (BigFloat<L>, BigFloat<L>) {
    let threshold = stirling_threshold::<L>();
    let mut y = x;
    let mut prod = BigFloat::<L>::ONE;
    let mut log_acc = BigFloat::<L>::ZERO;
    while y.to_f64() < threshold {
        prod *= y;
        // Fold into the log before the product overflows the exponent.
        if prod.exponent().is_some_and(|e| e > 1 << 40) {
            log_acc += prod.ln();
            prod = BigFloat::ONE;
        }
        y += BigFloat::ONE;
    }
    (y, log_acc + prod.ln())
}

/// Stirling's series for `ln Γ(y)`, `y` above the threshold.
fn stirling<const L: usize>(y: BigFloat<L>) -> BigFloat<L> {
    let half = BigFloat::<L>::from(0.5);
    let ln_2pi = (BigFloat::<L>::pi().mul_2exp(1)).ln();
    let mut sum = (y - half) * y.ln() - y + ln_2pi.mul_2exp(-1);
    let inv = BigFloat::<L>::ONE / y;
    let inv2 = inv * inv;
    let mut power = inv; // y^−(2k−1)
    for k in 1..=N_BERNOULLI {
        let b: BigFloat<L> = bernoulli_2k(k);
        let term = b * power / BigFloat::from((2 * k * (2 * k - 1)) as u64);
        if negligible(&term, &sum) {
            break;
        }
        sum += term;
        power *= inv2;
    }
    sum
}

fn is_nonpositive_integer<const L: usize>(x: BigFloat<L>) -> bool {
    x <= BigFloat::ZERO && x.trunc() == x
}

/// `sin(π x)`, reducing `x` modulo 2 exactly first.
fn sin_pi<const L: usize>(x: BigFloat<L>) -> BigFloat<L> {
    let two = BigFloat::<L>::from(2.0);
    let r = x - two * (x / two).round();
    (BigFloat::<L>::pi() * r).sin()
}

/// `ln |Γ(x)|`. `+inf` at the poles, NaN for NaN.
pub fn ln_gamma<const L: usize>(x: BigFloat<L>) -> BigFloat<L> {
    if x.is_nan() {
        return x;
    }
    if x.is_infinite() || is_nonpositive_integer(x) {
        return BigFloat::INFINITY;
    }
    if x.is_sign_negative() || x < BigFloat::from(0.5) {
        // Reflection: ln|Γ(x)| = ln π − ln|sin πx| − ln Γ(1 − x).
        if x.is_sign_negative() {
            return BigFloat::<L>::pi().ln() - sin_pi(x).abs().ln() - ln_gamma(BigFloat::ONE - x);
        }
    }
    let (y, ln_prod) = shift_up(x);
    stirling(y) - ln_prod
}

/// `Γ(x)`. NaN at the poles.
pub fn gamma<const L: usize>(x: BigFloat<L>) -> BigFloat<L> {
    if x.is_nan() || is_nonpositive_integer(x) {
        return BigFloat::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            BigFloat::NAN
        } else {
            x
        };
    }
    if x.is_sign_negative() {
        return BigFloat::<L>::pi() / (sin_pi(x) * gamma(BigFloat::ONE - x));
    }
    ln_gamma(x).exp()
}

/// The digamma function `ψ(x)`. NaN at the poles.
pub fn digamma<const L: usize>(x: BigFloat<L>) -> BigFloat<L> {
    if x.is_nan() || is_nonpositive_integer(x) {
        return BigFloat::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            BigFloat::NAN
        } else {
            x
        };
    }
    if x.is_sign_negative() {
        // ψ(x) = ψ(1 − x) − π cot(πx).
        let pi = BigFloat::<L>::pi();
        let two = BigFloat::<L>::from(2.0);
        let r = x - two * (x / two).round();
        let (s, c) = (pi * r).sin_cos();
        return digamma(BigFloat::ONE - x) - pi * c / s;
    }
    let threshold = stirling_threshold::<L>();
    let mut y = x;
    let mut acc = BigFloat::<L>::ZERO;
    while y.to_f64() < threshold {
        acc += BigFloat::ONE / y;
        y += BigFloat::ONE;
    }
    // ψ(y) ~ ln y − 1/(2y) − Σ B_2k / (2k y^2k).
    let inv = BigFloat::<L>::ONE / y;
    let inv2 = inv * inv;
    let mut sum = y.ln() - inv.mul_2exp(-1);
    let mut power = inv2;
    for k in 1..=N_BERNOULLI {
        let b: BigFloat<L> = bernoulli_2k(k);
        let term = b * power / BigFloat::from((2 * k) as u64);
        if negligible(&term, &sum) {
            break;
        }
        sum -= term;
        power *= inv2;
    }
    sum - acc
}

/// The trigamma function `ψ₁(x) = ψ'(x)`. NaN at the poles.
pub fn trigamma<const L: usize>(x: BigFloat<L>) -> BigFloat<L> {
    if x.is_nan() || is_nonpositive_integer(x) {
        return BigFloat::NAN;
    }
    if x.is_infinite() {
        return BigFloat::ZERO;
    }
    if x.is_sign_negative() {
        // ψ₁(x) = π² / sin²(πx) − ψ₁(1 − x).
        let pi = BigFloat::<L>::pi();
        let s = sin_pi(x);
        return pi * pi / (s * s) - trigamma(BigFloat::ONE - x);
    }
    let threshold = stirling_threshold::<L>();
    let mut y = x;
    let mut acc = BigFloat::<L>::ZERO;
    while y.to_f64() < threshold {
        acc += BigFloat::ONE / (y * y);
        y += BigFloat::ONE;
    }
    // ψ₁(y) ~ 1/y + 1/(2y²) + Σ B_2k / y^(2k+1).
    let inv = BigFloat::<L>::ONE / y;
    let inv2 = inv * inv;
    let mut sum = inv + inv2.mul_2exp(-1);
    let mut power = inv2 * inv;
    for k in 1..=N_BERNOULLI {
        let b: BigFloat<L> = bernoulli_2k(k);
        let term = b * power;
        if negligible(&term, &sum) {
            break;
        }
        sum += term;
        power *= inv2;
    }
    sum + acc
}

/// `ln B(a, b)` for `a, b > 0`.
pub fn ln_beta<const L: usize>(a: BigFloat<L>, b: BigFloat<L>) -> Result<BigFloat<L>> {
    if a.is_nan() || b.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(a > BigFloat::ZERO && b > BigFloat::ZERO) {
        return Err(invalid("beta needs a > 0 and b > 0"));
    }
    Ok(ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b))
}

/// `B(a, b) = Γ(a)Γ(b)/Γ(a+b)` for `a, b > 0`.
pub fn beta<const L: usize>(a: BigFloat<L>, b: BigFloat<L>) -> Result<BigFloat<L>> {
    Ok(ln_beta(a, b)?.exp())
}

// ---------------------------------------------------------------------------
// Incomplete gamma
// ---------------------------------------------------------------------------

fn check_gamma<const L: usize>(a: BigFloat<L>, x: BigFloat<L>) -> Result<()> {
    if a.is_nan() || x.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(a > BigFloat::ZERO) || !a.is_finite() {
        return Err(invalid("incomplete gamma needs finite a > 0"));
    }
    if x < BigFloat::ZERO {
        return Err(invalid("incomplete gamma needs x >= 0"));
    }
    Ok(())
}

const MAX_ITER: usize = 10_000_000;

fn no_convergence(algorithm: &'static str) -> StatError {
    StatError::NoConvergence {
        algorithm,
        iterations: MAX_ITER,
    }
}

/// `P(a, x)` by its positive series.
fn gamma_p_series<const L: usize>(a: BigFloat<L>, x: BigFloat<L>) -> Result<BigFloat<L>> {
    let mut term = BigFloat::<L>::ONE;
    let mut sum = BigFloat::<L>::ONE;
    let mut ap = a;
    for _ in 0..MAX_ITER {
        ap += BigFloat::ONE;
        term = term * x / ap;
        if negligible(&term, &sum) {
            let front = (a * x.ln() - x - ln_gamma(a + BigFloat::ONE)).exp();
            return Ok(front * sum);
        }
        sum += term;
    }
    Err(no_convergence("incomplete gamma series"))
}

/// A modified-Lentz evaluator for `b0 + a1/(b1 + a2/(b2 + …))`.
fn lentz<const L: usize>(
    b0: BigFloat<L>,
    mut coeffs: impl FnMut(usize) -> (BigFloat<L>, BigFloat<L>),
    algorithm: &'static str,
) -> Result<BigFloat<L>> {
    let tiny = BigFloat::<L>::exp2i(-(64 * L as i64) * 8);
    let fix = |v: BigFloat<L>| if v.is_zero() { tiny } else { v };
    let mut f = fix(b0);
    let mut c = f;
    let mut d = BigFloat::<L>::ZERO;
    let eps = BigFloat::<L>::exp2i(-(64 * L as i64) + 4);
    for n in 1..MAX_ITER {
        let (an, bn) = coeffs(n);
        d = fix(bn + an * d);
        c = fix(bn + an / c);
        d = BigFloat::ONE / d;
        let delta = c * d;
        f *= delta;
        if (delta - BigFloat::ONE).abs() < eps {
            return Ok(f);
        }
    }
    Err(no_convergence(algorithm))
}

/// `Q(a, x)` by Legendre's continued fraction, for `x >= a + 1`-ish.
fn gamma_q_cf<const L: usize>(a: BigFloat<L>, x: BigFloat<L>) -> Result<BigFloat<L>> {
    // Γ(a, x) = e^−x x^a / (x + 1 − a − 1(1−a)/(x + 3 − a − 2(2−a)/(x + 5 − a − …)))
    let one = BigFloat::<L>::ONE;
    let cf = lentz(
        x + one - a,
        |n| {
            let nf = BigFloat::<L>::from(n as u64);
            let an = -(nf * (nf - a));
            let bn = x + one - a + nf.mul_2exp(1);
            (an, bn)
        },
        "incomplete gamma continued fraction",
    )?;
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    Ok(front / cf)
}

/// `(P(a, x), Q(a, x))`, the smaller computed directly.
fn gamma_pq<const L: usize>(a: BigFloat<L>, x: BigFloat<L>) -> Result<(BigFloat<L>, BigFloat<L>)> {
    check_gamma(a, x)?;
    let one = BigFloat::<L>::ONE;
    if x.is_zero() {
        return Ok((BigFloat::ZERO, one));
    }
    if x.is_infinite() {
        return Ok((one, BigFloat::ZERO));
    }
    if x < a + one {
        let p = gamma_p_series(a, x)?;
        Ok((p, one - p))
    } else {
        let q = gamma_q_cf(a, x)?;
        Ok((one - q, q))
    }
}

/// The regularized lower incomplete gamma function `P(a, x)`.
pub fn gamma_p<const L: usize>(a: BigFloat<L>, x: BigFloat<L>) -> Result<BigFloat<L>> {
    Ok(gamma_pq(a, x)?.0)
}

/// The regularized upper incomplete gamma function `Q(a, x) = 1 − P(a, x)`.
pub fn gamma_q<const L: usize>(a: BigFloat<L>, x: BigFloat<L>) -> Result<BigFloat<L>> {
    Ok(gamma_pq(a, x)?.1)
}

/// The Gamma(a, 1) density `x^(a−1) e^−x / Γ(a)`.
fn gamma_density<const L: usize>(a: BigFloat<L>, x: BigFloat<L>) -> BigFloat<L> {
    if !(x > BigFloat::ZERO) {
        return BigFloat::ZERO;
    }
    ((a - BigFloat::ONE) * x.ln() - x - ln_gamma(a)).exp()
}

// ---------------------------------------------------------------------------
// Incomplete beta
// ---------------------------------------------------------------------------

fn check_beta<const L: usize>(a: BigFloat<L>, b: BigFloat<L>) -> Result<()> {
    if a.is_nan() || b.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(a > BigFloat::ZERO && b > BigFloat::ZERO && a.is_finite() && b.is_finite()) {
        return Err(invalid("incomplete beta needs finite a > 0 and b > 0"));
    }
    Ok(())
}

/// `x^a (1−x)^b / (a B(a, b)) × CF`, the direct side of `I_x(a, b)`.
fn beta_direct<const L: usize>(
    a: BigFloat<L>,
    b: BigFloat<L>,
    x: BigFloat<L>,
    y: BigFloat<L>,
) -> Result<BigFloat<L>> {
    // y = 1 − x, passed in so that it stays exact.
    let one = BigFloat::<L>::ONE;
    let ab = a + b;
    // Numerical Recipes' even/odd terms of the continued fraction
    // 1/(1+ d1/(1+ d2/(1+ …))).
    let cf = lentz(
        one,
        |n| {
            let m = BigFloat::<L>::from((n / 2) as u64);
            let m2 = m.mul_2exp(1);
            let an = if n % 2 == 0 {
                m * (b - m) * x / ((a + m2 - one) * (a + m2))
            } else {
                -((a + m) * (ab + m) * x) / ((a + m2) * (a + m2 + one))
            };
            (an, one)
        },
        "incomplete beta continued fraction",
    )?;
    let front = (a * x.ln() + b * y.ln() - ln_beta(a, b)?).exp();
    Ok(front / (a * cf))
}

/// `(I_x(a, b), 1 − I_x(a, b))`, the smaller side computed directly.
fn beta_pair<const L: usize>(
    a: BigFloat<L>,
    b: BigFloat<L>,
    x: BigFloat<L>,
) -> Result<(BigFloat<L>, BigFloat<L>)> {
    check_beta(a, b)?;
    if x.is_nan() {
        return Err(StatError::NaNInput);
    }
    let one = BigFloat::<L>::ONE;
    if x < BigFloat::ZERO || x > one {
        return Err(invalid("incomplete beta needs x in [0, 1]"));
    }
    if x.is_zero() {
        return Ok((BigFloat::ZERO, one));
    }
    if x == one {
        return Ok((one, BigFloat::ZERO));
    }
    let y = one - x;
    if x * (a + b + BigFloat::from(2.0)) < a + one {
        let i = beta_direct(a, b, x, y)?;
        Ok((i, one - i))
    } else {
        let ic = beta_direct(b, a, y, x)?;
        Ok((one - ic, ic))
    }
}

/// The regularized incomplete beta function `I_x(a, b)`.
pub fn beta_inc<const L: usize>(
    a: BigFloat<L>,
    b: BigFloat<L>,
    x: BigFloat<L>,
) -> Result<BigFloat<L>> {
    Ok(beta_pair(a, b, x)?.0)
}

/// The complement `1 − I_x(a, b) = I_{1−x}(b, a)`, without cancellation.
pub fn beta_inc_c<const L: usize>(
    a: BigFloat<L>,
    b: BigFloat<L>,
    x: BigFloat<L>,
) -> Result<BigFloat<L>> {
    Ok(beta_pair(a, b, x)?.1)
}

// ---------------------------------------------------------------------------
// Error function
// ---------------------------------------------------------------------------

/// The error function.
pub fn erf<const L: usize>(x: BigFloat<L>) -> BigFloat<L> {
    if x.is_nan() || x.is_zero() {
        return x;
    }
    let half = BigFloat::<L>::from(0.5);
    let p = match gamma_p(half, x * x) {
        Ok(p) => p,
        Err(_) => return BigFloat::NAN,
    };
    if x.is_sign_negative() {
        -p
    } else {
        p
    }
}

/// The complementary error function `1 − erf(x)`, accurate in the tail.
pub fn erfc<const L: usize>(x: BigFloat<L>) -> BigFloat<L> {
    if x.is_nan() {
        return x;
    }
    let half = BigFloat::<L>::from(0.5);
    let q = match gamma_q(half, x * x) {
        Ok(q) => q,
        Err(_) => return BigFloat::NAN,
    };
    if x.is_sign_negative() {
        BigFloat::<L>::from(2.0) - q
    } else {
        q
    }
}

// ---------------------------------------------------------------------------
// Inverses
// ---------------------------------------------------------------------------

/// Solves `f(x) = 0` for an increasing `f` on `[lo, hi]` by Newton steps
/// (from `x0`), falling back to bisection whenever a step leaves the
/// bracket. `f` returns `(f(x), f'(x))`.
fn solve_increasing<const L: usize>(
    mut f: impl FnMut(BigFloat<L>) -> Result<(BigFloat<L>, BigFloat<L>)>,
    mut lo: BigFloat<L>,
    mut hi: BigFloat<L>,
    x0: BigFloat<L>,
) -> Result<BigFloat<L>> {
    let mut x = if x0 > lo && x0 < hi {
        x0
    } else {
        (lo + hi).mul_2exp(-1)
    };
    let tol_bits = 64 * L as i64 - 8;
    for _ in 0..(64 * L * 4 + 200) {
        let (v, d) = f(x)?;
        if v.is_zero() {
            return Ok(x);
        }
        if v.is_sign_negative() {
            lo = x;
        } else {
            hi = x;
        }
        let newton = x - v / d;
        let next = if d > BigFloat::ZERO && newton > lo && newton < hi {
            newton
        } else if hi.is_infinite() {
            x.mul_2exp(1).max(BigFloat::ONE)
        } else if lo > BigFloat::ZERO && hi > lo.mul_2exp(4) {
            // Geometric bisection over wide positive brackets.
            (lo * hi).sqrt()
        } else {
            (lo + hi).mul_2exp(-1)
        };
        let step = (next - x).abs();
        x = next;
        let scale = x.abs().exponent().unwrap_or(0);
        if step.is_zero() || step.exponent().is_some_and(|e| e < scale - tol_bits) {
            return Ok(x);
        }
    }
    Err(no_convergence("arbitrary-precision root finder"))
}

fn check_prob<const L: usize>(p: BigFloat<L>, what: &'static str) -> Result<()> {
    if p.is_nan() {
        return Err(StatError::NaNInput);
    }
    if p < BigFloat::ZERO || p > BigFloat::ONE {
        return Err(invalid(what));
    }
    Ok(())
}

fn seed<const L: usize>(guess: core::result::Result<f64, StatError>) -> BigFloat<L> {
    match guess {
        Ok(g) if g.is_finite() => BigFloat::from(g),
        _ => BigFloat::NAN,
    }
}

/// The `x` with `P(a, x) = p`.
pub fn gamma_p_inv<const L: usize>(a: BigFloat<L>, p: BigFloat<L>) -> Result<BigFloat<L>> {
    check_gamma(a, BigFloat::ZERO)?;
    check_prob(p, "gamma_p_inv needs p in [0, 1]")?;
    if p.is_zero() {
        return Ok(BigFloat::ZERO);
    }
    if p == BigFloat::ONE {
        return Ok(BigFloat::INFINITY);
    }
    let q = BigFloat::<L>::ONE - p;
    if q < p {
        return gamma_q_inv(a, q);
    }
    let x0 = seed(crate::special::gamma_p_inv(a.to_f64(), p.to_f64()));
    solve_increasing(
        |x| Ok((gamma_p(a, x)? - p, gamma_density(a, x))),
        BigFloat::ZERO,
        BigFloat::INFINITY,
        x0,
    )
}

/// The `x` with `Q(a, x) = q`.
pub fn gamma_q_inv<const L: usize>(a: BigFloat<L>, q: BigFloat<L>) -> Result<BigFloat<L>> {
    check_gamma(a, BigFloat::ZERO)?;
    check_prob(q, "gamma_q_inv needs q in [0, 1]")?;
    if q.is_zero() {
        return Ok(BigFloat::INFINITY);
    }
    if q == BigFloat::ONE {
        return Ok(BigFloat::ZERO);
    }
    let p = BigFloat::<L>::ONE - q;
    if p < q {
        return gamma_p_inv(a, p);
    }
    let x0 = seed(crate::special::gamma_q_inv(a.to_f64(), q.to_f64()));
    // −Q is increasing.
    solve_increasing(
        |x| Ok((q - gamma_q(a, x)?, gamma_density(a, x))),
        BigFloat::ZERO,
        BigFloat::INFINITY,
        x0,
    )
}

/// The `x` in `[0, 1]` with `I_x(a, b) = p`.
pub fn beta_inc_inv<const L: usize>(
    a: BigFloat<L>,
    b: BigFloat<L>,
    p: BigFloat<L>,
) -> Result<BigFloat<L>> {
    check_beta(a, b)?;
    check_prob(p, "beta_inc_inv needs p in [0, 1]")?;
    let one = BigFloat::<L>::ONE;
    if p.is_zero() || p == one {
        return Ok(p);
    }
    let q = one - p;
    if q < p {
        // I_x(a, b) = p  ⇔  I_{1−x}(b, a) = 1 − p.
        return Ok(one - beta_inc_inv(b, a, q)?);
    }
    let lb = ln_beta(a, b)?;
    let x0 = seed(crate::special::beta_inc_inv(
        a.to_f64(),
        b.to_f64(),
        p.to_f64(),
    ));
    solve_increasing(
        |x| {
            let d = if x > BigFloat::ZERO && x < one {
                ((a - one) * x.ln() + (b - one) * (one - x).ln() - lb).exp()
            } else {
                BigFloat::ZERO
            };
            Ok((beta_inc(a, b, x)? - p, d))
        },
        BigFloat::ZERO,
        one,
        x0,
    )
}

/// The `x` with `erfc(x) = z`, for `z` in `[0, 2]`.
pub fn erfc_inv<const L: usize>(z: BigFloat<L>) -> Result<BigFloat<L>> {
    if z.is_nan() {
        return Err(StatError::NaNInput);
    }
    let two = BigFloat::<L>::from(2.0);
    if z < BigFloat::ZERO || z > two {
        return Err(invalid("erfc_inv needs z in [0, 2]"));
    }
    if z.is_zero() {
        return Ok(BigFloat::INFINITY);
    }
    if z == two {
        return Ok(BigFloat::NEG_INFINITY);
    }
    if z > BigFloat::ONE {
        return Ok(-erfc_inv(two - z)?);
    }
    if z == BigFloat::ONE {
        return Ok(BigFloat::ZERO);
    }
    let x0 = seed(crate::special::erfc_inv(z.to_f64()));
    let two_over_sqrt_pi = two / BigFloat::<L>::pi().sqrt();
    // −erfc is increasing on [0, ∞).
    solve_increasing(
        |x| Ok((z - erfc(x), two_over_sqrt_pi * (-(x * x)).exp())),
        BigFloat::ZERO,
        BigFloat::INFINITY,
        x0,
    )
}

/// The `x` with `erf(x) = y`, for `y` in `[−1, 1]`.
pub fn erf_inv<const L: usize>(y: BigFloat<L>) -> Result<BigFloat<L>> {
    if y.is_nan() {
        return Err(StatError::NaNInput);
    }
    let one = BigFloat::<L>::ONE;
    if y < -one || y > one {
        return Err(invalid("erf_inv needs y in [-1, 1]"));
    }
    if y.is_zero() {
        return Ok(y);
    }
    if y.is_sign_negative() {
        return Ok(-erf_inv(-y)?);
    }
    if y > BigFloat::from(0.5) {
        return erfc_inv(one - y);
    }
    let x0 = seed(crate::special::erf_inv(y.to_f64()));
    let two_over_sqrt_pi = BigFloat::<L>::from(2.0) / BigFloat::<L>::pi().sqrt();
    solve_increasing(
        |x| Ok((erf(x) - y, two_over_sqrt_pi * (-(x * x)).exp())),
        BigFloat::ZERO,
        BigFloat::INFINITY,
        x0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bigfloat::{F256, F512};

    fn f(x: f64) -> F512 {
        F512::from(x)
    }

    fn rel(a: F512, b: F512) -> f64 {
        ((a - b) / b).abs().to_f64()
    }

    #[test]
    fn bernoulli_numbers() {
        assert_eq!(bernoulli_2k::<4>(1).to_f64(), 1.0 / 6.0);
        assert_eq!(bernoulli_2k::<4>(2).to_f64(), -1.0 / 30.0);
        assert_eq!(bernoulli_2k::<4>(6).to_f64(), -691.0 / 2730.0);
        // B_50 = 495057205241079648212477525 / 66.
        let b50 = F512::from(495_057_205_241_079_648_212_477_525u128) / f(66.0);
        assert!(rel(bernoulli_2k::<8>(25), b50) < 1e-150);
        assert!(bernoulli_2k::<4>(0).is_nan());
    }

    #[test]
    fn gamma_values() {
        assert_eq!(gamma(f(5.0)).to_f64(), 24.0);
        let sqrt_pi = F512::pi().sqrt();
        assert!(rel(gamma(f(0.5)), sqrt_pi) < 1e-150);
        assert!(rel(gamma(f(-0.5)), -(sqrt_pi.mul_2exp(1))) < 1e-150);
        // Γ(171) = 170!
        let fact: F512 = (1..=170u64).map(F512::from).product();
        assert!(rel(gamma(f(171.0)), fact) < 1e-148);
        assert!(gamma(f(-2.0)).is_nan());
        assert_eq!(ln_gamma(f(1e6)).to_f64(), 12_815_504.569_147_611);
        // ψ(1) = −γ.
        let euler = F512::parse("0.57721566490153286060651209008240243104215933593992359880576723")
            .unwrap();
        assert!(rel(digamma(f(1.0)), -euler) < 1e-60);
        // ψ₁(1) = π²/6.
        let pi = F512::pi();
        assert!(rel(trigamma(f(1.0)), pi * pi / f(6.0)) < 1e-150);
        // ψ(−½) = ψ(3/2) (reflection: π cot(−π/2) = 0).
        assert!((digamma(f(-0.5)) - digamma(f(1.5))).abs().to_f64() < 1e-140);
    }

    #[test]
    fn incomplete_gamma() {
        // P(1, x) = 1 − e^−x.
        for &x in &[0.01, 0.5, 2.0, 10.0, 50.0] {
            let p = gamma_p(f(1.0), f(x)).unwrap();
            let want = -((-f(x)).exp_m1());
            assert!(rel(p, want) < 1e-150, "x={x}");
            let q = gamma_q(f(1.0), f(x)).unwrap();
            assert!(rel(q, (-f(x)).exp()) < 1e-150, "x={x}");
        }
        assert!(gamma_p(f(-1.0), f(1.0)).is_err());
    }

    #[test]
    fn error_function() {
        // erfc(26) ≈ 5.663192408856142e-296 (tail without cancellation).
        assert_eq!(erfc(f(26.0)).to_f64(), 5.663_192_408_856_143e-296);
        assert_eq!(erf(f(0.5)).to_f64(), 0.520_499_877_813_046_5);
        let x = erf_inv(f(0.3)).unwrap();
        assert!(rel(erf(x), f(0.3)) < 1e-140);
        let z = erfc_inv(f(1e-300)).unwrap();
        assert!(rel(erfc(z), f(1e-300)) < 1e-140);
    }

    #[test]
    fn incomplete_beta() {
        // I_x(1, 1) = x; I_x(a, 1) = x^a.
        let i = beta_inc(f(1.0), f(1.0), f(0.3)).unwrap();
        assert!(rel(i, f(0.3)) < 1e-150);
        let i = beta_inc(f(2.5), f(1.0), f(0.7)).unwrap();
        assert!(rel(i, f(0.7).powf(f(2.5))) < 1e-150);
        let c = beta_inc_c(f(2.5), f(1.0), f(0.7)).unwrap();
        assert!(rel(c, F512::ONE - f(0.7).powf(f(2.5))) < 1e-150);
        let x = beta_inc_inv(f(30.0), f(300.0), f(1e-8)).unwrap();
        assert!(rel(beta_inc(f(30.0), f(300.0), x).unwrap(), f(1e-8)) < 1e-140);
    }

    #[test]
    fn gamma_inverses() {
        for &(a, p) in &[(0.1, 1e-10), (2.5, 0.5), (1000.0, 0.99), (7.0, 1.0 - 1e-6)] {
            let x = gamma_p_inv(f(a), f(p)).unwrap();
            assert!(rel(gamma_p(f(a), x).unwrap(), f(p)) < 1e-140, "a={a} p={p}");
            let x = gamma_q_inv(f(a), f(p)).unwrap();
            assert!(rel(gamma_q(f(a), x).unwrap(), f(p)) < 1e-140, "a={a} q={p}");
        }
        let _ = F256::ONE;
    }
}
