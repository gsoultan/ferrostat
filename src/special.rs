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

use crate::error::{invalid, Result};

mod beta_inc;
mod erf;
mod gamma_inc;

pub use beta_inc::{beta_inc, beta_inc_inv};

pub use erf::{erf, erf_inv, erfc, erfc_inv};
pub use gamma_inc::{gamma_p, gamma_p_inv, gamma_q, gamma_q_inv};

/// `ln(√(2π))`.
const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_8;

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
    if x >= 10.0 {
        // Stirling's series: cheaper than the Lanczos sum (no divisions in a
        // loop) and more accurate, since the Lanczos coefficients carry a
        // relative error of about 1e-13 for large x.
        return (x - 0.5) * x.ln() - x + LN_SQRT_2PI + stirling_mu(x);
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
    if large < 10.0 {
        return Ok(ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b));
    }
    // ln Γ(large) − ln Γ(small + large) suffers cancellation when computed
    // directly; expand both with Stirling's series and subtract analytically.
    let sum = small + large;
    let diff =
        -(large - 0.5) * (small / large).ln_1p() - small * sum.ln() + small + stirling_mu(large)
            - stirling_mu(sum);
    Ok(ln_gamma(small) + diff)
}

/// The Stirling correction `μ(x) = ln Γ(x) − [(x − ½) ln x − x + ln √(2π)]`,
/// accurate to an ulp of `μ` for `x >= 10` (nine terms of the asymptotic
/// series, the last of order `x⁻¹⁷`).
pub(crate) fn stirling_mu(x: f64) -> f64 {
    let inv = 1.0 / x;
    let z = inv * inv;
    inv * (1.0 / 12.0
        + z * (-1.0 / 360.0
            + z * (1.0 / 1260.0
                + z * (-1.0 / 1680.0
                    + z * (1.0 / 1188.0
                        + z * (-691.0 / 360_360.0
                            + z * (1.0 / 156.0
                                + z * (-3617.0 / 122_400.0 + z * (43_867.0 / 244_188.0)))))))))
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

    #[test]
    fn special_cases_take_the_fast_paths_correctly() {
        // a = ½: P = erf(√x).
        assert!(close(
            gamma_p(0.5, 2.0).unwrap(),
            erf(2.0_f64.sqrt()),
            1e-15
        ));
        // Integer a with x >= a: the finite sum, checked against e^(−x)(1 + x).
        let x = 3.7_f64;
        assert!(close(
            gamma_q(2.0, x).unwrap(),
            (-x).exp() * (1.0 + x),
            1e-15
        ));
        // Half-integer a: Q(3/2, x) = erfc(√x) + 2√(x/π) e^(−x).
        let want = erfc(x.sqrt()) + 2.0 * (x / PI).sqrt() * (-x).exp();
        assert!(close(gamma_q(1.5, x).unwrap(), want, 1e-15));
    }

    #[test]
    fn inverses_reach_far_tails() {
        // Upper tails far below 1 − ε with a large shape used to fail.
        let x = gamma_q_inv(42.5, 1e-23).unwrap();
        assert!(close(gamma_q(42.5, x).unwrap(), 1e-23, 1e-12));
        // The smallest subnormal still has a finite inverse.
        let z = erfc_inv(5e-324).unwrap();
        assert!(z.is_finite() && z > 27.0 && z < 27.5);
        assert!(close(erfc(erfc_inv(1e-300).unwrap()), 1e-300, 1e-13));
        // Round trips through the incomplete beta.
        for &(a, b, p) in &[(2.0, 3.0, 0.3), (0.3, 3.2, 1e-7), (4955.0, 46.0, 0.25)] {
            let x = beta_inc_inv(a, b, p).unwrap();
            assert!(close(beta_inc(a, b, x).unwrap(), p, 1e-12), "{a} {b} {p}");
        }
    }

    #[test]
    fn huge_arguments_do_not_overflow_the_continued_fraction() {
        assert_eq!(gamma_q(3.0, 1e300).unwrap(), 0.0);
        assert_eq!(gamma_p(3.0, 1e300).unwrap(), 1.0);
        assert_eq!(gamma_q(3.0, f64::MAX).unwrap(), 0.0);
    }
}
