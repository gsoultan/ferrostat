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

#[allow(unused_imports)] // For distributions that carry an argument's rounding error.
pub(crate) use erf::erfc_dd;
pub use erf::{erf, erf_inv, erfc, erfc_inv};
pub(crate) use gamma_inc::log1pmx;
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

/// `sin(πx)`, exact in its argument reduction: `x − round(x)` is computed
/// without rounding, so the result keeps full relative precision next to
/// the integers (where `(π·x).sin()` loses it all).
fn sin_pi(x: f64) -> f64 {
    let n = x.round();
    let s = (PI * (x - n)).sin();
    if n % 2.0 == 0.0 {
        s
    } else {
        -s
    }
}

/// `π·cot(πx)`, with the same exact argument reduction as [`sin_pi`]
/// (cot has period π, so only `x − round(x)` matters).
fn pi_cot_pi(x: f64) -> f64 {
    PI / (PI * (x - x.round())).tan()
}

/// Taylor coefficients of `ln Γ(2 + z)`: `(1 − γ)` then
/// `(−1)ᵏ (ζ(k) − 1)/k` for k = 2…30 (computed with mpmath at 50 digits).
/// For `|z| <= ½` the terms fall like `4⁻ᵏ`, so thirty reach full precision.
#[allow(clippy::excessive_precision)]
const LN_GAMMA_2: [f64; 30] = [
    0.42278433509846713,
    0.3224670334241132,
    -0.0673523010531981,
    0.020580808427784546,
    -0.007385551028673986,
    0.0028905103307415234,
    -0.001192753911703261,
    0.0005096695247430425,
    -0.00022315475845357939,
    9.945751278180853e-05,
    -4.492623673813314e-05,
    2.050721277567069e-05,
    -9.439488275268397e-06,
    4.374866789907488e-06,
    -2.039215753801366e-06,
    9.55141213040742e-07,
    -4.492469198764566e-07,
    2.1207184805554665e-07,
    -1.0043224823968099e-07,
    4.7698101693639804e-08,
    -2.2711094608943164e-08,
    1.0838659214896955e-08,
    -5.183475041970047e-09,
    2.4836745438024785e-09,
    -1.1921401405860912e-09,
    5.731367241678862e-10,
    -2.7595228851242334e-10,
    1.330476437424449e-10,
    -6.4229645638381e-11,
    3.1044247747322276e-11,
];

/// `ln Γ(2 + z)` for `|z| <= ½`, accurate to an ulp of the result even next
/// to the root at `z = 0`.
fn ln_gamma_2(z: f64) -> f64 {
    z * erf::poly(&LN_GAMMA_2, z)
}

/// The positive root of ψ, as a double-double `X0_HI + X0_LO`.
const DIGAMMA_ROOT_HI: f64 = 1.4616321449683622;
const DIGAMMA_ROOT_LO: f64 = 9.549995429965697e-17;
/// Taylor coefficients of ψ around its positive root, `ψ⁽ᵏ⁾(x₀)/k!` for
/// k = 1…40 (mpmath, 50 digits); for `|x − x₀| <= 0.54` the terms fall like
/// `0.37ᵏ`.
#[allow(clippy::excessive_precision)]
const DIGAMMA_AT_ROOT: [f64; 40] = [
    0.9676722454476212,
    -0.4427631689835921,
    0.258499760955651,
    -0.16394270544240652,
    0.10782405069126237,
    -0.07219956125645471,
    0.04880428816414311,
    -0.03316112647484736,
    0.022597648232218104,
    -0.01542476590494896,
    0.010538791616612175,
    -0.007204534386356869,
    0.004926781395729853,
    -0.003369801655439328,
    0.002305126326734928,
    -0.0015769367714301972,
    0.0010788252019162967,
    -0.0007380709389960052,
    0.000504953265834602,
    -0.0003454680251063077,
    0.00023635601564027053,
    -0.00016170622091974803,
    0.0001106337276874741,
    -7.569179582195066e-05,
    5.178575795222081e-05,
    -3.5430070947659604e-05,
    2.424006611860132e-05,
    -1.6584242271854135e-05,
    1.134638458466385e-05,
    -7.762817668462094e-06,
    5.3110609208898636e-06,
    -3.6336507898010456e-06,
    2.486022733129538e-06,
    -1.7008538854332607e-06,
    1.1636675363548843e-06,
    -7.96142543124197e-07,
    5.446941930669446e-07,
    -3.7266161283438227e-07,
    2.549626552021554e-07,
    -1.7443695117727745e-07,
];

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
        return PI / (sin_pi(x) * gamma(1.0 - x));
    }
    if x > 171.7 {
        return f64::INFINITY;
    }
    if x < 2.5 {
        // |ln Γ| < 0.6 here and ln_gamma is accurate to an ulp, so exp
        // adds only about one more.
        return ln_gamma(x).exp();
    }
    // Γ(x) = Γ(w)·w(w+1)…(x−1) with w in [1.5, 2.5): products of exact
    // inputs (eight independent chains, so the latency overlaps) instead of
    // the Lanczos power, whose x·ln t rounding costs hundreds of ulps.
    let n = (x - 1.5).floor();
    let w = x - n;
    let mut acc = [1.0; 8];
    acc[0] = ln_gamma(w).exp();
    let mut k = w;
    while k + 7.0 < x - 0.25 {
        for (j, a) in acc.iter_mut().enumerate() {
            *a *= k + j as f64;
        }
        k += 8.0;
    }
    while k < x - 0.25 {
        acc[0] *= k;
        k += 1.0;
    }
    // Pairwise, so no partial product overflows before the true result.
    ((acc[0] * acc[1]) * (acc[2] * acc[3])) * ((acc[4] * acc[5]) * (acc[6] * acc[7]))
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
    if x.abs() < 1e-8 {
        // Γ(x) = 1/x − γ + O(x), so ln|Γ(x)| = −ln|x| − γx + O(x²). Needed
        // for subnormal x, where π / sin(πx) below would overflow.
        return -x.abs().ln() - std::f64::consts::EULER_GAMMA * x;
    }
    if x < 0.5 {
        // Reflection: ln|Γ(x)| = ln(π / |sin(πx)|) − ln|Γ(1 − x)|.
        return (PI / sin_pi(x).abs()).ln() - ln_gamma(1.0 - x);
    }
    if x >= 10.0 {
        // Stirling's series: cheaper than the Lanczos sum (no divisions in a
        // loop) and more accurate, since the Lanczos coefficients carry a
        // relative error of about 1e-13 for large x.
        return (x - 0.5) * x.ln() - x + LN_SQRT_2PI + stirling_mu(x);
    }
    if x < 1.5 {
        // ln Γ(x) = ln Γ(2 + z) − ln(1 + z) with z = x − 1 exact; keeps full
        // relative precision next to the root at x = 1.
        let z = x - 1.0;
        return ln_gamma_2(z) - z.ln_1p();
    }
    if x < 2.5 {
        // Next to the root at x = 2 (x − 2 is exact).
        return ln_gamma_2(x - 2.0);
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
        return digamma(1.0 - x) - pi_cot_pi(x);
    }
    if (1.0..=2.0).contains(&x) {
        // Around the root x₀ ≈ 1.4616 the recurrence below cancels; use the
        // Taylor series in (x − x₀), with x₀ in double-double.
        let d = (x - DIGAMMA_ROOT_HI) - DIGAMMA_ROOT_LO;
        return d * erf::poly(&DIGAMMA_AT_ROOT, d);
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

/// The trigamma function ψ′(x), the derivative of [`digamma`].
///
/// Returns `+inf` at the poles (zero and negative integers) and `NaN` for
/// NaN input.
pub fn trigamma(x: f64) -> f64 {
    if x.is_nan() || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x <= 0.0 && x == x.floor() {
        return f64::INFINITY;
    }
    if x == f64::INFINITY {
        return 0.0;
    }
    if x < 0.0 {
        // Reflection: ψ′(1 − x) + ψ′(x) = π² / sin²(πx).
        let s = sin_pi(x);
        return PI * PI / (s * s) - trigamma(1.0 - x);
    }
    if x < 1e-8 {
        // ψ′(x) = 1/x² + π²/6 + O(x).
        return 1.0 / (x * x) + PI * PI / 6.0;
    }
    let mut x = x;
    let mut result = 0.0;
    // ψ′(x) = ψ′(x + 1) + 1/x² moves x into the asymptotic range.
    while x < 12.0 {
        result += 1.0 / (x * x);
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    // 1/x + 1/(2x²) + Σ B₂ₖ / x^(2k+1).
    let series = inv
        * inv2
        * (1.0 / 6.0
            - inv2
                * (1.0 / 30.0
                    - inv2
                        * (1.0 / 42.0
                            - inv2
                                * (1.0 / 30.0
                                    - inv2
                                        * (5.0 / 66.0
                                            - inv2 * (691.0 / 2730.0 - inv2 * 7.0 / 6.0))))));
    result + inv + 0.5 * inv2 + series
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
    fn trigamma_matches_mpmath() {
        // mpmath psi(1, x) at 40 digits.
        let cases = [
            (1e-9, 9.999999999999999e+17),
            (0.001, 1000001.6425331958),
            (0.5, 4.934802200544679),
            (1.0, 1.6449340668482264),
            (1.4616, 0.9677007114650835),
            (2.0, 0.6449340668482264),
            (3.7, 0.3100378576700383),
            (9.99, 0.10527695014824179),
            (12.0, 0.08690187287176838),
            (25.5, 0.03999466964956292),
            (100.0, 0.010050166663333571),
            (1e6, 1.0000005000001667e-06),
            (-0.5, 8.934802200544679),
            (-1.3, 14.53687624413708),
            (-7.25, 19.61035453929327),
            (-20.9, 103.30911863492001),
        ];
        for (x, want) in cases {
            let got = trigamma(x);
            assert!(
                close(got, want, 4e-15),
                "trigamma({x}) = {got}, want {want}"
            );
        }
        assert_eq!(trigamma(0.0), f64::INFINITY);
        assert_eq!(trigamma(-3.0), f64::INFINITY);
        assert_eq!(trigamma(f64::INFINITY), 0.0);
        assert!(trigamma(f64::NAN).is_nan());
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

    #[test]
    fn erfc_dd_carries_the_low_part() {
        // erfc(26 + 2⁻⁴⁸) vs erfc(26): the low part moves the result by
        // about 2·26·2⁻⁴⁸ ≈ 1.8e-13 relative, ~800 ulps.
        let lo = 2f64.powi(-48);
        let shifted = erf::erfc_dd(26.0, lo);
        let ratio = shifted / erfc(26.0);
        let want = (-(2.0 * 26.0 + 1.0 / 26.0) * lo).exp();
        assert!((ratio - want).abs() < 1e-15, "{ratio} {want}");
    }
}
