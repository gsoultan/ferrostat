//! Functions of `f32` without branches, which compile to vector code in
//! loops. They compute in `f64` and round once, so results lie within
//! 0.501 units in the last place of the exact ones, closer than the C
//! library's.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, LOG2_E};

/// `if c { a } else { b }`, for values both computed.
#[inline(always)]
fn pick(c: bool, a: f64, b: f64) -> f64 {
    if c {
        a
    } else {
        b
    }
}

/// `x` within `±to`; NaN stays.
#[inline(always)]
fn within(x: f64, to: f64) -> f64 {
    let x = pick(x > to, to, x);
    pick(x < -to, -to, x)
}

#[inline(always)]
fn poly<const N: usize>(x: f64, c: [f64; N]) -> f64 {
    let mut y = 0.0;
    for c in c {
        y = y * x + c;
    }
    y
}

/// `eˣ` for `|x| < 700`, with a relative error below 1e-13.
#[inline(always)]
fn exp64(x: f64) -> f64 {
    /// Adding it leaves the nearest integer in the low bits.
    const SHIFT: f64 = 6_755_399_441_055_744.0;
    let t = x * LOG2_E + SHIFT;
    let r = x - (t - SHIFT) * LN_2;
    let p = poly(
        r,
        [
            1.0 / 3_628_800.0,
            1.0 / 362_880.0,
            1.0 / 40_320.0,
            1.0 / 5040.0,
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ],
    );
    p * f64::from_bits(t.to_bits().wrapping_add(1023) << 52)
}

/// `eˣ`.
#[inline(always)]
pub(crate) fn exp(x: f32) -> f32 {
    exp64(within(f64::from(x), 120.0)) as f32
}

/// `tanh x`.
#[inline(always)]
pub(crate) fn tanh(x: f32) -> f32 {
    let x = f64::from(x);
    let e = exp64(2.0 * within(x, 20.0));
    // Near 0 the difference would cancel.
    let small = x - x * x * x * (1.0 / 3.0);
    pick(x.abs() < 1e-3, small, (e - 1.0) / (e + 1.0)) as f32
}

/// `1 / (1 + e⁻ˣ)`.
#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + exp64(-within(f64::from(x), 120.0)))) as f32
}

/// `x / (1 + e⁻ˣ)`.
#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    let x = f64::from(x);
    // Past the clamp, 0 times an infinity would be NaN.
    let y = pick(x < -120.0, -0.0, x);
    (y / (1.0 + exp64(-within(x, 120.0)))) as f32
}

/// `erfc(x) · exp(x²)` for `x` in `0..=11`, by a polynomial in
/// `(x − 3.75) / (x + 3.75)` (Shepherd and Laframboise) with a relative
/// error of 1.2e-11.
#[inline(always)]
fn erfcx(x: f64) -> f64 {
    let t = (x - 3.75) / (x + 3.75);
    let p = poly(
        t,
        [
            0.000_033_090_280_204_048_507,
            0.000_045_501_810_100_339_61,
            -0.000_301_151_378_189_015_4,
            0.000_293_824_725_886_480_5,
            0.001_760_037_902_914_937,
            -0.009_746_016_042_426_412,
            0.028_361_373_120_018_727,
            -0.058_693_533_370_305_67,
            0.092_304_419_157_891_46,
            -0.108_803_919_088_792_38,
            0.082_276_733_527_877_2,
            0.003_585_415_216_835_672_3,
            -0.140_240_598_509_126_3,
            1.237_512_630_838_447_8,
        ],
    );
    p / (1.0 + 2.0 * x)
}

/// `erf x`.
#[inline(always)]
pub(crate) fn erf(x: f32) -> f32 {
    let x = f64::from(x);
    let a = within(x.abs(), 11.0);
    let u = a * a;
    let small = x * poly(
        u,
        [
            1.282_464_475_088_327_6e-6,
            -0.000_014_558_754_662_882_208,
            0.000_120_349_183_466_044_12,
            -0.000_854_765_883_082_573_1,
            0.005_223_964_717_025_379,
            -0.026_866_169_240_359_567,
            0.112_837_916_632_823_8,
            -0.376_126_389_030_221_7,
            1.128_379_167_095_507,
        ],
    );
    let large = (1.0 - erfcx(a) * exp64(-u)).copysign(x);
    pick(a < 0.75, small, large) as f32
}

/// The normal distribution function at `x`, and `exp(−x²/2)`.
#[inline(always)]
fn normal(x: f64) -> (f64, f64) {
    let a = within(x.abs(), 15.5);
    let e = exp64(-0.5 * (a * a));
    let tail = 0.5 * erfcx(a * FRAC_1_SQRT_2) * e;
    (pick(x > 0.0, 1.0 - tail, tail), e)
}

/// `x Φ(x)`.
#[inline(always)]
pub(crate) fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    // Past -15.5 the product is less than any `f32`.
    let y = pick(x < -15.5, -0.0, x);
    (y * normal(x).0) as f32
}

/// The derivative of [`gelu`], `Φ(x) + x φ(x)`.
#[inline(always)]
pub(crate) fn gelu_slope(x: f32) -> f32 {
    let x = f64::from(x);
    let (cdf, e) = normal(x);
    (cdf + within(x, 15.5) * (0.398_942_280_401_432_7 * e)) as f32
}

/// `x Φ(x)` with `Φ` by its tanh approximation.
#[inline(always)]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    let x = f64::from(x);
    let u = within(x, 12.0);
    let t = std::f64::consts::FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * (u + 0.044_715 * (u * u * u));
    // (1 + tanh t)/2, without the difference that cancels for x < 0.
    let p = 1.0 / (1.0 + exp64(-2.0 * within(t, 60.0)));
    let y = pick(x < -12.0, -0.0, x);
    (y * p) as f32
}

/// `ln x` for `x` that are 0, infinite, or at least as large as the least
/// `f32`, with a relative error below 1e-14; NaN for the others.
#[inline(always)]
fn ln64(x: f64) -> f64 {
    let b = x.to_bits();
    // The fraction in √½..√2, and the power of two.
    let k = b.wrapping_sub(0x3FE6_A09E_667F_3BCD) >> 52 << 52;
    let m = f64::from_bits(b.wrapping_sub(k));
    // The exponent as a float: its bits in the fraction of 1.5·2⁵².
    let e = f64::from_bits((k >> 52).wrapping_add(1 << 11) & 0xFFF | 0x4330_0000_0000_0000)
        - 4_503_599_627_372_544.0;
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let p = poly(
        z,
        [
            2.0 / 19.0,
            2.0 / 17.0,
            2.0 / 15.0,
            2.0 / 13.0,
            2.0 / 11.0,
            2.0 / 9.0,
            2.0 / 7.0,
            2.0 / 5.0,
            2.0 / 3.0,
            2.0,
        ],
    );
    let y = e * LN_2 + s * p;
    let y = pick(x == 0.0, f64::NEG_INFINITY, y);
    let y = pick(x == f64::INFINITY, x, y);
    pick(x >= 0.0, y, f64::NAN)
}

/// `ln x`.
#[inline(always)]
pub(crate) fn ln(x: f32) -> f32 {
    ln64(f64::from(x)) as f32
}

/// `xʸ`, as IEEE 754 defines it but for a NaN, which always wins.
#[inline(always)]
pub(crate) fn pow(x: f32, y: f32) -> f32 {
    let (x, y) = (f64::from(x), f64::from(y));
    let a = x.abs();
    let p = exp64(within(y * ln64(a), 120.0));
    let p = pick(y == 0.0 || a == 1.0, 1.0, p);
    // Floats of 2⁵² and above are even integers, as are the infinities.
    let whole = y == y.trunc();
    let h = 0.5 * y;
    let odd = whole && h != h.trunc();
    let p = pick(odd, p.copysign(x), p);
    let p = pick(x < 0.0 && !whole && a < f64::INFINITY, f64::NAN, p);
    (pick(x.is_nan() || y.is_nan(), f64::NAN, p)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distance from `y` to the exact value in units of its last place.
    fn ulps(y: f32, exact: f64) -> f64 {
        let e = exact as f32;
        if e == y {
            return 0.0;
        }
        let gap = f64::from(f32::from_bits(e.abs().to_bits() + 1)) - f64::from(e.abs());
        (f64::from(y) - exact).abs() / gap
    }

    fn sweep(f: fn(f32) -> f32, exact: fn(f64) -> f64, tol: f64) {
        for i in (0..=u32::MAX).step_by(4_099) {
            let x = f32::from_bits(i);
            let (y, e) = (f(x), exact(f64::from(x)));
            if x.is_nan() {
                assert!(y.is_nan());
            } else {
                assert!(ulps(y, e) <= tol, "{x}: {y} for {e}");
            }
        }
    }

    #[test]
    fn logarithms_and_powers_are_the_exact_ones_rounded() {
        let mut rng = crate::random::Rng::seed_from_u64(4);
        for _ in 0..400_000 {
            let r = rng.next_u64();
            let x = f32::from_bits((r as u32) & 0x7FFF_FFFF);
            if !x.is_finite() || x == 0.0 {
                continue;
            }
            assert!(ulps(ln(x), f64::from(x).ln()) < 0.501, "ln {x}");
            // Powers whose results are normal floats.
            let y = ((r >> 32) as f64 / 4_294_967_296.0 * 170.0 - 85.0) as f32;
            let y = y / (x.ln().abs().max(1e-3));
            let want = f64::from(x).powf(f64::from(y));
            if want < 3e38 && want > 1.2e-38 {
                assert!(ulps(pow(x, y), want) < 0.501, "{x}^{y}");
            }
        }
        let inf = f32::INFINITY;
        for x in [0.0f32, -0.0, 1.0, -1.0, 2.0, -8.0, 0.5, -0.5, inf, -inf] {
            for y in [
                0.0f32, -0.0, 1.0, 3.0, -3.0, 2.0, 0.5, -0.5, 2.5, inf, -inf, 1e30,
            ] {
                let (p, want) = (pow(x, y), x.powf(y));
                assert!(
                    p.to_bits() == want.to_bits() || p.is_nan() && want.is_nan(),
                    "{x}^{y}: {p} {want}"
                );
            }
        }
        assert!(pow(1.0, f32::NAN).is_nan() && pow(f32::NAN, 0.0).is_nan());
        assert!(ln(-1.0).is_nan() && ln(f32::NAN).is_nan());
        assert_eq!((ln(0.0), ln(inf), ln(1.0)), (-inf, inf, 0.0));
    }

    #[test]
    fn gelu_by_tanh_is_the_exact_one_rounded() {
        for i in -140_000..140_000 {
            let x = i as f32 * 1e-4;
            let v = f64::from(x);
            let t = (2.0 / std::f64::consts::PI).sqrt() * (v + 0.044_715 * v * v * v);
            let want = v / (1.0 + (-2.0 * t).exp());
            if want.abs() > 1e-37 {
                assert!(ulps(gelu_tanh(x), want) < 0.501, "{x}");
            }
        }
    }

    #[test]
    fn functions_round_the_exact_value() {
        sweep(exp, f64::exp, 0.501);
        sweep(tanh, f64::tanh, 0.501);
        sweep(erf, crate::special::erf, 0.501);
        sweep(sigmoid, |x| 1.0 / (1.0 + (-x).exp()), 0.501);
        let cdf = |x: f64| 0.5 * crate::special::erfc(-x * FRAC_1_SQRT_2);
        for i in -40_000..=40_000 {
            let x = f64::from(i) * 0.000_5;
            assert!(
                ulps(
                    gelu(x as f32),
                    f64::from(x as f32) * cdf(f64::from(x as f32))
                ) <= 0.501
            );
            let v = f64::from(x as f32);
            let slope = cdf(v) + v * (-0.5 * v * v).exp() * 0.398_942_280_401_432_7;
            assert!((f64::from(gelu_slope(x as f32)) - slope).abs() <= 6e-8);
            assert!(ulps(silu(x as f32), v / (1.0 + (-v).exp())) <= 0.501);
        }
        for f in [gelu, silu] {
            assert_eq!(f(f32::NEG_INFINITY), 0.0);
            assert_eq!(f(f32::INFINITY), f32::INFINITY);
            assert_eq!(f(f32::MIN), 0.0);
            assert!(f(f32::NAN).is_nan());
        }
        assert_eq!(gelu_slope(f32::INFINITY), 1.0);
        assert_eq!(gelu_slope(f32::NEG_INFINITY), 0.0);
    }
}
