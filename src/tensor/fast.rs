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
pub(super) fn exp(x: f32) -> f32 {
    exp64(within(f64::from(x), 120.0)) as f32
}

/// `tanh x`.
#[inline(always)]
pub(super) fn tanh(x: f32) -> f32 {
    let x = f64::from(x);
    let e = exp64(2.0 * within(x, 20.0));
    // Near 0 the difference would cancel.
    let small = x - x * x * x * (1.0 / 3.0);
    pick(x.abs() < 1e-3, small, (e - 1.0) / (e + 1.0)) as f32
}

/// `1 / (1 + e⁻ˣ)`.
#[inline(always)]
pub(super) fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + exp64(-within(f64::from(x), 120.0)))) as f32
}

/// `x / (1 + e⁻ˣ)`.
#[inline(always)]
pub(super) fn silu(x: f32) -> f32 {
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
pub(super) fn erf(x: f32) -> f32 {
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
pub(super) fn gelu(x: f32) -> f32 {
    let x = f64::from(x);
    // Past -15.5 the product is less than any `f32`.
    let y = pick(x < -15.5, -0.0, x);
    (y * normal(x).0) as f32
}

/// The derivative of [`gelu`], `Φ(x) + x φ(x)`.
#[inline(always)]
pub(super) fn gelu_slope(x: f32) -> f32 {
    let x = f64::from(x);
    let (cdf, e) = normal(x);
    (cdf + within(x, 15.5) * (0.398_942_280_401_432_7 * e)) as f32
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
