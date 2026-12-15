//! The error function, its complement and their inverses.
//!
//! `erf` and `erfc` use the rational approximations of FreeBSD's `s_erf.c`
//! (Sun Microsystems' fdlibm), which are accurate to below one ulp. The
//! inverses start from piecewise polynomial fits (coefficients fitted for
//! ferrostat against 50-digit `mpmath` values, relative error below 2e-8)
//! and finish with one Halley step on `erf`/`erfc`, or on `ln erfc` in the
//! far tail, which brings them to within an ulp or two.
//!
//! None of these functions loop, allocate or panic.

// The constants and the approximation scheme for `erf` and `erfc` below come
// from FreeBSD's /usr/src/lib/msun/src/s_erf.c, which carries this notice:
//
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

// The fdlibm constants are kept digit for digit as published.
#![allow(clippy::excessive_precision)]

use core::f64::consts::FRAC_2_SQRT_PI as TWO_OVER_SQRT_PI;

use crate::error::{invalid, Result, StatError};

/// erf(1) rounded to 24 bits.
const ERX: f64 = 8.450_629_115_104_675_292_97e-01;
/// `(2/√π − 1) · 8`, for tiny arguments.
const EFX8: f64 = 1.027_033_336_764_100_690_53e+00;

// erf on [0, 0.84375]: erf(x) = x + x·P(x²)/Q(x²).
const PP: [f64; 5] = [
    1.283_791_670_955_125_585_61e-01,
    -3.250_421_072_470_014_993_70e-01,
    -2.848_174_957_559_851_047_66e-02,
    -5.770_270_296_489_441_591_57e-03,
    -2.376_301_665_665_016_260_84e-05,
];
const QQ: [f64; 5] = [
    3.979_172_239_591_553_528_19e-01,
    6.502_224_998_876_729_444_85e-02,
    5.081_306_281_875_765_627_76e-03,
    1.324_947_380_043_216_445_26e-04,
    -3.960_228_278_775_368_123_20e-06,
];
// erf on [0.84375, 1.25]: erf(1 + s) = ERX + P(s)/Q(s).
const PA: [f64; 7] = [
    -2.362_118_560_752_659_440_77e-03,
    4.148_561_186_837_483_316_66e-01,
    -3.722_078_760_357_013_238_47e-01,
    3.183_466_199_011_617_536_74e-01,
    -1.108_946_942_823_966_774_76e-01,
    3.547_830_432_561_823_593_71e-02,
    -2.166_375_594_868_790_843_00e-03,
];
const QA: [f64; 6] = [
    1.064_208_804_008_442_282_86e-01,
    5.403_979_177_021_710_489_37e-01,
    7.182_865_441_419_626_628_68e-02,
    1.261_712_198_087_616_421_12e-01,
    1.363_708_391_202_905_073_62e-02,
    1.198_449_984_679_910_741_70e-02,
];
// erfc on [1.25, 1/0.35]: erfc(x) = exp(−x² − 0.5625 + R(1/x²)/S(1/x²)) / x.
const RA: [f64; 8] = [
    -9.864_944_034_847_148_227_05e-03,
    -6.938_585_727_071_817_643_72e-01,
    -1.055_862_622_532_329_098_14e+01,
    -6.237_533_245_032_600_603_96e+01,
    -1.623_966_694_625_734_703_55e+02,
    -1.846_050_929_067_110_359_94e+02,
    -8.128_743_550_630_659_342_46e+01,
    -9.814_329_344_169_145_485_92e+00,
];
const SA: [f64; 8] = [
    1.965_127_166_743_925_712_92e+01,
    1.376_577_541_435_190_426_00e+02,
    4.345_658_774_752_292_288_21e+02,
    6.453_872_717_332_678_803_36e+02,
    4.290_081_400_275_678_333_86e+02,
    1.086_350_055_417_794_351_34e+02,
    6.570_249_770_319_281_701_35e+00,
    -6.042_441_521_485_809_874_38e-02,
];
// erfc on [1/0.35, 28], same form.
const RB: [f64; 7] = [
    -9.864_942_924_700_099_285_97e-03,
    -7.992_832_376_805_230_065_74e-01,
    -1.775_795_491_775_475_198_89e+01,
    -1.606_363_848_558_219_160_62e+02,
    -6.375_664_433_683_896_277_22e+02,
    -1.025_095_131_611_077_249_54e+03,
    -4.835_191_916_086_513_970_19e+02,
];
const SB: [f64; 7] = [
    3.033_806_074_348_245_829_24e+01,
    3.257_925_129_965_739_188_26e+02,
    1.536_729_586_084_436_959_94e+03,
    3.199_858_219_508_595_539_08e+03,
    2.553_050_406_433_164_425_83e+03,
    4.745_285_412_069_553_672_15e+02,
    -2.244_095_244_658_581_833_62e+01,
];

/// Horner evaluation of `c[0] + c[1]·x + … + c[N−1]·x^(N−1)`.
#[inline(always)]
pub(crate) fn poly<const N: usize>(c: &[f64; N], x: f64) -> f64 {
    let mut acc = 0.0;
    let mut i = N;
    while i > 0 {
        i -= 1;
        acc = acc * x + c[i];
    }
    acc
}

/// `1 + x·(c[0] + c[1]·x + …)`: the denominators of the fdlibm fits.
#[inline(always)]
fn poly1<const N: usize>(c: &[f64; N], x: f64) -> f64 {
    1.0 + x * poly(c, x)
}

/// The high 32 bits of `|x|`, the key fdlibm uses to pick a range.
#[inline(always)]
fn high_word_abs(x: f64) -> u32 {
    ((x.to_bits() >> 32) as u32) & 0x7fff_ffff
}

/// `(x·P(x²)/Q(x²))` for `|x| < 0.84375`, so that `erf(x) = x + result`.
#[inline(always)]
fn erf_small_correction(x: f64) -> f64 {
    let z = x * x;
    x * (poly(&PP, z) / poly1(&QQ, z))
}

/// `erf(|x|) − ERX` for `|x|` in `[0.84375, 1.25]`.
#[inline(always)]
fn erf_near_one(ax: f64) -> f64 {
    let s = ax - 1.0;
    poly(&PA, s) / poly1(&QA, s)
}

/// The pieces of `erfc(x)` for `x` in `[1.25, 28]`:
/// `erfc(x) = exp(hi) · exp(lo) / x`, where `hi + lo = −x² − 0.5625 + R/S`
/// and `hi` is exact. Also returns `R/S − 0.5625`, so that
/// `erfcx(x) = erfc(x)·e^(x²) = exp(R/S − 0.5625) / x` without overflow.
#[inline(always)]
fn erfc_tail_parts(x: f64) -> (f64, f64, f64) {
    let s = 1.0 / (x * x);
    let rs = if x < 1.0 / 0.35 {
        poly(&RA, s) / poly1(&SA, s)
    } else {
        poly(&RB, s) / poly1(&SB, s)
    };
    // z is x with its low 32 bits cleared, so z·z is exact.
    let z = f64::from_bits(x.to_bits() & 0xffff_ffff_0000_0000);
    let hi = -z * z - 0.5625;
    let lo = (z - x) * (z + x) + rs;
    (hi, lo, rs - 0.5625)
}

/// `erfc(x)` for `x` in `[1.25, 28]`.
#[inline(always)]
fn erfc_tail(x: f64) -> f64 {
    let (hi, lo, _) = erfc_tail_parts(x);
    hi.exp() * lo.exp() / x
}

/// The error function `erf(x) = 2/√π ∫₀ˣ e^(−t²) dt`.
///
/// Accurate to within one ulp; about 5 ns per call.
pub fn erf(x: f64) -> f64 {
    let ix = high_word_abs(x);
    if ix >= 0x7ff0_0000 {
        // NaN stays NaN; ±inf gives ±1.
        return if x.is_nan() { x } else { 1.0_f64.copysign(x) };
    }
    if ix < 0x3feb_0000 {
        // |x| < 0.84375
        if ix < 0x3e30_0000 {
            // |x| < 2^-28: erf(x) = 2x/√π, scaled to avoid underflow.
            return 0.125 * (8.0 * x + EFX8 * x);
        }
        return x + erf_small_correction(x);
    }
    let ax = x.abs();
    let y = if ix < 0x3ff4_0000 {
        // |x| < 1.25
        ERX + erf_near_one(ax)
    } else if ix < 0x4018_0000 {
        // |x| < 6
        1.0 - erfc_tail(ax)
    } else {
        1.0
    };
    y.copysign(x)
}

/// The complementary error function `erfc(x) = 1 − erf(x)`, accurate to
/// within one ulp across its whole range, including the far tail where
/// `1 − erf(x)` would round to zero.
pub fn erfc(x: f64) -> f64 {
    let ix = high_word_abs(x);
    if ix >= 0x7ff0_0000 {
        // NaN stays NaN; erfc(+inf) = 0, erfc(−inf) = 2.
        return if x.is_nan() {
            x
        } else if x > 0.0 {
            0.0
        } else {
            2.0
        };
    }
    let negative = x < 0.0;
    if ix < 0x3feb_0000 {
        // |x| < 0.84375
        if ix < 0x3c70_0000 {
            // |x| < 2^-56
            return 1.0 - x;
        }
        let r = erf_small_correction(x);
        if negative || ix < 0x3fd0_0000 {
            // x < 1/4
            return 1.0 - (x + r);
        }
        return 0.5 - ((x - 0.5) + r);
    }
    let ax = x.abs();
    if ix < 0x3ff4_0000 {
        // |x| < 1.25
        let p = erf_near_one(ax);
        return if negative {
            1.0 + (ERX + p)
        } else {
            (1.0 - ERX) - p
        };
    }
    if ix < 0x403c_0000 {
        // |x| < 28
        let t = erfc_tail(ax);
        return if negative { 2.0 - t } else { t };
    }
    if negative {
        2.0
    } else {
        0.0
    }
}

/// `erfc(x + dx)` for a double-double argument `x + dx` with `|dx|` at most
/// about an ulp of `x`, to first order in `dx`.
///
/// In the far tail erfc's relative condition number is about `2x²`, so the
/// rounding of a computed argument (say `(μ − t)/(σ√2)`) costs thousands of
/// ulps unless its low part is carried in here.
#[allow(dead_code)] // Wired into distributions by the precision work.
pub(crate) fn erfc_dd(x: f64, dx: f64) -> f64 {
    let e = erfc(x);
    if dx == 0.0 || !dx.is_finite() {
        return e;
    }
    if (1.25..28.0).contains(&x) {
        // Relative form: d ln erfc / dx = −2/(√π erfcx(x)), no underflow.
        let (_, _, ln_erfcx_x) = erfc_tail_parts(x);
        let dlog = -TWO_OVER_SQRT_PI * x / ln_erfcx_x.exp();
        e * (1.0 + dx * dlog)
    } else {
        e - dx * TWO_OVER_SQRT_PI * (-x * x).exp()
    }
}

// ---------------------------------------------------------------------------
// Inverses
// ---------------------------------------------------------------------------

// The inverse is approximated as erfinv(y) ≈ y·p(w) with w = −ln(1 − y²)
// (Giles' variable), using a polynomial in a scaled variable on each range.
// Fitted for ferrostat by least squares at Chebyshev nodes against mpmath.

/// `w` in `[0, 6.25]`, variable `(w − 3.125) / 3.125`; rel. error < 6e-10.
const INV_A: [f64; 13] = [
    1.653_654_562_361_135_2,
    0.750_494_308_600_998_5,
    -0.058_922_545_774_402_72,
    -0.022_604_115_454_413_935,
    0.017_808_140_060_846_13,
    -0.004_140_074_551_318_173,
    -0.001_270_897_395_622_512_6,
    0.001_242_448_065_445_697_4,
    -0.000_265_536_052_472_817_13,
    -0.000_134_839_251_177_678_33,
    9.395_877_653_963_423e-05,
    1.490_932_399_926_716_4e-06,
    -1.153_781_143_560_278_3e-05,
];
/// `√w` in `[2.5, 4]`, variable `(√w − 3.25) / 0.75`; rel. error < 1e-10.
const INV_B: [f64; 11] = [
    3.083_885_610_464_064,
    0.753_944_228_451_960_7,
    0.003_021_142_526_023_042_5,
    -0.001_582_597_202_201_106_4,
    0.000_788_263_415_906_862_2,
    -0.000_400_301_313_587_999_8,
    0.000_169_878_312_963_773_73,
    -4.823_183_739_537_613e-05,
    1.970_288_948_693_965_4e-06,
    6.118_499_320_644_374e-06,
    -2.284_530_288_238_252e-06,
];
/// `√w` in `[4, 6]`, variable `√w − 5`; rel. error < 4e-11.
const INV_C: [f64; 10] = [
    4.849_906_401_519_026,
    1.010_300_464_336_271_2,
    -0.000_138_724_736_949_623_8,
    -0.000_215_021_217_786_978_42,
    7.603_725_746_062_073e-05,
    -1.972_447_053_334_955e-05,
    4.415_018_213_336_186e-06,
    -9.096_332_370_440_545e-07,
    3.414_955_721_592_752e-07,
    -1.357_437_031_379_462_9e-07,
];
/// `√w` in `[6, 27.5]`, variable `(√w − 16.75) / 10.75`; rel. error < 2e-8.
const INV_D: [f64; 13] = [
    16.669_370_770_713_606,
    10.782_665_052_350_522,
    -0.014_871_127_143_299_573,
    0.006_910_969_761_860_590_6,
    -0.003_081_281_776_852_113,
    0.001_599_849_211_099_267_2,
    -0.001_136_981_889_884_100_2,
    -0.000_417_283_154_404_458_3,
    0.001_259_173_129_541_676_4,
    0.000_809_329_222_311_249_3,
    -0.001_295_276_818_000_665_6,
    -0.000_572_789_000_600_197_1,
    0.000_662_912_791_544_797_8,
];

/// `erfinv(y) / y` as a function of `w = −ln(1 − y²)`.
#[inline(always)]
fn erf_inv_ratio(w: f64) -> f64 {
    if w < 6.25 {
        return poly(&INV_A, (w - 3.125) * (1.0 / 3.125));
    }
    let s = w.sqrt();
    if s < 4.0 {
        poly(&INV_B, (s - 3.25) * (1.0 / 0.75))
    } else if s < 6.0 {
        poly(&INV_C, s - 5.0)
    } else {
        poly(&INV_D, (s - 16.75) * (1.0 / 10.75))
    }
}

/// `erfinv(y)` for `y` in `[0, 0.5]`.
#[inline(always)]
fn erf_inv_central(y: f64) -> f64 {
    let w = -(-y * y).ln_1p();
    let x = y * erf_inv_ratio(w);
    // One Halley step on f(x) = erf(x) − y, with f''/f' = −2x.
    let f = erf(x) - y;
    let fp = TWO_OVER_SQRT_PI * (-x * x).exp();
    let t = f / fp;
    x - t / (1.0 + x * t)
}

/// `erfcinv(z)` for `z` in `(0, 0.5)`.
#[inline(always)]
fn erfc_inv_tail(z: f64) -> f64 {
    // w = −ln(1 − y²) with y = 1 − z, i.e. −ln(z(2 − z)), without cancellation.
    let w = -(z.ln() + (2.0 - z).ln());
    let x = (1.0 - z) * erf_inv_ratio(w);
    if x < 1.25 {
        // Halley on f(x) = erfc(x) − z, f' = −2/√π e^(−x²), f''/f' = −2x.
        let f = erfc(x) - z;
        let fp = -TWO_OVER_SQRT_PI * (-x * x).exp();
        let t = f / fp;
        return x - t / (1.0 + x * t);
    }
    // In the tail e^(−x²) underflows long before erfc(x) does, so solve
    // g(x) = ln erfc(x) − ln z = 0 instead. With erfcx = erfc·e^(x²):
    // g' = −2/(√π erfcx), and g''/g' = −(2x + g').
    let (hi, lo, ln_erfcx_x) = erfc_tail_parts(x);
    let g = (hi + lo - x.ln()) - z.ln();
    let gp = -TWO_OVER_SQRT_PI * x / ln_erfcx_x.exp();
    let t = g / gp;
    let ratio = -(2.0 * x + gp);
    x - t / (1.0 - 0.5 * t * ratio)
}

/// The inverse error function: the `x` with `erf(x) = y`, for `y` in `[−1, 1]`.
///
/// Accurate to an ulp or two; about 20 ns per call.
pub fn erf_inv(y: f64) -> Result<f64> {
    if y.is_nan() {
        return Err(StatError::NaNInput);
    }
    if !(-1.0..=1.0).contains(&y) {
        return Err(invalid("erf_inv needs y in [-1, 1]"));
    }
    let ay = y.abs();
    let x = if ay == 0.0 {
        return Ok(y);
    } else if ay == 1.0 {
        f64::INFINITY
    } else if ay <= 0.5 {
        erf_inv_central(ay)
    } else {
        // 1 − ay is exact here (Sterbenz), so the tail keeps full precision.
        erfc_inv_tail(1.0 - ay)
    };
    Ok(x.copysign(y))
}

/// The inverse complementary error function: the `x` with `erfc(x) = z`,
/// for `z` in `[0, 2]`.
///
/// Accurate to an ulp or two, down to the smallest subnormal `z`.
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
    // Reflect into (0, 1]: erfc⁻¹(z) = −erfc⁻¹(2 − z); 2 − z is exact.
    let (z, sign) = if z > 1.0 { (2.0 - z, -1.0) } else { (z, 1.0) };
    let x = if z >= 0.5 {
        // y = 1 − z is exact and at most 0.5.
        let y = 1.0 - z;
        if y == 0.0 {
            0.0
        } else {
            erf_inv_central(y)
        }
    } else {
        erfc_inv_tail(z)
    };
    Ok(sign * x)
}
