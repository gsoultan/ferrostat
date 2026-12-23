//! The float kernels of mimir's CPU backend, operation for operation.
//!
//! mimir computes `exp2` with its own table-driven kernel and `log2` and
//! `sin` with Go's `math` package, in `f64`, rounding the result to `f32`.
//! The functions here repeat those computations step by step (Rust never
//! fuses a multiply and an add, and neither does Go on x86-64), so an
//! element computed here has the bits mimir gives it.

/// `2^(j/64)` for `j` in `0..64`, as Go's `math.Exp2` rounds them.
const EXP2_TABLE: [u64; 64] = [
    0x3ff0000000000000,
    0x3ff02c9a3e778061,
    0x3ff059b0d3158574,
    0x3ff0874518759bc8,
    0x3ff0b5586cf9890f,
    0x3ff0e3ec32d3d1a2,
    0x3ff11301d0125b51,
    0x3ff1429aaea92de0,
    0x3ff172b83c7d517b,
    0x3ff1a35beb6fcb75,
    0x3ff1d4873168b9aa,
    0x3ff2063b88628cd6,
    0x3ff2387a6e756238,
    0x3ff26b4565e27cdd,
    0x3ff29e9df51fdee1,
    0x3ff2d285a6e4030b,
    0x3ff306fe0a31b715,
    0x3ff33c08b26416ff,
    0x3ff371a7373aa9cb,
    0x3ff3a7db34e59ff7,
    0x3ff3dea64c123422,
    0x3ff4160a21f72e2a,
    0x3ff44e086061892d,
    0x3ff486a2b5c13cd0,
    0x3ff4bfdad5362a27,
    0x3ff4f9b2769d2ca7,
    0x3ff5342b569d4f82,
    0x3ff56f4736b527da,
    0x3ff5ab07dd485429,
    0x3ff5e76f15ad2148,
    0x3ff6247eb03a5584,
    0x3ff6623882552224,
    0x3ff6a09e667f3bcc,
    0x3ff6dfb23c651a2f,
    0x3ff71f75e8ec5f74,
    0x3ff75feb564267c9,
    0x3ff7a11473eb0187,
    0x3ff7e2f336cf4e62,
    0x3ff82589994cce12,
    0x3ff868d99b4492ec,
    0x3ff8ace5422aa0dc,
    0x3ff8f1ae99157736,
    0x3ff93737b0cdc5e5,
    0x3ff97d829fde4e50,
    0x3ff9c49182a3f090,
    0x3ffa0c667b5de565,
    0x3ffa5503b23e255c,
    0x3ffa9e6b5579fdbf,
    0x3ffae89f995ad3ae,
    0x3ffb33a2b84f15fb,
    0x3ffb7f76f2fb5e47,
    0x3ffbcc1e904bc1d2,
    0x3ffc199bdd85529c,
    0x3ffc67f12e57d14b,
    0x3ffcb720dcef9069,
    0x3ffd072d4a07897c,
    0x3ffd5818dcfba487,
    0x3ffda9e603db3286,
    0x3ffdfc97337b9b5f,
    0x3ffe502ee78b3ff6,
    0x3ffea4afa2a490da,
    0x3ffefa1bee615a27,
    0x3fff50765b6e4540,
    0x3fffa7c1819e90d8,
];

/// `ln(2)^k / k!`, the Taylor coefficients of `2^f`.
#[allow(clippy::approx_constant)]
const EXP2_COEF: [f64; 4] = [
    6.931_471_805_599_453e-1,
    2.402_265_069_591_007e-1,
    5.550_410_866_482_157_6e-2,
    9.618_129_107_628_477e-3,
];

/// `2^x`, as mimir's `exp2f`.
#[inline(always)]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
pub(super) fn exp2(x: f32) -> f32 {
    // The ends of the clamp round to 0 and +Inf as every value past them
    // does, and a NaN passes through every step: no branch, so that loops
    // over it vectorize.
    let x = if x > 129.0 { 129.0 } else { x };
    let x = if x < -151.0 { -151.0 } else { x };
    const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5·2^52
    let t = f64::from(x) * 64.0 + SHIFT;
    let f = f64::from(x) - (t - SHIFT) / 64.0;
    let k = (t.to_bits() as i64).wrapping_sub(SHIFT.to_bits() as i64);
    let c = &EXP2_COEF;
    let p = 1.0 + f * (c[0] + f * (c[1] + f * (c[2] + f * c[3])));
    let scale = f64::from_bits(((k >> 6).wrapping_add(1023) as u64) << 52);
    (f64::from_bits(EXP2_TABLE[(k & 63) as usize]) * p * scale) as f32
}

/// Go's `math.Frexp` for a finite, non-zero `f`.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn frexp(f: f64) -> (f64, i32) {
    let (mut f, mut exp) = (f, 0i32);
    if f.abs() < f64::MIN_POSITIVE {
        f *= 4_503_599_627_370_496.0; // 2^52
        exp = -52;
    }
    let mut x = f.to_bits();
    exp += ((x >> 52) & 0x7ff) as i32 - 1023 + 1;
    x &= !(0x7ff << 52);
    x |= 1022 << 52;
    (f64::from_bits(x), exp)
}

/// Go's `math.Log(x · 2^exp)` for `x` in `[0.5, 1)`.
#[inline]
#[allow(clippy::excessive_precision)] // as Go writes them
fn log_parts(x: f64, exp: i32) -> f64 {
    const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1;
    const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
    const L1: f64 = 6.666_666_666_666_735_130e-1;
    const L2: f64 = 3.999_999_999_940_941_908e-1;
    const L3: f64 = 2.857_142_874_366_239_149e-1;
    const L4: f64 = 2.222_219_843_214_978_396e-1;
    const L5: f64 = 1.818_357_216_161_805_012e-1;
    const L6: f64 = 1.531_383_769_920_937_332e-1;
    const L7: f64 = 1.479_819_860_511_658_591e-1;
    const HALF_SQRT2: f64 = f64::from_bits(0x3fe6_a09e_667f_3bcd);
    let (mut f1, mut k) = (x, f64::from(exp));
    if f1 < HALF_SQRT2 {
        f1 *= 2.0;
        k -= 1.0;
    }
    let f = f1 - 1.0;
    let s = f / (2.0 + f);
    let s2 = s * s;
    let s4 = s2 * s2;
    let t1 = s2 * (L1 + s4 * (L3 + s4 * (L5 + s4 * L7)));
    let t2 = s4 * (L2 + s4 * (L4 + s4 * L6));
    let r = t1 + t2;
    let hfsq = 0.5 * f * f;
    k * LN2_HI - ((hfsq - (s * (hfsq + r) + k * LN2_LO)) - f)
}

/// `log2(x)`, as `float32(math.Log2(float64(x)))` in Go.
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(super) fn log2(x: f32) -> f32 {
    const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
    let x = f64::from(x);
    // Frexp returns 0, ±Inf and NaN as they are, and Log then gives
    // -Inf, +Inf or NaN.
    if x.is_nan() || x == f64::INFINITY {
        return x as f32;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x < 0.0 {
        return f32::NAN;
    }
    let (frac, exp) = frexp(x);
    if frac == 0.5 {
        return (exp - 1) as f32;
    }
    (log_parts(frac, 0) * INV_LN2 + f64::from(exp)) as f32
}

/// The binary digits of 4/π, as Go's `mPi4`.
const M_PI4: [u64; 20] = [
    0x0000_0000_0000_0001,
    0x45f3_06dc_9c88_2a53,
    0xf84e_afa3_ea69_bb81,
    0xb6c5_2b32_7887_2083,
    0xfca2_c757_bd77_8ac3,
    0x6e48_dc74_849b_a5c0,
    0x0c92_5dd4_13a3_2439,
    0xfc3b_d639_6253_4e7d,
    0xd104_6bea_5d76_8909,
    0xd338_e04d_68be_fc82,
    0x7323_ac73_06a6_73e9,
    0x3908_bf17_7bf2_5076,
    0x3ff1_2fff_bc0b_301f,
    0xde5e_2316_b414_da3e,
    0xda6c_fd9e_4f96_136e,
    0x9e8c_7ecd_3cbf_d45a,
    0xea4f_758f_d7cb_e2f6,
    0x7a0e_73ef_14a5_25d4,
    0xd7f6_bf62_3f1a_ba10,
    0xac06_608d_f8f6_d757,
];

const PI4: f64 = f64::from_bits(0x3fe9_21fb_5444_2d18);

/// Go's `trigReduce` (Payne-Hanek) for `x >= 2^29`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn trig_reduce(x: f64) -> (u64, f64) {
    let mut ix = x.to_bits();
    let exp = ((ix >> 52) & 0x7ff) as i32 - 1023 - 52;
    ix &= !(0x7ff << 52);
    ix |= 1 << 52;
    let e = (exp + 61) as u32;
    let (digit, shift) = ((e / 64) as usize, e % 64);
    // Go shifts by 64 to zero; Rust must be told.
    let join = |a: u64, b: u64| {
        if shift == 0 {
            a
        } else {
            (a << shift) | (b >> (64 - shift))
        }
    };
    let z0 = join(M_PI4[digit], M_PI4[digit + 1]);
    let z1 = join(M_PI4[digit + 1], M_PI4[digit + 2]);
    let z2 = join(M_PI4[digit + 2], M_PI4[digit + 3]);
    let z2hi = ((u128::from(z2) * u128::from(ix)) >> 64) as u64;
    let z1p = u128::from(z1) * u128::from(ix);
    let (z1hi, z1lo) = ((z1p >> 64) as u64, z1p as u64);
    let z0lo = z0.wrapping_mul(ix);
    let (lo, c) = z1lo.overflowing_add(z2hi);
    let mut hi = z0lo.wrapping_add(z1hi).wrapping_add(u64::from(c));
    let mut j = hi >> 61;
    hi = hi << 3 | lo >> 61;
    let lz = hi.leading_zeros();
    let e = u64::from(1023 - (lz + 1));
    // lz is at most 63 for a finite x, so the shifts stay in range but for
    // the one by lz + 1 = 64.
    hi = if lz + 1 >= 64 {
        lo
    } else {
        (hi << (lz + 1)) | (lo >> (64 - (lz + 1)))
    };
    hi >>= 64 - 52;
    hi |= e << 52;
    let mut z = f64::from_bits(hi);
    if j & 1 == 1 {
        j += 1;
        j &= 7;
        z -= 1.0;
    }
    (j, z * PI4)
}

/// `sin(x)`, as `float32(math.Sin(float64(x)))` in Go.
#[allow(clippy::cast_possible_truncation)]
pub(super) fn sin(x: f32) -> f32 {
    sin_cos(f64::from(x)).0 as f32
}

/// Go's `math.Sin(x)` and `math.Cos(x)`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub(super) fn sin_cos(x: f64) -> (f64, f64) {
    const PI4A: f64 = f64::from_bits(0x3fe9_21fb_4000_0000);
    const PI4B: f64 = f64::from_bits(0x3e64_442d_0000_0000);
    const PI4C: f64 = f64::from_bits(0x3ce8_4698_98cc_5170);
    const FOUR_OVER_PI: f64 = f64::from_bits(0x3ff4_5f30_6dc9_c883);
    const SIN: [u64; 6] = [
        0x3de5_d8fd_1fd1_9ccd,
        0xbe5a_e5e5_a929_1f5d,
        0x3ec7_1de3_567d_48a1,
        0xbf2a_01a0_19bf_df03,
        0x3f81_1111_1110_f7d0,
        0xbfc5_5555_5555_5548,
    ];
    const COS: [u64; 6] = [
        0xbda8_fa49_a086_1a9b,
        0x3e21_ee9d_7b4e_3f05,
        0xbe92_7e4f_7eac_4bc6,
        0x3efa_01a0_19c8_44f5,
        0xbf56_c16c_16c1_4f91,
        0x3fa5_5555_5555_554b,
    ];
    let mut x = x;
    if x == 0.0 {
        return (x, 1.0);
    }
    if x.is_nan() || x.is_infinite() {
        return (f64::NAN, f64::NAN);
    }
    let mut sign = false;
    if x < 0.0 {
        x = -x;
        sign = true;
    }
    let (mut j, z);
    if x >= 536_870_912.0 {
        (j, z) = trig_reduce(x);
    } else {
        j = (x * FOUR_OVER_PI) as u64;
        let mut y = j as f64;
        if j & 1 == 1 {
            j += 1;
            y += 1.0;
        }
        j &= 7;
        z = ((x - y * PI4A) - y * PI4B) - y * PI4C;
    }
    let mut cos_sign = false;
    if j > 3 {
        sign = !sign;
        cos_sign = true;
        j -= 4;
    }
    if j > 1 {
        cos_sign = !cos_sign;
    }
    let zz = z * z;
    let c = |t: &[u64; 6], i: usize| f64::from_bits(t[i]);
    let poly = |t: &[u64; 6]| {
        (((((c(t, 0) * zz) + c(t, 1)) * zz + c(t, 2)) * zz + c(t, 3)) * zz + c(t, 4)) * zz + c(t, 5)
    };
    let cos = 1.0 - 0.5 * zz + zz * zz * poly(&COS);
    let sin = z + z * zz * poly(&SIN);
    let (s, c) = if j == 1 || j == 2 {
        (cos, sin)
    } else {
        (sin, cos)
    };
    (if sign { -s } else { s }, if cos_sign { -c } else { c })
}

/// Go's `math.Log(x)` for a positive finite `x`.
pub(super) fn ln(x: f64) -> f64 {
    let (frac, exp) = frexp(x);
    log_parts(frac, exp)
}

/// The remainder of `a / b` with the sign of `a`, as Go's `math.Mod` in
/// `f64` (C's `fmod`, which is exact).
#[inline]
#[allow(clippy::cast_possible_truncation)]
pub(super) fn fmod(a: f32, b: f32) -> f32 {
    (f64::from(a) % f64::from(b)) as f32
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]
mod tests {
    use super::*;

    fn mix(i: u64) -> u64 {
        let mut z = (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// The FNV-1a hash of `f` on 4 million pairs: raw bit patterns, which
    /// reach every exponent, and numbers of everyday size.
    fn hash(f: impl Fn(f32, f32) -> f32) -> u64 {
        (0..4_000_000u64).fold(0xcbf2_9ce4_8422_2325, |h, i| {
            let r = mix(i);
            let (lo, hi) = (r as u32, (r >> 32) as u32);
            let (a, b) = if i & 1 == 0 {
                (f32::from_bits(lo), f32::from_bits(hi))
            } else {
                (
                    lo.cast_signed() as f32 / 16_777_216.0,
                    hi.cast_signed() as f32 / 268_435_456.0,
                )
            };
            let v = f(a, b);
            let w = if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() };
            (h ^ u64::from(w)).wrapping_mul(0x100_0000_01b3)
        })
    }

    #[test]
    fn kernels_have_the_bits_of_mimirs() {
        assert_eq!(hash(|a, _| exp2(a)), 0xdb37ca7d1677bd7b);
        assert_eq!(hash(|a, _| log2(a)), 0x61d488df9e146e88);
        assert_eq!(hash(|a, _| sin(a)), 0x9271abcfbe4319e9);
        assert_eq!(hash(fmod), 0xfc08d419bd60d2b0);
        assert_eq!(hash(super::super::eval::max), 0xae6e82ee2822f5fe);
    }
}
