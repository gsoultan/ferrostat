//! Null distributions of the Kolmogorov–Smirnov statistics.
//!
//! - [`smirnov_sf`]: the one-sided statistic `D⁺ₙ` (SciPy's
//!   `special.smirnov` / `stats.ksone.sf`), exact.
//! - [`kolmogorov_smirnov_sf`]: the two-sided statistic `Dₙ` (SciPy's
//!   `stats.kstwo.sf`), following Simard & L'Ecuyer (2011) as SciPy does:
//!   Durbin's matrix method (Marsaglia–Tsang–Wang), Pomeranz's recursion,
//!   the Pelz–Good expansion, or twice the one-sided tail, depending on `n`
//!   and `d`.
//! - [`kolmogorov_sf`]: the limit distribution of `√n·Dₙ` (SciPy's
//!   `special.kolmogorov` / `stats.kstwobign.sf`).

use std::f64::consts::PI;

use super::{Scratch, StackScratch};
use crate::distributions::{bd0, stirling_error};

/// Rescaling factor `2¹²⁸` that keeps the matrix and recursion methods in
/// range; exponents are tracked separately.
const EP128: f64 = 3.402_823_669_209_385e38;
const EM128: f64 = 1.0 / EP128;
const E128: i32 = 128;

/// Largest `n` for which [`smirnov_sf`] sums the exact series.
const SMIRNOV_EXACT_MAX: u64 = 1_000_000;

/// `P(D⁺ₙ >= d)`: the upper tail of the one-sided Kolmogorov–Smirnov
/// statistic for a sample of size `n` (SciPy's `special.smirnov(n, d)`).
///
/// Exact for `n <= 1 000 000`, from the Birnbaum–Tingey formula: a sum of
/// `⌊n(1 − d)⌋ + 1` positive terms, each a binomial probability evaluated
/// with Loader's saddle-point method, so there is no cancellation and the
/// far tail keeps full relative precision. Larger
/// `n` use the approximation `exp(−(6nd + 1)²/(18n))`, accurate to better
/// than 1e-6 relative there. `NaN` for `n = 0` or a `NaN` `d`.
pub fn smirnov_sf(n: u64, d: f64) -> f64 {
    if n == 0 || d.is_nan() {
        return f64::NAN;
    }
    if d <= 0.0 {
        return 1.0;
    }
    if d >= 1.0 {
        return 0.0;
    }
    let nf = n as f64;
    if n == 1 {
        return 1.0 - d;
    }
    // Massart's bound P <= exp(−2nd²): below the smallest subnormal.
    if 2.0 * nf * d * d > 745.2 {
        return 0.0;
    }
    if n > SMIRNOV_EXACT_MAX {
        // The exact sum has ~n terms; for huge n use the corrected
        // exponential approximation exp(−(6nd + 1)² / (18n)), whose
        // relative error is O(1/n) (below 1e-6 here).
        return (-(6.0 * nf * d + 1.0).powi(2) / (18.0 * nf)).exp().clamp(0.0, 1.0);
    }
    // P = d · Σ_{j=0}^{⌊n(1−d)⌋} C(n, j) (d + j/n)^{j−1} (1 − d − j/n)^{n−j}
    let jmax = (nf * (1.0 - d)).floor();
    let jmax = if jmax.is_finite() && jmax >= 0.0 {
        jmax as u64
    } else {
        0
    };
    // Each term is (d/a)·Binomial(n, a).pmf(j) with a = d + j/n, evaluated
    // with Loader's saddle-point form so it stays accurate to a few ulps
    // for any n (summing ln C(n, j) + … directly cancels catastrophically).
    let nd = nf * d;
    let mut sum = 0.0;
    for j in 0..=jmax.min(n - 1) {
        let jf = j as f64;
        let np = nd + jf; // n·a
        let nq = (nf - jf) - nd; // n·(1 − a), without cancellation
        if nq <= 0.0 {
            continue;
        }
        let ln_pmf = if j == 0 {
            nf * (-d).ln_1p()
        } else {
            let k = nf - jf;
            stirling_error(nf) - stirling_error(jf) - stirling_error(k) - bd0(jf, np) - bd0(k, nq)
                + 0.5 * (nf / (2.0 * PI * jf * k)).ln()
        };
        sum += nd / np * ln_pmf.exp();
    }
    sum.clamp(0.0, 1.0)
}

/// `P(K > z)` for the Kolmogorov distribution `K`, the limit of `√n·Dₙ`
/// (SciPy's `special.kolmogorov(z)`, `stats.kstwobign.sf`).
pub fn kolmogorov_sf(z: f64) -> f64 {
    if z.is_nan() {
        return f64::NAN;
    }
    if z <= 0.0 {
        return 1.0;
    }
    if z < 1.0 {
        // Jacobi-theta form, converging fast for small z:
        // P(K <= z) = √(2π)/z Σ_{k>=1} exp(−(2k−1)²π²/(8z²)).
        let w = -PI * PI / (8.0 * z * z);
        let mut cdf = 0.0;
        for k in 1..=8u32 {
            let m = f64::from(2 * k - 1);
            let t = (m * m * w).exp();
            cdf += t;
            if t < 1e-17 * cdf {
                break;
            }
        }
        return (1.0 - (2.0 * PI).sqrt() / z * cdf).clamp(0.0, 1.0);
    }
    // P(K > z) = 2 Σ_{k>=1} (−1)^{k−1} exp(−2k²z²)
    let mut sum = 0.0;
    let mut sign = 1.0;
    for k in 1..=100u32 {
        let kf = f64::from(k);
        let t = (-2.0 * kf * kf * z * z).exp();
        sum += sign * t;
        if t <= 1e-17 * sum.abs() || t == 0.0 {
            break;
        }
        sign = -sign;
    }
    (2.0 * sum).clamp(0.0, 1.0)
}

/// `P(Dₙ >= d)`: the upper tail of the two-sided Kolmogorov–Smirnov
/// statistic for a sample of size `n` (SciPy's `stats.kstwo.sf(d, n)`).
///
/// Needs scratch for Durbin's matrix and Pomeranz's recursion when `n`
/// and `d` call for them; up to 512 values live on the stack.
pub fn kolmogorov_smirnov_sf(n: u64, d: f64) -> f64 {
    kolmogn_sf(n, d, &mut StackScratch::new())
}

/// `ln(n!/nⁿ)` by Stirling's series (accurate for `n > 140`).
fn ln_nfact_div_npown(n: f64) -> f64 {
    const C: [f64; 8] = [
        -2.955_065_359_477_124e-2,
        6.410_256_410_256_41e-3,
        -1.917_526_917_526_917_6e-3,
        8.417_508_417_508_418e-4,
        -5.952_380_952_380_952e-4,
        7.936_507_936_507_937e-4,
        -2.777_777_777_777_778e-3,
        8.333_333_333_333_333e-2,
    ];
    let rn = 1.0 / n;
    let x = rn / n;
    let poly = C.iter().fold(0.0, |acc, &c| acc * x + c);
    n.ln() / 2.0 - n + (2.0 * PI).ln() / 2.0 + rn * poly
}

/// [`kolmogorov_smirnov_sf`] with caller-supplied scratch.
pub(crate) fn kolmogn_sf(n: u64, x: f64, scratch: &mut impl Scratch) -> f64 {
    if n == 0 || x.is_nan() {
        return f64::NAN;
    }
    if x >= 1.0 {
        return 0.0;
    }
    if x <= 0.0 {
        return 1.0;
    }
    let nf = n as f64;
    let t = nf * x;
    if t <= 1.0 {
        // Ruben–Gambino: P(Dₙ <= x) = n!/nⁿ (2t − 1)ⁿ for 1/(2n) <= x <= 1/n.
        if t <= 0.5 {
            return 1.0;
        }
        let cdf = if n <= 140 {
            (1..=n).fold(1.0, |p, i| p * (i as f64 / nf) * (2.0 * t - 1.0))
        } else {
            (ln_nfact_div_npown(nf) + nf * (2.0 * t - 1.0).ln()).exp()
        };
        return (1.0 - cdf).clamp(0.0, 1.0);
    }
    if t >= nf - 1.0 {
        return (2.0 * (1.0 - x).powf(nf)).clamp(0.0, 1.0);
    }
    if x >= 0.5 {
        return (2.0 * smirnov_sf(n, x)).clamp(0.0, 1.0);
    }
    let nxx = t * x;
    let cdf = if n <= 140 {
        if nxx <= 0.754_693 {
            dmtw_cdf(n, x, scratch)
        } else if nxx <= 4.0 {
            pomeranz_cdf(n, x, scratch)
        } else {
            return (2.0 * smirnov_sf(n, x)).clamp(0.0, 1.0);
        }
    } else {
        if nxx >= 370.0 {
            return 0.0;
        }
        if nxx >= 2.2 {
            return (2.0 * smirnov_sf(n, x)).clamp(0.0, 1.0);
        }
        if n <= 100_000 && nf * x.powf(1.5) <= 1.4 {
            dmtw_cdf(n, x, scratch)
        } else {
            pelz_good_cdf(nf, x)
        }
    };
    (1.0 - cdf).clamp(0.0, 1.0)
}

/// `ldexp`: `x · 2^e` without overflow in the intermediate power.
fn ldexp(mut x: f64, mut e: i32) -> f64 {
    while e > 1000 {
        x *= 2f64.powi(1000);
        e -= 1000;
    }
    while e < -1000 {
        x *= 2f64.powi(-1000);
        e += 1000;
    }
    x * 2f64.powi(e)
}

/// `out = a · b` for `m × m` row-major matrices.
fn matmul(a: &[f64], b: &[f64], out: &mut [f64], m: usize) {
    for (orow, arow) in out.chunks_exact_mut(m).zip(a.chunks_exact(m)) {
        orow.fill(0.0);
        for (&aik, brow) in arow.iter().zip(b.chunks_exact(m)) {
            if aik != 0.0 {
                for (o, &bkj) in orow.iter_mut().zip(brow) {
                    *o += aik * bkj;
                }
            }
        }
    }
}

/// `P(Dₙ <= d)` by Durbin's matrix method as refined by Marsaglia, Tsang
/// and Wang (2003). Needs `3m²` scratch values, `m = 2⌈nd⌉ − 1`.
fn dmtw_cdf(n: u64, d: f64, scratch: &mut impl Scratch) -> f64 {
    let nf = n as f64;
    let nd = nf * d;
    if d >= 1.0 {
        return 1.0;
    }
    if nd <= 0.5 {
        return 0.0;
    }
    let k = nd.ceil() as usize;
    let h = k as f64 - nd;
    let m = 2 * k - 1;
    let buf = scratch.slice(3 * m * m);
    let (hm, rest) = buf.split_at_mut(m * m);
    let (pw, tmp) = rest.split_at_mut(m * m);

    // H[i][j] = 1/(i−j+1)! for i − j + 1 >= 0, with the first column and
    // last row adjusted by the powers of h.
    hm.fill(0.0);
    let at = |i: usize, j: usize| i * m + j;
    // Columns 1.. hold H[i][j] = 1/(i − j + 1)! on and below the
    // superdiagonal.
    for i in 0..m {
        for j in 1..=(i + 1).min(m - 1) {
            if let Some(c) = hm.get_mut(at(i, j)) {
                *c = inv_factorial(i + 1 - j);
            }
        }
    }
    // Column 0 is v[j] = (1 − h^{j+1}) / (j+1)!, with the last entry
    // corrected; the last row is v reversed.
    let mut inv_fact = 1.0;
    for j in 0..m {
        inv_fact /= (j + 1) as f64;
        let v = if j == m - 1 {
            let tt = (2.0 * h - 1.0).max(0.0).powi(m as i32) - 2.0 * h.powi(m as i32);
            (1.0 + tt) * inv_fact
        } else {
            (1.0 - h.powi((j + 1) as i32)) * inv_fact
        };
        if let Some(c) = hm.get_mut(at(j, 0)) {
            *c = v;
        }
    }
    for j in 0..m {
        let src = hm.get(at(m - 1 - j, 0)).copied().unwrap_or(0.0);
        if let Some(c) = hm.get_mut(at(m - 1, j)) {
            *c = src;
        }
    }

    // Hpwr = H^n by repeated squaring, with exponent tracking.
    pw.fill(0.0);
    for i in 0..m {
        if let Some(c) = pw.get_mut(at(i, i)) {
            *c = 1.0;
        }
    }
    let mut nn = n;
    let mut expnt: i32 = 0;
    let mut h_expnt: i32 = 0;
    while nn > 0 {
        if nn % 2 == 1 {
            matmul(pw, hm, tmp, m);
            pw.copy_from_slice(tmp);
            expnt += h_expnt;
        }
        matmul(hm, hm, tmp, m);
        hm.copy_from_slice(tmp);
        h_expnt *= 2;
        if hm.get(at(k - 1, k - 1)).is_some_and(|v| v.abs() > EP128) {
            for v in hm.iter_mut() {
                *v /= EP128;
            }
            h_expnt += E128;
        }
        nn /= 2;
    }
    let mut p = pw.get(at(k - 1, k - 1)).copied().unwrap_or(f64::NAN);
    for i in 1..=n {
        p = i as f64 * p / nf;
        if p.abs() < EM128 {
            p *= EP128;
            expnt -= E128;
        }
    }
    if expnt != 0 {
        p = ldexp(p, expnt);
    }
    p.clamp(0.0, 1.0)
}

/// `1/p!` (underflows to 0 for large `p`, which is harmless here).
fn inv_factorial(p: usize) -> f64 {
    let mut f = 1.0;
    for i in 2..=p {
        f /= i as f64;
        if f == 0.0 {
            break;
        }
    }
    f
}

/// The row-`i` interval `[j1, j2]` of Pomeranz's recursion.
fn pomeranz_j1j2(i: i64, n: i64, ll: i64, ceilf: i64, roundf: i64) -> (i64, i64) {
    let (j1, j2) = if i == 0 {
        (-ll - ceilf - 1, ll + ceilf - 1)
    } else {
        let (ip1div2, ip1mod2) = ((i + 1) / 2, (i + 1) % 2);
        if ip1mod2 == 0 {
            if ip1div2 == n + 1 {
                (n - ll - ceilf - 1, n + ll + ceilf - 1)
            } else {
                (
                    ip1div2 - 1 - ll - roundf - 1,
                    ip1div2 + ll - 1 + ceilf - 1,
                )
            }
        } else {
            (ip1div2 - 1 - ll - 1, ip1div2 + ll + roundf - 1)
        }
    };
    ((j1 + 2).max(0), j2.min(n))
}

/// `P(Dₙ <= d)` by Pomeranz's (1974) recursion. Needs `5 · 2(⌊nd⌋ + 1)`
/// scratch values.
fn pomeranz_cdf(n: u64, x: f64, scratch: &mut impl Scratch) -> f64 {
    let nf = n as f64;
    let ni = n as i64;
    let t = nf * x;
    let ll = t.floor() as i64;
    let f = t - ll as f64;
    let g = f.min(1.0 - f);
    let ceilf = i64::from(f > 0.0);
    let roundf = i64::from(f > 0.5);
    let npwrs = (2 * (ll + 1)) as usize;
    let buf = scratch.slice(5 * npwrs);
    let (gpower, rest) = buf.split_at_mut(npwrs);
    let (twogpower, rest) = rest.split_at_mut(npwrs);
    let (onem2gpower, rest) = rest.split_at_mut(npwrs);
    let (va, vb) = rest.split_at_mut(npwrs);
    let (g_n, two_g_n, one_m2g_n) = (g / nf, 2.0 * g / nf, (1.0 - 2.0 * g) / nf);
    let (mut a, mut b, mut c) = (1.0, 1.0, 1.0);
    for (mi, ((gp, tg), om)) in gpower
        .iter_mut()
        .zip(twogpower.iter_mut())
        .zip(onem2gpower.iter_mut())
        .enumerate()
    {
        if mi > 0 {
            let mf = mi as f64;
            a *= g_n / mf;
            b *= two_g_n / mf;
            c *= one_m2g_n / mf;
        }
        *gp = a;
        *tg = b;
        *om = c;
    }
    // Two rolling rows; `cur` is V1 in SciPy's code, `prev` is V0.
    let (mut prev, mut cur) = (va, vb);
    cur.fill(0.0);
    prev.fill(0.0);
    if let Some(c0) = cur.first_mut() {
        *c0 = 1.0;
    }
    let (mut prev_s, mut cur_s): (i64, i64) = (0, 0);
    let mut expnt: i32 = 0;
    let (mut j1, _) = pomeranz_j1j2(0, ni, ll, ceilf, roundf);
    for i in 1..(2 * ni + 2) {
        let k1 = j1;
        std::mem::swap(&mut prev, &mut cur);
        std::mem::swap(&mut prev_s, &mut cur_s);
        cur.fill(0.0);
        let (nj1, j2) = pomeranz_j1j2(i, ni, ll, ceilf, roundf);
        j1 = nj1;
        let pwrs: &[f64] = if i == 1 || i == 2 * ni + 1 {
            gpower
        } else if i % 2 == 1 {
            twogpower
        } else {
            onem2gpower
        };
        let ln2 = j2 - k1 + 1;
        if ln2 > 0 {
            let start = (k1 - prev_s).max(0) as usize;
            let vlen = (ln2 as usize).min(prev.len().saturating_sub(start));
            let plen = (ln2 as usize).min(pwrs.len());
            let conv_start = (j1 - k1).max(0) as usize;
            let conv_len = (j2 - j1 + 1).max(0) as usize;
            for (o, out) in cur.iter_mut().take(conv_len).enumerate() {
                let idx = conv_start + o;
                // conv[idx] = Σ_{a+b=idx} v[a] p[b]
                let lo = idx.saturating_sub(plen.saturating_sub(1));
                let hi = idx.min(vlen.saturating_sub(1));
                let mut s = 0.0;
                if vlen > 0 && lo <= hi {
                    for aa in lo..=hi {
                        let va = prev.get(start + aa).copied().unwrap_or(0.0);
                        let pb = pwrs.get(idx - aa).copied().unwrap_or(0.0);
                        s += va * pb;
                    }
                }
                *out = s;
            }
            let mx = cur.iter().copied().fold(0.0, f64::max);
            if mx > 0.0 && mx < EM128 {
                for v in cur.iter_mut() {
                    *v *= EP128;
                }
                expnt -= E128;
            }
            cur_s = prev_s + j1 - k1;
        }
    }
    let mut ans = cur.get((ni - cur_s).max(0) as usize).copied().unwrap_or(0.0);
    for mi in 1..=n {
        if ans.abs() > EP128 {
            ans *= EM128;
            expnt += E128;
        }
        ans *= mi as f64;
    }
    if expnt != 0 {
        ans = ldexp(ans, expnt);
    }
    ans.clamp(0.0, 1.0)
}

/// `P(Dₙ <= x)` by the Pelz–Good (1976) asymptotic expansion.
fn pelz_good_cdf(n: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let pi2 = PI * PI;
    let pi4 = pi2 * pi2;
    let pi6 = pi4 * pi2;
    let z = n.sqrt() * x;
    let (z2, z3, z4, z6) = (z * z, z * z * z, z.powi(4), z.powi(6));
    let qlog = -pi2 / 8.0 / z2;
    if qlog < -708.0 {
        return 0.0;
    }
    let q = qlog.exp();
    let k1a = -z2;
    let k1b = pi2 / 4.0;
    let k2a = 6.0 * z6 + 2.0 * z4;
    let k2b = (2.0 * z4 - 5.0 * z2) * pi2 / 4.0;
    let k2c = pi4 * (1.0 - 2.0 * z2) / 16.0;
    let k3d = pi6 * (5.0 - 30.0 * z2) / 64.0;
    let k3c = pi4 * (-60.0 * z2 + 212.0 * z4) / 16.0;
    let k3b = pi2 * (135.0 * z4 - 96.0 * z6) / 4.0;
    let k3a = -30.0 * z6 - 90.0 * z.powi(8);
    let mut kk = [0.0f64; 4];
    let maxk = (16.0 * z / PI).ceil().max(1.0) as u32;
    for k in (1..=maxk).rev() {
        let m = f64::from(2 * k - 1);
        let (m2, m4, m6) = (m * m, m.powi(4), m.powi(6));
        let qpower = q.powf(8.0 * f64::from(k));
        let coeffs = [
            1.0,
            k1a + k1b * m2,
            k2a + k2b * m2 + k2c * m4,
            k3a + k3b * m2 + k3c * m4 + k3d * m6,
        ];
        for (v, c) in kk.iter_mut().zip(coeffs) {
            *v = *v * qpower + c;
        }
    }
    let sqrt2pi = (2.0 * PI).sqrt();
    let div = [z, 6.0 * z4, 72.0 * z.powi(7), 6480.0 * z.powi(10)];
    for (v, dv) in kk.iter_mut().zip(div) {
        *v = *v * q * sqrt2pi / dv;
    }
    let q2 = (-pi2 / 2.0 / z2).exp();
    let sqrt3z = 3f64.sqrt() * z;
    let (mut k2extra, mut k3extra) = (0.0, 0.0);
    for k in (1..=maxk).rev() {
        let kf = f64::from(k);
        let ks2 = kf * kf;
        let qp = q2.powf(ks2);
        k2extra += ks2 * qp;
        let kspi = PI * kf;
        k3extra += (sqrt3z + kspi) * (sqrt3z - kspi) * ks2 * qp;
    }
    let [k0, k1, mut k2, mut k3] = kk;
    k2 += k2extra * pi2 * sqrt2pi / (-36.0 * z3);
    k3 += k3extra * pi2 * sqrt2pi / (216.0 * z6);
    k0 + k1 / n.sqrt() + k2 / n + k3 / n.powf(1.5)
}
