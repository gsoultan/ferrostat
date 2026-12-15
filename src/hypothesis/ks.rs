//! Kolmogorov–Smirnov tests.

use super::kolmogorov::{kolmogn_sf, kolmogorov_sf, smirnov_sf};
use super::{clamp_p, sort, Alternative, Method, Scratch, StackScratch, Workspace, EXACT_WORK_MAX};
use crate::error::{check_data, invalid, Result};
use crate::special::binomial;

/// The result of a Kolmogorov–Smirnov test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KsTest {
    /// The KS statistic: the largest distance between the two CDFs, in
    /// the direction the alternative asks about.
    pub statistic: f64,
    /// The p-value for the chosen alternative.
    pub p_value: f64,
    /// The data value at which the statistic is attained.
    pub location: f64,
    /// `+1` if the statistic is the largest `F_x − F_ref` (one-sample:
    /// empirical above the reference; two-sample: `x`'s ECDF above `y`'s),
    /// `−1` if it is the largest difference the other way.
    pub sign: i8,
    /// How the p-value was computed (never [`Method::Auto`]).
    pub method: Method,
}

/// One-sample Kolmogorov–Smirnov test of `H₀: data come from the
/// continuous distribution with CDF cdf` (SciPy's `ks_1samp` / `kstest`).
///
/// `cdf` is any CDF, for example `|x| normal.cdf(x)` for a
/// [`Continuous`](crate::distributions::Continuous) distribution; it must
/// return values in `[0, 1]`.
///
/// [`Alternative::Greater`] tests whether the data's CDF lies above
/// `cdf` (statistic `D⁺`), [`Alternative::Less`] below (`D⁻`); both use the
/// exact one-sided distribution. The two-sided p-value is exact for
/// [`Method::Auto`] and [`Method::Exact`] (SciPy's default, `stats.kstwo`),
/// and Kolmogorov's limit for [`Method::Asymptotic`].
///
/// Scratch: `n` values to sort, plus the exact distribution's matrix in
/// some cases; up to 512 values live on the stack.
///
/// ```
/// use ferrostat::distributions::{Continuous, Normal};
/// use ferrostat::hypothesis::{ks_1samp, Alternative, Method};
///
/// let z = Normal::standard();
/// let data = [-1.2, -0.4, 0.1, 0.3, 0.9, 1.4, -0.7, 0.05];
/// let r = ks_1samp(&data, |x| z.cdf(x), Alternative::TwoSided, Method::Auto).unwrap();
/// assert!(r.p_value > 0.5);
/// ```
pub fn ks_1samp(
    data: &[f64],
    cdf: impl Fn(f64) -> f64,
    alternative: Alternative,
    method: Method,
) -> Result<KsTest> {
    one_sample(data, cdf, alternative, method, &mut StackScratch::new())
}

/// [`ks_1samp`] using `ws` for scratch.
pub fn ks_1samp_with(
    data: &[f64],
    cdf: impl Fn(f64) -> f64,
    alternative: Alternative,
    method: Method,
    ws: &mut Workspace,
) -> Result<KsTest> {
    one_sample(data, cdf, alternative, method, ws)
}

fn one_sample(
    data: &[f64],
    cdf: impl Fn(f64) -> f64,
    alt: Alternative,
    method: Method,
    scratch: &mut impl Scratch,
) -> Result<KsTest> {
    check_data(data)?;
    let n = data.len();
    let nf = n as f64;
    // (D⁺, where), (D⁻, where)
    let (mut dp, mut dp_at) = (f64::NEG_INFINITY, f64::NAN);
    let (mut dm, mut dm_at) = (f64::NEG_INFINITY, f64::NAN);
    {
        let xs = scratch.slice(n);
        xs.copy_from_slice(data);
        sort(xs);
        for (i, &x) in xs.iter().enumerate() {
            let f = cdf(x);
            if !(0.0..=1.0).contains(&f) {
                return Err(invalid("cdf must return values in [0, 1]"));
            }
            let plus = (i + 1) as f64 / nf - f;
            let minus = f - i as f64 / nf;
            if plus > dp {
                dp = plus;
                dp_at = x;
            }
            if minus > dm {
                dm = minus;
                dm_at = x;
            }
        }
    }
    let n64 = n as u64;
    let (statistic, location, sign, p, used) = match alt {
        Alternative::Greater => (dp, dp_at, 1, smirnov_sf(n64, dp), Method::Exact),
        Alternative::Less => (dm, dm_at, -1, smirnov_sf(n64, dm), Method::Exact),
        Alternative::TwoSided => {
            let (d, at, s) = if dp > dm {
                (dp, dp_at, 1)
            } else {
                (dm, dm_at, -1)
            };
            match method {
                Method::Asymptotic => (d, at, s, kolmogorov_sf(d * nf.sqrt()), Method::Asymptotic),
                Method::Auto | Method::Exact => {
                    (d, at, s, kolmogn_sf(n64, d, scratch), Method::Exact)
                }
            }
        }
    };
    Ok(KsTest {
        statistic,
        p_value: clamp_p(p),
        location,
        sign,
        method: used,
    })
}

/// Largest sample size for which [`Method::Auto`] computes an exact
/// two-sample p-value (SciPy's `MAX_AUTO_N`).
const KS2_AUTO_EXACT: usize = 10_000;

/// Two-sample Kolmogorov–Smirnov test of `H₀: x and y come from the same
/// continuous distribution` (SciPy's `ks_2samp`).
///
/// The statistic is the largest distance between the two empirical CDFs:
/// `max(F_x − F_y)` for [`Alternative::Greater`], `max(F_y − F_x)` for
/// [`Alternative::Less`], and the larger of the two for the two-sided
/// test.
///
/// [`Method::Auto`] follows SciPy: exact when both samples have at most
/// 10 000 values, otherwise asymptotic. An exact computation that would
/// overflow falls back to the asymptotic one, as in SciPy.
///
/// Scratch: `n₁ + n₂` values, plus `min(n₁, n₂) + 1` for some exact
/// p-values; up to 512 values live on the stack.
///
/// ```
/// use ferrostat::hypothesis::{ks_2samp, Alternative, Method};
///
/// let x = [0.61, 0.29, 0.06, 0.59, -1.73, -0.74, 0.51, -0.56, 0.39, 1.64];
/// let y = [2.26, 1.92, 0.94, 3.03, 1.43, 1.39, 2.55, 2.84, 1.75, 0.63];
/// let r = ks_2samp(&x, &y, Alternative::TwoSided, Method::Auto).unwrap();
/// assert!((r.statistic - 0.9).abs() < 1e-15);
/// assert!((r.p_value - 0.00021650176448938054).abs() < 1e-15);
/// ```
pub fn ks_2samp(x: &[f64], y: &[f64], alternative: Alternative, method: Method) -> Result<KsTest> {
    two_sample(x, y, alternative, method, &mut StackScratch::new())
}

/// [`ks_2samp`] using `ws` for scratch.
pub fn ks_2samp_with(
    x: &[f64],
    y: &[f64],
    alternative: Alternative,
    method: Method,
    ws: &mut Workspace,
) -> Result<KsTest> {
    two_sample(x, y, alternative, method, ws)
}

/// Greatest common divisor.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn two_sample(
    x: &[f64],
    y: &[f64],
    alt: Alternative,
    method: Method,
    scratch: &mut impl Scratch,
) -> Result<KsTest> {
    check_data(x)?;
    check_data(y)?;
    let (n1, n2) = (x.len(), y.len());
    let (f1, f2) = (n1 as f64, n2 as f64);
    // Largest F_x − F_y and F_y − F_x, as floats and as exact integers
    // i·n₂ − j·n₁.
    let (mut max_s, mut max_at, mut max_int) = (0.0f64, f64::NAN, 0i128);
    let (mut min_s, mut min_at, mut min_int) = (0.0f64, f64::NAN, 0i128);
    {
        let buf = scratch.slice(n1 + n2);
        let (xs, ys) = buf.split_at_mut(n1);
        xs.copy_from_slice(x);
        ys.copy_from_slice(y);
        sort(xs);
        sort(ys);
        let (mut i, mut j) = (0usize, 0usize);
        let mut first = true;
        loop {
            let v = match (xs.get(i), ys.get(j)) {
                (Some(&a), Some(&b)) => a.min(b),
                (Some(&a), None) => a,
                (None, Some(&b)) => b,
                (None, None) => break,
            };
            i += xs
                .get(i..)
                .map_or(0, |s| s.iter().take_while(|&&a| a == v).count());
            j += ys
                .get(j..)
                .map_or(0, |s| s.iter().take_while(|&&b| b == v).count());
            let diff = i as f64 / f1 - j as f64 / f2;
            let int = i as i128 * n2 as i128 - j as i128 * n1 as i128;
            if first || diff > max_s {
                (max_s, max_at, max_int) = (diff, v, int);
            }
            if first || diff < min_s {
                (min_s, min_at, min_int) = (diff, v, int);
            }
            first = false;
        }
    }
    let min_d = (-min_s).clamp(0.0, 1.0);
    let take_min = match alt {
        Alternative::Less => true,
        Alternative::Greater => false,
        Alternative::TwoSided => min_d > max_s,
    };
    let (d, location, sign, d_int) = if take_min {
        (min_d, min_at, -1i8, (-min_int).max(0))
    } else {
        (max_s, max_at, 1i8, max_int.max(0))
    };

    let g = gcd(n1 as u64, n2 as u64).max(1);
    let (n1g, n2g) = (n1 as u64 / g, n2 as u64 / g);
    let mut used = match method {
        Method::Auto if n1.max(n2) <= KS2_AUTO_EXACT => Method::Exact,
        Method::Auto => Method::Asymptotic,
        Method::Exact if n1g >= i32::MAX as u64 / n2g.max(1) => Method::Asymptotic,
        Method::Exact if (n1 as u64).saturating_mul(n2 as u64) > EXACT_WORK_MAX => {
            Method::Asymptotic
        }
        m => m,
    };
    let mut p = f64::NAN;
    if used == Method::Exact {
        // d · lcm(n₁, n₂) is the integer h = (i·n₂ − j·n₁)/g.
        let h = u64::try_from(d_int / i128::from(g)).unwrap_or(u64::MAX);
        match exact_2samp(n1 as u64, n2 as u64, g, h, alt, scratch) {
            Some(prob) => p = prob,
            None => used = Method::Asymptotic,
        }
    }
    if used == Method::Asymptotic {
        let (m, n) = (f1.max(f2), f1.min(f2));
        let en = m * n / (m + n);
        p = if alt == Alternative::TwoSided {
            kolmogn_sf(en.round_ties_even() as u64, d, scratch)
        } else {
            let z = en.sqrt() * d;
            (-2.0 * z * z - 2.0 * z * (m + 2.0 * n) / (m * n * (m + n)).sqrt() / 3.0).exp()
        };
    }
    Ok(KsTest {
        statistic: d,
        p_value: clamp_p(p),
        location,
        sign,
        method: used,
    })
}

/// The exact two-sample p-value, or `None` if it overflows.
fn exact_2samp(
    n1: u64,
    n2: u64,
    g: u64,
    h: u64,
    alt: Alternative,
    scratch: &mut impl Scratch,
) -> Option<f64> {
    if h == 0 {
        return Some(1.0);
    }
    let prob = if alt == Alternative::TwoSided {
        if n1 == n2 {
            prob_outside_square(n1, h)
        } else {
            outer_prob_inside(n1, n2, g, h, scratch)
        }
    } else if n1 == n2 {
        (0..h).fold(1.0, |p, j| {
            p * (n1 as f64 - j as f64) / (n1 as f64 + j as f64 + 1.0)
        })
    } else {
        let paths = count_paths_outside(n1, n2, g, h, scratch)?;
        let all = binomial(n1 + n2, n1);
        if !all.is_finite() || !paths.is_finite() || paths > all {
            return None;
        }
        paths / all
    };
    (0.0..=1.0).contains(&prob).then_some(prob)
}

/// Proportion of lattice paths from `(0, 0)` to `(n, n)` that touch
/// `|x − y| >= h`.
fn prob_outside_square(n: u64, h: u64) -> f64 {
    let nf = n as f64;
    let mut p = 0.0;
    let mut k = (n / h) as i64;
    while k >= 0 {
        let kh = (k as u64 * h) as f64;
        let mut p1 = 1.0;
        for j in 0..h {
            let jf = j as f64;
            p1 = (nf - kh - jf) * p1 / (nf + kh + jf + 1.0);
        }
        p = p1 * (1.0 - p);
        k -= 1;
    }
    2.0 * p
}

/// Proportion of lattice paths from `(0, 0)` to `(m, n)` that leave the
/// band `|x/m − y/n| < h/lcm(m, n)`. Keeps one sliding column of path
/// probabilities: `n + 1` scratch values at most.
fn outer_prob_inside(m: u64, n: u64, g: u64, h: u64, scratch: &mut impl Scratch) -> f64 {
    let (m, n) = if m < n { (n, m) } else { (m, n) };
    let (mg, ng) = ((m / g) as i64, (n / g) as i64);
    let (n_i, h_i) = (n as i64, h as i64);
    let ceil_div = |a: i64, b: i64| -> i64 { -((-a).div_euclid(b)) };
    let mut minj: i64 = 0;
    let mut maxj: i64 = ceil_div(h_i, mg).min(n_i + 1);
    let mut curlen = maxj - minj;
    let len_a = ((2 * maxj + 2).min(n_i + 1)).max(1) as usize;
    let a = scratch.slice(len_a);
    // Holds 1 − (proportion of paths inside), so small p-values keep
    // their precision (Viehmann, 2021).
    a.fill(1.0);
    for slot in a.iter_mut().take(maxj.max(0) as usize) {
        *slot = 0.0;
    }
    for i in 1..=m as i64 {
        let (lastminj, lastlen) = (minj, curlen);
        minj = ((ng * i - h_i).div_euclid(mg) + 1).max(0).min(n_i);
        maxj = ceil_div(ng * i + h_i, mg).min(n_i + 1);
        if maxj <= minj {
            return 1.0;
        }
        let fi = i as f64;
        let mut val = if minj == 0 { 0.0 } else { 1.0 };
        for jj in 0..(maxj - minj) {
            let j = jj + minj;
            let src = (jj + minj - lastminj) as usize;
            let prev = a.get(src).copied().unwrap_or(0.0);
            val = (prev * fi + val * j as f64) / (fi + j as f64);
            if let Some(slot) = a.get_mut(jj as usize) {
                *slot = val;
            }
        }
        curlen = maxj - minj;
        if lastlen > curlen {
            let from = (maxj - minj) as usize;
            let to = from + (lastlen - curlen) as usize;
            for slot in a.iter_mut().take(to).skip(from) {
                *slot = 1.0;
            }
        }
    }
    a.get((maxj - minj - 1).max(0) as usize)
        .copied()
        .unwrap_or(f64::NAN)
}

/// Number of lattice paths from `(0, 0)` to `(m, n)` that go below the
/// diagonal `m·y <= n·x − h·g` (Hodges, 1958). `None` on overflow.
fn count_paths_outside(m: u64, n: u64, g: u64, h: u64, scratch: &mut impl Scratch) -> Option<f64> {
    let (m, n) = if m < n { (n, m) } else { (m, n) };
    let (mg, ng) = ((m / g) as i64, (n / g) as i64);
    let (hi, ni, mi) = (h as i64, n as i64, m as i64);
    let lxj = ni + (mg - hi).div_euclid(mg);
    if lxj <= 0 {
        return Some(binomial(m + n, n));
    }
    let xj = |j: i64| (hi + mg * j + ng - 1).div_euclid(ng);
    let bin = |a: i64, b: i64| -> f64 {
        if a < 0 || b < 0 {
            0.0
        } else {
            binomial(a as u64, b as u64)
        }
    };
    let b = scratch.slice(lxj as usize);
    if let Some(b0) = b.first_mut() {
        *b0 = 1.0;
    }
    for j in 1..lxj {
        let xjj = xj(j);
        let mut bj = bin(xjj + j, j);
        for i in 0..j {
            let bi = b.get(i as usize).copied().unwrap_or(0.0);
            bj -= bin(xjj - xj(i) + j - i, j - i) * bi;
        }
        if !bj.is_finite() {
            return None;
        }
        if let Some(slot) = b.get_mut(j as usize) {
            *slot = bj;
        }
    }
    let mut num = 0.0;
    for j in 0..lxj {
        let bj = b.get(j as usize).copied().unwrap_or(0.0);
        num += bj * bin((mi - xj(j)) + (ni - j), ni - j);
    }
    num.is_finite().then_some(num)
}
