//! The Anderson–Darling goodness-of-fit test with estimated parameters.

use super::{sort, Scratch, StackScratch, Workspace};
use crate::error::{check_data, invalid, Result, StatError};
use crate::numeric::brent;
use crate::special::erfc;

/// The distribution family [`anderson`] tests for. Its location and scale
/// are estimated from the data, as SciPy does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AndersonDist {
    /// Normal: sample mean and standard deviation (`ddof = 1`).
    #[default]
    Normal,
    /// Exponential with location 0: scale = sample mean. Data must be
    /// non-negative.
    Exponential,
    /// Logistic: maximum-likelihood location and scale.
    Logistic,
    /// Gumbel for maxima (SciPy's `gumbel_r`): maximum likelihood.
    GumbelR,
    /// Gumbel for minima (SciPy's `gumbel_l`): maximum likelihood.
    GumbelL,
}

/// The result of an Anderson–Darling test.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anderson {
    /// The Anderson–Darling statistic `A²`.
    pub statistic: f64,
    /// SciPy's `method="interpolate"` p-value: linear interpolation of the
    /// significance levels against the critical values, clamped to the
    /// table's ends (so it never leaves `[0.01, 0.15]` for the normal and
    /// exponential tests, `[0.01, 0.25]` for Gumbel and `[0.005, 0.25]` for
    /// logistic). Use [`Anderson::critical_values`] for a decision at a
    /// fixed level.
    pub p_value: f64,
    /// The fitted location (0 for the exponential).
    pub loc: f64,
    /// The fitted scale.
    pub scale: f64,
    critical: [f64; 6],
    levels: [f64; 6],
    len: usize,
}

impl Anderson {
    /// Critical values of `A²` for the levels in
    /// [`significance_levels`](Self::significance_levels), adjusted for the
    /// sample size and rounded to 3 decimals as in SciPy. Reject at level
    /// `αᵢ` when the statistic exceeds the `i`-th value.
    pub fn critical_values(&self) -> &[f64] {
        self.critical.get(..self.len).unwrap_or_default()
    }

    /// Significance levels as fractions (SciPy reports them in percent):
    /// `0.15, 0.10, 0.05, 0.025, 0.01` for the normal and exponential tests,
    /// `0.25, 0.10, 0.05, 0.025, 0.01` for Gumbel and
    /// `0.25, 0.10, 0.05, 0.025, 0.01, 0.005` for the logistic.
    pub fn significance_levels(&self) -> &[f64] {
        self.levels.get(..self.len).unwrap_or_default()
    }
}

/// Stephens' asymptotic critical values and the levels they belong to.
const A_NORM: [f64; 5] = [0.561, 0.631, 0.752, 0.873, 1.035];
const A_EXPON: [f64; 5] = [0.916, 1.062, 1.321, 1.591, 1.959];
const A_LOGISTIC: [f64; 6] = [0.426, 0.563, 0.66, 0.769, 0.906, 1.01];
const A_GUMBEL: [f64; 5] = [0.474, 0.637, 0.757, 0.877, 1.038];
const SIG_NORM: [f64; 5] = [0.15, 0.10, 0.05, 0.025, 0.01];
const SIG_LOGISTIC: [f64; 6] = [0.25, 0.10, 0.05, 0.025, 0.01, 0.005];
const SIG_GUMBEL: [f64; 5] = [0.25, 0.10, 0.05, 0.025, 0.01];

/// Anderson–Darling test of `H₀: data come from the given family` with
/// location and scale estimated from the data (SciPy's `anderson` with
/// `method="interpolate"`).
///
/// `A² = −n − Σᵢ (2i − 1)/n · [ln F(yᵢ) + ln(1 − F(y₍ₙ₊₁₋ᵢ₎))]` over the
/// sorted data `y`, with the log-CDF and log-survival function evaluated
/// directly so far-tail points keep their weight. Needs at least 2 values
/// that are not all equal; [`AndersonDist::Exponential`] also needs
/// non-negative data with a positive mean.
///
/// The logistic and Gumbel fits are solved to machine precision (SciPy's
/// logistic fit stops at a tolerance of `1e-5`, so its statistic can differ
/// from this one in about the fifth digit; the values here match a
/// 50-digit reference to about `1e-13`).
///
/// Scratch: `n` values; up to 512 live on the stack, see
/// [`anderson_with`]. `O(n log n)`.
///
/// ```
/// use ferrostat::hypothesis::{anderson, AndersonDist};
///
/// let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 7.0, 8.2];
/// let r = anderson(&data, AndersonDist::Normal).unwrap();
/// assert!((r.statistic - 0.16245712883932484).abs() < 1e-13);
/// assert_eq!(r.critical_values(), &[0.497, 0.559, 0.666, 0.773, 0.917]);
/// assert_eq!(r.p_value, 0.15); // below every critical value
/// ```
pub fn anderson(data: &[f64], dist: AndersonDist) -> Result<Anderson> {
    anderson_impl(data, dist, &mut StackScratch::new())
}

/// [`anderson`] using `ws` for scratch: no allocation once `ws` holds `n`
/// values.
pub fn anderson_with(data: &[f64], dist: AndersonDist, ws: &mut Workspace) -> Result<Anderson> {
    anderson_impl(data, dist, ws)
}

fn anderson_impl(data: &[f64], dist: AndersonDist, scratch: &mut impl Scratch) -> Result<Anderson> {
    check_data(data)?;
    let n = data.len();
    if n < 2 {
        return Err(StatError::NotEnoughData { needed: 2, got: n });
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(invalid("data must be finite"));
    }
    let y = scratch.slice(n);
    y.copy_from_slice(data);
    if dist == AndersonDist::GumbelL {
        // A² is unchanged by reflecting both the data and the distribution.
        y.iter_mut().for_each(|v| *v = -*v);
    }
    sort(y);
    let y = &*y;
    let (first, last) = (
        y.first().copied().unwrap_or(0.0),
        y.last().copied().unwrap_or(0.0),
    );
    if first == last {
        return Err(invalid("data must not be constant"));
    }
    let nf = n as f64;
    let (loc, scale, statistic) = match dist {
        AndersonDist::Normal => {
            let (m, ssd) = crate::descriptive::kernels::mean_and_ssd(y)?;
            let s = (ssd / (nf - 1.0)).sqrt();
            (m, s, a2(y, m, s, ln_ndtr))
        }
        AndersonDist::Exponential => {
            if first < 0.0 {
                return Err(invalid("exponential data must be non-negative"));
            }
            let m = crate::descriptive::kernels::checked_mean(y)?;
            (0.0, m, a2(y, 0.0, m, ln_expon_cdf))
        }
        AndersonDist::Logistic => {
            let (a, b) = fit_logistic(y)?;
            (a, b, a2(y, a, b, ln_logistic_cdf))
        }
        AndersonDist::GumbelR | AndersonDist::GumbelL => {
            let (a, b) = fit_gumbel_r(y)?;
            let loc = if dist == AndersonDist::GumbelL { -a } else { a };
            (loc, b, a2(y, a, b, ln_gumbel_r_cdf))
        }
    };
    let (avals, sig, factor): (&[f64], &[f64], f64) = match dist {
        AndersonDist::Normal => (&A_NORM, &SIG_NORM, 1.0 + 0.75 / nf + 2.25 / (nf * nf)),
        AndersonDist::Exponential => (&A_EXPON, &SIG_NORM, 1.0 + 0.6 / nf),
        AndersonDist::Logistic => (&A_LOGISTIC, &SIG_LOGISTIC, 1.0 + 0.25 / nf),
        AndersonDist::GumbelR | AndersonDist::GumbelL => {
            (&A_GUMBEL, &SIG_GUMBEL, 1.0 + 0.2 / nf.sqrt())
        }
    };
    let mut critical = [0.0; 6];
    let mut levels = [0.0; 6];
    for ((c, l), (&a, &s)) in critical
        .iter_mut()
        .zip(levels.iter_mut())
        .zip(avals.iter().zip(sig))
    {
        // NumPy's `around(x, 3)`: round half to even at the third decimal.
        *c = (a / factor * 1000.0).round_ties_even() / 1000.0;
        *l = s;
    }
    let len = avals.len();
    let p_value = interp(
        statistic,
        critical.get(..len).unwrap_or_default(),
        levels.get(..len).unwrap_or_default(),
    );
    Ok(Anderson {
        statistic,
        p_value,
        loc,
        scale,
        critical,
        levels,
        len,
    })
}

/// `A²` for sorted `y` against a location-scale family given by
/// `ln_cdf(w) -> (ln F(w), ln(1 − F(w)))`.
fn a2(y: &[f64], loc: f64, scale: f64, ln_cdf: impl Fn(f64) -> (f64, f64)) -> f64 {
    let n = y.len();
    let nf = n as f64;
    let mut s = 0.0;
    for (i, (&lo, &hi)) in y.iter().zip(y.iter().rev()).enumerate() {
        let (lf, _) = ln_cdf((lo - loc) / scale);
        let (_, ls) = ln_cdf((hi - loc) / scale);
        s += (2.0 * i as f64 + 1.0) * (lf + ls);
    }
    -nf - s / nf
}

/// Linear interpolation of `ys` against increasing `xs`, clamped to the
/// ends (NumPy's `interp`).
fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    let (Some(&x0), Some(&y0)) = (xs.first(), ys.first()) else {
        return f64::NAN;
    };
    if x <= x0 {
        return y0;
    }
    for ((w0, w1), (v0, v1)) in xs.windows(2).zip(ys.windows(2)).map(|(a, b)| {
        (
            (
                a.first().copied().unwrap_or(0.0),
                a.get(1).copied().unwrap_or(0.0),
            ),
            (
                b.first().copied().unwrap_or(0.0),
                b.get(1).copied().unwrap_or(0.0),
            ),
        )
    }) {
        if x <= w1 {
            return v0 + (x - w0) * (v1 - v0) / (w1 - w0);
        }
    }
    ys.last().copied().unwrap_or(f64::NAN)
}

// ---------------------------------------------------------------------------
// Log-CDFs: (ln F(w), ln(1 − F(w)))
// ---------------------------------------------------------------------------

/// `ln Φ(w)` for the standard normal, with the asymptotic series below
/// `−30` where `erfc` underflows.
fn ln_ndtr_one(w: f64) -> f64 {
    if w > -30.0 {
        (0.5 * erfc(-w * std::f64::consts::FRAC_1_SQRT_2)).ln()
    } else {
        // ln Φ(w) = −w²/2 − ln(−w√(2π)) + ln(1 − 1/w² + 3/w⁴ − 15/w⁶ + …).
        let w2 = w * w;
        let series = 1.0 - 1.0 / w2 + 3.0 / (w2 * w2) - 15.0 / (w2 * w2 * w2);
        -0.5 * w2 - (-w * (2.0 * std::f64::consts::PI).sqrt()).ln() + series.ln()
    }
}

fn ln_ndtr(w: f64) -> (f64, f64) {
    (ln_ndtr_one(w), ln_ndtr_one(-w))
}

fn ln_expon_cdf(w: f64) -> (f64, f64) {
    ((-(-w).exp_m1()).ln(), -w)
}

/// `ln(1 + eˣ)` without overflow or loss for large `|x|`.
fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn ln_logistic_cdf(w: f64) -> (f64, f64) {
    (-softplus(-w), -softplus(w))
}

fn ln_gumbel_r_cdf(w: f64) -> (f64, f64) {
    let e = (-w).exp();
    (-e, (-(-e).exp_m1()).ln())
}

// ---------------------------------------------------------------------------
// Maximum-likelihood fits
// ---------------------------------------------------------------------------

/// Iteration cap for the Newton and bracketing loops.
const MAX_ITER: usize = 200;

/// Logistic maximum likelihood: solves `Σ tanh(tᵢ/2) = 0` and
/// `Σ tᵢ tanh(tᵢ/2) = n` for `tᵢ = (yᵢ − a)/b` by damped Newton steps.
fn fit_logistic(y: &[f64]) -> Result<(f64, f64)> {
    let n = y.len() as f64;
    let (m, ssd) = crate::descriptive::kernels::mean_and_ssd(y)?;
    let mut a = m;
    let mut b = (ssd / (n - 1.0)).sqrt() * 3f64.sqrt() / std::f64::consts::PI;
    let residual = |a: f64, b: f64| -> ([f64; 2], [f64; 4]) {
        let (mut f1, mut f2) = (0.0, -n);
        let (mut j11, mut j12, mut j21, mut j22) = (0.0, 0.0, 0.0, 0.0);
        for &v in y {
            let t = (v - a) / b;
            let s = (0.5 * t).tanh();
            let ds = 0.5 * (1.0 - s * s); // d tanh(t/2)/dt
            let g = s + t * ds; // d (t tanh(t/2))/dt
            f1 += s;
            f2 += t * s;
            // dt/da = −1/b, dt/db = −t/b.
            j11 -= ds / b;
            j12 -= ds * t / b;
            j21 -= g / b;
            j22 -= g * t / b;
        }
        ([f1, f2], [j11, j12, j21, j22])
    };
    let norm = |f: [f64; 2]| f[0].abs() + f[1].abs();
    for _ in 0..MAX_ITER {
        let ([f1, f2], [j11, j12, j21, j22]) = residual(a, b);
        let det = j11 * j22 - j12 * j21;
        if !(det.is_finite() && det != 0.0) {
            break;
        }
        let da = (f1 * j22 - f2 * j12) / det;
        let db = (j11 * f2 - j21 * f1) / det;
        // Backtrack until the step keeps b > 0 and lowers the residual.
        let f0 = norm([f1, f2]);
        let mut step = 1.0;
        let (mut na, mut nb) = (a - da, b - db);
        for _ in 0..60 {
            if nb > 0.0 && norm(residual(na, nb).0) <= f0 {
                break;
            }
            step *= 0.5;
            na = a - step * da;
            nb = b - step * db;
        }
        if !(nb > 0.0) {
            break;
        }
        let done = (na - a).abs() <= 4.0 * f64::EPSILON * (a.abs() + b)
            && (nb - b).abs() <= 4.0 * f64::EPSILON * b;
        a = na;
        b = nb;
        if done {
            return Ok((a, b));
        }
    }
    // Newton can stall at the last ulp; accept if the residual is tiny.
    let ([f1, f2], _) = residual(a, b);
    if f1.abs() <= 1e-9 * n && f2.abs() <= 1e-9 * n {
        Ok((a, b))
    } else {
        Err(StatError::NoConvergence {
            algorithm: "logistic maximum likelihood",
            iterations: MAX_ITER,
        })
    }
}

/// Gumbel (maxima) maximum likelihood, as SciPy's `gumbel_r.fit`: the
/// scale solves `ȳ − Σ yᵢ e^{−yᵢ/s} / Σ e^{−yᵢ/s} − s = 0`, then
/// `loc = −s · ln(Σ e^{−yᵢ/s} / n)`. Works on `uᵢ = yᵢ − min y` so the
/// weights cannot overflow.
fn fit_gumbel_r(y: &[f64]) -> Result<(f64, f64)> {
    let n = y.len() as f64;
    let ymin = y.first().copied().unwrap_or(0.0);
    let mean_u = crate::descriptive::kernels::checked_mean(y)? - ymin;
    let mean_u = mean_u.max(0.0);
    // (Σ wᵢ, Σ uᵢ wᵢ) with wᵢ = e^{−uᵢ/s}.
    let sums = |s: f64| -> (f64, f64) {
        let (mut sw, mut suw) = (0.0, 0.0);
        for &v in y {
            let u = v - ymin;
            let w = (-u / s).exp();
            sw += w;
            suw += u * w;
        }
        (sw, suw)
    };
    let g = |s: f64| -> f64 {
        let (sw, suw) = sums(s);
        mean_u - suw / sw - s
    };
    // g > 0 as s → 0 and g(mean_u) < 0.
    let hi = mean_u;
    let mut lo = 0.5 * mean_u;
    let mut found = false;
    for _ in 0..MAX_ITER {
        if g(lo) > 0.0 {
            found = true;
            break;
        }
        lo *= 0.5;
    }
    if !found || !(g(hi) < 0.0) {
        return Err(StatError::NoConvergence {
            algorithm: "Gumbel maximum likelihood",
            iterations: MAX_ITER,
        });
    }
    let s = brent(&g, lo, hi, 0.0)?;
    let (sw, _) = sums(s);
    Ok((ymin - s * (sw / n).ln(), s))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_matches_numpy() {
        let xs = [1.0, 2.0, 3.0];
        let ys = [0.15, 0.10, 0.05];
        assert_eq!(interp(0.5, &xs, &ys), 0.15);
        assert_eq!(interp(4.0, &xs, &ys), 0.05);
        assert!((interp(1.5, &xs, &ys) - 0.125).abs() < 1e-15);
    }

    #[test]
    fn normal_log_cdf_is_continuous_at_the_switch() {
        let a = ln_ndtr_one(-30.0 + 1e-9);
        let b = ln_ndtr_one(-30.0 - 1e-9);
        assert!((a - b).abs() < 1e-9 * a.abs());
    }
}
