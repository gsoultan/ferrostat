//! The studentized range distribution.

use std::f64::consts::{FRAC_1_SQRT_2, LN_2, PI};

use crate::error::{invalid, Result};
use crate::special::{erf, erfc, ln_gamma, log1pmx, stirling_mu};

/// The studentized range distribution (SciPy `studentized_range`, R's
/// `ptukey`/`qtukey`): the range of `k` independent standard normal
/// draws divided by an independent `√(χ²_ν / ν)`. It gives the p-values
/// and critical values of Tukey's HSD test
/// ([`tukey_hsd`](crate::hypothesis::tukey_hsd)).
///
/// The CDF is a double integral,
/// `F(q) = ∫₀^∞ f_S(s) · k∫ φ(z) [Φ(z) − Φ(z − qs)]^{k−1} dz ds`,
/// computed with the trapezoidal rule on both levels, halving the step until
/// it converges (exponentially fast for these analytic integrands)
/// (no allocation). The upper tail is integrated directly, as
/// `k∫ φ(z) [Φ(z)^{k−1} − (Φ(z) − Φ(z − w))^{k−1}] dz` rearranged so that
/// nothing cancels, so small p-values keep their relative precision. With
/// `ν = ∞` only the inner integral remains. Results agree with 512-bit
/// references to about 1e-13 relative.
///
/// Each evaluation costs a few thousand normal-CDF calls (tens of
/// microseconds to a few milliseconds); [`ppf`](Self::ppf) takes about ten
/// of them.
///
/// Unlike the other distributions this one does not implement
/// [`Continuous`](super::Continuous): its moments and entropy have no closed
/// form.
///
/// ```
/// use ferrostat::distributions::StudentizedRange;
///
/// let d = StudentizedRange::new(3.0, 10.0).unwrap();
/// // The 5% critical value of Tukey's HSD with 3 groups and 10 df.
/// let q = d.isf(0.05);
/// assert!((q - 3.876_776_750_013_18).abs() < 1e-12);
/// assert!((d.sf(q) - 0.05).abs() < 1e-14);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentizedRange {
    k: f64,
    df: f64,
    /// `ν/2`.
    x: f64,
    /// ln of the density of `ln S` at its mode, `ln 2 + x ln x − x − ln Γ(x)`.
    ln_norm: f64,
    /// Starting step in `u`: the density of `u` has width `1/√(2ν)`.
    h0: f64,
}

/// The first pass integrates over `u = ln s` where the density of `u` is
/// within `e^{−CORE}` of its peak.
const CORE: f64 = 40.0;
/// Below this the CDF and density follow their power laws at 0 exactly
/// (to `O(q²)`).
const Q_TINY: f64 = 1e-100;
/// The widest range ever needed: beyond `e^{−TAIL}` everything underflows.
const TAIL: f64 = 745.0;
/// The inner CDF integral covers `|z| <= Z_PAD`, where `φ` exceeds `e^{−45}`.
const Z_PAD: f64 = 9.5;
/// Two successive trapezoidal sums must agree to this (the last one is
/// then far more accurate, see [`trapezoid`]).
const RTOL: f64 = 1e-12;

impl StudentizedRange {
    /// The studentized range of `k` groups, `1 < k <= 1000`, with
    /// `df >= 1` degrees of freedom (`df = ∞` gives the range of `k`
    /// standard normals).
    ///
    /// SciPy also accepts `df < 1` and more groups; there the integrands get
    /// so narrow (all the mass of `S` near zero, or a `φ(z)ᵏ` peak of width
    /// `1/√k`) that each evaluation would take seconds. Tukey's test never
    /// produces `df < 1`.
    pub fn new(k: f64, df: f64) -> Result<Self> {
        if !(k > 1.0 && k <= 1000.0) {
            return Err(invalid("k must be in (1, 1000]"));
        }
        if !(df >= 1.0) {
            return Err(invalid("df must be >= 1"));
        }
        let x = df / 2.0;
        let ln_norm = if x >= 10.0 {
            LN_2 + 0.5 * x.ln() - 0.5 * (2.0 * PI).ln() - stirling_mu(x)
        } else {
            LN_2 + x * x.ln() - x - ln_gamma(x)
        };
        Ok(Self {
            k,
            df,
            x,
            ln_norm,
            h0: (2.0 * df).sqrt().recip().min(0.5),
        })
    }

    /// The number of groups `k`.
    pub fn k(&self) -> f64 {
        self.k
    }

    /// The degrees of freedom `ν`.
    pub fn df(&self) -> f64 {
        self.df
    }

    /// `(P(Q <= q), P(Q > q))`, each to full relative precision.
    pub fn cdf_sf(&self, q: f64) -> (f64, f64) {
        if q.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if q <= 0.0 {
            return (0.0, 1.0);
        }
        if q == f64::INFINITY {
            return (1.0, 0.0);
        }
        if q < Q_TINY {
            // F(q) = C q^{k−1} (1 + O(q²)): scale from Q_TINY, where q·s
            // stays clear of subnormals (whose coarse spacing would make
            // the integrands steps).
            let c = self.cdf_sf(Q_TINY).0 * (q / Q_TINY).powf(self.k - 1.0);
            return (c, 1.0 - c);
        }
        let k = self.k;
        let [p, s] = if self.df.is_infinite() {
            range_cdf_sf(k, q)
        } else {
            self.outer(|u: f64| {
                let wgt = self.weight(u);
                if wgt == 0.0 {
                    return [0.0; 2];
                }
                let [p, s] = range_cdf_sf(k, q * u.exp());
                [wgt * p, wgt * s]
            })
        };
        let t = p + s;
        if t > 0.0 {
            ((p / t).clamp(0.0, 1.0), (s / t).clamp(0.0, 1.0))
        } else {
            (f64::NAN, f64::NAN)
        }
    }

    /// The cumulative distribution function `P(Q <= q)`.
    pub fn cdf(&self, q: f64) -> f64 {
        self.cdf_sf(q).0
    }

    /// The survival function `P(Q > q)`, accurate far into the tail.
    pub fn sf(&self, q: f64) -> f64 {
        self.cdf_sf(q).1
    }

    /// The probability density at `q`.
    pub fn pdf(&self, q: f64) -> f64 {
        if q.is_nan() {
            return f64::NAN;
        }
        if q <= 0.0 || q.is_infinite() {
            return 0.0;
        }
        if q < Q_TINY {
            // f(q) = C q^{k−2} (1 + O(q²)), as in `cdf_sf`.
            return self.pdf(Q_TINY) * (q / Q_TINY).powf(self.k - 2.0);
        }
        let k = self.k;
        if self.df.is_infinite() {
            return range_pdf(k, q);
        }
        let [d] = self.outer(|u: f64| {
            let wgt = self.weight(u);
            if wgt == 0.0 {
                return [0.0];
            }
            let s = u.exp();
            [wgt * s * range_pdf(k, q * s)]
        });
        d
    }

    /// The quantile function: the `q` with `cdf(q) = p`. `NaN` unless `p`
    /// is in `[0, 1]`.
    pub fn ppf(&self, p: f64) -> f64 {
        if !(0.0..=1.0).contains(&p) {
            return f64::NAN;
        }
        if p > 0.5 {
            return self.invert(1.0 - p, true);
        }
        self.invert(p, false)
    }

    /// The inverse survival function: the `q` with `sf(q) = α`.
    pub fn isf(&self, alpha: f64) -> f64 {
        if !(0.0..=1.0).contains(&alpha) {
            return f64::NAN;
        }
        if alpha > 0.5 {
            return self.invert(1.0 - alpha, false);
        }
        self.invert(alpha, true)
    }

    /// Solves `sf(q) = target` (`upper`) or `cdf(q) = target`.
    fn invert(&self, target: f64, upper: bool) -> f64 {
        if target == 0.0 {
            return if upper { f64::INFINITY } else { 0.0 };
        }
        let level = if upper { 1.0 - target } else { target };
        if !upper {
            // Below Q_TINY the CDF is the power law C q^{k−1}: invert it.
            let c0 = self.cdf_sf(Q_TINY).0;
            if target <= c0 {
                return Q_TINY * (target / c0).powf((self.k - 1.0).recip());
            }
        }
        // Signed so that g increases with q and has its root at the answer;
        // ln of the tail keeps small targets well scaled.
        let g = |q: f64| {
            let (c, s) = self.cdf_sf(q);
            if upper {
                target.ln() - s.ln()
            } else {
                c.ln() - target.ln()
            }
        };
        let mut a = initial_guess(level, self.k, self.df).max(1e-3);
        let mut ga = g(a);
        if ga.is_nan() {
            return f64::NAN;
        }
        // Step away from the guess by a factor that squares each time, so
        // roots many orders of magnitude off take a few dozen evaluations.
        let mut step: f64 = if ga < 0.0 { 1.25 } else { 0.8 };
        let mut b = a;
        let mut gb = ga;
        for _ in 0..60 {
            b = (a * step).max(Q_TINY);
            if !b.is_finite() {
                return f64::NAN;
            }
            gb = g(b);
            if gb.is_nan() || (gb >= 0.0) != (ga >= 0.0) || gb == 0.0 {
                break;
            }
            a = b;
            ga = gb;
            step *= step;
        }
        if gb.is_nan() || (gb > 0.0) == (ga > 0.0) {
            return if gb == 0.0 { b } else { f64::NAN };
        }
        brent_root(&g, a, b, ga, gb)
    }
}

impl StudentizedRange {
    /// `∫ f(u) du` over the range of `u = ln S` that matters: first where
    /// the density of `u` is within `e^{−CORE}` of its peak, then wider on
    /// any side where `f` is not yet negligible at the end (as in the far
    /// tails, where the mass sits at extreme `s`).
    fn outer<const N: usize>(&self, mut f: impl FnMut(f64) -> [f64; N]) -> [f64; N] {
        let (mut tail_lo, mut tail_hi) = (CORE, CORE);
        // The density of u falls like e^{νu} on the left, so the mass beyond
        // an end is about f(end)/ν there.
        let left = self.df.recip().max(1.0);
        loop {
            let (lo, hi) = u_range(self.x, tail_lo, tail_hi);
            // A coarse sum is enough to judge the ends; refine only once the
            // range is right (a truncated integrand converges slowly).
            let rough = trapezoid(&mut f, lo, hi, self.h0, 0);
            let (fl, fh) = (f(lo), f(hi));
            let open = |end: [f64; N], scale: f64| {
                end.iter()
                    .zip(rough.iter())
                    .any(|(&e, &r)| e.abs() * scale > 1e-16 * r.abs())
            };
            let more_lo = tail_lo < TAIL && open(fl, left);
            let more_hi = tail_hi < TAIL && open(fh, 1.0);
            if !more_lo && !more_hi {
                return trapezoid(&mut f, lo, hi, self.h0, LEVELS);
            }
            if more_lo {
                tail_lo = (2.0 * tail_lo).min(TAIL);
            }
            if more_hi {
                tail_hi = (2.0 * tail_hi).min(TAIL);
            }
        }
    }

    /// The density of `u = ln S`, `S = √(χ²_ν/ν)`:
    /// `exp(ln_norm + x · (2u − e^{2u} + 1))`.
    #[inline]
    fn weight(&self, u: f64) -> f64 {
        (self.ln_norm + self.x * ln_s2_excess(u)).exp()
    }
}

/// `ln(s²) − (s² − 1) = 2u − (e^{2u} − 1)` for `s = eᵘ`, without
/// cancellation near `u = 0` and without rounding `e^{2u} − 1` to `−1`.
#[inline]
fn ln_s2_excess(u: f64) -> f64 {
    let d = (2.0 * u).exp_m1();
    if u.abs() > 0.25 {
        2.0 * u - d
    } else {
        log1pmx(d)
    }
}

/// The `u` below and above 0 where `x(e^{2u} − 1 − 2u)` reaches `tail_lo`
/// and `tail_hi`: the density of `u = ln S` is that far below its peak.
fn u_range(x: f64, tail_lo: f64, tail_hi: f64) -> (f64, f64) {
    let excess = |u: f64| -x * ln_s2_excess(u);
    let solve = |inner: f64, outer: f64, tail: f64| {
        let (mut a, mut b) = (inner, outer);
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if m == a || m == b {
                break;
            }
            if excess(m) > tail {
                b = m;
            } else {
                a = m;
            }
        }
        b
    };
    let mut lo = -1.0;
    while excess(lo) <= tail_lo && lo > -1e6 {
        lo *= 2.0;
    }
    let mut hi = 1.0;
    while excess(hi) <= tail_hi && hi < 1e3 {
        hi *= 2.0;
    }
    (solve(0.0, lo, tail_lo), solve(0.0, hi, tail_hi))
}

/// Upper tail of the standard normal.
#[inline]
fn upper(z: f64) -> f64 {
    0.5 * erfc(z * FRAC_1_SQRT_2)
}

/// `Φ(z) − Φ(z − w)` for `w >= 0`, without cancelling where avoidable.
#[inline]
fn band(z: f64, w: f64) -> f64 {
    let lo = z - w;
    if w <= 0.25 {
        // Narrow bands cancel in any difference of tails: expand around
        // the midpoint m,
        // ∫_{m−h}^{m+h} φ = 2φ(m) Σₙ h^{2n+1} He₂ₙ(m) / (2n+1)!.
        let (m, h) = (z - 0.5 * w, 0.5 * w);
        let h2 = h * h;
        let (mut he_prev, mut he) = (1.0, m); // He₀, He₁
        let mut term = h; // h^{2n+1}/(2n+1)!
        let mut sum = h;
        let mut n = 0.0;
        for _ in 0..40 {
            // Advance two Hermite orders: He_{j+1} = m He_j − j He_{j−1}.
            let j = 2.0 * n + 1.0;
            let he2 = m * he - j * he_prev; // He_{2n+2}
            let he3 = m * he2 - (j + 1.0) * he; // He_{2n+3}
            term *= h2 / ((j + 1.0) * (j + 2.0));
            let t = term * he2;
            sum += t;
            he_prev = he2;
            he = he3;
            n += 1.0;
            if t.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        return 2.0 * phi(m) * sum;
    }
    if lo >= 0.0 {
        upper(lo) - upper(z)
    } else if z <= 0.0 {
        upper(-z) - upper(-lo)
    } else {
        0.5 * (erf(z * FRAC_1_SQRT_2) + erf(-lo * FRAC_1_SQRT_2))
    }
}

/// Where the tail and density integrands, both below
/// `k² e^{−w²/4 − (z − w/2)²}`, are within `e^{−45}` of the result.
fn band_range(k: f64, w: f64) -> (f64, f64) {
    let half = (90.0 + 2.0 * k.ln()).sqrt();
    (0.5 * w - half, 0.5 * w + half)
}

/// Starting step for the inner integrals: the integrands are as narrow as
/// `φ(z)^k`, of width `1/√k`.
fn inner_step(k: f64) -> f64 {
    k.sqrt().recip().min(1.0)
}

/// Standard normal density.
#[inline]
fn phi(z: f64) -> f64 {
    const C: f64 = 0.398_942_280_401_432_7;
    C * (-0.5 * z * z).exp()
}

/// `[P(R <= w), P(R > w)]` for the range `R` of `k` standard normals.
fn range_cdf_sf(k: f64, w: f64) -> [f64; 2] {
    if !(w > 0.0) {
        return [0.0, 1.0];
    }
    if w.is_infinite() {
        return [1.0, 0.0];
    }
    let km1 = k - 1.0;
    let h = inner_step(k);
    // The CDF integrand φ(z) D^{k−1} is negligible beyond |z| = Z_PAD
    // (and near z ∈ [0, w] when w is small).
    let [p] = trapezoid(
        &mut |z: f64| [phi(z) * band(z, w).powf(km1)],
        -Z_PAD,
        Z_PAD + w.min(2.0),
        h,
        LEVELS,
    );
    // The tail integrand is below k² φ(z) Φ(z − w) ≤ k² e^{−w²/4 − (z − w/2)²}
    // while the tail itself exceeds about e^{−w²/4}.
    let (lo, hi) = band_range(k, w);
    let [s] = trapezoid(
        &mut |z: f64| {
            let a = upper(-z);
            let b = upper(w - z);
            // Φ(z)^{k−1} − D^{k−1} = −A^{k−1} expm1((k−1) ln(1 − B/A)).
            if b > 0.0 && a > 0.0 {
                [-phi(z) * a.powf(km1) * (km1 * (-b / a).ln_1p()).exp_m1()]
            } else {
                [0.0]
            }
        },
        lo,
        hi,
        h,
        LEVELS,
    );
    [k * p, k * s]
}

/// The density of the range of `k` standard normals at `w`.
fn range_pdf(k: f64, w: f64) -> f64 {
    let (lo, hi) = band_range(k, w);
    let [d] = trapezoid(
        &mut |z: f64| [phi(z) * phi(z - w) * band(z, w).powf(k - 2.0)],
        lo,
        hi,
        inner_step(k),
        LEVELS,
    );
    k * (k - 1.0) * d
}

// ---------------------------------------------------------------------------
// Trapezoidal rule with step halving.
//
// Every integrand here is analytic and negligible at both ends of its
// range, where the trapezoidal rule converges exponentially fast (its error
// falls like e^{−c/h²}): one halving of the step roughly squares the
// relative error. Halving until two successive sums agree to [`RTOL`]
// therefore leaves the last sum accurate to far below that, and the nested
// grids reuse every earlier evaluation.

/// Most halvings of the starting step.
const LEVELS: usize = 14;
/// Most nodes in one sum, bounding the work for any input.
const NODES_MAX: usize = 1 << 15;

/// `∫ₐᵇ f` for a vector-valued `f` negligible near `a` and `b`, starting
/// from a step of about `h0` and halving it at most `levels` times.
fn trapezoid<const N: usize>(
    f: &mut impl FnMut(f64) -> [f64; N],
    a: f64,
    b: f64,
    h0: f64,
    levels: usize,
) -> [f64; N] {
    let width = b - a;
    if !(width > 0.0) {
        return [0.0; N];
    }
    let mut n = (width / h0).ceil().clamp(2.0, 4096.0) as usize;
    let mut h = width / n as f64;
    let mut sum = [0.0; N];
    for i in 0..=n {
        let v = f(a + h * i as f64);
        let wt = if i == 0 || i == n { 0.5 } else { 1.0 };
        for (s, x) in sum.iter_mut().zip(v) {
            *s += wt * x;
        }
    }
    let mut prev: [f64; N] = core::array::from_fn(|c| sum.get(c).copied().unwrap_or(0.0) * h);
    for _ in 0..levels {
        if n >= NODES_MAX {
            break;
        }
        h *= 0.5;
        for i in 0..n {
            let v = f(a + h * (2 * i + 1) as f64);
            for (s, x) in sum.iter_mut().zip(v) {
                *s += x;
            }
        }
        n *= 2;
        let next: [f64; N] = core::array::from_fn(|c| sum.get(c).copied().unwrap_or(0.0) * h);
        let done = next
            .iter()
            .zip(prev.iter())
            .all(|(&x, &y)| (x - y).abs() <= RTOL * x.abs() || x.abs() < 1e-300);
        prev = next;
        if done {
            break;
        }
    }
    prev
}

/// Brent's method on a bracket `[a, b]` with `g(a)`, `g(b)` of opposite
/// signs, to a relative tolerance of a few ulps.
fn brent_root(g: &impl Fn(f64) -> f64, a: f64, b: f64, ga: f64, gb: f64) -> f64 {
    let (mut a, mut b, mut fa, mut fb) = (a, b, ga, gb);
    let (mut c, mut fc) = (a, fa);
    let mut d = b - a;
    let mut e = d;
    for _ in 0..200 {
        if (fb > 0.0) == (fc > 0.0) {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol = 2.0 * f64::EPSILON * b.abs();
        let m = 0.5 * (c - b);
        if m.abs() <= tol || fb == 0.0 {
            return b;
        }
        if e.abs() >= tol && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q);
            if a == c {
                p = 2.0 * m * s;
                q = 1.0 - s;
            } else {
                let qq = fa / fc;
                let r = fb / fc;
                p = s * (2.0 * m * qq * (qq - r) - (b - a) * (r - 1.0));
                q = (qq - 1.0) * (r - 1.0) * (s - 1.0);
            }
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            if 2.0 * p < (3.0 * m * q - (tol * q).abs()).min((e * q).abs()) {
                e = d;
                d = p / q;
            } else {
                d = m;
                e = d;
            }
        } else {
            d = m;
            e = d;
        }
        a = b;
        fa = fb;
        b += if d.abs() > tol { d } else { tol.copysign(m) };
        fb = g(b);
        if fb.is_nan() {
            return f64::NAN;
        }
    }
    b
}

/// A rough quantile (R's `qinv`, after Odeh & Evans and Gleason), used
/// only to start the root search.
fn initial_guess(p: f64, k: f64, df: f64) -> f64 {
    let ps = 0.5 - 0.5 * p;
    let yi = (1.0 / (ps * ps)).ln().sqrt();
    let mut t = yi
        + ((((yi * -0.453_642_210_148e-4 - 0.204_231_210_125) * yi - 0.342_242_088_547) * yi
            - 1.0)
            * yi
            + 0.322_232_421_088)
            / ((((yi * 0.385_607_006_34e-2 + 0.103_537_752_850) * yi + 0.531_103_462_366) * yi
                + 0.588_581_570_495)
                * yi
                + 0.993_484_626_06e-1);
    let v = df;
    if v < 120.0 {
        t += (t * t * t + t) / v / 4.0;
    }
    let mut q = 0.8832 - 0.2368 * t;
    if v < 120.0 {
        q += -1.214 / v + 1.208 * t / v;
    }
    let g = t * (q * (k - 1.0).ln() + std::f64::consts::SQRT_2);
    if g.is_finite() && g > 0.0 {
        g
    } else {
        3.0
    }
}
