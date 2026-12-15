#!/usr/bin/env python3
"""Generate reference values for ferrostat's distribution, KDE and Python
`statistics` parity tests.

Densities, CDFs and survival functions are computed with mpmath at 50
digits (SciPy's are off by up to ~1e-9 in some tails, e.g. the F and
binomial survival functions); quantiles, moments and fits come from SciPy;
`statistics` values come from the Python standard library (3.13+ for
`kde`). Python is only a test oracle: it
never ships with the crate. Regenerate with:

    pip install numpy scipy mpmath
    python3 scripts/gen_distributions.py > tests/reference/distributions.rs
"""

import math
import statistics as st
import sys

import mpmath as mp
import numpy as np
import scipy
from scipy import stats

out = []
mp.mp.dps = 50


def I(a, b, x):
    return mp.betainc(a, b, 0, x, regularized=True)


def Ic(a, b, x):
    return mp.betainc(a, b, x, 1, regularized=True)


def P(a, x):
    return mp.gammainc(a, 0, x, regularized=True)


def Q(a, x):
    return mp.gammainc(a, x, mp.inf, regularized=True)


def exact(name, params, x):
    """(pdf, cdf, sf) at x with mpmath."""
    x = mp.mpf(x)
    p = [mp.mpf(v) for v in params]
    if name == "normal":
        m, s = p
        z = (x - m) / s
        return mp.npdf(x, m, s), mp.ncdf(z), mp.ncdf(-z)
    if name == "student_t":
        (n,) = p
        pdf = mp.gamma((n + 1) / 2) / (mp.sqrt(n * mp.pi) * mp.gamma(n / 2)) * (1 + x * x / n) ** (-(n + 1) / 2)
        tail = I(n / 2, mp.mpf(1) / 2, n / (n + x * x)) / 2
        return (pdf, tail, 1 - tail) if x < 0 else (pdf, 1 - tail, tail)
    if name in ("chi_squared", "gamma", "exponential"):
        if name == "chi_squared":
            k, th = p[0] / 2, mp.mpf(2)
        elif name == "gamma":
            k, th = p
        else:
            k, th = mp.mpf(1), 1 / p[0]
        if x <= 0:
            return mp.mpf(0), mp.mpf(0), mp.mpf(1)
        pdf = x ** (k - 1) * mp.exp(-x / th) / (mp.gamma(k) * th**k)
        return pdf, P(k, x / th), Q(k, x / th)
    if name == "fisher_f":
        d1, d2 = p
        if x <= 0:
            return mp.mpf(0), mp.mpf(0), mp.mpf(1)
        pdf = mp.sqrt((d1 * x) ** d1 * d2**d2 / (d1 * x + d2) ** (d1 + d2)) / (x * mp.beta(d1 / 2, d2 / 2))
        y = d1 * x / (d1 * x + d2)
        return pdf, I(d1 / 2, d2 / 2, y), Ic(d1 / 2, d2 / 2, y)
    if name == "beta":
        a, b = p
        if x <= 0:
            return mp.mpf(0), mp.mpf(0), mp.mpf(1)
        if x >= 1:
            return mp.mpf(0), mp.mpf(1), mp.mpf(0)
        pdf = x ** (a - 1) * (1 - x) ** (b - 1) / mp.beta(a, b)
        return pdf, I(a, b, x), Ic(a, b, x)
    if name == "uniform":
        lo, hi = p
        c = min(max((x - lo) / (hi - lo), 0), 1)
        return (1 / (hi - lo) if lo <= x <= hi else mp.mpf(0)), c, 1 - c
    if name == "lognormal":
        m, s = p
        if x <= 0:
            return mp.mpf(0), mp.mpf(0), mp.mpf(1)
        z = (mp.log(x) - m) / s
        return mp.npdf(mp.log(x), m, s) / x, mp.ncdf(z), mp.ncdf(-z)
    raise ValueError(name)


def exact_discrete(name, params, k):
    """(pmf, cdf, sf) at k with mpmath."""
    if name == "binomial":
        n, p = int(params[0]), mp.mpf(params[1])
        pmf = mp.binomial(n, k) * p**k * (1 - p) ** (n - k)
        if k >= n:
            return pmf, mp.mpf(1), mp.mpf(0)
        return pmf, Ic(k + 1, n - k, p), I(k + 1, n - k, p)
    if name == "poisson":
        lam = mp.mpf(params[0])
        pmf = mp.exp(k * mp.log(lam) - lam - mp.loggamma(k + 1))
        return pmf, Q(k + 1, lam), P(k + 1, lam)
    raise ValueError(name)


def refine(name, params, target, guess, which):
    """Polishes SciPy's quantile so that the exact cdf (which=1) or sf
    (which=2) equals target, solving in log space for the tails."""
    if not math.isfinite(guess) or guess == 0:
        return guess
    t = mp.log(mp.mpf(target))
    g = lambda x: mp.log(exact(name, params, x)[which]) - t
    try:
        x = mp.findroot(g, (mp.mpf(guess) * (1 - mp.mpf(10) ** -7), mp.mpf(guess) * (1 + mp.mpf(10) ** -7)), solver="secant", tol=mp.mpf(10) ** -40)
        if not mp.isfinite(x):
            raise ValueError("non-finite root")
    except (ValueError, ZeroDivisionError):
        print(f"warning: kept SciPy's value for {name}{params} q={target} which={which}", file=sys.stderr)
        return guess
    if abs(x - guess) > 1e-6 * abs(guess):
        print(f"warning: refine moved {name}{params} {target} from {guess} to {x}", file=sys.stderr)
    return x


def ln(v):
    return mp.log(v) if v > 0 else -mp.inf


def f(x):
    x = float(x) if not isinstance(x, mp.mpf) else float(mp.nstr(x, 20, strip_zeros=False)) if mp.isfinite(x) else float(x)
    if math.isnan(x):
        return "f64::NAN"
    if math.isinf(x):
        return "f64::INFINITY" if x > 0 else "f64::NEG_INFINITY"
    return repr(x) if ("." in repr(x) or "e" in repr(x)) else repr(x) + ".0"


def tup(xs):
    return "(" + ", ".join(f(x) for x in xs) + ")"


PROBS = [1e-12, 1e-6, 0.01, 0.05, 0.3, 0.5, 0.7, 0.95, 0.99, 1 - 1e-6]
X_PROBS = [1e-9, 1e-3, 0.1, 0.4, 0.5, 0.75, 0.97, 0.9999, 1 - 1e-9]

CONTINUOUS = [
    ("normal", (0.0, 1.0), lambda m, s: stats.norm(m, s)),
    ("normal", (3500.0, 600.0), lambda m, s: stats.norm(m, s)),
    ("normal", (-2.0, 0.01), lambda m, s: stats.norm(m, s)),
    ("student_t", (1.0,), lambda d: stats.t(d)),
    ("student_t", (2.5,), lambda d: stats.t(d)),
    ("student_t", (10.0,), lambda d: stats.t(d)),
    ("student_t", (300.0,), lambda d: stats.t(d)),
    ("chi_squared", (1.0,), lambda k: stats.chi2(k)),
    ("chi_squared", (3.5,), lambda k: stats.chi2(k)),
    ("chi_squared", (50.0,), lambda k: stats.chi2(k)),
    ("chi_squared", (1000.0,), lambda k: stats.chi2(k)),
    ("fisher_f", (1.0, 1.0), lambda a, b: stats.f(a, b)),
    ("fisher_f", (3.0, 12.0), lambda a, b: stats.f(a, b)),
    ("fisher_f", (10.0, 50.0), lambda a, b: stats.f(a, b)),
    ("fisher_f", (100.0, 7.0), lambda a, b: stats.f(a, b)),
    ("gamma", (0.3, 2.0), lambda k, t: stats.gamma(k, scale=t)),
    ("gamma", (1.0, 1.0), lambda k, t: stats.gamma(k, scale=t)),
    ("gamma", (5.0, 0.5), lambda k, t: stats.gamma(k, scale=t)),
    ("gamma", (200.0, 3.0), lambda k, t: stats.gamma(k, scale=t)),
    ("beta", (0.5, 0.5), lambda a, b: stats.beta(a, b)),
    ("beta", (2.0, 5.0), lambda a, b: stats.beta(a, b)),
    ("beta", (0.3, 7.0), lambda a, b: stats.beta(a, b)),
    ("beta", (50.0, 80.0), lambda a, b: stats.beta(a, b)),
    ("exponential", (0.5,), lambda r: stats.expon(scale=1 / r)),
    ("exponential", (3.0,), lambda r: stats.expon(scale=1 / r)),
    ("uniform", (-1.0, 4.0), lambda a, b: stats.uniform(a, b - a)),
    ("lognormal", (0.0, 1.0), lambda m, s: stats.lognorm(s, scale=math.exp(m))),
    ("lognormal", (1.5, 0.3), lambda m, s: stats.lognorm(s, scale=math.exp(m))),
]

DISCRETE = [
    ("binomial", (10, 0.3), lambda n, p: stats.binom(n, p)),
    ("binomial", (1, 0.5), lambda n, p: stats.binom(n, p)),
    ("binomial", (200, 0.97), lambda n, p: stats.binom(n, p)),
    ("binomial", (5000, 0.01), lambda n, p: stats.binom(n, p)),
    ("poisson", (0.7,), lambda l: stats.poisson(l)),
    ("poisson", (4.0,), lambda l: stats.poisson(l)),
    ("poisson", (120.0,), lambda l: stats.poisson(l)),
    ("poisson", (10000.0,), lambda l: stats.poisson(l)),
]

out.append(
    f"// @generated by scripts/gen_distributions.py from SciPy {scipy.__version__}, "
    f"NumPy {np.__version__} and Python {sys.version.split()[0]}. Do not edit.\n"
)
out.append("#![allow(clippy::all, clippy::unreadable_literal, dead_code)]\n")
out.append(
    """/// One continuous distribution: points are (x, pdf, ln_pdf, cdf, sf),
/// quantiles are (p, ppf, isf), moments are mean, variance, skewness,
/// excess kurtosis, entropy.
pub struct ContCase {
    pub name: &'static str,
    pub params: &'static [f64],
    pub points: &'static [(f64, f64, f64, f64, f64)],
    pub quantiles: &'static [(f64, f64, f64)],
    pub moments: [f64; 5],
}

/// One discrete distribution: points are (k, pmf, ln_pmf, cdf, sf).
pub struct DiscCase {
    pub name: &'static str,
    pub params: &'static [f64],
    pub points: &'static [(u64, f64, f64, f64, f64)],
    pub quantiles: &'static [(f64, f64, f64)],
    pub moments: [f64; 5],
}
"""
)


def moments(d, exact_entropy=None):
    m, v, s, k = d.stats(moments="mvsk")
    return [m, v, s, k, d.entropy() if exact_entropy is None else exact_entropy]


def discrete_entropy(name, params, d):
    """−Σ p ln p over mean ± 50σ with mpmath (SciPy's sum does not
    converge for large Poisson means)."""
    m, s = d.mean(), d.std()
    lo, hi = max(0, int(m - 50 * s - 50)), int(m + 50 * s + 50)
    if name == "binomial":
        hi = min(hi, int(params[0]))
    h = mp.mpf(0)
    for k in range(lo, hi + 1):
        pk = exact_discrete(name, params, k)[0]
        if pk > 0:
            h -= pk * mp.log(pk)
    return h


out.append("pub const CONTINUOUS: &[ContCase] = &[")
for name, params, make in CONTINUOUS:
    d = make(*params)
    xs = sorted({float(f"{d.ppf(p):.6g}") for p in X_PROBS})
    if name == "beta":
        # Rounding can land on an endpoint, where the density is a limit.
        xs = [x for x in xs if 0 < x < 1]
    pts = []
    for x in xs:
        pdf, cdf, sf = exact(name, params, x)
        pts.append(tup((x, pdf, ln(pdf), cdf, sf)))
    qs = [tup((p, refine(name, params, p, d.ppf(p), 1), refine(name, params, p, d.isf(p), 2))) for p in PROBS]
    out.append(
        f'    ContCase {{ name: "{name}", params: &[{", ".join(f(p) for p in params)}],\n'
        f'        points: &[{", ".join(pts)}],\n'
        f'        quantiles: &[{", ".join(qs)}],\n'
        f'        moments: [{", ".join(f(m) for m in moments(d))}] }},'
    )
out.append("];\n")

out.append("pub const DISCRETE: &[DiscCase] = &[")
for name, params, make in DISCRETE:
    d = make(*params)
    ks = sorted({int(max(0, d.ppf(p))) for p in X_PROBS} | {0})
    pts = []
    for k in ks:
        pmf, cdf, sf = exact_discrete(name, params, k)
        pts.append("(" + str(k) + ", " + ", ".join(f(v) for v in (pmf, ln(pmf), cdf, sf)) + ")")
    qs = [tup((p, d.ppf(p), d.isf(p))) for p in PROBS]
    out.append(
        f'    DiscCase {{ name: "{name}", params: &[{", ".join(f(p) for p in params)}],\n'
        f'        points: &[{", ".join(pts)}],\n'
        f'        quantiles: &[{", ".join(qs)}],\n'
        f'        moments: [{", ".join(f(m) for m in moments(d, discrete_entropy(name, params, d)))}] }},'
    )
out.append("];\n")

# Maximum-likelihood fits on fixed samples.
rng = np.random.default_rng(20261215)
pos = rng.gamma(2.5, 1.7, size=200)
unit = rng.beta(2.2, 4.5, size=200)
out.append(f"pub const FIT_POSITIVE: &[f64] = &[{', '.join(f(x) for x in pos)}];")
out.append(f"pub const FIT_UNIT: &[f64] = &[{', '.join(f(x) for x in unit)}];")
k, _, th = stats.gamma.fit(pos, floc=0)
out.append(f"/// (shape, scale)\npub const FIT_GAMMA: (f64, f64) = {tup((k, th))};")
a, b, _, _ = stats.beta.fit(unit, floc=0, fscale=1)
out.append(f"/// (a, b)\npub const FIT_BETA: (f64, f64) = {tup((a, b))};")
s, _, sc = stats.lognorm.fit(pos, floc=0)
out.append(f"/// (mu, sigma)\npub const FIT_LOGNORMAL: (f64, f64) = {tup((math.log(sc), s))};")
m, s = stats.norm.fit(pos)
out.append(f"/// (mu, sigma)\npub const FIT_NORMAL: (f64, f64) = {tup((m, s))};\n")

# Python's statistics module.
SAMPLE = [2.75, 1.75, 1.25, 0.25, 0.5, 1.25, 3.5, 4.0, 0.75, 9.5, 2.5, 1.0]
out.append(f"pub const SAMPLE: &[f64] = &[{', '.join(f(x) for x in SAMPLE)}];")
nd = st.NormalDist.from_samples(SAMPLE)
out.append(f"/// NormalDist.from_samples(SAMPLE): (mu, sigma)\npub const FROM_SAMPLES: (f64, f64) = {tup((nd.mean, nd.stdev))};")
pairs = [((2.4, 1.6), (3.2, 2.0)), ((0, 1), (0, 1)), ((0, 1), (1.5, 1)), ((10, 0.5), (11, 3))]
rows = [tup((*a, *b, st.NormalDist(*a).overlap(st.NormalDist(*b)))) for a, b in pairs]
out.append(f"/// (mu1, s1, mu2, s2, overlap)\npub const OVERLAP: &[(f64, f64, f64, f64, f64)] = &[{', '.join(rows)}];")
out.append(
    f"/// NormalDist(100, 15).quantiles(10)\npub const NORMAL_DECILES: &[f64] = &[{', '.join(f(x) for x in st.NormalDist(100, 15).quantiles(10))}];"
)

rows = []
for n in (2, 3, 4, 10, 100):
    for method in ("exclusive", "inclusive"):
        for data in (SAMPLE, SAMPLE[:3], SAMPLE[:1]):
            q = st.quantiles(data, n=n, method=method)
            rows.append(
                f'({n}, "{method}", {len(data)}, &[{", ".join(f(x) for x in q)}])'
            )
out.append(
    "/// (n, method, how many leading SAMPLE values, cut points)\n"
    "pub const QUANTILE_CUTS: &[(usize, &str, usize, &[f64])] = &[\n    "
    + ",\n    ".join(rows)
    + "\n];"
)

X = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10.5]
Y = [1.1, 2.5, 2.9, 4.4, 5.1, 6.6, 6.9, 8.4, 9.0, 10.7]
lr = st.linear_regression(X, Y)
lp = st.linear_regression(X, Y, proportional=True)
out.append(f"pub const LR_X: &[f64] = &[{', '.join(f(x) for x in X)}];")
out.append(f"pub const LR_Y: &[f64] = &[{', '.join(f(x) for x in Y)}];")
out.append(f"/// (slope, intercept) and proportional slope\npub const LR: (f64, f64, f64) = {tup((lr.slope, lr.intercept, lp.slope))};")

KDE_DATA = [-2.1, -1.3, -0.4, 1.9, 5.1, 6.2]
KX = [-6.0, -2.1, -1.0, 0.0, 0.3, 2.5, 5.5, 7.9, 12.0]
KERNELS = ["normal", "logistic", "sigmoid", "rectangular", "triangular", "parabolic", "quartic", "triweight", "cosine"]
out.append(f"pub const KDE_DATA: &[f64] = &[{', '.join(f(x) for x in KDE_DATA)}];")
rows = []
for kname in KERNELS:
    for h in (0.7, 1.5):
        pdf = st.kde(KDE_DATA, h, kname)
        cdf = st.kde(KDE_DATA, h, kname, cumulative=True)
        vals = ", ".join(tup((x, pdf(x), cdf(x))) for x in KX)
        rows.append(f'("{kname}", {f(h)}, &[{vals}])')
out.append(
    "/// (kernel, h, [(x, pdf, cdf)])\n"
    "pub const KDE: &[(&str, f64, &[(f64, f64, f64)])] = &[\n    " + ",\n    ".join(rows) + "\n];"
)
g = stats.gaussian_kde(SAMPLE)
gs = stats.gaussian_kde(SAMPLE, bw_method="silverman")
sd = np.std(SAMPLE, ddof=1)
out.append(
    f"/// gaussian_kde(SAMPLE) bandwidths (scott, silverman) and pdf at 3.0\n"
    f"pub const GAUSSIAN_KDE: (f64, f64, f64) = {tup((g.factor * sd, gs.factor * sd, g(3.0)[0]))};"
)

print("\n".join(out))
