//! `tests/reference/hypothesis_extra.rs`: rank ANOVAs (Kruskal–Wallis,
//! Friedman), Fisher's exact test and the odds ratio, Anderson–Darling,
//! two-way ANOVA, tests for equal variances (Bartlett, Levene, Fligner),
//! moment normality tests, the binomial test and p-value adjustment.
//!
//! Every statistic and p-value follows SciPy's (or statsmodels') definition
//! and is computed at 512 bits: ranks are exact half-integers, exact tests
//! sum exact probabilities, fitted parameters (logistic and Gumbel maximum
//! likelihood, the conditional odds ratio and its limits) are solved to
//! full precision, and the reference distributions come from
//! `ferrostat::bigfloat::special`. Inputs are drawn once from ferrostat's
//! seeded generator and written into the file, so the tables are
//! self-contained.

use ferrostat::bigfloat::special as sp;
use ferrostat::hypothesis as h;
use ferrostat::random::Rng;

use crate::mp::{arr, f, fu, lit, ncdf, sum, tup, F};

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

fn normal(rng: &mut Rng, n: usize, loc: f64, scale: f64, digits: Option<i32>) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let x = loc + scale * rng.standard_normal();
            match digits {
                Some(d) => {
                    let p = 10f64.powi(d);
                    (x * p).round() / p
                }
                None => x,
            }
        })
        .collect()
}

fn expo(rng: &mut Rng, n: usize, scale: f64) -> Vec<f64> {
    (0..n)
        .map(|_| -scale * (1.0 - rng.next_f64()).ln())
        .collect()
}

fn gumbel(rng: &mut Rng, n: usize, loc: f64, scale: f64) -> Vec<f64> {
    (0..n)
        .map(|_| loc - scale * (-(rng.next_f64().max(1e-300)).ln()).ln())
        .collect()
}

fn logistic(rng: &mut Rng, n: usize, loc: f64, scale: f64) -> Vec<f64> {
    (0..n)
        .map(|_| {
            let u = rng.next_f64().clamp(1e-12, 1.0 - 1e-12);
            loc + scale * (u / (1.0 - u)).ln()
        })
        .collect()
}

fn groups_lit(gs: &[Vec<f64>]) -> String {
    format!(
        "&[{}]",
        gs.iter().map(|g| arr(g)).collect::<Vec<_>>().join(", ")
    )
}

// ---------------------------------------------------------------------------
// High-precision helpers
// ---------------------------------------------------------------------------

pub(crate) fn chi2_sf(x: F, df: f64) -> F {
    sp::gamma_q(f(df / 2.0), x.mul_2exp(-1)).unwrap()
}

pub(crate) fn f_sf(x: F, d1: f64, d2: f64) -> F {
    let t = f(d2) / (f(d2) + f(d1) * x);
    sp::beta_inc(f(d2 / 2.0), f(d1 / 2.0), t).unwrap()
}

/// Standard normal quantile.
fn ndtri(p: F) -> F {
    -F::from(2.0).sqrt() * sp::erfc_inv(p.mul_2exp(1)).unwrap()
}

/// Average ranks (1-based) of `xs` among `pool`.
fn avg_rank(pool: &[f64], v: f64) -> F {
    let below = pool.iter().filter(|&&s| s < v).count() as u64;
    let eq = pool.iter().filter(|&&s| s == v).count() as u64;
    fu(2 * below + eq + 1).mul_2exp(-1)
}

fn tie_sum(pool: &[f64]) -> F {
    let mut s = pool.to_vec();
    s.sort_by(f64::total_cmp);
    let mut total = F::ZERO;
    let mut i = 0;
    while i < s.len() {
        let t = s[i..].iter().take_while(|&&x| x == s[i]).count() as u64;
        total += fu(t * t * t - t);
        i += t as usize;
    }
    total
}

fn mean_f(xs: &[F]) -> F {
    sum(xs.iter().copied()) / fu(xs.len() as u64)
}

// ---------------------------------------------------------------------------
// Kruskal–Wallis and Friedman
// ---------------------------------------------------------------------------

fn kruskal(gs: &[Vec<f64>]) -> (F, F) {
    let pool: Vec<f64> = gs.iter().flatten().copied().collect();
    let n = fu(pool.len() as u64);
    let mut ssbn = F::ZERO;
    for g in gs {
        let r = sum(g.iter().map(|&v| avg_rank(&pool, v)));
        ssbn += r.square() / fu(g.len() as u64);
    }
    let hraw = F::from(12.0) / (n * (n + F::ONE)) * ssbn - F::from(3.0) * (n + F::ONE);
    let ties = F::ONE - tie_sum(&pool) / (n * n * n - n);
    let stat = hraw / ties;
    (stat, chi2_sf(stat, (gs.len() - 1) as f64))
}

fn friedman(gs: &[Vec<f64>]) -> (F, F) {
    let k = gs.len();
    let n = gs[0].len();
    let mut rs = vec![F::ZERO; k];
    let mut ties = F::ZERO;
    for i in 0..n {
        let block: Vec<f64> = gs.iter().map(|g| g[i]).collect();
        for (j, r) in rs.iter_mut().enumerate() {
            *r += avg_rank(&block, block[j]);
        }
        ties += tie_sum(&block);
    }
    let (kf, nf) = (fu(k as u64), fu(n as u64));
    let c = F::ONE - ties / (kf * (kf * kf - F::ONE) * nf);
    let ssbn = sum(rs.iter().map(|r| r.square()));
    let stat =
        (F::from(12.0) / (kf * nf * (kf + F::ONE)) * ssbn - F::from(3.0) * nf * (kf + F::ONE)) / c;
    (stat, chi2_sf(stat, (k - 1) as f64))
}

// ---------------------------------------------------------------------------
// Fisher's exact test and the odds ratio
// ---------------------------------------------------------------------------

/// Support and unnormalised weights `C(r1,x)C(M−r1,c1−x)ωˣ` (as logs).
struct Hyper {
    lo: u64,
    hi: u64,
    ln_w: Vec<F>,
}

fn ln_choose(n: u64, k: u64) -> F {
    sp::ln_gamma(fu(n + 1)) - sp::ln_gamma(fu(k + 1)) - sp::ln_gamma(fu(n - k + 1))
}

fn hyper(t: [[u64; 2]; 2]) -> Hyper {
    let [[a, b], [c, d]] = t;
    let (r1, c1, m) = (a + b, a + c, a + b + c + d);
    let lo = (r1 + c1).saturating_sub(m);
    let hi = r1.min(c1);
    let ln_w = (lo..=hi)
        .map(|x| ln_choose(r1, x) + ln_choose(m - r1, c1 - x))
        .collect();
    Hyper { lo, hi, ln_w }
}

/// Normalised probabilities under odds ratio `exp(lw)`.
fn probs(hp: &Hyper, lw: F) -> Vec<F> {
    let raw: Vec<F> = hp
        .ln_w
        .iter()
        .enumerate()
        .map(|(i, &l)| l + lw * fu(hp.lo + i as u64))
        .collect();
    let mx = raw.iter().copied().fold(F::NEG_INFINITY, F::max);
    let e: Vec<F> = raw.iter().map(|&l| (l - mx).exp()).collect();
    let z = sum(e.iter().copied());
    e.into_iter().map(|v| v / z).collect()
}

fn mean_var(hp: &Hyper, p: &[F]) -> (F, F) {
    let m = sum(p.iter().enumerate().map(|(i, &q)| q * fu(hp.lo + i as u64)));
    let v = sum(p
        .iter()
        .enumerate()
        .map(|(i, &q)| q * (fu(hp.lo + i as u64) - m).square()));
    (m, v)
}

/// Solves for `lw` with Newton steps safeguarded by bisection on a bracket
/// found by doubling.
fn solve_lw(mut g: impl FnMut(F) -> (F, F)) -> F {
    let (mut lo, mut hi) = (F::from(-1.0), F::from(1.0));
    while g(lo).0 > F::ZERO {
        lo = lo.mul_2exp(1);
    }
    while g(hi).0 < F::ZERO {
        hi = hi.mul_2exp(1);
    }
    crate::mp::solve(g, lo, hi, 0.0)
}

struct FisherRef {
    table: [[u64; 2]; 2],
    p: [F; 3], // two-sided, less, greater
    cond: F,
    ci95: (F, F),
    ci90_less_hi: F,
    ci90_greater_lo: F,
}

fn fisher(t: [[u64; 2]; 2]) -> FisherRef {
    let hp = hyper(t);
    let p = probs(&hp, F::ZERO);
    let x = t[0][0];
    let ix = (x - hp.lo) as usize;
    let px = p[ix];
    let less = sum(p[..=ix].iter().copied());
    let greater = sum(p[ix..].iter().copied());
    let tol = px * F::from(1.0 + 1e-14);
    let mut two = sum(p.iter().copied().filter(|&q| q <= tol));
    if two > F::ONE {
        two = F::ONE;
    }
    // Conditional MLE and limits.
    let xf = fu(x);
    let cond = if x == hp.lo {
        F::ZERO
    } else if x == hp.hi {
        F::INFINITY
    } else {
        solve_lw(|lw| {
            let q = probs(&hp, lw);
            let (m, v) = mean_var(&hp, &q);
            (m - xf, v)
        })
        .exp()
    };
    // ln P(X >= x) − ln α (increasing in lw) and ln α − ln P(X <= x).
    let lower = |alpha: f64| -> F {
        if t[0][0] == 0 || t[1][1] == 0 {
            return F::ZERO;
        }
        let la = f(alpha).ln();
        solve_lw(|lw| {
            let q = probs(&hp, lw);
            let (m, _) = mean_var(&hp, &q);
            let tail = sum(q[ix..].iter().copied());
            let first = sum(q[ix..]
                .iter()
                .enumerate()
                .map(|(i, &v)| v * fu(x + i as u64)));
            (tail.ln() - la, first / tail - m)
        })
        .exp()
    };
    let upper = |alpha: f64| -> F {
        if t[0][1] == 0 || t[1][0] == 0 {
            return F::INFINITY;
        }
        let la = f(alpha).ln();
        solve_lw(|lw| {
            let q = probs(&hp, lw);
            let (m, _) = mean_var(&hp, &q);
            let tail = sum(q[..=ix].iter().copied());
            let first = sum(q[..=ix]
                .iter()
                .enumerate()
                .map(|(i, &v)| v * fu(hp.lo + i as u64)));
            (la - tail.ln(), m - first / tail)
        })
        .exp()
    };
    FisherRef {
        table: t,
        p: [two, less, greater],
        cond,
        ci95: (lower(0.025), upper(0.025)),
        ci90_less_hi: upper(0.10),
        ci90_greater_lo: lower(0.10),
    }
}

// ---------------------------------------------------------------------------
// Anderson–Darling
// ---------------------------------------------------------------------------

fn ad_stat(y: &[f64], loc: F, scale: F, lncdf: impl Fn(F) -> (F, F)) -> F {
    let mut ys = y.to_vec();
    ys.sort_by(f64::total_cmp);
    let n = ys.len();
    let mut s = F::ZERO;
    for i in 0..n {
        let (lf, _) = lncdf((f(ys[i]) - loc) / scale);
        let (_, ls) = lncdf((f(ys[n - 1 - i]) - loc) / scale);
        s += fu(2 * i as u64 + 1) * (lf + ls);
    }
    -fu(n as u64) - s / fu(n as u64)
}

fn ln_ncdf(w: F) -> (F, F) {
    (ncdf(w).ln(), ncdf(-w).ln())
}
fn ln_expon(w: F) -> (F, F) {
    ((-(-w).exp_m1()).ln(), -w)
}
fn ln_logistic(w: F) -> (F, F) {
    (-((-w).exp().ln_1p()), -(w.exp().ln_1p()))
}
fn ln_gumbel(w: F) -> (F, F) {
    let e = (-w).exp();
    (-e, (-(-e).exp_m1()).ln())
}

/// Logistic MLE by Newton's method from ferrostat's estimate.
fn fit_logistic(y: &[f64], a0: f64, b0: f64) -> (F, F) {
    let (mut a, mut b) = (f(a0), f(b0));
    let n = fu(y.len() as u64);
    for _ in 0..40 {
        let (mut f1, mut f2) = (F::ZERO, -n);
        let (mut j11, mut j12, mut j21, mut j22) = (F::ZERO, F::ZERO, F::ZERO, F::ZERO);
        for &v in y {
            let t = (f(v) - a) / b;
            let s = t.mul_2exp(-1).tanh();
            let ds = (F::ONE - s * s).mul_2exp(-1);
            let g = s + t * ds;
            f1 += s;
            f2 += t * s;
            j11 -= ds / b;
            j12 -= ds * t / b;
            j21 -= g / b;
            j22 -= g * t / b;
        }
        let det = j11 * j22 - j12 * j21;
        a -= (f1 * j22 - f2 * j12) / det;
        b -= (j11 * f2 - j21 * f1) / det;
    }
    (a, b)
}

/// Gumbel (maxima) MLE: Newton on the scale equation from ferrostat's
/// estimate, then the closed-form location.
fn fit_gumbel_r(y: &[f64], s0: f64) -> (F, F) {
    let ymin = y.iter().copied().fold(f64::INFINITY, f64::min);
    let u: Vec<F> = y.iter().map(|&v| f(v) - f(ymin)).collect();
    let n = fu(y.len() as u64);
    let ubar = mean_f(&u);
    let mut s = f(s0);
    for _ in 0..60 {
        let (mut a, mut b, mut c) = (F::ZERO, F::ZERO, F::ZERO);
        for &ui in &u {
            let w = (-ui / s).exp();
            a += w;
            b += ui * w;
            c += ui * ui * w;
        }
        let g = ubar - b / a - s;
        let dg = -(c * a - b * b) / (a * a * s * s) - F::ONE;
        s -= g / dg;
    }
    let a = sum(u.iter().map(|&ui| (-ui / s).exp()));
    (f(ymin) - s * (a / n).ln(), s)
}

// ---------------------------------------------------------------------------
// Two-way ANOVA
// ---------------------------------------------------------------------------

/// Residual sum of squares of a least-squares fit with an intercept and the
/// given dummy columns (row-major `n × p`).
pub(crate) fn rss(y: &[f64], cols: &[Vec<F>]) -> F {
    let n = y.len();
    let p = cols.len() + 1;
    let x = |i: usize, j: usize| if j == 0 { F::ONE } else { cols[j - 1][i] };
    let mut xtx = vec![F::ZERO; p * p];
    let mut xty = vec![F::ZERO; p];
    for i in 0..n {
        for j in 0..p {
            xty[j] += x(i, j) * f(y[i]);
            for k in 0..p {
                xtx[j * p + k] += x(i, j) * x(i, k);
            }
        }
    }
    let (beta, _) = crate::mp::gauss(&xtx, p, &xty, 1);
    sum((0..n).map(|i| {
        let fit = sum((0..p).map(|j| x(i, j) * beta[j]));
        (f(y[i]) - fit).square()
    }))
}

fn dummies(levels: &[usize]) -> Vec<Vec<F>> {
    let l = levels.iter().max().unwrap() + 1;
    (1..l)
        .map(|k| {
            levels
                .iter()
                .map(|&v| if v == k { F::ONE } else { F::ZERO })
                .collect()
        })
        .collect()
}

struct TwoWayRef {
    ss: [F; 4],
    df: [f64; 4],
}

fn twoway(y: &[f64], a: &[usize], b: &[usize], interaction: bool, type1: bool) -> TwoWayRef {
    let (da, db) = (dummies(a), dummies(b));
    let mut dab = Vec::new();
    for ca in &da {
        for cb in &db {
            dab.push(ca.iter().zip(cb).map(|(&u, &v)| u * v).collect::<Vec<F>>());
        }
    }
    let r0 = rss(y, &[]);
    let ra = rss(y, &da);
    let rb = rss(y, &db);
    let add: Vec<Vec<F>> = da.iter().chain(&db).cloned().collect();
    let radd = rss(y, &add);
    let full: Vec<Vec<F>> = add.iter().chain(&dab).cloned().collect();
    let rfull = rss(y, &full);
    let (la, lb) = (da.len() + 1, db.len() + 1);
    let n = y.len();
    let ss_a = if type1 { r0 - ra } else { rb - radd };
    let ss_b = ra - radd;
    if interaction {
        TwoWayRef {
            ss: [ss_a, ss_b, radd - rfull, rfull],
            df: [
                (la - 1) as f64,
                (lb - 1) as f64,
                ((la - 1) * (lb - 1)) as f64,
                (n - la * lb) as f64,
            ],
        }
    } else {
        TwoWayRef {
            ss: [ss_a, ss_b, F::NAN, radd],
            df: [
                (la - 1) as f64,
                (lb - 1) as f64,
                f64::NAN,
                (n - la - lb + 1) as f64,
            ],
        }
    }
}

// ---------------------------------------------------------------------------
// Equal variances
// ---------------------------------------------------------------------------

fn var1(g: &[F]) -> F {
    let m = mean_f(g);
    sum(g.iter().map(|&v| (v - m).square())) / fu(g.len() as u64 - 1)
}

fn bartlett(gs: &[Vec<f64>]) -> (F, F) {
    let k = fu(gs.len() as u64);
    let ni: Vec<F> = gs.iter().map(|g| fu(g.len() as u64)).collect();
    let ssq: Vec<F> = gs
        .iter()
        .map(|g| var1(&g.iter().map(|&v| f(v)).collect::<Vec<_>>()))
        .collect();
    let ntot = sum(ni.iter().copied());
    let spsq = sum(ni.iter().zip(&ssq).map(|(&n, &s)| (n - F::ONE) * s)) / (ntot - k);
    let numer =
        (ntot - k) * spsq.ln() - sum(ni.iter().zip(&ssq).map(|(&n, &s)| (n - F::ONE) * s.ln()));
    let denom = F::ONE
        + (sum(ni.iter().map(|&n| F::ONE / (n - F::ONE))) - F::ONE / (ntot - k))
            / (F::from(3.0) * (k - F::ONE));
    let t = numer / denom;
    (t, chi2_sf(t, (gs.len() - 1) as f64))
}

fn center(g: &[f64], c: &str, trim: f64) -> F {
    let mut s = g.to_vec();
    s.sort_by(f64::total_cmp);
    match c {
        "mean" => mean_f(&g.iter().map(|&v| f(v)).collect::<Vec<_>>()),
        "median" => crate::mp::median(g),
        _ => {
            let cut = (trim * g.len() as f64) as usize;
            mean_f(
                &s[cut..g.len() - cut]
                    .iter()
                    .map(|&v| f(v))
                    .collect::<Vec<_>>(),
            )
        }
    }
}

fn levene(gs: &[Vec<f64>], c: &str, trim: f64) -> (F, F) {
    let k = gs.len();
    let z: Vec<Vec<F>> = gs
        .iter()
        .map(|g| {
            let cc = center(g, c, trim);
            g.iter().map(|&v| (f(v) - cc).abs()).collect()
        })
        .collect();
    let ntot: usize = gs.iter().map(Vec::len).sum();
    let zbar: Vec<F> = z.iter().map(|zi| mean_f(zi)).collect();
    let zall = sum(z.iter().zip(&zbar).map(|(zi, &m)| fu(zi.len() as u64) * m)) / fu(ntot as u64);
    let dfd = (ntot - k) as f64;
    let dfn = (k - 1) as f64;
    let numer = f(dfd)
        * sum(z
            .iter()
            .zip(&zbar)
            .map(|(zi, &m)| fu(zi.len() as u64) * (m - zall).square()));
    let denom = f(dfn)
        * sum(z
            .iter()
            .zip(&zbar)
            .map(|(zi, &m)| sum(zi.iter().map(|&v| (v - m).square()))));
    let w = numer / denom;
    (w, f_sf(w, dfn, dfd))
}

fn fligner(gs: &[Vec<f64>], c: &str, trim: f64) -> (F, F) {
    // SciPy ranks the f64 deviations `|x − center|`, so ties are decided in
    // f64 (with the correctly rounded center); the scores and statistic are
    // then computed at 512 bits.
    let devs: Vec<Vec<F>> = gs
        .iter()
        .map(|g| {
            let cc = center(g, c, trim).to_f64();
            g.iter().map(|&v| f((v - cc).abs())).collect()
        })
        .collect();
    let pool: Vec<F> = devs.iter().flatten().copied().collect();
    let n = pool.len();
    let rank = |v: F| -> F {
        let below = pool.iter().filter(|&&s| s < v).count() as u64;
        let eq = pool.iter().filter(|&&s| s == v).count() as u64;
        fu(2 * below + eq + 1).mul_2exp(-1)
    };
    let score = |v: F| ndtri(rank(v) / fu(2 * (n as u64 + 1)) + F::from(0.5));
    let a: Vec<Vec<F>> = devs
        .iter()
        .map(|d| d.iter().map(|&v| score(v)).collect())
        .collect();
    let all: Vec<F> = a.iter().flatten().copied().collect();
    let abar = mean_f(&all);
    let v2 = var1(&all);
    let stat = sum(a
        .iter()
        .map(|ai| fu(ai.len() as u64) * (mean_f(ai) - abar).square()))
        / v2;
    (stat, chi2_sf(stat, (gs.len() - 1) as f64))
}

// ---------------------------------------------------------------------------
// Normality
// ---------------------------------------------------------------------------

fn sk_ku(x: &[f64]) -> (F, F, F) {
    let xs: Vec<F> = x.iter().map(|&v| f(v)).collect();
    let n = fu(x.len() as u64);
    let m = mean_f(&xs);
    let m2 = sum(xs.iter().map(|&v| (v - m).powi(2))) / n;
    let m3 = sum(xs.iter().map(|&v| (v - m).powi(3))) / n;
    let m4 = sum(xs.iter().map(|&v| (v - m).powi(4))) / n;
    (n, m3 / (m2 * m2.sqrt()), m4 / (m2 * m2))
}

fn skew_z(n: F, g1: F) -> F {
    let c = |v: f64| f(v);
    let y = g1 * ((n + c(1.0)) * (n + c(3.0)) / (c(6.0) * (n - c(2.0)))).sqrt();
    let beta2 = c(3.0) * (n * n + c(27.0) * n - c(70.0)) * (n + c(1.0)) * (n + c(3.0))
        / ((n - c(2.0)) * (n + c(5.0)) * (n + c(7.0)) * (n + c(9.0)));
    let w2 = -F::ONE + (c(2.0) * (beta2 - F::ONE)).sqrt();
    let delta = F::ONE / (c(0.5) * w2.ln()).sqrt();
    let alpha = (c(2.0) / (w2 - F::ONE)).sqrt();
    let r = y / alpha;
    delta * (r + (r * r + F::ONE).sqrt()).ln()
}

fn kurt_z(n: F, b2: F) -> F {
    let c = |v: f64| f(v);
    let e = c(3.0) * (n - c(1.0)) / (n + c(1.0));
    let varb2 = c(24.0) * n * (n - c(2.0)) * (n - c(3.0))
        / ((n + c(1.0)) * (n + c(1.0)) * (n + c(3.0)) * (n + c(5.0)));
    let x = (b2 - e) / varb2.sqrt();
    let sb1 = c(6.0) * (n * n - c(5.0) * n + c(2.0)) / ((n + c(7.0)) * (n + c(9.0)))
        * (c(6.0) * (n + c(3.0)) * (n + c(5.0)) / (n * (n - c(2.0)) * (n - c(3.0)))).sqrt();
    let a = c(6.0) + c(8.0) / sb1 * (c(2.0) / sb1 + (F::ONE + c(4.0) / (sb1 * sb1)).sqrt());
    let term1 = F::ONE - c(2.0) / (c(9.0) * a);
    let denom = F::ONE + x * (c(2.0) / (a - c(4.0))).sqrt();
    let mag = ((F::ONE - c(2.0) / a) / denom.abs()).powf(F::ONE / c(3.0));
    let term2 = if denom.is_sign_negative() { -mag } else { mag };
    (term1 - term2) / (c(2.0) / (c(9.0) * a)).sqrt()
}

// ---------------------------------------------------------------------------
// Binomial test
// ---------------------------------------------------------------------------

fn binom_pmfs(n: u64, p: f64) -> Vec<F> {
    let (lp, lq) = (f(p).ln(), (F::ONE - f(p)).ln());
    (0..=n)
        .map(|k| {
            if p == 0.0 {
                return if k == 0 { F::ONE } else { F::ZERO };
            }
            if p == 1.0 {
                return if k == n { F::ONE } else { F::ZERO };
            }
            (ln_choose(n, k) + lp * fu(k) + lq * fu(n - k)).exp()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

pub fn run() {
    let mut out: Vec<String> = Vec::new();
    let mut rng = Rng::seed_from_u64(20_261_215);
    out.push("// @generated by `cargo run --release --features bigfloat --example gen_reference -- hypothesis_extra`. Do not edit.".into());
    out.push(String::new());
    out.push("#![allow(clippy::all, clippy::unreadable_literal, clippy::excessive_precision, dead_code)]".into());
    out.push(String::new());
    out.push(
        r"/// Groups, statistic, p-value (and a center for Levene/Fligner).
pub struct GroupCase {
    pub groups: &'static [&'static [f64]],
    pub center: &'static str,
    pub trim: f64,
    pub statistic: f64,
    pub p: f64,
}

/// A 2x2 table: p-values (two-sided, less, greater), sample and
/// conditional odds ratios, conditional 95% interval, one-sided 90% limits,
/// and the sample (Woolf) 95% interval.
pub struct FisherCase {
    pub table: [[u64; 2]; 2],
    pub p: (f64, f64, f64),
    pub sample: f64,
    pub conditional: f64,
    pub ci95: (f64, f64),
    pub ci90_less_hi: f64,
    pub ci90_greater_lo: f64,
    pub sample_ci95: (f64, f64),
}

/// Anderson–Darling: family, data, statistic, fitted loc and scale,
/// critical values and the interpolated p-value.
pub struct AdCase {
    pub dist: &'static str,
    pub data: &'static [f64],
    pub statistic: f64,
    pub loc: f64,
    pub scale: f64,
    pub critical: &'static [f64],
    pub p: f64,
}

/// Two-way ANOVA: data, factors, model, then (A, B, AB, residual) sums of
/// squares and degrees of freedom, and (A, B, AB) F and p (NaN when absent).
pub struct TwoWayCase {
    pub y: &'static [f64],
    pub a: &'static [usize],
    pub b: &'static [usize],
    pub interaction: bool,
    pub type1: bool,
    pub ss: [f64; 4],
    pub df: [f64; 4],
    pub f: [f64; 3],
    pub p: [f64; 3],
}

/// Moment normality tests on one sample.
pub struct NormCase {
    pub data: &'static [f64],
    pub skew_z: f64,
    pub skew_p: f64,
    pub kurt_z: f64,
    pub kurt_p: f64,
    pub omnibus: f64,
    pub omnibus_p: f64,
    pub jb: f64,
    pub jb_p: f64,
}

/// Binomial test: k, n, p, alternative, p-value and 95% intervals
/// (exact, Wilson, Wilson with continuity correction).
pub struct BinomCase {
    pub k: u64,
    pub n: u64,
    pub prob: f64,
    pub alternative: &'static str,
    pub p: f64,
    pub exact: (f64, f64),
    pub wilson: (f64, f64),
    pub wilson_cc: (f64, f64),
}

/// p-values and their Bonferroni, Holm, BH and BY adjustments.
pub struct AdjustCase {
    pub ps: &'static [f64],
    pub bonferroni: &'static [f64],
    pub holm: &'static [f64],
    pub bh: &'static [f64],
    pub by: &'static [f64],
}
"
        .into(),
    );

    // Group sets shared by the k-sample tests.
    let mut sets: Vec<Vec<Vec<f64>>> = vec![
        vec![
            vec![2.9, 3.0, 2.5, 2.6, 3.2],
            vec![3.8, 2.7, 4.0, 2.4],
            vec![2.8, 3.4, 3.7, 2.2, 2.0],
        ],
        vec![
            vec![8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99],
            vec![8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05],
            vec![8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98],
        ],
    ];
    sets.push(vec![
        normal(&mut rng, 12, 0.0, 1.0, None),
        normal(&mut rng, 7, 0.4, 2.0, None),
    ]);
    sets.push(vec![
        normal(&mut rng, 20, 10.0, 1.0, Some(0)),
        normal(&mut rng, 25, 10.5, 1.5, Some(0)),
        normal(&mut rng, 15, 9.5, 1.0, Some(0)),
        normal(&mut rng, 30, 10.0, 3.0, Some(0)),
    ]);
    sets.push(vec![
        normal(&mut rng, 150, 0.0, 1.0, None),
        normal(&mut rng, 120, 0.1, 1.2, None),
        normal(&mut rng, 90, -0.1, 0.8, None),
    ]);
    // Groups that barely differ: statistic near 0.
    sets.push(vec![
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        vec![1.5, 2.5, 3.5, 4.5, 5.5, 6.0],
    ]);

    let push_groups = |out: &mut Vec<String>, name: &str, rows: Vec<(String, &str, f64, F, F)>| {
        out.push(format!("pub const {name}: &[GroupCase] = &["));
        for (g, c, trim, s, p) in rows {
            out.push(format!(
                "    GroupCase {{ groups: {g}, center: {c:?}, trim: {}, statistic: {}, p: {} }},",
                lit(trim),
                lit(s.to_f64()),
                lit(p.to_f64())
            ));
        }
        out.push("];\n".into());
    };

    let rows = sets
        .iter()
        .map(|gs| {
            let (s, p) = kruskal(gs);
            (groups_lit(gs), "", 0.0, s, p)
        })
        .collect();
    push_groups(&mut out, "KRUSKAL", rows);

    let mut fsets: Vec<Vec<Vec<f64>>> = vec![vec![
        vec![72.0, 96.0, 88.0, 92.0, 74.0, 76.0, 82.0],
        vec![120.0, 120.0, 132.0, 120.0, 101.0, 96.0, 112.0],
        vec![76.0, 95.0, 104.0, 96.0, 84.0, 72.0, 76.0],
    ]];
    let base = normal(&mut rng, 30, 0.0, 1.0, None);
    fsets.push(
        (0..4)
            .map(|j| {
                base.iter()
                    .map(|&b| b + 0.2 * j as f64 + 0.5 * rng.standard_normal())
                    .collect()
            })
            .collect(),
    );
    fsets.push(
        (0..5)
            .map(|_| normal(&mut rng, 12, 3.0, 1.0, Some(0)))
            .collect(),
    );
    let rows = fsets
        .iter()
        .map(|gs| {
            let (s, p) = friedman(gs);
            (groups_lit(gs), "", 0.0, s, p)
        })
        .collect();
    push_groups(&mut out, "FRIEDMAN", rows);

    let rows = sets
        .iter()
        .map(|gs| {
            let (s, p) = bartlett(gs);
            (groups_lit(gs), "", 0.0, s, p)
        })
        .collect();
    push_groups(&mut out, "BARTLETT", rows);

    let mut lrows = Vec::new();
    let mut frows = Vec::new();
    for gs in &sets {
        for (c, trim) in [("median", 0.0), ("mean", 0.0), ("trimmed", 0.1)] {
            let (s, p) = levene(gs, c, trim);
            lrows.push((groups_lit(gs), c, trim, s, p));
            let (s, p) = fligner(gs, c, trim);
            frows.push((groups_lit(gs), c, trim, s, p));
        }
    }
    push_groups(&mut out, "LEVENE", lrows);
    push_groups(&mut out, "FLIGNER", frows);

    // Fisher.
    let tables: [[[u64; 2]; 2]; 12] = [
        [[8, 2], [1, 5]],
        [[3, 1], [1, 3]],
        [[1, 9], [11, 3]],
        [[0, 5], [5, 0]],
        [[10, 0], [0, 10]],
        [[7, 12], [9, 4]],
        [[100, 2], [3, 98]],
        [[50, 60], [55, 52]],
        [[0, 3], [2, 4]],
        [[2, 7], [8, 2]],
        [[523, 1], [2, 611]],
        [[12, 340], [25, 310]],
    ];
    out.push("pub const FISHER: &[FisherCase] = &[".into());
    for t in tables {
        let r = fisher(t);
        let s = h::odds_ratio(t, h::OddsRatioKind::Sample).unwrap();
        let sci = s
            .confidence_interval(0.95, ferrostat::Alternative::TwoSided)
            .unwrap();
        // The Woolf interval is a closed form; recompute it at 512 bits.
        let [[a, b], [c, d]] = r.table;
        let sci = if a * b * c * d > 0 {
            let lor = (fu(a) * fu(d) / (fu(b) * fu(c))).ln();
            let se = (F::ONE / fu(a) + F::ONE / fu(b) + F::ONE / fu(c) + F::ONE / fu(d)).sqrt();
            let z = ndtri(f(0.975));
            ((lor - z * se).exp().to_f64(), (lor + z * se).exp().to_f64())
        } else {
            sci
        };
        out.push(format!(
            "    FisherCase {{ table: {:?}, p: {}, sample: {}, conditional: {}, ci95: {}, ci90_less_hi: {}, ci90_greater_lo: {}, sample_ci95: {} }},",
            r.table,
            tup(&r.p.map(|v| v.to_f64())),
            lit(s.statistic),
            lit(r.cond.to_f64()),
            tup(&[r.ci95.0.to_f64(), r.ci95.1.to_f64()]),
            lit(r.ci90_less_hi.to_f64()),
            lit(r.ci90_greater_lo.to_f64()),
            tup(&[sci.0, sci.1]),
        ));
    }
    out.push("];\n".into());

    // Anderson–Darling.
    let ad_inputs: Vec<(&str, Vec<f64>)> = vec![
        ("norm", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.5, 7.0, 8.2]),
        ("norm", normal(&mut rng, 35, 0.0, 1.0, None)),
        ("norm", expo(&mut rng, 60, 1.0)),
        ("norm", normal(&mut rng, 500, 5.0, 2.0, Some(1))),
        ("expon", expo(&mut rng, 40, 2.0)),
        ("expon", normal(&mut rng, 30, 5.0, 1.0, None)),
        ("logistic", logistic(&mut rng, 50, 1.0, 2.0)),
        ("logistic", normal(&mut rng, 80, 0.0, 1.0, None)),
        ("gumbel_r", gumbel(&mut rng, 45, 2.0, 0.5)),
        (
            "gumbel_l",
            gumbel(&mut rng, 45, 2.0, 0.5).iter().map(|v| -v).collect(),
        ),
        ("gumbel_r", normal(&mut rng, 60, 0.0, 1.0, None)),
    ];
    out.push("pub const ANDERSON: &[AdCase] = &[".into());
    for (dist, data) in ad_inputs {
        let kind = match dist {
            "norm" => h::AndersonDist::Normal,
            "expon" => h::AndersonDist::Exponential,
            "logistic" => h::AndersonDist::Logistic,
            "gumbel_r" => h::AndersonDist::GumbelR,
            _ => h::AndersonDist::GumbelL,
        };
        let ours = h::anderson(&data, kind).unwrap();
        let xs: Vec<F> = data.iter().map(|&v| f(v)).collect();
        let (loc, scale, stat) = match dist {
            "norm" => {
                let m = mean_f(&xs);
                let s = var1(&xs).sqrt();
                (m, s, ad_stat(&data, m, s, ln_ncdf))
            }
            "expon" => {
                let m = mean_f(&xs);
                (F::ZERO, m, ad_stat(&data, F::ZERO, m, ln_expon))
            }
            "logistic" => {
                let (a, b) = fit_logistic(&data, ours.loc, ours.scale);
                (a, b, ad_stat(&data, a, b, ln_logistic))
            }
            "gumbel_r" => {
                let (a, b) = fit_gumbel_r(&data, ours.scale);
                (a, b, ad_stat(&data, a, b, ln_gumbel))
            }
            _ => {
                let neg: Vec<f64> = data.iter().map(|v| -v).collect();
                let (a, b) = fit_gumbel_r(&neg, ours.scale);
                (-a, b, ad_stat(&neg, a, b, ln_gumbel))
            }
        };
        // Critical values and interpolation follow SciPy's f64 definitions.
        let crit = ours.critical_values().to_vec();
        let sig = ours.significance_levels().to_vec();
        let a2 = stat.to_f64();
        let p = if a2 <= crit[0] {
            sig[0]
        } else if a2 >= *crit.last().unwrap() {
            *sig.last().unwrap()
        } else {
            let i = crit.iter().position(|&c| a2 <= c).unwrap();
            sig[i - 1] + (a2 - crit[i - 1]) * (sig[i] - sig[i - 1]) / (crit[i] - crit[i - 1])
        };
        out.push(format!(
            "    AdCase {{ dist: {dist:?}, data: {}, statistic: {}, loc: {}, scale: {}, critical: {}, p: {} }},",
            arr(&data),
            lit(a2),
            lit(loc.to_f64()),
            lit(scale.to_f64()),
            arr(&crit),
            lit(p)
        ));
    }
    out.push("];\n".into());

    // Two-way ANOVA.
    let mut designs: Vec<(Vec<f64>, Vec<usize>, Vec<usize>)> = Vec::new();
    {
        // Balanced 2×3, 4 replicates.
        let (mut y, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..2 {
            for j in 0..3 {
                for _ in 0..4 {
                    y.push(10.0 + i as f64 + 0.7 * j as f64 + rng.standard_normal());
                    a.push(i);
                    b.push(j);
                }
            }
        }
        designs.push((y, a, b));
        // Unbalanced 3×4 with interaction.
        let (mut y, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..3 {
            for j in 0..4 {
                let reps = 2 + (i * 3 + j * 5) % 4;
                for _ in 0..reps {
                    let inter = if i == 2 && j == 3 { 1.5 } else { 0.0 };
                    y.push(
                        5.0 + 0.5 * i as f64 - 0.3 * j as f64 + inter + 0.8 * rng.standard_normal(),
                    );
                    a.push(i);
                    b.push(j);
                }
            }
        }
        designs.push((y, a, b));
        // Unbalanced 4×2, large offset (tests cancellation).
        let (mut y, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..4 {
            for j in 0..2 {
                for _ in 0..(1 + (i + 2 * j) % 3 + 1) {
                    y.push(1e6 + 0.01 * i as f64 + 0.02 * j as f64 + 0.01 * rng.standard_normal());
                    a.push(i);
                    b.push(j);
                }
            }
        }
        designs.push((y, a, b));
    }
    out.push("pub const TWOWAY: &[TwoWayCase] = &[".into());
    for (y, a, b) in &designs {
        for (interaction, type1) in [(true, false), (true, true), (false, false), (false, true)] {
            let r = twoway(y, a, b, interaction, type1);
            let ms_r = r.ss[3] / f(r.df[3]);
            let mut fs = [f64::NAN; 3];
            let mut ps = [f64::NAN; 3];
            for i in 0..3 {
                if r.df[i].is_nan() {
                    continue;
                }
                let fv = r.ss[i] / f(r.df[i]) / ms_r;
                fs[i] = fv.to_f64();
                ps[i] = f_sf(fv, r.df[i], r.df[3]).to_f64();
            }
            let usz = |v: &[usize]| format!("&{v:?}");
            out.push(format!(
                "    TwoWayCase {{ y: {}, a: {}, b: {}, interaction: {interaction}, type1: {type1}, ss: [{}], df: [{}], f: [{}], p: [{}] }},",
                arr(y),
                usz(a),
                usz(b),
                r.ss.iter().map(|v| lit(v.to_f64())).collect::<Vec<_>>().join(", "),
                r.df.iter().map(|&v| lit(v)).collect::<Vec<_>>().join(", "),
                fs.iter().map(|&v| lit(v)).collect::<Vec<_>>().join(", "),
                ps.iter().map(|&v| lit(v)).collect::<Vec<_>>().join(", "),
            ));
        }
    }
    out.push("];\n".into());

    // Normality.
    let norm_inputs = vec![
        normal(&mut rng, 20, 0.0, 1.0, None),
        normal(&mut rng, 100, 3.0, 2.0, None),
        expo(&mut rng, 50, 1.0),
        logistic(&mut rng, 300, 0.0, 1.0),
        (1..=25).map(f64::from).collect::<Vec<_>>(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8000.0],
    ];
    out.push("pub const NORMALITY: &[NormCase] = &[".into());
    for x in &norm_inputs {
        let (n, g1, b2) = sk_ku(x);
        let zs = skew_z(n, g1);
        let zk = kurt_z(n, b2);
        let two = |z: F| (ncdf(-z.abs())).mul_2exp(1);
        let om = zs * zs + zk * zk;
        let jb = n / f(6.0) * (g1 * g1 + (b2 - f(3.0)).square() / f(4.0));
        out.push(format!(
            "    NormCase {{ data: {}, skew_z: {}, skew_p: {}, kurt_z: {}, kurt_p: {}, omnibus: {}, omnibus_p: {}, jb: {}, jb_p: {} }},",
            arr(x),
            lit(zs.to_f64()),
            lit(two(zs).to_f64()),
            lit(zk.to_f64()),
            lit(two(zk).to_f64()),
            lit(om.to_f64()),
            lit((-om.mul_2exp(-1)).exp().to_f64()),
            lit(jb.to_f64()),
            lit((-jb.mul_2exp(-1)).exp().to_f64()),
        ));
    }
    out.push("];\n".into());

    // Binomial test.
    let binoms: [(u64, u64, f64); 10] = [
        (3, 15, 0.1),
        (7, 20, 0.5),
        (0, 10, 0.3),
        (10, 10, 0.3),
        (682, 925, 0.75),
        (1, 1000, 0.01),
        (40, 50, 0.5),
        (5, 100, 0.2),
        (12, 30, 1.0 / 3.0),
        (50, 100, 0.5),
    ];
    out.push("pub const BINOM: &[BinomCase] = &[".into());
    for (k, n, prob) in binoms {
        let pm = binom_pmfs(n, prob);
        for alt in ["two-sided", "less", "greater"] {
            let pv = match alt {
                "less" => sum(pm[..=k as usize].iter().copied()),
                "greater" => sum(pm[k as usize..].iter().copied()),
                _ => {
                    let tol = pm[k as usize] * f(1.0 + 1e-7);
                    sum(pm.iter().copied().filter(|&q| q <= tol)).min(F::ONE)
                }
            };
            let alpha = if alt == "two-sided" { 0.025 } else { 0.05 };
            let (kf, nf) = (fu(k), fu(n));
            let lo_exact = if k == 0 || alt == "less" {
                F::ZERO
            } else {
                sp::beta_inc_inv(kf, nf - kf + F::ONE, f(alpha)).unwrap()
            };
            let hi_exact = if k == n || alt == "greater" {
                F::ONE
            } else {
                F::ONE - sp::beta_inc_inv(nf - kf, kf + F::ONE, f(alpha)).unwrap()
            };
            let z = ndtri(F::ONE - f(alpha));
            let ph = kf / nf;
            let q = F::ONE - ph;
            let denom = (nf + z * z).mul_2exp(1);
            let center = (nf * ph * f(2.0) + z * z) / denom;
            let d = z / denom * (f(4.0) * nf * ph * q + z * z).sqrt();
            let dlo_cc = (F::ONE
                + z * (z * z - f(2.0) - F::ONE / nf + f(4.0) * ph * (nf * q + F::ONE)).sqrt())
                / denom;
            let dhi_cc = (F::ONE
                + z * (z * z + f(2.0) - F::ONE / nf + f(4.0) * ph * (nf * q - F::ONE)).sqrt())
                / denom;
            let lo_clip = |v: F| {
                if k == 0 || alt == "less" {
                    0.0
                } else {
                    v.to_f64()
                }
            };
            let hi_clip = |v: F| {
                if k == n || alt == "greater" {
                    1.0
                } else {
                    v.to_f64()
                }
            };
            out.push(format!(
                "    BinomCase {{ k: {k}, n: {n}, prob: {}, alternative: {alt:?}, p: {}, exact: {}, wilson: {}, wilson_cc: {} }},",
                lit(prob),
                lit(pv.to_f64()),
                tup(&[lo_exact.to_f64(), hi_exact.to_f64()]),
                tup(&[lo_clip(center - d), hi_clip(center + d)]),
                tup(&[lo_clip(center - dlo_cc), hi_clip(center + dhi_cc)]),
            ));
        }
    }
    out.push("];\n".into());

    // p-value adjustment (definitions; exact arithmetic then one rounding).
    let psets: Vec<Vec<f64>> = vec![
        vec![0.01, 0.04, 0.03, 0.005],
        vec![
            0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216, 0.222, 0.251,
            0.269, 0.275, 0.34,
        ],
        vec![0.5, 0.5, 0.5],
        vec![1.0, 0.0, 0.2],
    ];
    out.push("pub const ADJUST: &[AdjustCase] = &[".into());
    for ps in &psets {
        let m = ps.len();
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| ps[a].total_cmp(&ps[b]).then(a.cmp(&b)));
        let bonf: Vec<f64> = ps
            .iter()
            .map(|&p| (f(p) * fu(m as u64)).min(F::ONE).to_f64())
            .collect();
        let mut holm = vec![0.0; m];
        let mut run = F::ZERO;
        for (j, &i) in order.iter().enumerate() {
            run = run.max((fu((m - j) as u64) * f(ps[i])).min(F::ONE));
            holm[i] = run.to_f64();
        }
        let step_up = |c: F| {
            let mut o = vec![0.0; m];
            let mut run = F::INFINITY;
            for (j, &i) in order.iter().enumerate().rev() {
                run = run.min(f(ps[i]) * fu(m as u64) / fu(j as u64 + 1) * c);
                o[i] = run.min(F::ONE).to_f64();
            }
            o
        };
        let cby = sum((1..=m).map(|i| F::ONE / fu(i as u64)));
        out.push(format!(
            "    AdjustCase {{ ps: {}, bonferroni: {}, holm: {}, bh: {}, by: {} }},",
            arr(ps),
            arr(&bonf),
            arr(&holm),
            arr(&step_up(F::ONE)),
            arr(&step_up(cby))
        ));
    }
    out.push("];".into());

    println!("{}", out.join("\n"));
}
