//! `tests/reference/hypothesis_more.rs`: the studentized range
//! distribution and Tukey's HSD (with Games–Howell), McNemar's test,
//! Fisher's exact test on r×c tables, and Type III sums of squares for the
//! two-way ANOVA.
//!
//! - The studentized range is the double integral
//!   `∫₀^∞ f_S(s) k∫ φ(z) [Φ(z) − Φ(z − qs)]^{k−1} dz ds` evaluated at 128
//!   bits with nested composite 24-point Gauss–Legendre quadrature (panels
//!   of width 2 in `z` and `1/√ν` in `ln s`); running with `REFINE=1`
//!   halves every panel, and the tables do not change. The upper tail uses
//!   `Φ^{k−1} − D^{k−1} = (Φ − D) Σ Φᵐ D^{k−2−m}` (integer `k`), so it keeps
//!   its relative precision. Quantiles are found by the secant method on
//!   that CDF.
//! - Fisher's r×c test enumerates every table with the observed margins
//!   and sums exact probabilities (`Π rᵢ! Π cⱼ! / (N! Π nᵢⱼ!)`) at 512 bits,
//!   counting tables no more likely than the observed one within a
//!   relative `10⁻⁷`.
//! - Type III sums of squares are differences of residual sums of squares
//!   between least-squares fits with sum-to-zero contrasts.
//! - McNemar sums binomial probabilities exactly.

use ferrostat::bigfloat::special as sp;
use ferrostat::bigfloat::{BigFloat, F128};
use ferrostat::random::Rng;

use crate::hypothesis_extra::{chi2_sf, f_sf, rss};
use crate::mp::{arr, f, fu, lit, sum, F};

type G = F128;

fn g(x: f64) -> G {
    G::from(x)
}

// ---------------------------------------------------------------------------
// Composite Gauss–Legendre quadrature
// ---------------------------------------------------------------------------

/// Order of the Gauss–Legendre rule on each panel.
const ORDER: usize = 24;

/// Nodes and weights of the `ORDER`-point rule on `[-1, 1]`, by Newton's
/// method on the Legendre polynomial at 128 bits.
fn gl_rule() -> Vec<(G, G)> {
    let n = ORDER;
    let mut out = Vec::new();
    for i in 0..n {
        let mut x = g((std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos());
        let mut dp = G::ONE;
        for _ in 0..100 {
            let (mut p0, mut p1) = (G::ONE, x);
            for j in 2..=n {
                let jf = g(j as f64);
                let p2 = ((jf.mul_2exp(1) - G::ONE) * x * p1 - (jf - G::ONE) * p0) / jf;
                p0 = p1;
                p1 = p2;
            }
            dp = g(n as f64) * (x * p1 - p0) / (x * x - G::ONE);
            let dx = p1 / dp;
            x -= dx;
            if dx.abs() < g(1e-36) {
                break;
            }
        }
        out.push((x, G::from(2.0) / ((G::ONE - x * x) * dp * dp)));
    }
    out
}

thread_local! {
    static RULE: Vec<(G, G)> = gl_rule();
}

/// `∫ₐᵇ f` for a vector-valued `f` with panels of width at most `width`.
/// `REFINE` (an environment variable) halves the panels, to check that the
/// results do not move.
fn panels<const N: usize>(mut fun: impl FnMut(G) -> [G; N], a: G, b: G, width: f64) -> [G; N] {
    let refine = std::env::var_os("REFINE").is_some();
    let width = if refine { width / 2.0 } else { width };
    let count = ((b - a).to_f64() / width).ceil().max(1.0) as u64;
    let h = (b - a) / G::from(count);
    let mut acc = [G::ZERO; N];
    RULE.with(|rule| {
        for p in 0..count {
            let lo = a + h * G::from(p);
            let mid = lo + h.mul_2exp(-1);
            let half = h.mul_2exp(-1);
            for &(x, w) in rule {
                let v = fun(mid + half * x);
                for i in 0..N {
                    acc[i] += half * w * v[i];
                }
            }
        }
    });
    acc
}

// ---------------------------------------------------------------------------
// Studentized range
// ---------------------------------------------------------------------------

fn phi(z: G) -> G {
    (-(z * z).mul_2exp(-1)).exp() / G::pi().mul_2exp(1).sqrt()
}

/// Grid spacing of the normal-CDF table.
const STEP: f64 = 1.0 / 16.0;
/// The table covers `|z| <= SPAN`; beyond, the asymptotic series is used.
const SPAN: f64 = 36.0;

/// `Φ` at `z = i·STEP` for `|z| <= SPAN` (from `erfc`, which at 128 bits
/// costs about 100 µs, too slow to call at every node).
fn phi_table() -> Vec<G> {
    let n = (SPAN / STEP) as i64;
    (-n..=n)
        .map(|i| sp::erfc(-g(i as f64 * STEP) / g(2.0).sqrt()).mul_2exp(-1))
        .collect()
}

thread_local! {
    static PHI: Vec<G> = phi_table();
}

/// `Φ(−x)` for large `x` by the asymptotic series
/// `φ(x)/x · Σ (−1)ⁿ (2n − 1)!! / x²ⁿ`, summed to its smallest term.
fn lower_tail_asym(x: G) -> G {
    let x2 = x * x;
    let (mut term, mut total) = (G::ONE, G::ONE);
    for n in 1..200 {
        let next = -term * g((2 * n - 1) as f64) / x2;
        if next.abs() >= term.abs() {
            break;
        }
        term = next;
        total += term;
        if term.abs() < total.abs() * g(1e-40) {
            break;
        }
    }
    phi(x) / x * total
}

/// The standard normal CDF: the nearest table entry and its Taylor series
/// `Φ(z₀ + t) = Φ(z₀) + φ(z₀) Σₙ (−1)ⁿ⁻¹ Heₙ₋₁(z₀) tⁿ / n!`.
fn big_phi(z: G) -> G {
    let zf = z.to_f64();
    if zf < -SPAN {
        return lower_tail_asym(-z);
    }
    if zf > SPAN {
        return G::ONE - lower_tail_asym(z);
    }
    let i = (zf / STEP).round();
    let z0 = g(i * STEP);
    let t = z - z0;
    if t.is_zero() {
        return PHI.with(|tab| tab[(i as i64 + (SPAN / STEP) as i64) as usize]);
    }
    let base = PHI.with(|tab| tab[(i as i64 + (SPAN / STEP) as i64) as usize]);
    let (mut he_prev, mut he) = (G::ZERO, G::ONE); // He₋₁, He₀
    let mut tn = t; // tⁿ/n!
    let mut series = G::ZERO;
    for n in 1..80u32 {
        // Term n uses He_{n−1}.
        let term = if n % 2 == 1 { he * tn } else { -he * tn };
        series += term;
        let m = g(f64::from(n - 1));
        let next = z0 * he - m * he_prev;
        he_prev = he;
        he = next;
        tn = tn * t / g(f64::from(n + 1));
        // Odd Hermite values vanish at 0: bound the next two terms.
        if (tn * (he.abs() + he_prev.abs())).abs() < series.abs() * g(1e-42) {
            break;
        }
    }
    base + phi(z0) * series
}

/// `[P(R ≤ w), P(R > w), density]` for the range of `k` standard normals.
fn range_all(k: u64, w: G) -> [G; 3] {
    let lo = -g(12.0);
    let hi = w + g(12.0);
    let km1 = k - 1;
    let r = panels(
        |z| {
            let a = big_phi(z);
            let b = big_phi(z - w);
            let d = a - b;
            let f = phi(z);
            let p = f * d.powi(km1 as i64);
            // A^{k−1} − D^{k−1} = B Σ_{m=0}^{k−2} A^m D^{k−2−m}
            let mut geo = G::ZERO;
            for m in 0..km1 {
                geo += a.powi(m as i64) * d.powi((km1 - 1 - m) as i64);
            }
            let s = f * b * geo;
            let dens = f * phi(z - w) * d.powi(k as i64 - 2);
            [p, s, dens]
        },
        lo,
        hi,
        2.0,
    );
    let kk = G::from(k);
    [kk * r[0], kk * r[1], kk * (kk - G::ONE) * r[2]]
}

/// `[cdf, sf, pdf]` of the studentized range at `q`.
fn sr_all(q: f64, k: u64, df: f64) -> [G; 3] {
    sr_all_g(g(q), k, df)
}

/// The `q` with `cdf(q) = p`, by the secant method from a starting guess.
fn sr_ppf(p: f64, k: u64, df: f64, guess: f64) -> G {
    let target = g(p);
    let eval = |q: G| sr_all_g(q, k, df)[0] - target;
    let (mut x0, mut x1) = (g(guess * (1.0 - 1e-6)), g(guess * (1.0 + 1e-6)));
    let (mut f0, mut f1) = (eval(x0), eval(x1));
    for _ in 0..30 {
        let x2 = x1 - f1 * (x1 - x0) / (f1 - f0);
        x0 = x1;
        f0 = f1;
        x1 = x2;
        f1 = eval(x1);
        if (x1 - x0).abs() < x1.abs() * g(1e-26) {
            return x1;
        }
    }
    panic!("secant did not converge");
}

/// `[cdf, sf, pdf]` of the studentized range at `q`.
fn sr_all_g(q: G, k: u64, df: f64) -> [G; 3] {
    if df.is_infinite() {
        return range_all(k, q);
    }
    let x = g(df / 2.0);
    let c = g(2.0).ln() + x * x.ln() - sp::ln_gamma(x);
    let lw = |u: G| c + x * (u.mul_2exp(1) - u.mul_2exp(1).exp());
    let peak = lw(G::ZERO);
    let edge = |dir: f64| {
        let mut u = dir * 0.01;
        while lw(g(u)) > peak - g(80.0) {
            u *= 1.5;
        }
        g(u)
    };
    // Panels a fraction of the width 1/√(2ν) of the density of u.
    let width = (1.0 / df.sqrt()).min(0.5);
    panels(
        |u| {
            let wgt = lw(u).exp();
            let s = u.exp();
            let r = range_all(k, q * s);
            [wgt * r[0], wgt * r[1], wgt * s * r[2]]
        },
        edge(-1.0),
        edge(1.0),
        width,
    )
}

fn to512(x: G) -> F {
    BigFloat::<2>::convert::<8>(&x)
}

// ---------------------------------------------------------------------------
// Fisher r×c
// ---------------------------------------------------------------------------

fn fact(n: u64) -> F {
    (1..=n).fold(F::ONE, |a, i| a * fu(i))
}

fn tables(rows: &[u64], cols: &[u64], out: &mut Vec<Vec<u64>>, cur: &mut Vec<u64>) {
    // Fill column by column (column-major in `cur`).
    let r = rows.len();
    let j = cur.len() / r;
    if j + 1 == cols.len() {
        let mut t = cur.clone();
        t.extend_from_slice(rows);
        out.push(t);
        return;
    }
    fn comps(n: u64, caps: &[u64], acc: &mut Vec<u64>, all: &mut Vec<Vec<u64>>) {
        if caps.len() == 1 {
            if n <= caps[0] {
                acc.push(n);
                all.push(acc.clone());
                acc.pop();
            }
            return;
        }
        for v in 0..=n.min(caps[0]) {
            acc.push(v);
            comps(n - v, &caps[1..], acc, all);
            acc.pop();
        }
    }
    let mut cs = Vec::new();
    comps(cols[j], rows, &mut Vec::new(), &mut cs);
    for col in cs {
        let rem: Vec<u64> = rows.iter().zip(&col).map(|(a, b)| a - b).collect();
        let len = cur.len();
        cur.extend_from_slice(&col);
        tables(&rem, cols, out, cur);
        cur.truncate(len);
    }
}

fn fisher_rxc(t: &[u64], c: usize) -> (F, F) {
    let r = t.len() / c;
    let rows: Vec<u64> = (0..r)
        .map(|i| t[i * c..(i + 1) * c].iter().sum())
        .filter(|&s| s > 0)
        .collect();
    let cols: Vec<u64> = (0..c)
        .map(|j| (0..r).map(|i| t[i * c + j]).sum())
        .filter(|&s| s > 0)
        .collect();
    if rows.len() < 2 || cols.len() < 2 {
        return (F::ONE, F::ONE);
    }
    let n: u64 = rows.iter().sum();
    let num = rows.iter().chain(&cols).fold(F::ONE, |a, &v| a * fact(v)) / fact(n);
    let prob = |cells: &[u64]| num / cells.iter().fold(F::ONE, |a, &v| a * fact(v));
    let obs = prob(t);
    let mut all = Vec::new();
    tables(&rows, &cols, &mut all, &mut Vec::new());
    let cut = obs * (F::ONE + f(1e-7));
    let p = sum(all.iter().map(|tb| prob(tb)).filter(|&q| q <= cut));
    (obs, p)
}

// ---------------------------------------------------------------------------
// Type III two-way ANOVA
// ---------------------------------------------------------------------------

/// Sum-to-zero contrast columns of a factor.
fn sum_coded(levels: &[usize]) -> Vec<Vec<F>> {
    let l = levels.iter().max().unwrap() + 1;
    (0..l - 1)
        .map(|k| {
            levels
                .iter()
                .map(|&v| {
                    if v == k {
                        F::ONE
                    } else if v == l - 1 {
                        -F::ONE
                    } else {
                        F::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

/// (A, B, AB, residual) Type III sums of squares and degrees of freedom.
fn type3(y: &[f64], a: &[usize], b: &[usize], interaction: bool) -> ([F; 4], [f64; 4]) {
    let (ca, cb) = (sum_coded(a), sum_coded(b));
    let mut cab = Vec::new();
    if interaction {
        for u in &ca {
            for v in &cb {
                cab.push(u.iter().zip(v).map(|(&p, &q)| p * q).collect::<Vec<F>>());
            }
        }
    }
    let join = |parts: &[&Vec<Vec<F>>]| -> Vec<Vec<F>> {
        parts.iter().flat_map(|p| p.iter().cloned()).collect()
    };
    let full = rss(y, &join(&[&ca, &cb, &cab]));
    let no_a = rss(y, &join(&[&cb, &cab]));
    let no_b = rss(y, &join(&[&ca, &cab]));
    let no_ab = rss(y, &join(&[&ca, &cb]));
    let (la, lb) = (ca.len() + 1, cb.len() + 1);
    let n = y.len();
    if interaction {
        (
            [no_a - full, no_b - full, no_ab - full, full],
            [
                (la - 1) as f64,
                (lb - 1) as f64,
                ((la - 1) * (lb - 1)) as f64,
                (n - la * lb) as f64,
            ],
        )
    } else {
        (
            [no_a - full, no_b - full, F::NAN, full],
            [
                (la - 1) as f64,
                (lb - 1) as f64,
                f64::NAN,
                (n - la - lb + 1) as f64,
            ],
        )
    }
}

// ---------------------------------------------------------------------------
// Output
// ---------------------------------------------------------------------------

/// `f` over `items` on all cores, results in order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut slots: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    let done = std::sync::Mutex::new(&mut slots);
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(item) = items.get(i) else { break };
                let r = f(item);
                done.lock().unwrap()[i] = Some(r);
            });
        }
    });
    slots.into_iter().map(Option::unwrap).collect()
}

/// The table-and-series normal CDF against `erfc` directly.
fn check_big_phi() {
    for &z in &[
        -40.3, -36.01, -20.3, -7.77, -1.03125, -0.4, 0.0, 0.031, 2.5, 9.99, 35.9, 37.5,
    ] {
        let direct = sp::erfc(-g(z) / g(2.0).sqrt()).mul_2exp(-1);
        let fast = big_phi(g(z));
        let rel = ((fast - direct) / direct).abs().to_f64();
        assert!(rel < 1e-33, "big_phi({z}) off by {rel:e}");
    }
}

pub fn run() {
    let mut out: Vec<String> = Vec::new();
    check_big_phi();
    let mut rng = Rng::seed_from_u64(20_261_216);
    out.push("// @generated by `cargo run --release --features bigfloat --example gen_reference -- hypothesis_more`. Do not edit.".into());
    out.push(String::new());
    out.push("#![allow(clippy::all, clippy::unreadable_literal, clippy::excessive_precision, dead_code)]".into());
    out.push(String::new());
    out.push(
        r"/// Studentized range at (q, k, df): CDF, survival function, density.
pub struct SrCase {
    pub q: f64,
    pub k: f64,
    pub df: f64,
    pub cdf: f64,
    pub sf: f64,
    pub pdf: f64,
}

/// Studentized range quantile: `ppf(p) = q`.
pub struct SrPpfCase {
    pub p: f64,
    pub k: f64,
    pub df: f64,
    pub q: f64,
}

/// Tukey HSD on `groups`: per pair (i < j, in order) the mean difference,
/// p-value and 95% simultaneous interval.
pub struct TukeyCase {
    pub groups: &'static [&'static [f64]],
    pub equal_var: bool,
    pub diff: &'static [f64],
    pub p: &'static [f64],
    pub low: &'static [f64],
    pub high: &'static [f64],
}

/// McNemar on a 2×2 table: exact (min count, p), χ² and corrected χ²
/// (statistic, p).
pub struct McNemarCase {
    pub table: [[u64; 2]; 2],
    pub exact: (f64, f64),
    pub chi2: (f64, f64),
    pub chi2_corrected: (f64, f64),
}

/// Fisher's exact test on an r×c table: probability of the table, p-value.
pub struct FisherRxcCase {
    pub table: &'static [u64],
    pub cols: usize,
    pub statistic: f64,
    pub p: f64,
}

/// Two-way ANOVA with Type III sums of squares: (A, B, AB, residual) SS and
/// df, (A, B, AB) F and p (NaN when absent).
pub struct TwoWay3Case {
    pub y: &'static [f64],
    pub a: &'static [usize],
    pub b: &'static [usize],
    pub interaction: bool,
    pub ss: [f64; 4],
    pub df: [f64; 4],
    pub f: [f64; 3],
    pub p: [f64; 3],
}
"
        .into(),
    );

    // Studentized range.
    let inf = f64::INFINITY;
    let sr_points: &[(f64, u64, f64)] = &[
        (3.0, 3, 10.0),
        (0.5, 4, 5.0),
        (8.0, 5, 20.0),
        (20.0, 3, 3.0),
        (3.5, 10, inf),
        (0.2, 3, inf),
        (2.0, 2, 1.0),
        (4.0, 6, 1000.0),
        (4.0, 3, 1e6),
        (1.0, 20, 30.0),
        (6.5, 50, 12.0),
        (12.0, 4, 60.0),
        (25.0, 3, 40.0),
        (3.3, 2, 2.5),
    ];
    out.push("pub const SR: &[SrCase] = &[".into());
    let results = par_map(sr_points, |&(q, k, df)| {
        let t = std::time::Instant::now();
        let r = sr_all(q, k, df);
        eprintln!("sr {q} {k} {df}: {:?}", t.elapsed());
        r
    });
    for (&(q, k, df), r) in sr_points.iter().zip(&results) {
        out.push(format!(
            "    SrCase {{ q: {}, k: {}, df: {}, cdf: {}, sf: {}, pdf: {} }},",
            lit(q),
            lit(k as f64),
            lit(df),
            lit(r[0].to_f64()),
            lit(r[1].to_f64()),
            lit(r[2].to_f64()),
        ));
    }
    out.push("];\n".into());

    let ppf_points: &[(f64, u64, f64)] = &[
        (0.95, 3, 10.0),
        (0.99, 5, 20.0),
        (0.5, 4, inf),
        (0.05, 6, 8.0),
        (0.999, 3, 2.0),
    ];
    out.push("pub const SR_PPF: &[SrPpfCase] = &[".into());
    let results = par_map(ppf_points, |&(p, k, df)| {
        let guess = ferrostat::distributions::StudentizedRange::new(k as f64, df)
            .unwrap()
            .ppf(p);
        let q = sr_ppf(p, k, df, guess);
        eprintln!("ppf {p} {k} {df} done");
        q
    });
    for (&(p, k, df), q) in ppf_points.iter().zip(&results) {
        out.push(format!(
            "    SrPpfCase {{ p: {}, k: {}, df: {}, q: {} }},",
            lit(p),
            lit(k as f64),
            lit(df),
            lit(q.to_f64())
        ));
    }
    out.push("];\n".into());

    // Tukey HSD.
    let normal = |rng: &mut Rng, n: usize, loc: f64, sd: f64| -> Vec<f64> {
        (0..n)
            .map(|_| ((loc + sd * rng.standard_normal()) * 100.0).round() / 100.0)
            .collect()
    };
    let tukey_sets: Vec<(Vec<Vec<f64>>, bool)> = vec![
        (
            vec![
                vec![24.5, 23.5, 26.4, 27.1, 29.9],
                vec![28.4, 34.2, 29.5, 32.2, 30.1],
                vec![26.1, 28.3, 24.3, 26.2, 27.8],
            ],
            true,
        ),
        (
            vec![
                normal(&mut rng, 8, 10.0, 2.0),
                normal(&mut rng, 11, 12.0, 2.0),
                normal(&mut rng, 6, 10.5, 2.0),
                normal(&mut rng, 9, 13.0, 2.0),
            ],
            true,
        ),
        (
            vec![
                normal(&mut rng, 7, 5.0, 1.0),
                normal(&mut rng, 12, 6.5, 3.0),
                normal(&mut rng, 9, 5.2, 0.5),
            ],
            false,
        ),
    ];
    out.push("pub const TUKEY: &[TukeyCase] = &[".into());
    // Per pair: (set, difference, standard error, df, statistic).
    let mut pairs: Vec<(usize, F, F, f64, F)> = Vec::new();
    for (c, (gs, equal_var)) in tukey_sets.iter().enumerate() {
        let k = gs.len();
        let ns: Vec<F> = gs.iter().map(|g| fu(g.len() as u64)).collect();
        let means: Vec<F> = gs.iter().map(|g| crate::mp::mean(g)).collect();
        let ssds: Vec<F> = gs.iter().map(|g| crate::mp::ssd(g)).collect();
        let vars: Vec<F> = ssds
            .iter()
            .zip(&ns)
            .map(|(&s, &n)| s / (n - F::ONE))
            .collect();
        let total: u64 = gs.iter().map(|g| g.len() as u64).sum();
        let df_pool = (total - k as u64) as f64;
        let mse = sum(ssds.iter().copied()) / f(df_pool);
        for i in 0..k {
            for j in i + 1..k {
                let d = means[i] - means[j];
                let (se, df) = if *equal_var {
                    (
                        (mse * (F::ONE / ns[i] + F::ONE / ns[j]))
                            .mul_2exp(-1)
                            .sqrt(),
                        df_pool,
                    )
                } else {
                    // The Welch df enters the distribution as an f64, as in
                    // the library.
                    let (a, b) = (vars[i] / ns[i], vars[j] / ns[j]);
                    let df = (a + b).square()
                        / (a.square() / (ns[i] - F::ONE) + b.square() / (ns[j] - F::ONE));
                    ((a + b).mul_2exp(-1).sqrt(), df.to_f64())
                };
                pairs.push((c, d, se, df, d.abs() / se));
            }
        }
    }
    // p-values and 95% critical values, in parallel.
    let mut keys: Vec<(u64, f64)> = Vec::new();
    for &(c, _, _, df, _) in &pairs {
        let key = (tukey_sets[c].0.len() as u64, df);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    let jobs: Vec<(u64, f64, G, bool)> = pairs
        .iter()
        .map(|&(c, _, _, df, stat)| (tukey_sets[c].0.len() as u64, df, stat.convert::<2>(), true))
        .chain(keys.iter().map(|&(k, df)| (k, df, G::ZERO, false)))
        .collect();
    let results = par_map(&jobs, |&(k, df, stat, is_p)| {
        if is_p {
            to512(sr_all_g(stat, k, df)[1])
        } else {
            let guess = ferrostat::distributions::StudentizedRange::new(k as f64, df)
                .unwrap()
                .ppf(0.95);
            to512(sr_ppf(0.95, k, df, guess))
        }
    });
    let (pvals, crit_of_key) = results.split_at(pairs.len());
    let crits: Vec<F> = pairs
        .iter()
        .map(|&(c, _, _, df, _)| {
            let key = (tukey_sets[c].0.len() as u64, df);
            crit_of_key[keys.iter().position(|&x| x == key).unwrap()]
        })
        .collect();
    for (c, (gs, equal_var)) in tukey_sets.iter().enumerate() {
        let (mut diff, mut ps, mut lows, mut highs) = (vec![], vec![], vec![], vec![]);
        for (idx, &(_, d, se, _, _)) in pairs.iter().enumerate().filter(|(_, p)| p.0 == c) {
            diff.push(d.to_f64());
            ps.push(pvals[idx].to_f64());
            lows.push((d - crits[idx] * se).to_f64());
            highs.push((d + crits[idx] * se).to_f64());
        }
        let groups = format!(
            "&[{}]",
            gs.iter().map(|g| arr(g)).collect::<Vec<_>>().join(", ")
        );
        out.push(format!(
            "    TukeyCase {{ groups: {groups}, equal_var: {equal_var}, diff: {}, p: {}, low: {}, high: {} }},",
            arr(&diff),
            arr(&ps),
            arr(&lows),
            arr(&highs)
        ));
    }
    out.push("];\n".into());

    // McNemar.
    let mc_tables: &[[[u64; 2]; 2]] = &[
        [[794, 86], [150, 570]],
        [[10, 3], [9, 12]],
        [[5, 0], [0, 7]],
        [[20, 7], [7, 30]],
        [[0, 1], [0, 0]],
        [[100, 40], [12, 300]],
        [[1, 25], [2, 3]],
    ];
    out.push("pub const MCNEMAR: &[McNemarCase] = &[".into());
    for t in mc_tables {
        let (b, c) = (t[0][1], t[1][0]);
        let n = b + c;
        let m = b.min(c);
        let exact_p = if n == 0 {
            F::ONE
        } else {
            let tail = sum((0..=m).map(|i| fact(n) / (fact(i) * fact(n - i))));
            (tail.mul_2exp(1) / F::from(2.0).powi(n as i64)).min(F::ONE)
        };
        let chi = |corr: bool| -> (f64, f64) {
            if n == 0 {
                return (f64::NAN, f64::NAN);
            }
            let d = b.abs_diff(c);
            let dd = if corr && d > 0 { d - 1 } else { d };
            let s = fu(dd * dd) / fu(n);
            (s.to_f64(), chi2_sf(s, 1.0).to_f64())
        };
        let (c0, c1) = (chi(false), chi(true));
        out.push(format!(
            "    McNemarCase {{ table: {t:?}, exact: ({}, {}), chi2: ({}, {}), chi2_corrected: ({}, {}) }},",
            lit(m as f64),
            lit(exact_p.to_f64()),
            lit(c0.0),
            lit(c0.1),
            lit(c1.0),
            lit(c1.1),
        ));
    }
    out.push("];\n".into());

    // Fisher r×c.
    let fx_tables: Vec<(Vec<u64>, usize)> = vec![
        (vec![3, 1, 0, 1, 2, 4, 0, 3, 2], 3),
        (vec![1, 2, 3, 4], 2),
        (vec![10, 2, 3, 15, 4, 1, 0, 7, 8, 3, 5, 6], 4),
        (vec![0, 0, 5, 0, 3, 4, 0, 0, 2, 9, 0, 0], 3),
        (vec![2, 0, 0, 2], 2),
        (vec![1, 1, 1, 1, 1, 1, 1, 1, 1], 3),
        (vec![5, 0, 0, 0, 5, 0, 0, 0, 5], 3),
        (vec![4, 1, 2, 0, 3, 1, 2, 2, 0, 1, 4, 3], 3),
        (vec![7], 1),
        (vec![0, 0, 0, 0], 2),
        (vec![3, 4, 5], 3),
    ];
    out.push("pub const FISHER_RXC: &[FisherRxcCase] = &[".into());
    for (t, c) in &fx_tables {
        let (s, p) = fisher_rxc(t, *c);
        out.push(format!(
            "    FisherRxcCase {{ table: &{t:?}, cols: {c}, statistic: {}, p: {} }},",
            lit(s.to_f64()),
            lit(p.to_f64())
        ));
    }
    out.push("];\n".into());

    // Type III two-way ANOVA.
    let mut designs: Vec<(Vec<f64>, Vec<usize>, Vec<usize>)> = Vec::new();
    {
        // Unbalanced 2×3.
        let (mut y, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..2 {
            for j in 0..3 {
                for _ in 0..(2 + (i + 2 * j) % 3) {
                    y.push(4.0 + i as f64 + 0.6 * j as f64 + rng.standard_normal());
                    a.push(i);
                    b.push(j);
                }
            }
        }
        designs.push((y, a, b));
        // Unbalanced 3×4 with an interaction.
        let (mut y, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..3 {
            for j in 0..4 {
                for _ in 0..(1 + (i * 3 + j * 5) % 4) {
                    let inter = if i == 1 && j == 2 { 2.0 } else { 0.0 };
                    y.push(
                        5.0 - 0.4 * i as f64 + 0.3 * j as f64 + inter + 0.9 * rng.standard_normal(),
                    );
                    a.push(i);
                    b.push(j);
                }
            }
        }
        designs.push((y, a, b));
        // Unbalanced 4×2 around 1e6.
        let (mut y, mut a, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..4 {
            for j in 0..2 {
                for _ in 0..(2 + (2 * i + j) % 3) {
                    y.push(1e6 + 0.01 * i as f64 - 0.02 * j as f64 + 0.01 * rng.standard_normal());
                    a.push(i);
                    b.push(j);
                }
            }
        }
        designs.push((y, a, b));
    }
    out.push("pub const TWOWAY3: &[TwoWay3Case] = &[".into());
    for (y, a, b) in &designs {
        for interaction in [true, false] {
            let (ss, df) = type3(y, a, b, interaction);
            let ms_r = ss[3] / f(df[3]);
            let mut fs = [f64::NAN; 3];
            let mut ps = [f64::NAN; 3];
            for i in 0..3 {
                if df[i].is_nan() {
                    continue;
                }
                let fv = ss[i] / f(df[i]) / ms_r;
                fs[i] = fv.to_f64();
                ps[i] = f_sf(fv, df[i], df[3]).to_f64();
            }
            let usz = |v: &[usize]| format!("&{v:?}");
            out.push(format!(
                "    TwoWay3Case {{ y: {}, a: {}, b: {}, interaction: {interaction}, ss: [{}], df: [{}], f: [{}], p: [{}] }},",
                arr(y),
                usz(a),
                usz(b),
                ss.iter().map(|v| lit(v.to_f64())).collect::<Vec<_>>().join(", "),
                df.iter().map(|&v| lit(v)).collect::<Vec<_>>().join(", "),
                fs.iter().map(|&v| lit(v)).collect::<Vec<_>>().join(", "),
                ps.iter().map(|&v| lit(v)).collect::<Vec<_>>().join(", "),
            ));
        }
    }
    out.push("];".into());

    println!("{}", out.join("\n"));
}
