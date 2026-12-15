//! Reference values for the hypothesis tests, following SciPy's
//! definitions (`ttest_*`, `f_oneway`, `chisquare`, `chi2_contingency`,
//! `mannwhitneyu`, `wilcoxon`, `ks_1samp`, `ks_2samp`, `shapiro`) and its
//! rules for choosing an exact or an asymptotic p-value.
//!
//! Everything a test computes from the data is done at 512 bits: means,
//! sums of squares, ranks, the Kolmogorov–Smirnov statistics. Exact null
//! distributions are counted exactly (Mann–Whitney, signed ranks, lattice
//! paths) or evaluated from their exact formulas (Birnbaum–Tingey, Durbin's
//! matrix, Ruben–Gambino). Where SciPy's p-value is itself an asymptotic
//! formula (the normal approximations, the Kolmogorov limit, Pelz–Good,
//! Royston's Shapiro–Wilk approximation), that formula is the definition
//! and it is evaluated at 512 bits.

use crate::hyp_inputs::ALL;
use crate::mp::{f, fu, lit, ncdf, F};
use ferrostat::bigfloat::special as sp;

fn data(name: &str) -> &'static [f64] {
    ALL.iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| *v)
        .unwrap_or_else(|| panic!("no dataset {name}"))
}

fn arr(xs: &[f64]) -> String {
    format!(
        "&[{}]",
        xs.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(", ")
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Alt {
    Two,
    Less,
    Greater,
}

impl Alt {
    const ALL: [Alt; 3] = [Alt::Two, Alt::Less, Alt::Greater];
    fn rs(self) -> &'static str {
        match self {
            Alt::Two => "Alternative::TwoSided",
            Alt::Less => "Alternative::Less",
            Alt::Greater => "Alternative::Greater",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Meth {
    Auto,
    Exact,
    Asymp,
}

impl Meth {
    fn rs(self) -> &'static str {
        match self {
            Meth::Auto => "Method::Auto",
            Meth::Exact => "Method::Exact",
            Meth::Asymp => "Method::Asymptotic",
        }
    }
}

/// `ferrostat::hypothesis::EXACT_WORK_MAX`: exact computations that would
/// take more steps fall back to the asymptotic ones.
const EXACT_WORK_MAX: u64 = 1 << 26;

fn half() -> F {
    F::ONE.mul_2exp(-1)
}

fn clamp01(p: F) -> F {
    p.max(F::ZERO).min(F::ONE)
}

/// SciPy's `_get_pvalue` for a symmetric null distribution.
fn symmetric_p(stat: F, alt: Alt, sf: impl Fn(F) -> F) -> F {
    clamp01(match alt {
        Alt::Less => sf(-stat),
        Alt::Greater => sf(stat),
        Alt::Two => sf(stat.abs()).mul_2exp(1),
    })
}

fn norm_sf(z: F) -> F {
    ncdf(-z)
}

/// Student t upper tail.
fn t_sf(t: F, df: F) -> F {
    if t.is_infinite() {
        return if t > F::ZERO { F::ZERO } else { F::ONE };
    }
    let x = df / (df + t * t);
    let tail = sp::beta_inc(df * half(), half(), x).unwrap() * half();
    if t >= F::ZERO {
        tail
    } else {
        F::ONE - tail
    }
}

/// Student t inverse upper tail, for `q <= 1/2`.
fn t_isf(q: F, df: F) -> F {
    assert!(q <= half());
    if q == half() {
        return F::ZERO;
    }
    let x = sp::beta_inc_inv(df * half(), half(), q.mul_2exp(1)).unwrap();
    (df * (F::ONE - x) / x).sqrt()
}

fn chi2_sf(x: F, df: F) -> F {
    sp::gamma_q(df * half(), x * half()).unwrap()
}

fn f_sf(x: F, d1: F, d2: F) -> F {
    sp::beta_inc(d2 * half(), d1 * half(), d2 / (d2 + d1 * x)).unwrap()
}

fn mean_ssd(xs: &[f64]) -> (F, F) {
    let n = fu(xs.len() as u64);
    let m = xs.iter().map(|&v| f(v)).sum::<F>() / n;
    let ss = xs.iter().map(|&v| (f(v) - m).square()).sum::<F>();
    (m, ss)
}

// ------------------------------------------------------------------ t-tests

struct TRes {
    t: F,
    p: F,
    df: F,
    est: F,
    se: F,
}

fn t_finish(est: F, null: F, se: F, df: F, alt: Alt) -> TRes {
    let t = (est - null) / se;
    TRes {
        t,
        p: symmetric_p(t, alt, |v| t_sf(v, df)),
        df,
        est,
        se,
    }
}

fn t_ci(r: &TRes, alt: Alt, conf: f64) -> (f64, f64) {
    match alt {
        Alt::Two => {
            let q = t_isf(f((1.0 - conf) / 2.0), r.df) * r.se;
            ((r.est - q).to_f64(), (r.est + q).to_f64())
        }
        Alt::Less => (
            f64::NEG_INFINITY,
            (r.est + t_isf(f(1.0 - conf), r.df) * r.se).to_f64(),
        ),
        Alt::Greater => (
            (r.est - t_isf(f(1.0 - conf), r.df) * r.se).to_f64(),
            f64::INFINITY,
        ),
    }
}

fn ttests(w: &mut Vec<String>) {
    w.push("pub const TTESTS: &[TCase] = &[".into());
    let mut case =
        |kind: &str, a: &str, b: Option<&str>, mu: f64, equal: bool, alt: Alt, r: TRes| {
            let (c95, c80) = (t_ci(&r, alt, 0.95), t_ci(&r, alt, 0.80));
            w.push(format!(
                "TCase {{ kind: \"{kind}\", a: {a}, b: {}, popmean: {}, variances: {}, alt: {}, \
             statistic: {}, p: {}, df: {}, ci95: ({}, {}), ci80: ({}, {}) }},",
                b.unwrap_or("&[]"),
                lit(mu),
                if equal {
                    "Variances::Equal"
                } else {
                    "Variances::Unequal"
                },
                alt.rs(),
                lit(r.t.to_f64()),
                lit(r.p.to_f64()),
                lit(r.df.to_f64()),
                lit(c95.0),
                lit(c95.1),
                lit(c80.0),
                lit(c80.1),
            ));
        };
    for alt in Alt::ALL {
        for (a, mu) in [
            ("D3", 0.0),
            ("D10", 1.0),
            ("D25", 0.0),
            ("E40", 2.5),
            ("D200", 0.1),
        ] {
            let x = data(a);
            let n = fu(x.len() as u64);
            let (m, ss) = mean_ssd(x);
            let se = (ss / (n - F::ONE) / n).sqrt();
            case(
                "1samp",
                a,
                None,
                mu,
                true,
                alt,
                t_finish(m, f(mu), se, n - F::ONE, alt),
            );
        }
        for (a, b) in [("D8", "D10"), ("D25", "E40"), ("D3", "U7"), ("D60", "N70")] {
            for equal in [true, false] {
                let (xa, xb) = (data(a), data(b));
                let (na, nb) = (fu(xa.len() as u64), fu(xb.len() as u64));
                let ((ma, ssa), (mb, ssb)) = (mean_ssd(xa), mean_ssd(xb));
                let (se, df) = if equal {
                    let df = na + nb - F::from(2.0);
                    (((ssa + ssb) / df * (F::ONE / na + F::ONE / nb)).sqrt(), df)
                } else {
                    let va = ssa / (na - F::ONE) / na;
                    let vb = ssb / (nb - F::ONE) / nb;
                    let s = va + vb;
                    let df = s * s / (va * va / (na - F::ONE) + vb * vb / (nb - F::ONE));
                    (s.sqrt(), df)
                };
                case(
                    "ind",
                    a,
                    Some(b),
                    0.0,
                    equal,
                    alt,
                    t_finish(ma - mb, F::ZERO, se, df, alt),
                );
            }
        }
        for (a, b) in [("W20", "WT20"), ("D60", "WT60")] {
            // The differences are formed in f64, as SciPy and ferrostat do.
            let d: Vec<f64> = data(a).iter().zip(data(b)).map(|(x, y)| x - y).collect();
            let n = fu(d.len() as u64);
            let (m, ss) = mean_ssd(&d);
            let se = (ss / (n - F::ONE) / n).sqrt();
            case(
                "rel",
                a,
                Some(b),
                0.0,
                true,
                alt,
                t_finish(m, F::ZERO, se, n - F::ONE, alt),
            );
        }
    }
    w.push("];".into());
}

// -------------------------------------------------------------------- ANOVA

fn anova(w: &mut Vec<String>) {
    w.push("pub const ANOVA: &[AnovaCase] = &[".into());
    let sets: [&[&str]; 4] = [
        &["D8", "D10"],
        &["D3", "U7", "U9"],
        &["D25", "E40", "T30", "N70"],
        &["E12", "S12", "U9", "D10", "W20"],
    ];
    for gs in sets {
        let groups: Vec<&[f64]> = gs.iter().map(|g| data(g)).collect();
        let k = groups.len() as u64;
        let n: u64 = groups.iter().map(|g| g.len() as u64).sum();
        let all: Vec<f64> = groups.iter().flat_map(|g| g.iter().copied()).collect();
        let (grand, _) = mean_ssd(&all);
        let (mut ssb, mut ssw) = (F::ZERO, F::ZERO);
        for g in &groups {
            let (m, ss) = mean_ssd(g);
            ssb += fu(g.len() as u64) * (m - grand).square();
            ssw += ss;
        }
        let (d1, d2) = (fu(k - 1), fu(n - k));
        let stat = (ssb / d1) / (ssw / d2);
        w.push(format!(
            "AnovaCase {{ groups: &[{}], statistic: {}, p: {}, df: ({}, {}) }},",
            gs.join(", "),
            lit(stat.to_f64()),
            lit(f_sf(stat, d1, d2).to_f64()),
            lit(d1.to_f64()),
            lit(d2.to_f64()),
        ));
    }
    w.push("];".into());
}

// --------------------------------------------------------------- chi-square

fn chisquare(w: &mut Vec<String>) {
    w.push("pub const CHISQUARE: &[ChiCase] = &[".into());
    type Chi = (&'static [f64], Option<&'static [f64]>, usize);
    let cases: [Chi; 6] = [
        (&[16.0, 18.0, 16.0, 14.0, 12.0, 12.0], None, 0),
        (
            &[16.0, 18.0, 16.0, 14.0, 12.0, 12.0],
            Some(&[16.0, 16.0, 16.0, 16.0, 16.0, 8.0]),
            0,
        ),
        (
            &[16.0, 18.0, 16.0, 14.0, 12.0, 12.0],
            Some(&[16.0, 16.0, 16.0, 16.0, 16.0, 8.0]),
            2,
        ),
        (&[3.0, 0.0, 9.0, 1.0, 2.0, 7.0, 1.0, 1.0], None, 1),
        (&[1000.0, 1100.0, 950.0, 990.0, 960.0], None, 0),
        (&[10.5, 20.25, 30.0], Some(&[20.25, 20.25, 20.25]), 0),
    ];
    for (o, e, ddof) in cases {
        let k = o.len() as u64;
        let exp: Vec<F> = match e {
            Some(e) => e.iter().map(|&v| f(v)).collect(),
            None => {
                let m = o.iter().map(|&v| f(v)).sum::<F>() / fu(k);
                vec![m; o.len()]
            }
        };
        let stat = o
            .iter()
            .zip(&exp)
            .map(|(&ov, &ev)| (f(ov) - ev).square() / ev)
            .sum::<F>();
        let df = fu(k - 1 - ddof as u64);
        w.push(format!(
            "ChiCase {{ obs: {}, exp: {}, ddof: {ddof}, statistic: {}, p: {}, df: {} }},",
            arr(o),
            e.map_or("None".into(), |e| format!("Some({})", arr(e))),
            lit(stat.to_f64()),
            lit(chi2_sf(stat, df).to_f64()),
            lit(df.to_f64()),
        ));
    }
    w.push("];".into());
}

fn contingency(w: &mut Vec<String>) {
    w.push("pub const CONTINGENCY: &[ContCase] = &[".into());
    let tables: [&[&[f64]]; 6] = [
        &[&[10.0, 10.0, 20.0], &[20.0, 20.0, 20.0]],
        &[&[12.0, 5.0], &[7.0, 7.0]],
        &[&[3.0, 30.0], &[25.0, 2.0]],
        &[&[100.0, 2.0], &[3.0, 1.0]],
        &[
            &[5.0, 9.0, 13.0, 2.0],
            &[8.0, 12.0, 4.0, 7.0],
            &[6.0, 6.0, 6.0, 6.0],
        ],
        &[&[1.0, 2.0, 3.0, 4.0, 5.0]],
    ];
    for t in tables {
        let (r, c) = (t.len(), t[0].len());
        let flat: Vec<f64> = t.iter().flat_map(|row| row.iter().copied()).collect();
        let total = flat.iter().map(|&v| f(v)).sum::<F>();
        let rows: Vec<F> = t
            .iter()
            .map(|row| row.iter().map(|&v| f(v)).sum())
            .collect();
        let cols: Vec<F> = (0..c)
            .map(|j| t.iter().map(|row| f(row[j])).sum())
            .collect();
        let expected: Vec<F> = (0..r)
            .flat_map(|i| (0..c).map(move |j| (i, j)))
            .map(|(i, j)| rows[i] * cols[j] / total)
            .collect();
        let dof = (r - 1) * (c - 1);
        for corr in [true, false] {
            let yates = corr && dof == 1;
            let mut stat = F::ZERO;
            for (&o, &e) in flat.iter().zip(&expected) {
                let mut d = f(o) - e;
                if yates {
                    let mag = (d.abs() - half()).max(F::ZERO);
                    d = if d < F::ZERO { -mag } else { mag };
                }
                stat += d * d / e;
            }
            let (stat, p) = if dof == 0 {
                (F::ZERO, F::ONE)
            } else {
                (stat, chi2_sf(stat, fu(dof as u64)))
            };
            let exp: Vec<f64> = expected.iter().map(F::to_f64).collect();
            w.push(format!(
                "ContCase {{ rows: {r}, cols: {c}, table: {}, correction: {corr}, statistic: {}, \
                 p: {}, df: {}, expected: {} }},",
                arr(&flat),
                lit(stat.to_f64()),
                lit(p.to_f64()),
                lit(dof as f64),
                arr(&exp),
            ));
        }
    }
    w.push("];".into());
}

// ----------------------------------------------------------- Mann–Whitney U

/// Rank sum of `x` within `x ∪ y` (midranks) and the tie term `Σ t³ − t`.
fn rank_sum(x: &[f64], y: &[f64]) -> (F, F) {
    let mut all: Vec<(f64, bool)> = x
        .iter()
        .map(|&v| (v, true))
        .chain(y.iter().map(|&v| (v, false)))
        .collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut r1, mut ties) = (F::ZERO, F::ZERO);
    let mut start = 0u64;
    for g in all.chunk_by(|a, b| a.0 == b.0) {
        let t = g.len() as u64;
        let cx = g.iter().filter(|e| e.1).count() as u64;
        // Average 1-based rank of the group: start + (t + 1)/2.
        r1 += fu(cx) * (fu(start) + fu(t + 1) * half());
        ties += fu(t * t * t - t);
        start += t;
    }
    (r1, ties)
}

/// `P(U >= k)` for samples of sizes `m` and `n`, by exact counting.
fn mwu_sf(k: u64, m: usize, n: usize) -> F {
    let total = m * n;
    // c[j][u]: arrangements of i x's and j y's with U = u (rolling in i).
    let mut c = vec![vec![0u128; total + 1]; n + 1];
    for row in c.iter_mut() {
        row[0] = 1;
    }
    for _ in 1..=m {
        let mut next = vec![vec![0u128; total + 1]; n + 1];
        next[0][0] = 1;
        for j in 1..=n {
            for u in 0..=total {
                let from_x = if u >= j { c[j][u - j] } else { 0 };
                next[j][u] = from_x.checked_add(next[j - 1][u]).unwrap();
            }
        }
        c = next;
    }
    let all: u128 = c[n].iter().sum();
    let tail: u128 = c[n].iter().skip(k as usize).sum();
    F::from_u128(tail) / F::from_u128(all)
}

fn mwu(w: &mut Vec<String>) {
    w.push("pub const MWU: &[MwuCase] = &[".into());
    let mut case = |x: &str, y: &str, alt: Alt, meth: Meth| {
        let (xs, ys) = (data(x), data(y));
        let (n1, n2) = (xs.len(), ys.len());
        let (r1, tie) = rank_sum(xs, ys);
        let (f1, f2) = (fu(n1 as u64), fu(n2 as u64));
        let u1 = r1 - f1 * (f1 + F::ONE) * half();
        let u2 = f1 * f2 - u1;
        let mut used = match meth {
            Meth::Auto if (n1 > 8 && n2 > 8) || tie > F::ZERO => Meth::Asymp,
            Meth::Auto => Meth::Exact,
            m => m,
        };
        let (u, factor) = match alt {
            Alt::Greater => (u1, 1u64),
            Alt::Less => (u2, 1),
            Alt::Two => (u1.max(u2), 2),
        };
        let k = u.max(F::ZERO).floor().to_f64() as u64;
        let total = (n1 * n2) as u64;
        let work = (n1.min(n2) as u64) * (k.min(total.saturating_sub(k)) + 1);
        if used == Meth::Exact && work > EXACT_WORK_MAX {
            used = Meth::Asymp;
        }
        let p = if used == Meth::Exact {
            clamp01(if k == 0 { F::ONE } else { mwu_sf(k, n1, n2) } * fu(factor))
        } else {
            let n = f1 + f2;
            let mu = f1 * f2 * half();
            let s = (f1 * f2 / F::from(12.0) * ((n + F::ONE) - tie / (n * (n - F::ONE)))).sqrt();
            let num = u1 - mu;
            let sign = match alt {
                Alt::Greater => F::ONE,
                Alt::Less => -F::ONE,
                Alt::Two if num > F::ZERO => F::ONE,
                Alt::Two if num < F::ZERO => -F::ONE,
                Alt::Two => F::ZERO,
            };
            symmetric_p((num - half() * sign) / s, alt, norm_sf)
        };
        w.push(format!(
            "MwuCase {{ x: {x}, y: {y}, alt: {}, method: {}, statistic: {}, p: {} }},",
            alt.rs(),
            meth.rs(),
            lit(u1.to_f64()),
            lit(p.to_f64()),
        ));
    };
    for (x, y) in [
        ("U7", "U9"),
        ("D3", "D25"),
        ("U9", "D10"),
        ("T15", "T30"),
        ("U7", "D200"),
        ("D8", "E40"),
    ] {
        for alt in Alt::ALL {
            for meth in [Meth::Auto, Meth::Exact, Meth::Asymp] {
                if meth == Meth::Exact && x == "T15" {
                    continue; // SciPy's exact ignores ties.
                }
                case(x, y, alt, meth);
            }
        }
    }
    // Larger forced-exact cases stress the truncated generating function.
    for (x, y) in [("U30", "U50"), ("W40", "D60"), ("U50", "N70")] {
        for alt in Alt::ALL {
            case(x, y, alt, Meth::Exact);
        }
    }
    w.push("];".into());
}

// --------------------------------------------------------- Wilcoxon signed

fn wilcoxon(w: &mut Vec<String>) {
    w.push("pub const WILCOXON: &[WilcoxonCase] = &[".into());
    let cases: [(&str, Option<&str>, &[Meth]); 9] = [
        ("W20", None, &[Meth::Auto, Meth::Exact, Meth::Asymp]),
        ("W40", None, &[Meth::Auto, Meth::Exact, Meth::Asymp]),
        ("W80", None, &[Meth::Auto, Meth::Exact, Meth::Asymp]),
        ("WZ", None, &[Meth::Auto, Meth::Asymp]),
        ("WT", None, &[Meth::Auto, Meth::Asymp]),
        ("WT20", None, &[Meth::Auto, Meth::Asymp]),
        ("WT60", None, &[Meth::Auto]),
        ("D25", Some("E40"), &[Meth::Auto, Meth::Exact, Meth::Asymp]),
        ("D10", Some("U30"), &[Meth::Auto, Meth::Exact]),
    ];
    for (x, y, meths) in cases {
        let xs = data(x);
        let d: Vec<f64> = match y {
            None => xs.to_vec(),
            Some(y) => xs.iter().zip(data(y)).map(|(a, b)| a - b).collect(),
        };
        let len = d.len();
        let mut nz: Vec<f64> = d.iter().copied().filter(|&v| v != 0.0).collect();
        let zeros = len - nz.len();
        nz.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        let n = nz.len();
        let (mut twice_plus, mut tie) = (0u64, 0u64);
        let mut twice_ranks = Vec::with_capacity(n);
        let mut start = 0u64;
        for g in nz.chunk_by(|a, b| a.abs() == b.abs()) {
            let t = g.len() as u64;
            let twice_avg = 2 * start + t + 1;
            let pos = g.iter().filter(|&&v| v > 0.0).count() as u64;
            twice_plus += pos * twice_avg;
            tie += t * t * t - t;
            twice_ranks.extend(std::iter::repeat_n(twice_avg, g.len()));
            start += t;
        }
        let r_plus = fu(twice_plus) * half();
        let nf = fu(n as u64);
        let total = nf * (nf + F::ONE) * half();
        for alt in Alt::ALL {
            for &meth in meths {
                let statistic = if alt == Alt::Two {
                    r_plus.min(total - r_plus)
                } else {
                    r_plus
                };
                enum How {
                    Exact,
                    Enumerate,
                    Normal,
                }
                let nu = n as u64;
                let how = match meth {
                    Meth::Asymp => How::Normal,
                    Meth::Exact if nu * (nu * (nu + 1) / 4 + 1) > EXACT_WORK_MAX => How::Normal,
                    Meth::Exact => How::Exact,
                    Meth::Auto if len > 50 => How::Normal,
                    Meth::Auto if tie == 0 && zeros == 0 => How::Exact,
                    Meth::Auto if len <= 13 => How::Enumerate,
                    Meth::Auto => How::Normal,
                };
                // Distribution of the doubled T⁺ over all 2ⁿ sign patterns.
                let tails = |ranks: &[u64]| -> (F, F) {
                    let max: u64 = ranks.iter().sum();
                    let mut dist = vec![0u128; max as usize + 1];
                    dist[0] = 1;
                    for &r in ranks {
                        for s in (0..dist.len() - r as usize).rev() {
                            let v = dist[s];
                            dist[s + r as usize] += v;
                        }
                    }
                    let all: u128 = dist.iter().sum();
                    let t = twice_plus as usize;
                    let le: u128 = dist.iter().take(t + 1).sum();
                    let ge: u128 = dist.iter().skip(t).sum();
                    (
                        F::from_u128(le) / F::from_u128(all),
                        F::from_u128(ge) / F::from_u128(all),
                    )
                };
                let p = match how {
                    How::Exact => {
                        // Untied ranks 1..n (doubled 2..2n); for half-integer
                        // T⁺ (ties) use P(T <= ⌈T⁺⌉) and P(T >= ⌊T⁺⌋).
                        let ranks: Vec<u64> = (1..=nu).map(|r| 2 * r).collect();
                        let max: u64 = ranks.iter().sum();
                        let mut dist = vec![0u128; max as usize + 1];
                        dist[0] = 1;
                        for &r in &ranks {
                            for s in (0..dist.len() - r as usize).rev() {
                                let v = dist[s];
                                dist[s + r as usize] += v;
                            }
                        }
                        let all: u128 = dist.iter().sum();
                        let hi = 2 * r_plus.to_f64().ceil() as usize;
                        let lo = 2 * r_plus.to_f64().floor() as usize;
                        let le: u128 = dist.iter().take(hi + 1).sum();
                        let ge: u128 = dist.iter().skip(lo).sum();
                        let (le, ge) = (
                            F::from_u128(le) / F::from_u128(all),
                            F::from_u128(ge) / F::from_u128(all),
                        );
                        clamp01(match alt {
                            Alt::Less => le,
                            Alt::Greater => ge,
                            Alt::Two => le.min(ge).mul_2exp(1),
                        })
                    }
                    How::Enumerate => {
                        let (le, ge) = tails(&twice_ranks);
                        clamp01(match alt {
                            Alt::Less => le,
                            Alt::Greater => ge,
                            Alt::Two => le.min(ge).mul_2exp(1),
                        })
                    }
                    How::Normal => {
                        let mn = nf * (nf + F::ONE) * F::from(0.25);
                        let se = ((nf * (nf + F::ONE) * (nf.mul_2exp(1) + F::ONE)
                            - fu(tie) * half())
                            / F::from(24.0))
                        .sqrt();
                        symmetric_p((r_plus - mn) / se, alt, norm_sf)
                    }
                };
                let ys = y.map_or("None".into(), |y| format!("Some({y}.split_at({len}).0)"));
                w.push(format!(
                    "WilcoxonCase {{ x: {x}, y: {ys}, alt: {}, method: {}, statistic: {}, p: {} }},",
                    alt.rs(),
                    meth.rs(),
                    lit(statistic.to_f64()),
                    lit(p.to_f64()),
                ));
            }
        }
    }
    w.push("];".into());
}

// ------------------------------------------------- Kolmogorov–Smirnov nulls

/// `P(D⁺ₙ >= d)`, exact (Birnbaum–Tingey), with ferrostat's cutoffs.
fn smirnov_sf(n: u64, d: f64) -> F {
    if d <= 0.0 {
        return F::ONE;
    }
    if d >= 1.0 {
        return F::ZERO;
    }
    let nf = n as f64;
    if n == 1 {
        return F::ONE - f(d);
    }
    if 2.0 * nf * d * d > 745.2 {
        return F::ZERO;
    }
    assert!(n <= 1_000_000);
    let jmax = (nf * (1.0 - d)).floor() as u64;
    let (dd, nn) = (f(d), fu(n));
    let mut sum = F::ZERO;
    let mut c = F::ONE; // C(n, j)
    for j in 0..=jmax.min(n - 1) {
        if j > 0 {
            c = c * fu(n - j + 1) / fu(j);
        }
        let a = dd + fu(j) / nn;
        let b = F::ONE - a;
        if b <= F::ZERO {
            continue;
        }
        sum += c * a.powi(j as i64 - 1) * b.powi((n - j) as i64);
    }
    clamp01(dd * sum)
}

/// `P(K > z)` for the Kolmogorov limit distribution.
fn kolmogorov_sf(z: F) -> F {
    if z <= F::ZERO {
        return F::ONE;
    }
    let pi = F::pi();
    if z < F::ONE {
        let wv = -(pi * pi) / (F::from(8.0) * z * z);
        let mut cdf = F::ZERO;
        for k in 1..200u64 {
            let m = fu(2 * k - 1);
            let t = (m * m * wv).exp();
            cdf += t;
            if t < cdf * F::from(1e-160) {
                break;
            }
        }
        return clamp01(F::ONE - (pi.mul_2exp(1)).sqrt() / z * cdf);
    }
    let mut sum = F::ZERO;
    for k in 1..400u64 {
        let kf = fu(k);
        let t = (-(F::from(2.0)) * kf * kf * z * z).exp();
        if k % 2 == 1 {
            sum += t;
        } else {
            sum -= t;
        }
        if t < sum.abs() * F::from(1e-160) {
            break;
        }
    }
    clamp01(sum.mul_2exp(1))
}

/// `n!/nⁿ`.
fn nfact_div_npown(n: u64) -> F {
    let nn = fu(n);
    (1..=n).fold(F::ONE, |p, i| p * fu(i) / nn)
}

/// `P(Dₙ <= d)` by Durbin's matrix method (exact).
fn durbin_cdf(n: u64, d: f64) -> F {
    let nd = fu(n) * f(d);
    let k = (-(-nd).floor()).to_f64() as u64;
    let h = fu(k) - nd;
    let m = 2 * k as usize - 1;
    let mut fact = vec![F::ONE; m + 2];
    for i in 1..m + 2 {
        fact[i] = fact[i - 1] * fu(i as u64);
    }
    let mut hm = vec![F::ZERO; m * m];
    for i in 0..m {
        for j in 1..=(i + 1).min(m - 1) {
            hm[i * m + j] = F::ONE / fact[i + 1 - j];
        }
    }
    let two_h1 = (h.mul_2exp(1) - F::ONE).max(F::ZERO);
    for j in 0..m {
        let v = if j == m - 1 {
            (F::ONE + two_h1.powi(m as i64) - h.powi(m as i64).mul_2exp(1)) / fact[j + 1]
        } else {
            (F::ONE - h.powi(j as i64 + 1)) / fact[j + 1]
        };
        hm[j * m] = v;
    }
    for j in 0..m {
        hm[(m - 1) * m + j] = hm[(m - 1 - j) * m];
    }
    let mul = |a: &[F], b: &[F]| -> Vec<F> {
        let mut out = vec![F::ZERO; m * m];
        for i in 0..m {
            for l in 0..m {
                let a_il = a[i * m + l];
                if a_il.is_zero() {
                    continue;
                }
                for j in 0..m {
                    out[i * m + j] += a_il * b[l * m + j];
                }
            }
        }
        out
    };
    let mut pw = vec![F::ZERO; m * m];
    for i in 0..m {
        pw[i * m + i] = F::ONE;
    }
    let mut nn = n;
    while nn > 0 {
        if nn % 2 == 1 {
            pw = mul(&pw, &hm);
        }
        nn /= 2;
        if nn > 0 {
            hm = mul(&hm, &hm);
        }
    }
    let kk = k as usize - 1;
    clamp01(pw[kk * m + kk] * nfact_div_npown(n))
}

/// The Pelz–Good expansion of `P(Dₙ <= x)`.
fn pelz_good_cdf(n: f64, x: f64) -> F {
    let pi = F::pi();
    let (pi2, nn) = (pi * pi, f(n));
    let pi4 = pi2 * pi2;
    let pi6 = pi4 * pi2;
    let z = nn.sqrt() * f(x);
    let (z2, z3) = (z * z, z * z * z);
    let (z4, z6) = (z2 * z2, z3 * z3);
    let q = (-pi2 / F::from(8.0) / z2).exp();
    let k1a = -z2;
    let k1b = pi2 / F::from(4.0);
    let k2a = F::from(6.0) * z6 + F::from(2.0) * z4;
    let k2b = (F::from(2.0) * z4 - F::from(5.0) * z2) * pi2 / F::from(4.0);
    let k2c = pi4 * (F::ONE - F::from(2.0) * z2) / F::from(16.0);
    let k3d = pi6 * (F::from(5.0) - F::from(30.0) * z2) / F::from(64.0);
    let k3c = pi4 * (F::from(-60.0) * z2 + F::from(212.0) * z4) / F::from(16.0);
    let k3b = pi2 * (F::from(135.0) * z4 - F::from(96.0) * z6) / F::from(4.0);
    let k3a = F::from(-30.0) * z6 - F::from(90.0) * z4 * z4;
    let mut kk = [F::ZERO; 4];
    let maxk = (16.0 * z.to_f64() / std::f64::consts::PI).ceil().max(1.0) as u64;
    for k in (1..=maxk).rev() {
        let mf = fu(2 * k - 1);
        let (m2, m4) = (mf * mf, mf.powi(4));
        let m6 = m4 * m2;
        let qpower = q.powi(8 * k as i64);
        let coeffs = [
            F::ONE,
            k1a + k1b * m2,
            k2a + k2b * m2 + k2c * m4,
            k3a + k3b * m2 + k3c * m4 + k3d * m6,
        ];
        for (v, c) in kk.iter_mut().zip(coeffs) {
            *v = *v * qpower + c;
        }
    }
    let sqrt2pi = pi.mul_2exp(1).sqrt();
    let div = [
        z,
        F::from(6.0) * z4,
        F::from(72.0) * z.powi(7),
        F::from(6480.0) * z.powi(10),
    ];
    for (v, dv) in kk.iter_mut().zip(div) {
        *v = *v * q * sqrt2pi / dv;
    }
    let q2 = (-pi2 / F::from(2.0) / z2).exp();
    let sqrt3z = F::from(3.0).sqrt() * z;
    let (mut k2extra, mut k3extra) = (F::ZERO, F::ZERO);
    for k in (1..=maxk).rev() {
        let ks2 = fu(k * k);
        let qp = q2.powi((k * k) as i64);
        k2extra += ks2 * qp;
        let kspi = pi * fu(k);
        k3extra += (sqrt3z + kspi) * (sqrt3z - kspi) * ks2 * qp;
    }
    let [k0, k1, mut k2, mut k3] = kk;
    k2 += k2extra * pi2 * sqrt2pi / (F::from(-36.0) * z3);
    k3 += k3extra * pi2 * sqrt2pi / (F::from(216.0) * z6);
    k0 + k1 / nn.sqrt() + k2 / nn + k3 / (nn * nn.sqrt())
}

/// `P(Dₙ >= x)`, SciPy's `kstwo.sf`: the same choice of method by `n`
/// and `x` as SciPy (Simard & L'Ecuyer), each evaluated at 512 bits.
fn kolmogn_sf(n: u64, x: f64) -> F {
    if x >= 1.0 {
        return F::ZERO;
    }
    if x <= 0.0 {
        return F::ONE;
    }
    let nf = n as f64;
    let t = nf * x;
    if t <= 1.0 {
        if t <= 0.5 {
            return F::ONE;
        }
        let cdf = nfact_div_npown(n) * (f(t).mul_2exp(1) - F::ONE).powi(n as i64);
        return clamp01(F::ONE - cdf);
    }
    if t >= nf - 1.0 {
        return clamp01((F::ONE - f(x)).powi(n as i64).mul_2exp(1));
    }
    if x >= 0.5 {
        return clamp01(smirnov_sf(n, x).mul_2exp(1));
    }
    let nxx = t * x;
    let cdf = if n <= 140 {
        if nxx <= 4.0 {
            durbin_cdf(n, x)
        } else {
            return clamp01(smirnov_sf(n, x).mul_2exp(1));
        }
    } else {
        if nxx >= 370.0 {
            return F::ZERO;
        }
        if nxx >= 2.2 {
            return clamp01(smirnov_sf(n, x).mul_2exp(1));
        }
        if n <= 100_000 && nf * x.powf(1.5) <= 1.4 {
            durbin_cdf(n, x)
        } else {
            pelz_good_cdf(nf, x)
        }
    };
    clamp01(F::ONE - cdf)
}

// ------------------------------------------------------------ KS tests

fn ks_1samp(w: &mut Vec<String>) {
    w.push("pub const KS_1SAMP: &[Ks1Case] = &[".into());
    for x in [
        "D3", "D8", "D25", "W80", "S100", "D200", "N1000", "N1200", "N12000", "E40", "U30",
    ] {
        let mut xs = data(x).to_vec();
        xs.sort_by(f64::total_cmp);
        let n = xs.len();
        let nn = fu(n as u64);
        let (mut dp, mut dp_at) = (F::NEG_INFINITY, f64::NAN);
        let (mut dm, mut dm_at) = (F::NEG_INFINITY, f64::NAN);
        for (i, &v) in xs.iter().enumerate() {
            let c = ncdf(f(v));
            let plus = fu(i as u64 + 1) / nn - c;
            let minus = c - fu(i as u64) / nn;
            if plus > dp {
                (dp, dp_at) = (plus, v);
            }
            if minus > dm {
                (dm, dm_at) = (minus, v);
            }
        }
        for alt in Alt::ALL {
            let meths: &[Meth] = if alt == Alt::Two {
                &[Meth::Auto, Meth::Asymp]
            } else {
                &[Meth::Auto]
            };
            for &meth in meths {
                let (d, at, sign) = match alt {
                    Alt::Greater => (dp, dp_at, 1),
                    Alt::Less => (dm, dm_at, -1),
                    Alt::Two if dp > dm => (dp, dp_at, 1),
                    Alt::Two => (dm, dm_at, -1),
                };
                let df = d.to_f64();
                let p = match (alt, meth) {
                    (Alt::Two, Meth::Asymp) => kolmogorov_sf(d * nn.sqrt()),
                    (Alt::Two, _) => kolmogn_sf(n as u64, df),
                    _ => smirnov_sf(n as u64, df),
                };
                w.push(format!(
                    "Ks1Case {{ x: {x}, alt: {}, method: {}, statistic: {}, p: {}, location: {}, sign: {sign} }},",
                    alt.rs(),
                    meth.rs(),
                    lit(df),
                    lit(p.to_f64()),
                    lit(at),
                ));
            }
        }
    }
    w.push("];".into());
}

/// Fraction of lattice paths from `(0, 0)` to `(n1, n2)` that touch the
/// boundary: `|i·n2 − j·n1| >= h` (two-sided), `i·n2 − j·n1 >= h`
/// (greater) or `j·n1 − i·n2 >= h` (less).
fn paths_outside(n1: usize, n2: usize, h: i128, alt: Alt) -> F {
    let outside = |i: usize, j: usize| {
        let v = i as i128 * n2 as i128 - j as i128 * n1 as i128;
        match alt {
            Alt::Two => v.abs() >= h,
            Alt::Greater => v >= h,
            Alt::Less => -v >= h,
        }
    };
    // (paths that have not touched, paths that have), one row at a time.
    let mut inside = vec![F::ZERO; n2 + 1];
    let mut touched = vec![F::ZERO; n2 + 1];
    for i in 0..=n1 {
        for j in 0..=n2 {
            let (mut a, mut b) = if i == 0 && j == 0 {
                (F::ONE, F::ZERO)
            } else {
                let (mut a, mut b) = (F::ZERO, F::ZERO);
                if i > 0 {
                    a += inside[j];
                    b += touched[j];
                }
                if j > 0 {
                    a += inside[j - 1];
                    b += touched[j - 1];
                }
                (a, b)
            };
            if outside(i, j) {
                b += a;
                a = F::ZERO;
            }
            inside[j] = a;
            touched[j] = b;
        }
    }
    touched[n2] / (inside[n2] + touched[n2])
}

fn ks_2samp(w: &mut Vec<String>) {
    w.push("pub const KS_2SAMP_CASES: &[Ks2Case] = &[".into());
    for (x, y) in [
        ("D8", "D10"),
        ("U30", "U50"),
        ("D25", "D25B"),
        ("T15", "T30"),
        ("W40", "W80"),
        ("D60", "N70"),
        ("N1000", "N1200"),
        ("N9000", "N12000"),
        ("D3", "E40"),
        ("U7", "U9"),
    ] {
        let (mut xs, mut ys) = (data(x).to_vec(), data(y).to_vec());
        xs.sort_by(f64::total_cmp);
        ys.sort_by(f64::total_cmp);
        let (n1, n2) = (xs.len(), ys.len());
        // Largest i·n2 − j·n1 and its location, and the smallest.
        let (mut max_i, mut max_at) = (0i128, f64::NAN);
        let (mut min_i, mut min_at) = (0i128, f64::NAN);
        let (mut i, mut j, mut first) = (0usize, 0usize, true);
        while i < n1 || j < n2 {
            let v = match (xs.get(i), ys.get(j)) {
                (Some(&a), Some(&b)) => a.min(b),
                (Some(&a), None) => a,
                (None, Some(&b)) => b,
                (None, None) => unreachable!(),
            };
            while i < n1 && xs[i] == v {
                i += 1;
            }
            while j < n2 && ys[j] == v {
                j += 1;
            }
            let int = i as i128 * n2 as i128 - j as i128 * n1 as i128;
            if first || int > max_i {
                (max_i, max_at) = (int, v);
            }
            if first || int < min_i {
                (min_i, min_at) = (int, v);
            }
            first = false;
        }
        let scale = fu((n1 * n2) as u64);
        for alt in Alt::ALL {
            for meth in [Meth::Auto, Meth::Asymp] {
                let take_min = match alt {
                    Alt::Less => true,
                    Alt::Greater => false,
                    Alt::Two => -min_i > max_i,
                };
                let (d_int, at, sign) = if take_min {
                    ((-min_i).max(0), min_at, -1)
                } else {
                    (max_i.max(0), max_at, 1)
                };
                let d = (F::from_i128(d_int) / scale).to_f64().clamp(0.0, 1.0);
                let mut used = match meth {
                    Meth::Auto if n1.max(n2) <= 10_000 => Meth::Exact,
                    _ => Meth::Asymp,
                };
                // ferrostat (like SciPy) counts one-sided paths in f64 and
                // falls back to the asymptotic p-value when C(n1+n2, n1)
                // overflows.
                if used == Meth::Exact && alt != Alt::Two && n1 != n2 {
                    let ln_c = sp::ln_gamma(fu((n1 + n2 + 1) as u64))
                        - sp::ln_gamma(fu(n1 as u64 + 1))
                        - sp::ln_gamma(fu(n2 as u64 + 1));
                    if ln_c > F::from(f64::MAX.ln()) {
                        used = Meth::Asymp;
                    }
                }
                let p = if used == Meth::Exact {
                    if d_int == 0 {
                        F::ONE
                    } else {
                        paths_outside(n1, n2, d_int, alt)
                    }
                } else {
                    let (fm, fnn) = ((n1.max(n2)) as f64, (n1.min(n2)) as f64);
                    let en = fm * fnn / (fm + fnn);
                    if alt == Alt::Two {
                        kolmogn_sf(en.round_ties_even() as u64, d)
                    } else {
                        let (m, nn) = (f(fm), f(fnn));
                        let z = (m * nn / (m + nn)).sqrt() * f(d);
                        (-(z * z).mul_2exp(1)
                            - z.mul_2exp(1) * (m + nn.mul_2exp(1))
                                / (m * nn * (m + nn)).sqrt()
                                / F::from(3.0))
                        .exp()
                    }
                };
                w.push(format!(
                    "Ks2Case {{ x: {x}, y: {y}, alt: {}, method: {}, statistic: {}, p: {}, location: {}, sign: {sign} }},",
                    alt.rs(),
                    meth.rs(),
                    lit(d),
                    lit(clamp01(p).to_f64()),
                    lit(at),
                ));
            }
        }
    }
    w.push("];".into());
}

fn ks_tables(w: &mut Vec<String>) {
    w.push("/// (n, d, kstwo.sf(d, n)): SciPy's definition, at 512 bits.".into());
    w.push("pub const KSTWO_SF: &[(u64, f64, f64)] = &[".into());
    let mut grid: Vec<(u64, f64)> = Vec::new();
    for n in [
        1u64, 2, 3, 5, 10, 20, 50, 100, 140, 141, 500, 1000, 5000, 20000, 100_001, 200_000,
    ] {
        for d in [
            0.001, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.95,
        ] {
            grid.push((n, d));
        }
    }
    for n in [3u64, 7, 40, 140, 300] {
        for t in [0.6, 0.9, 1.0] {
            grid.push((n, t / n as f64));
        }
    }
    for (n, d) in grid {
        w.push(format!(
            "({n}, {}, {}),",
            lit(d),
            lit(kolmogn_sf(n, d).to_f64())
        ));
    }
    w.push("];".into());
    w.push("/// (n, d, P(D+ >= d)): the exact Birnbaum-Tingey sum at 512 bits.".into());
    w.push("pub const SMIRNOV_SF: &[(u64, f64, f64)] = &[".into());
    for n in [1u64, 2, 5, 10, 50, 200, 1000, 3000] {
        for d in [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.99] {
            w.push(format!(
                "({n}, {}, {}),",
                lit(d),
                lit(smirnov_sf(n, d).to_f64())
            ));
        }
    }
    w.push("];".into());
    w.push("/// (z, P(K > z)): the Kolmogorov limit distribution at 512 bits.".into());
    w.push("pub const KOLMOGOROV_SF: &[(f64, f64)] = &[".into());
    for z in [
        0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 0.99, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 6.0,
    ] {
        w.push(format!(
            "({}, {}),",
            lit(z),
            lit(kolmogorov_sf(f(z)).to_f64())
        ));
    }
    w.push("];".into());
}

// ----------------------------------------------------------- Shapiro–Wilk

fn ndtri(p: F) -> F {
    -F::from(2.0).sqrt() * sp::erfc_inv(p.mul_2exp(1)).unwrap()
}

fn poly(c: &[f64], x: F) -> F {
    c.iter().rev().fold(F::ZERO, |acc, &v| acc * x + f(v))
}

fn shapiro(w: &mut Vec<String>) {
    w.push("pub const SHAPIRO: &[ShapiroCase] = &[".into());
    for x in [
        "D3", "S5", "D8", "S11", "S12", "D25", "E40", "S100", "T30", "S500", "N1000", "S5001",
    ] {
        let mut y = data(x).to_vec();
        y.sort_by(f64::total_cmp);
        let n = y.len();
        let (_, ss) = mean_ssd(&y);
        let spread = |i: usize| f(y[n - 1 - i]) - f(y[i]);
        let (wv, p) = if n == 3 {
            let num = spread(0) / F::from(2.0).sqrt();
            let wv = (num * num / ss).max(F::from(0.75)).min(F::ONE);
            let p = F::ONE - F::from(6.0) / F::pi() * wv.sqrt().acos();
            (wv, clamp01(p))
        } else {
            let an = fu(n as u64);
            let m: Vec<F> = (0..n / 2)
                .map(|i| ndtri((fu(i as u64 + 1) - F::from(0.375)) / (an + F::from(0.25))))
                .collect();
            let mtm = m.iter().map(|&v| v * v).sum::<F>().mul_2exp(1);
            let u = F::ONE / an.sqrt();
            let (mn, mnm1) = (-m[0], -m[1]);
            let w_an = mn / mtm.sqrt()
                + poly(
                    &[0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056],
                    u,
                );
            let w_anm1 = mnm1 / mtm.sqrt()
                + poly(
                    &[0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633],
                    u,
                );
            let two = F::from(2.0);
            let phi = if n <= 5 {
                (mtm - two * mn * mn) / (F::ONE - two * w_an * w_an)
            } else {
                (mtm - two * mn * mn - two * mnm1 * mnm1)
                    / (F::ONE - two * w_an * w_an - two * w_anm1 * w_anm1)
            };
            let inv_sqrt_phi = F::ONE / phi.sqrt();
            let mut num = F::ZERO;
            for (i, &mi) in m.iter().enumerate() {
                let k = match i {
                    0 => w_an,
                    1 if n > 5 => w_anm1,
                    _ => -mi * inv_sqrt_phi,
                };
                num += k * spread(i);
            }
            let wv = num * num / ss;
            let (g_w, mu, sigma) = if n <= 11 {
                let gamma = poly(&[-2.273, 0.459], an);
                (
                    -(gamma - (F::ONE - wv).ln()).ln(),
                    poly(&[0.5440, -0.39978, 0.025054, -0.0006714], an),
                    poly(&[1.3822, -0.77857, 0.062767, -0.0020322], an).exp(),
                )
            } else {
                let ln_n = an.ln();
                (
                    (F::ONE - wv).ln(),
                    poly(&[-1.5861, -0.31082, -0.083751, 0.0038915], ln_n),
                    poly(&[-0.4803, -0.082676, 0.0030302], ln_n).exp(),
                )
            };
            (wv, clamp01(norm_sf((g_w - mu) / sigma)))
        };
        w.push(format!(
            "ShapiroCase {{ x: {x}, statistic: {}, p: {} }},",
            lit(wv.to_f64()),
            lit(p.to_f64())
        ));
    }
    w.push("];".into());
}

const STRUCTS: &str = "pub struct TCase { pub kind: &'static str, pub a: &'static [f64], pub b: &'static [f64], pub popmean: f64,
    pub variances: Variances, pub alt: Alternative,
    pub statistic: f64, pub p: f64, pub df: f64, pub ci95: (f64, f64), pub ci80: (f64, f64) }
pub struct AnovaCase { pub groups: &'static [&'static [f64]], pub statistic: f64, pub p: f64, pub df: (f64, f64) }
pub struct ChiCase { pub obs: &'static [f64], pub exp: Option<&'static [f64]>, pub ddof: usize, pub statistic: f64, pub p: f64, pub df: f64 }
pub struct ContCase { pub rows: usize, pub cols: usize, pub table: &'static [f64], pub correction: bool,
    pub statistic: f64, pub p: f64, pub df: f64, pub expected: &'static [f64] }
pub struct MwuCase { pub x: &'static [f64], pub y: &'static [f64], pub alt: Alternative, pub method: Method,
    pub statistic: f64, pub p: f64 }
pub struct WilcoxonCase { pub x: &'static [f64], pub y: Option<&'static [f64]>, pub alt: Alternative, pub method: Method,
    pub statistic: f64, pub p: f64 }
pub struct Ks1Case { pub x: &'static [f64], pub alt: Alternative, pub method: Method,
    pub statistic: f64, pub p: f64, pub location: f64, pub sign: i8 }
pub struct Ks2Case { pub x: &'static [f64], pub y: &'static [f64], pub alt: Alternative, pub method: Method,
    pub statistic: f64, pub p: f64, pub location: f64, pub sign: i8 }
pub struct ShapiroCase { pub x: &'static [f64], pub statistic: f64, pub p: f64 }";

pub fn run() {
    let mut w: Vec<String> = vec![
        "// @generated by `cargo run --release --features bigfloat --example gen_reference -- hypothesis`. Do not edit.".into(),
        "#![allow(dead_code, clippy::approx_constant, clippy::excessive_precision, clippy::unreadable_literal)]".into(),
        "use ferrostat::hypothesis::{Alternative, Method, Variances};".into(),
        String::new(),
    ];
    for (name, v) in ALL {
        w.push(format!("pub const {name}: &[f64] = {};", arr(v)));
    }
    w.push(String::new());
    w.push(STRUCTS.into());
    ttests(&mut w);
    anova(&mut w);
    chisquare(&mut w);
    contingency(&mut w);
    mwu(&mut w);
    wilcoxon(&mut w);
    ks_1samp(&mut w);
    ks_2samp(&mut w);
    ks_tables(&mut w);
    shapiro(&mut w);
    println!("{}", w.join("\n"));
}
