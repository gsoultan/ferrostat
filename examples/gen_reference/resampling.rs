//! Reference values for the resampling tests: bootstrap intervals
//! (percentile, basic and BCa, following `scipy.stats.bootstrap`) and
//! permutation-test p-values (following `scipy.stats.permutation_test`).
//!
//! The bootstrap distribution is rebuilt from an independent port of
//! ferrostat's resampling stream (xoshiro256** seeded by SplitMix64, one
//! stream per resample, Lemire's bounded draw), with every statistic
//! evaluated in the same `f64` arithmetic as the test closures, exactly as
//! the former Python oracle did. SciPy's interval *definitions* are then
//! applied at 512 bits: NumPy's linear percentile, the BCa bias correction
//! `z₀` and the jackknife acceleration. Exact permutation tests enumerate
//! every rearrangement.

use crate::inputs::{RS_NORMAL, RS_PX, RS_PY, RS_SKEWED, RS_XA, RS_YA};
use crate::mp::{arr, f, fu, lit, ncdf, F};
use ferrostat::bigfloat::special as sp;

/// (design or kind, statistic, x, y, seed, resamples).
type Case = (
    &'static str,
    &'static str,
    &'static [f64],
    &'static [f64],
    u64,
    usize,
);

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Port of `ferrostat::random::Rng`'s integer stream.
struct Rng([u64; 4]);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut st = seed;
        Self(std::array::from_fn(|_| {
            st = st.wrapping_add(GAMMA);
            mix(st)
        }))
    }

    fn stream(key: u64, index: u64) -> Self {
        Self::new(key ^ mix(index.wrapping_add(GAMMA)))
    }

    fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let result = s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let mut m = u128::from(self.next_u64()) * u128::from(n);
        if (m as u64) < n {
            let threshold = n.wrapping_neg() % n;
            while (m as u64) < threshold {
                m = u128::from(self.next_u64()) * u128::from(n);
            }
        }
        (m >> 64) as usize
    }

    fn shuffle(&mut self, items: &mut [f64]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }
}

// Statistics in the same `f64` arithmetic as the Rust test closures.
fn seq_mean(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for &v in x {
        s += v;
    }
    s / x.len() as f64
}

fn median_odd(x: &[f64]) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(f64::total_cmp);
    s[s.len() / 2]
}

fn diff_means(x: &[f64], y: &[f64]) -> f64 {
    seq_mean(x) - seq_mean(y)
}

fn mean_diff(x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0;
    for (a, b) in x.iter().zip(y) {
        s += a - b;
    }
    s / x.len() as f64
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut s = 0.0;
    for (a, b) in x.iter().zip(y) {
        s += a * b;
    }
    s
}

/// A statistic of one or two samples.
#[derive(Clone, Copy)]
enum Stat {
    One(fn(&[f64]) -> f64),
    Two(fn(&[f64], &[f64]) -> f64),
}

impl Stat {
    fn of(name: &str) -> Self {
        match name {
            "mean" => Self::One(seq_mean),
            "median" => Self::One(median_odd),
            "diff_means" => Self::Two(diff_means),
            "mean_diff" => Self::Two(mean_diff),
            "dot" => Self::Two(dot),
            _ => unreachable!(),
        }
    }

    fn eval(self, x: &[f64], y: &[f64]) -> f64 {
        match self {
            Self::One(g) => g(x),
            Self::Two(g) => g(x, y),
        }
    }
}

fn boot_distribution(
    design: &str,
    x: &[f64],
    y: &[f64],
    stat: Stat,
    n: usize,
    seed: u64,
) -> Vec<f64> {
    let key = Rng::new(seed).next_u64();
    (0..n as u64)
        .map(|i| {
            let mut r = Rng::stream(key, i);
            match design {
                "one" => {
                    let a: Vec<f64> = x.iter().map(|_| x[r.below(x.len())]).collect();
                    stat.eval(&a, &[])
                }
                "independent" => {
                    let a: Vec<f64> = x.iter().map(|_| x[r.below(x.len())]).collect();
                    let b: Vec<f64> = y.iter().map(|_| y[r.below(y.len())]).collect();
                    stat.eval(&a, &b)
                }
                _ => {
                    let (mut a, mut b) = (Vec::new(), Vec::new());
                    for _ in x {
                        let j = r.below(x.len());
                        a.push(x[j]);
                        b.push(y[j]);
                    }
                    stat.eval(&a, &b)
                }
            }
        })
        .collect()
}

/// `np.percentile(sorted, q)` with the default linear method: NumPy's
/// `f64` index arithmetic, interpolation at full precision.
fn np_percentile(sorted: &[f64], q: f64) -> F {
    let q = q / 100.0;
    let n = sorted.len();
    let vi = (n as f64 - 1.0) * q;
    if vi >= (n - 1) as f64 {
        return f(sorted[n - 1]);
    }
    if vi <= 0.0 {
        return f(sorted[0]);
    }
    let prev = vi.floor();
    let g = vi - prev;
    let i = prev as usize;
    f(sorted[i]) + (f(sorted[i + 1]) - f(sorted[i])) * f(g)
}

/// Standard normal quantile.
fn ndtri(p: F) -> F {
    if p <= F::ZERO {
        return F::NEG_INFINITY;
    }
    if p >= F::ONE {
        return F::INFINITY;
    }
    -F::from(2.0).sqrt() * sp::erfc_inv(p.mul_2exp(1)).unwrap()
}

/// SciPy's BCa `(α₁, α₂)` for nominal levels `(α, 1 − α)`.
fn bca_levels(design: &str, x: &[f64], y: &[f64], stat: Stat, dist: &[f64], alpha: f64) -> (F, F) {
    let theta = stat.eval(x, y);
    let below = dist.iter().filter(|&&v| v < theta).count();
    let at_most = dist.iter().filter(|&&v| v <= theta).count();
    let z0 = ndtri(fu((below + at_most) as u64) / fu(2 * dist.len() as u64));

    // Jackknife values, one list per sample (pairs count as one sample).
    let leave = |v: &[f64], i: usize| -> Vec<f64> {
        v.iter()
            .enumerate()
            .filter(|&(k, _)| k != i)
            .map(|(_, &u)| u)
            .collect()
    };
    let mut groups: Vec<Vec<f64>> = Vec::new();
    match design {
        "one" => groups.push((0..x.len()).map(|i| stat.eval(&leave(x, i), &[])).collect()),
        "independent" => {
            groups.push((0..x.len()).map(|i| stat.eval(&leave(x, i), y)).collect());
            groups.push((0..y.len()).map(|i| stat.eval(x, &leave(y, i))).collect());
        }
        _ => groups.push(
            (0..x.len())
                .map(|i| stat.eval(&leave(x, i), &leave(y, i)))
                .collect(),
        ),
    }
    let (mut num, mut den) = (F::ZERO, F::ZERO);
    for g in &groups {
        let n = fu(g.len() as u64);
        let dot = g.iter().map(|&v| f(v)).sum::<F>() / n;
        let u: Vec<F> = g.iter().map(|&v| (n - F::ONE) * (dot - f(v))).collect();
        num += u.iter().map(|&v| v * v * v).sum::<F>() / (n * n * n);
        den += u.iter().map(|&v| v * v).sum::<F>() / (n * n);
    }
    let a_hat = num / (den * den.sqrt() * F::from(6.0));
    let z_alpha = ndtri(f(alpha));
    let level = |z: F| {
        let s = z0 + z;
        ncdf(z0 + s / (F::ONE - a_hat * s))
    };
    (level(z_alpha), level(-z_alpha))
}

fn perm_random(kind: &str, x: &[f64], y: &[f64], stat: Stat, n_res: usize, seed: u64) -> Vec<f64> {
    let key = Rng::new(seed).next_u64();
    let (nx, n) = (x.len(), x.len() + y.len());
    (0..n_res as u64)
        .map(|i| {
            let mut r = Rng::stream(key, i);
            match kind {
                "two_sample" => {
                    let mut pool: Vec<f64> = x.iter().chain(y).copied().collect();
                    if nx <= n - nx {
                        for k in 0..nx {
                            let j = k + r.below(n - k);
                            pool.swap(k, j);
                        }
                    } else {
                        for k in (nx..n).rev() {
                            let j = r.below(k + 1);
                            pool.swap(k, j);
                        }
                    }
                    stat.eval(&pool[..nx], &pool[nx..])
                }
                "paired" => {
                    let (mut a, mut b) = (x.to_vec(), y.to_vec());
                    for c in (0..a.len()).step_by(64) {
                        let bits = r.next_u64();
                        for k in c..(c + 64).min(a.len()) {
                            if (bits >> (k - c)) & 1 == 1 {
                                std::mem::swap(&mut a[k], &mut b[k]);
                            }
                        }
                    }
                    stat.eval(&a, &b)
                }
                _ => {
                    let mut b = y.to_vec();
                    r.shuffle(&mut b);
                    stat.eval(x, &b)
                }
            }
        })
        .collect()
}

/// Every rearrangement's statistic for an exact test.
fn perm_exact(kind: &str, x: &[f64], y: &[f64], stat: Stat) -> Vec<f64> {
    let mut out = Vec::new();
    match kind {
        "two_sample" => {
            let pool: Vec<f64> = x.iter().chain(y).copied().collect();
            let n = pool.len();
            for mask in 0u32..(1 << n) {
                if mask.count_ones() as usize != x.len() {
                    continue;
                }
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for (k, &v) in pool.iter().enumerate() {
                    if mask >> k & 1 == 1 {
                        a.push(v);
                    } else {
                        b.push(v);
                    }
                }
                out.push(stat.eval(&a, &b));
            }
        }
        "paired" => {
            for mask in 0u32..(1 << x.len()) {
                let (mut a, mut b) = (x.to_vec(), y.to_vec());
                for k in 0..x.len() {
                    if mask >> k & 1 == 1 {
                        std::mem::swap(&mut a[k], &mut b[k]);
                    }
                }
                out.push(stat.eval(&a, &b));
            }
        }
        _ => {
            // All n! pairings, by Heap's algorithm.
            let mut b = y.to_vec();
            let n = b.len();
            let mut c = vec![0; n];
            out.push(stat.eval(x, &b));
            let mut i = 0;
            while i < n {
                if c[i] < i {
                    if i % 2 == 0 {
                        b.swap(0, i);
                    } else {
                        b.swap(c[i], i);
                    }
                    out.push(stat.eval(x, &b));
                    c[i] += 1;
                    i = 0;
                } else {
                    c[i] = 0;
                    i += 1;
                }
            }
        }
    }
    out
}

/// SciPy's p-value: counts with a relative tie tolerance, `+1` on both
/// sides for a random test.
fn pvalue(observed: f64, null: &[f64], exact: bool, alt: &str) -> f64 {
    let gamma = (observed * 100.0 * f64::EPSILON).abs();
    let adj = u64::from(!exact);
    let total = fu(null.len() as u64 + adj);
    let less = fu(null.iter().filter(|&&v| v <= observed + gamma).count() as u64 + adj) / total;
    let greater = fu(null.iter().filter(|&&v| v >= observed - gamma).count() as u64 + adj) / total;
    match alt {
        "less" => less.to_f64(),
        "greater" => greater.to_f64(),
        _ => F::ONE.min(less.min(greater).mul_2exp(1)).to_f64(),
    }
}

fn binomial(n: u64, k: u64) -> u64 {
    (1..=k).fold(1, |acc, i| acc * (n + 1 - i) / i)
}

pub fn run() {
    let mut out: Vec<String> = Vec::new();
    let mut w = |s: &str| out.push(s.to_string());
    w("// @generated by `cargo run --release --features bigfloat --example gen_reference -- resampling`. Do not edit.");
    w("");
    w("#![allow(clippy::all, clippy::unreadable_literal, dead_code)]");
    w("");
    w("/// A bootstrap case: design, statistic, data, seed, resamples, then");
    w("/// (method, alternative, confidence, low, high) rows and the standard error.");
    w("pub struct BootCase {");
    for field in [
        "design: &'static str",
        "statistic: &'static str",
        "x: &'static [f64]",
        "y: &'static [f64]",
        "seed: u64",
        "n_resamples: usize",
        "estimate: f64",
        "standard_error: f64",
        "intervals: &'static [(&'static str, &'static str, f64, f64, f64)]",
    ] {
        w(&format!("    pub {field},"));
    }
    w("}");
    w("");
    w("/// A permutation case: kind, statistic, data, seed, resamples,");
    w("/// alternative, then statistic, p-value, null size and exactness.");
    w("pub struct PermCase {");
    for field in [
        "kind: &'static str",
        "statistic: &'static str",
        "x: &'static [f64]",
        "y: &'static [f64]",
        "seed: u64",
        "n_resamples: usize",
        "alternative: &'static str",
        "observed: f64",
        "p_value: f64",
        "null_size: usize",
        "exact: bool",
    ] {
        w(&format!("    pub {field},"));
    }
    w("}");
    w("");

    let boot_cases: [Case; 5] = [
        ("one", "mean", &RS_NORMAL, &[], 1, 2000),
        ("one", "median", &RS_SKEWED, &[], 2, 3000),
        ("one", "mean", &RS_SKEWED, &[], 3, 999),
        ("independent", "diff_means", &RS_XA, &RS_YA, 4, 2500),
        ("paired", "mean_diff", &RS_PX, &RS_PY, 5, 2000),
    ];
    w("pub const BOOT: &[BootCase] = &[");
    for (design, sname, x, y, seed, n_res) in boot_cases {
        let stat = Stat::of(sname);
        let dist = boot_distribution(design, x, y, stat, n_res, seed);
        let mut sorted = dist.clone();
        sorted.sort_by(f64::total_cmp);
        let estimate = stat.eval(x, y);
        let mut rows = Vec::new();
        for method in ["percentile", "basic", "bca"] {
            for (alt, conf) in [
                ("two-sided", 0.95),
                ("less", 0.9),
                ("greater", 0.9),
                ("two-sided", 0.8),
            ] {
                let alpha = if alt == "two-sided" {
                    (1.0 - conf) / 2.0
                } else {
                    1.0 - conf
                };
                let (lo_q, hi_q) = if method == "bca" {
                    let (a1, a2) = bca_levels(design, x, y, stat, &dist, alpha);
                    (
                        (a1 * F::from(100.0)).to_f64(),
                        (a2 * F::from(100.0)).to_f64(),
                    )
                } else {
                    (alpha * 100.0, (1.0 - alpha) * 100.0)
                };
                let (mut lo, mut hi) = (np_percentile(&sorted, lo_q), np_percentile(&sorted, hi_q));
                if method == "basic" {
                    let two_theta = f(estimate).mul_2exp(1);
                    (lo, hi) = (two_theta - hi, two_theta - lo);
                }
                let lo = if alt == "less" {
                    f64::NEG_INFINITY
                } else {
                    lo.to_f64()
                };
                let hi = if alt == "greater" {
                    f64::INFINITY
                } else {
                    hi.to_f64()
                };
                rows.push(format!(
                    "(\"{method}\", \"{alt}\", {conf:?}, {}, {})",
                    lit(lo),
                    lit(hi)
                ));
            }
        }
        let n = fu(dist.len() as u64);
        let m = dist.iter().map(|&v| f(v)).sum::<F>() / n;
        let se = (dist.iter().map(|&v| (f(v) - m).square()).sum::<F>() / (n - F::ONE)).sqrt();
        w("    BootCase {");
        w(&format!("        design: \"{design}\","));
        w(&format!("        statistic: \"{sname}\","));
        w(&format!("        x: {},", arr(x)));
        w(&format!("        y: {},", arr(y)));
        w(&format!("        seed: {seed},"));
        w(&format!("        n_resamples: {n_res},"));
        w(&format!("        estimate: {},", lit(estimate)));
        w(&format!("        standard_error: {},", lit(se.to_f64())));
        w(&format!("        intervals: &[{}],", rows.join(", ")));
        w("    },");
    }
    w("];");
    w("");

    let perm_cases: [Case; 7] = [
        (
            "two_sample",
            "diff_means",
            &RS_XA[..6],
            &RS_YA[..5],
            6,
            9999,
        ),
        ("paired", "mean_diff", &RS_PX[..9], &RS_PY[..9], 7, 9999),
        ("correlation", "dot", &RS_PX[..6], &RS_PY[..6], 8, 9999),
        ("two_sample", "diff_means", &RS_XA, &RS_YA, 9, 1500),
        ("two_sample", "diff_means", &RS_YA, &RS_XA, 10, 1500),
        ("paired", "mean_diff", &RS_PX, &RS_PY, 11, 1500),
        ("correlation", "dot", &RS_PX, &RS_PY, 12, 1500),
    ];
    w("pub const PERM: &[PermCase] = &[");
    for (kind, sname, x, y, seed, n_res) in perm_cases {
        let stat = Stat::of(sname);
        let observed = stat.eval(x, y);
        let n_max: u64 = match kind {
            "two_sample" => binomial((x.len() + y.len()) as u64, x.len() as u64),
            "paired" => 1 << x.len(),
            // SciPy permutes every sample, (n!)² arrangements; ferrostat
            // enumerates the n! distinct pairings. Both give the same exact
            // p-value.
            _ => (1..=x.len() as u64).product(),
        };
        let exact = n_max <= n_res as u64;
        let null = if exact {
            perm_exact(kind, x, y, stat)
        } else {
            perm_random(kind, x, y, stat, n_res, seed)
        };
        let size = if exact { n_max as usize } else { n_res };
        assert_eq!(null.len(), size);
        for alt in ["two-sided", "less", "greater"] {
            let p = pvalue(observed, &null, exact, alt);
            w("    PermCase {");
            w(&format!("        kind: \"{kind}\","));
            w(&format!("        statistic: \"{sname}\","));
            w(&format!("        x: {},", arr(x)));
            w(&format!("        y: {},", arr(y)));
            w(&format!("        seed: {seed},"));
            w(&format!("        n_resamples: {n_res},"));
            w(&format!("        alternative: \"{alt}\","));
            w(&format!("        observed: {},", lit(observed)));
            w(&format!("        p_value: {},", lit(p)));
            w(&format!("        null_size: {size},"));
            w(&format!("        exact: {exact},"));
            w("    },");
        }
    }
    w("];");
    println!("{}", out.join("\n"));
}
