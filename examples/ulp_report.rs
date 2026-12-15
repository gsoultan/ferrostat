//! Measures the accuracy of ferrostat's `f64` functions in units in the
//! last place (ulps), against 512-bit references from `ferrostat::bigfloat`.
//!
//! ```text
//! cargo run --release --features bigfloat --example ulp_report
//! ```
//!
//! For each function it prints the maximum and mean error over a dense
//! grid of arguments and the argument where the maximum occurs. An error
//! of 0.5 ulp is correct rounding; under 1 ulp is "faithful".

#![allow(clippy::unwrap_used, clippy::cast_possible_wrap)]

use ferrostat::bigfloat::{special as bs, F512};
use ferrostat::descriptive as d;
use ferrostat::distributions::{Continuous, Normal, StudentT};
use ferrostat::linalg::Matrix;
use ferrostat::random::Rng;
use ferrostat::special as sp;

type F = F512;

/// The error of `got` in ulps of the exact value `want`.
fn ulps(got: f64, want: F) -> f64 {
    let w = want.to_f64();
    if got.is_nan() || w.is_nan() {
        return if got.is_nan() && w.is_nan() {
            0.0
        } else {
            f64::INFINITY
        };
    }
    if w.is_infinite() || got.is_infinite() {
        return if got == w { 0.0 } else { f64::INFINITY };
    }
    if w == 0.0 {
        return if got == 0.0 { 0.0 } else { f64::INFINITY };
    }
    // One ulp of the correctly rounded value (spacing above |w|).
    let ulp = (w.abs().next_up() - w.abs()).max(f64::from_bits(1));
    ((F::from(got) - want).abs() / F::from(ulp)).to_f64()
}

struct Stat {
    name: String,
    max: f64,
    at: String,
    total: f64,
    n: usize,
}

impl Stat {
    fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            max: 0.0,
            at: String::new(),
            total: 0.0,
            n: 0,
        }
    }
    fn add(&mut self, err: f64, at: impl FnOnce() -> String) {
        if err > self.max {
            self.max = err;
            self.at = at();
        }
        if err.is_finite() {
            self.total += err;
        }
        self.n += 1;
    }
    fn print(&self) {
        println!(
            "{:<28} max {:>12.2} ulp  mean {:>8.3}  n={:<5} worst at {}",
            self.name,
            self.max,
            self.total / self.n.max(1) as f64,
            self.n,
            self.at
        );
    }
}

fn grid(lo: f64, hi: f64, n: usize, log: bool) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let t = i as f64 / (n - 1) as f64;
            if log {
                (lo.ln() + t * (hi.ln() - lo.ln())).exp()
            } else {
                lo + t * (hi - lo)
            }
        })
        .collect()
}

fn special() {
    println!("== special functions ==");
    let mut s = Stat::new("erf");
    for x in grid(-6.0, 6.0, 601, false) {
        s.add(ulps(sp::erf(x), bs::erf(F::from(x))), || format!("{x}"));
    }
    s.print();
    let mut s = Stat::new("erfc");
    for x in grid(-6.0, 27.0, 801, false) {
        s.add(ulps(sp::erfc(x), bs::erfc(F::from(x))), || format!("{x}"));
    }
    s.print();
    let mut s = Stat::new("erf_inv");
    for y in grid(-0.999, 0.999, 401, false) {
        s.add(
            ulps(sp::erf_inv(y).unwrap(), bs::erf_inv(F::from(y)).unwrap()),
            || format!("{y}"),
        );
    }
    s.print();
    let mut s = Stat::new("erfc_inv");
    for z in grid(1e-300, 1.0, 301, true) {
        s.add(
            ulps(sp::erfc_inv(z).unwrap(), bs::erfc_inv(F::from(z)).unwrap()),
            || format!("{z}"),
        );
    }
    s.print();
    let mut s = Stat::new("gamma");
    for x in grid(0.01, 170.0, 501, true)
        .into_iter()
        .chain(grid(-20.5, -0.01, 200, false))
    {
        s.add(ulps(sp::gamma(x), bs::gamma(F::from(x))), || format!("{x}"));
    }
    s.print();
    let mut s = Stat::new("ln_gamma");
    for x in grid(1e-3, 1e6, 501, true) {
        s.add(ulps(sp::ln_gamma(x), bs::ln_gamma(F::from(x))), || {
            format!("{x}")
        });
    }
    s.print();
    let mut s = Stat::new("digamma");
    for x in grid(1e-3, 1e4, 401, true) {
        s.add(ulps(sp::digamma(x), bs::digamma(F::from(x))), || {
            format!("{x}")
        });
    }
    s.print();
    let (mut sp_, mut sq) = (Stat::new("gamma_p"), Stat::new("gamma_q"));
    for a in grid(0.05, 500.0, 25, true) {
        for x in grid(0.01, 1000.0, 25, true) {
            let (fa, fx) = (F::from(a), F::from(x));
            sp_.add(
                ulps(sp::gamma_p(a, x).unwrap(), bs::gamma_p(fa, fx).unwrap()),
                || format!("a={a} x={x}"),
            );
            sq.add(
                ulps(sp::gamma_q(a, x).unwrap(), bs::gamma_q(fa, fx).unwrap()),
                || format!("a={a} x={x}"),
            );
        }
    }
    sp_.print();
    sq.print();
    let mut s = Stat::new("beta_inc");
    for a in grid(0.1, 300.0, 12, true) {
        for b in grid(0.1, 300.0, 12, true) {
            for x in grid(0.001, 0.999, 15, false) {
                let want = bs::beta_inc(F::from(a), F::from(b), F::from(x)).unwrap();
                s.add(ulps(sp::beta_inc(a, b, x).unwrap(), want), || {
                    format!("a={a} b={b} x={x}")
                });
            }
        }
    }
    s.print();
    let mut s = Stat::new("ln_beta");
    for a in grid(0.1, 1e4, 30, true) {
        for b in grid(0.1, 1e4, 30, true) {
            let want = bs::ln_beta(F::from(a), F::from(b)).unwrap();
            s.add(ulps(sp::ln_beta(a, b).unwrap(), want), || {
                format!("a={a} b={b}")
            });
        }
    }
    s.print();
}

fn distributions() {
    println!("== distributions ==");
    let n = Normal::standard();
    let sqrt2 = F::from(2.0).sqrt();
    let (mut c, mut q) = (Stat::new("normal cdf"), Stat::new("normal ppf"));
    for x in grid(-38.0, 8.0, 461, false) {
        let want = bs::erfc(-F::from(x) / sqrt2).mul_2exp(-1);
        c.add(ulps(n.cdf(x), want), || format!("{x}"));
    }
    for p in grid(1e-300, 0.5, 301, true) {
        let want = -bs::erfc_inv(F::from(p).mul_2exp(1)).unwrap() * sqrt2;
        q.add(ulps(n.ppf(p), want), || format!("{p}"));
    }
    c.print();
    q.print();
    let mut s = Stat::new("student_t(5) sf");
    let t = StudentT::new(5.0).unwrap();
    for x in grid(0.1, 1e4, 201, true) {
        let nu = F::from(5.0);
        let xf = F::from(x);
        let want = bs::beta_inc(nu.mul_2exp(-1), F::from(0.5), nu / (nu + xf * xf))
            .unwrap()
            .mul_2exp(-1);
        s.add(ulps(t.sf(x), want), || format!("{x}"));
    }
    s.print();
}

fn exact_mean(x: &[f64]) -> F {
    x.iter().map(|&v| F::from(v)).sum::<F>() / F::from(x.len() as u64)
}

fn descriptive() {
    println!("== descriptive (adversarial data) ==");
    let mut rng = Rng::seed_from_u64(7);
    let mut sets: Vec<(String, Vec<f64>)> = Vec::new();
    for &(offset, scale, n) in &[
        (0.0, 1.0, 1000usize),
        (1e9, 1.0, 1000),
        (1e9, 1.0, 100_000),
        (1e12, 1e-3, 10_000),
        (-5e7, 3.0, 50_000),
    ] {
        let v: Vec<f64> = (0..n)
            .map(|_| offset + scale * rng.standard_normal())
            .collect();
        sets.push((format!("N({offset:e},{scale:e}) n={n}"), v));
    }
    // Heavy cancellation: huge values of both signs.
    let v: Vec<f64> = (0..20_000)
        .map(|i| if i % 2 == 0 { 1e16 } else { -1e16 } + rng.standard_normal())
        .collect();
    sets.push(("±1e16 + N(0,1)".into(), v));

    let (mut sm, mut sv, mut ssk, mut sku) = (
        Stat::new("mean"),
        Stat::new("variance"),
        Stat::new("skewness (biased), abs err in ε"),
        Stat::new("kurtosis (biased, Pearson)"),
    );
    let (mut scov, mut scor) = (Stat::new("covariance"), Stat::new("pearson"));
    for (name, x) in &sets {
        let n = F::from(x.len() as u64);
        let m = exact_mean(x);
        let dev: Vec<F> = x.iter().map(|&v| F::from(v) - m).collect();
        let m2 = dev.iter().map(|&d| d * d).sum::<F>() / n;
        let m3 = dev.iter().map(|&d| d * d * d).sum::<F>() / n;
        let m4 = dev.iter().map(|&d| (d * d).square()).sum::<F>() / n;
        sm.add(ulps(d::mean(x).unwrap(), m), || name.clone());
        sv.add(ulps(d::variance(x).unwrap(), m2 * n / (n - F::ONE)), || {
            name.clone()
        });
        // Skewness is O(1) and often ≈ 0, where ulps say nothing: measure
        // the absolute error in units of f64::EPSILON instead.
        let sk = F::from(d::skewness_with(x, true).unwrap()) - m3 / m2.powf(F::from(1.5));
        ssk.add((sk.abs() / F::from(f64::EPSILON)).to_f64(), || name.clone());
        sku.add(
            ulps(d::kurtosis_with(x, true, false).unwrap(), m4 / (m2 * m2)),
            || name.clone(),
        );
        // y = 0.5 x + noise, sharing x's offset.
        let y: Vec<f64> = x.iter().map(|&v| 0.5 * v + rng.standard_normal()).collect();
        let my = exact_mean(&y);
        let sxy = x
            .iter()
            .zip(&y)
            .map(|(&a, &b)| (F::from(a) - m) * (F::from(b) - my))
            .sum::<F>();
        let syy = y.iter().map(|&b| (F::from(b) - my).square()).sum::<F>();
        let sxx = m2 * n;
        scov.add(
            ulps(d::covariance(x, &y).unwrap(), sxy / (n - F::ONE)),
            || name.clone(),
        );
        scor.add(
            ulps(d::correlation(x, &y).unwrap(), sxy / (sxx * syy).sqrt()),
            || name.clone(),
        );
    }
    for s in [&sm, &sv, &ssk, &sku, &scov, &scor] {
        s.print();
    }
}

/// Solves `A x = b` exactly enough (Gaussian elimination at 512 bits).
fn exact_solve(a: &Matrix, b: &[f64]) -> Vec<F> {
    let n = b.len();
    let mut m: Vec<Vec<F>> = (0..n)
        .map(|i| {
            let mut r: Vec<F> = a.row(i).iter().map(|&v| F::from(v)).collect();
            r.push(F::from(b[i]));
            r
        })
        .collect();
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| m[i][k].abs().partial_cmp(&m[j][k].abs()).unwrap())
            .unwrap();
        m.swap(k, p);
        for i in k + 1..n {
            let f = m[i][k] / m[k][k];
            for j in k..=n {
                let t = m[k][j];
                m[i][j] -= f * t;
            }
        }
    }
    let mut x = vec![F::ZERO; n];
    for i in (0..n).rev() {
        let mut s = m[i][n];
        for j in i + 1..n {
            s -= m[i][j] * x[j];
        }
        x[i] = s / m[i][i];
    }
    x
}

fn linalg() {
    println!("== linalg (worst component of x in A x = b) ==");
    let mut rng = Rng::seed_from_u64(11);
    let (mut slu, mut sch) = (
        Stat::new("Matrix::solve"),
        Stat::new("Cholesky::solve_refined"),
    );
    let (mut slu_ill, mut sch_ill) = (
        Stat::new("Matrix::solve (ill-conditioned)"),
        Stat::new("Cholesky::solve_refined (Hilbert)"),
    );
    for &n in &[4usize, 10, 30, 80] {
        for rep in 0..5 {
            let a = Matrix::from_vec(n, n, (0..n * n).map(|_| rng.standard_normal()).collect())
                .unwrap();
            let b: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
            let want = exact_solve(&a, &b);
            let got = a.solve(&b).unwrap();
            let e = got
                .iter()
                .zip(&want)
                .map(|(&g, &w)| ulps(g, w))
                .fold(0.0, f64::max);
            slu.add(e, || format!("random n={n} #{rep}"));
            // SPD: Bᵀ B + I.
            let spd = a.gram().try_add(&Matrix::identity(n)).unwrap();
            let want = exact_solve(&spd, &b);
            let got = ferrostat::linalg::Cholesky::new(&spd)
                .unwrap()
                .solve_refined(&spd, &b)
                .unwrap();
            let e = got
                .iter()
                .zip(&want)
                .map(|(&g, &w)| ulps(g, w))
                .fold(0.0, f64::max);
            sch.add(e, || format!("BᵀB+I n={n} #{rep}"));
            // Graded rows: condition number around 1e8.
            let mut g = a.clone();
            for i in 0..n {
                let s = 10f64.powf(-8.0 * i as f64 / n as f64);
                g.row_mut(i).iter_mut().for_each(|v| *v *= s);
            }
            let g = g.matmul(&a.transpose()).unwrap();
            let want = exact_solve(&g, &b);
            // The pivot test may (rightly) call a few of these singular.
            if let Ok(got) = g.solve(&b) {
                let e = got
                    .iter()
                    .zip(&want)
                    .map(|(&g, &w)| ulps(g, w))
                    .fold(0.0, f64::max);
                slu_ill.add(e, || format!("graded n={n} #{rep}"));
            }
        }
    }
    for n in 2..=9usize {
        let h = Matrix::from_vec(
            n,
            n,
            (0..n * n)
                .map(|k| 1.0 / ((k / n + k % n + 1) as f64))
                .collect(),
        )
        .unwrap();
        let b = vec![1.0; n];
        let want = exact_solve(&h, &b);
        let got = ferrostat::linalg::Cholesky::new(&h)
            .unwrap()
            .solve_refined(&h, &b)
            .unwrap();
        let e = got
            .iter()
            .zip(&want)
            .map(|(&g, &w)| ulps(g, w))
            .fold(0.0, f64::max);
        sch_ill.add(e, || format!("Hilbert n={n}"));
    }
    for s in [&slu, &sch, &slu_ill, &sch_ill] {
        s.print();
    }
}

fn main() {
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if which == "all" || which == "special" {
        special();
    }
    if which == "all" || which == "distributions" {
        distributions();
    }
    if which == "all" || which == "descriptive" {
        descriptive();
    }
    if which == "all" || which == "linalg" {
        linalg();
    }
}
