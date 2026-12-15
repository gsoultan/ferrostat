//! `tests/reference/distributions.rs`: distribution densities, CDFs,
//! quantiles and moments; maximum-likelihood fits; Python `statistics`
//! parity (NormalDist, quantiles, linear regression, KDE).

use ferrostat::bigfloat::special as sp;
use ferrostat::distributions::{self as fd, Continuous};

use crate::inputs::*;
use crate::mp::*;

#[derive(Clone, Copy)]
enum Cont {
    Normal(f64, f64),
    StudentT(f64),
    ChiSquared(f64),
    FisherF(f64, f64),
    Gamma(f64, f64),
    Beta(f64, f64),
    Exponential(f64),
    Uniform(f64, f64),
    LogNormal(f64, f64),
}

impl Cont {
    fn name(self) -> &'static str {
        match self {
            Cont::Normal(..) => "normal",
            Cont::StudentT(..) => "student_t",
            Cont::ChiSquared(..) => "chi_squared",
            Cont::FisherF(..) => "fisher_f",
            Cont::Gamma(..) => "gamma",
            Cont::Beta(..) => "beta",
            Cont::Exponential(..) => "exponential",
            Cont::Uniform(..) => "uniform",
            Cont::LogNormal(..) => "lognormal",
        }
    }

    fn params(self) -> Vec<f64> {
        match self {
            Cont::Normal(a, b)
            | Cont::FisherF(a, b)
            | Cont::Gamma(a, b)
            | Cont::Beta(a, b)
            | Cont::Uniform(a, b)
            | Cont::LogNormal(a, b) => vec![a, b],
            Cont::StudentT(a) | Cont::ChiSquared(a) | Cont::Exponential(a) => vec![a],
        }
    }

    /// ferrostat's own f64 distribution, used only to seed the quantile
    /// search.
    fn seed(self) -> Box<dyn Continuous> {
        match self {
            Cont::Normal(m, s) => Box::new(fd::Normal::new(m, s).unwrap()),
            Cont::StudentT(n) => Box::new(fd::StudentT::new(n).unwrap()),
            Cont::ChiSquared(k) => Box::new(fd::ChiSquared::new(k).unwrap()),
            Cont::FisherF(a, b) => Box::new(fd::FisherF::new(a, b).unwrap()),
            Cont::Gamma(k, t) => Box::new(fd::Gamma::new(k, t).unwrap()),
            Cont::Beta(a, b) => Box::new(fd::Beta::new(a, b).unwrap()),
            Cont::Exponential(r) => Box::new(fd::Exponential::new(r).unwrap()),
            Cont::Uniform(a, b) => Box::new(fd::Uniform::new(a, b).unwrap()),
            Cont::LogNormal(m, s) => Box::new(fd::LogNormal::new(m, s).unwrap()),
        }
    }

    fn support(self) -> (F, F) {
        match self {
            Cont::Normal(..) | Cont::StudentT(..) => (F::NEG_INFINITY, F::INFINITY),
            Cont::Beta(..) => (F::ZERO, F::ONE),
            Cont::Uniform(a, b) => (f(a), f(b)),
            _ => (F::ZERO, F::INFINITY),
        }
    }

    /// `(pdf, cdf, sf)` at `x`.
    fn exact(self, x: F) -> (F, F, F) {
        let zero_left = (F::ZERO, F::ZERO, F::ONE);
        let one = F::ONE;
        match self {
            Cont::Normal(m, s) => {
                let z = (x - f(m)) / f(s);
                (npdf(z) / f(s), ncdf(z), ncdf(-z))
            }
            Cont::StudentT(n) => {
                let n = f(n);
                let half = f(0.5);
                let ln_norm = sp::ln_gamma((n + one) * half)
                    - sp::ln_gamma(n * half)
                    - (n * F::pi()).ln() * half;
                let pdf = (ln_norm - (n + one) * half * (x * x / n).ln_1p()).exp();
                let y = n / (n + x * x);
                let tail = sp::beta_inc(n * half, half, y).unwrap() * half;
                let body = one - tail;
                if x.is_sign_negative() {
                    (pdf, tail, body)
                } else {
                    (pdf, body, tail)
                }
            }
            Cont::ChiSquared(k) => Cont::Gamma(k / 2.0, 2.0).exact(x),
            Cont::Exponential(r) => {
                if !(x > F::ZERO) {
                    return zero_left;
                }
                let r = f(r);
                let e = (-(r * x)).exp();
                (r * e, -((-(r * x)).exp_m1()), e)
            }
            Cont::Gamma(k, th) => {
                if !(x > F::ZERO) {
                    return zero_left;
                }
                let (k, th) = (f(k), f(th));
                let z = x / th;
                let pdf = ((k - one) * z.ln() - z - sp::ln_gamma(k)).exp() / th;
                (pdf, sp::gamma_p(k, z).unwrap(), sp::gamma_q(k, z).unwrap())
            }
            Cont::FisherF(d1, d2) => {
                if !(x > F::ZERO) {
                    return zero_left;
                }
                let (d1, d2) = (f(d1), f(d2));
                let (a, b) = (d1.mul_2exp(-1), d2.mul_2exp(-1));
                let ln_pdf = ((d1 * (d1 * x).ln() + d2 * d2.ln() - (d1 + d2) * (d1 * x + d2).ln())
                    .mul_2exp(-1))
                    - x.ln()
                    - sp::ln_beta(a, b).unwrap();
                let y = d1 * x / (d1 * x + d2);
                (
                    ln_pdf.exp(),
                    sp::beta_inc(a, b, y).unwrap(),
                    sp::beta_inc_c(a, b, y).unwrap(),
                )
            }
            Cont::Beta(a, b) => {
                if !(x > F::ZERO) {
                    return zero_left;
                }
                if x >= one {
                    return (F::ZERO, one, F::ZERO);
                }
                let (a, b) = (f(a), f(b));
                let ln_pdf =
                    (a - one) * x.ln() + (b - one) * (one - x).ln() - sp::ln_beta(a, b).unwrap();
                (
                    ln_pdf.exp(),
                    sp::beta_inc(a, b, x).unwrap(),
                    sp::beta_inc_c(a, b, x).unwrap(),
                )
            }
            Cont::Uniform(lo, hi) => {
                let (lo, hi) = (f(lo), f(hi));
                let c = ((x - lo) / (hi - lo)).max(F::ZERO).min(one);
                let pdf = if x >= lo && x <= hi {
                    one / (hi - lo)
                } else {
                    F::ZERO
                };
                (pdf, c, one - c)
            }
            Cont::LogNormal(m, s) => {
                if !(x > F::ZERO) {
                    return zero_left;
                }
                let z = (x.ln() - f(m)) / f(s);
                (npdf(z) / (f(s) * x), ncdf(z), ncdf(-z))
            }
        }
    }

    fn ppf(self, p: f64) -> f64 {
        let (lo, hi) = self.support();
        let seed = self.seed().ppf(p);
        let target = f(p);
        solve(
            |x| {
                let (pdf, cdf, _) = self.exact(x);
                (cdf - target, pdf)
            },
            lo,
            hi,
            seed,
        )
        .to_f64()
    }

    fn isf(self, q: f64) -> f64 {
        let (lo, hi) = self.support();
        let seed = self.seed().isf(q);
        let target = f(q);
        solve(
            |x| {
                let (pdf, _, sf) = self.exact(x);
                (target - sf, pdf)
            },
            lo,
            hi,
            seed,
        )
        .to_f64()
    }

    /// Mean, variance, skewness, excess kurtosis and entropy, with SciPy's
    /// conventions for moments that do not exist.
    fn moments(self) -> [F; 5] {
        let one = F::ONE;
        let (inf, nan) = (F::INFINITY, F::NAN);
        let half = f(0.5);
        let ln_2pi = F::pi().mul_2exp(1).ln();
        match self {
            Cont::Normal(m, s) => {
                let s = f(s);
                [
                    f(m),
                    s * s,
                    F::ZERO,
                    F::ZERO,
                    (ln_2pi + one).mul_2exp(-1) + s.ln(),
                ]
            }
            Cont::StudentT(n) => {
                let nf = f(n);
                let mean = if n > 1.0 { F::ZERO } else { inf };
                let var = if n > 2.0 {
                    nf / (nf - f(2.0))
                } else if n > 1.0 {
                    inf
                } else {
                    nan
                };
                let skew = if n > 3.0 { F::ZERO } else { nan };
                let kurt = if n > 4.0 {
                    f(6.0) / (nf - f(4.0))
                } else if n > 2.0 {
                    inf
                } else {
                    nan
                };
                let a = (nf + one) * half;
                let b = nf * half;
                let ent = a * (sp::digamma(a) - sp::digamma(b))
                    + nf.sqrt().ln()
                    + sp::ln_beta(b, half).unwrap();
                [mean, var, skew, kurt, ent]
            }
            Cont::ChiSquared(k) => {
                let kf = f(k);
                let h = kf * half;
                let ent = h + (f(2.0)).ln() + sp::ln_gamma(h) + (one - h) * sp::digamma(h);
                [kf, kf.mul_2exp(1), (f(8.0) / kf).sqrt(), f(12.0) / kf, ent]
            }
            Cont::Exponential(r) => {
                let r = f(r);
                [one / r, one / (r * r), f(2.0), f(6.0), one - r.ln()]
            }
            Cont::Gamma(k, th) => {
                let (k, th) = (f(k), f(th));
                let ent = k + th.ln() + sp::ln_gamma(k) + (one - k) * sp::digamma(k);
                [k * th, k * th * th, f(2.0) / k.sqrt(), f(6.0) / k, ent]
            }
            Cont::FisherF(d1, d2) => {
                let (a, b) = (f(d1), f(d2));
                let two = f(2.0);
                let mean = if d2 > 2.0 { b / (b - two) } else { inf };
                let var = if d2 > 4.0 {
                    two * b * b * (a + b - two) / (a * (b - two).square() * (b - f(4.0)))
                } else {
                    inf
                };
                let skew = if d2 > 6.0 {
                    (two * a + b - two) * (f(8.0) * (b - f(4.0))).sqrt()
                        / ((b - f(6.0)) * (a * (a + b - two)).sqrt())
                } else {
                    nan
                };
                let kurt = if d2 > 8.0 {
                    f(12.0)
                        * (a * (f(5.0) * b - f(22.0)) * (a + b - two)
                            + (b - f(4.0)) * (b - two).square())
                        / (a * (b - f(6.0)) * (b - f(8.0)) * (a + b - two))
                } else {
                    nan
                };
                let (ha, hb) = (a * half, b * half);
                let ent = sp::ln_gamma(ha) + sp::ln_gamma(hb) - sp::ln_gamma(ha + hb)
                    + (one - ha) * sp::digamma(ha)
                    - (one + hb) * sp::digamma(hb)
                    + (ha + hb) * sp::digamma(ha + hb)
                    + (b / a).ln();
                [mean, var, skew, kurt, ent]
            }
            Cont::Beta(a, b) => {
                let (a, b) = (f(a), f(b));
                let s = a + b;
                let two = f(2.0);
                let ent = sp::ln_beta(a, b).unwrap()
                    - (a - one) * sp::digamma(a)
                    - (b - one) * sp::digamma(b)
                    + (s - two) * sp::digamma(s);
                [
                    a / s,
                    a * b / (s * s * (s + one)),
                    two * (b - a) * (s + one).sqrt() / ((s + two) * (a * b).sqrt()),
                    f(6.0) * ((a - b).square() * (s + one) - a * b * (s + two))
                        / (a * b * (s + two) * (s + f(3.0))),
                    ent,
                ]
            }
            Cont::Uniform(lo, hi) => {
                let (lo, hi) = (f(lo), f(hi));
                let w = hi - lo;
                [(lo + hi) * half, w * w / f(12.0), F::ZERO, -f(1.2), w.ln()]
            }
            Cont::LogNormal(m, s) => {
                let (m, s) = (f(m), f(s));
                let s2 = s * s;
                let em1 = s2.exp_m1();
                [
                    (m + s2 * half).exp(),
                    em1 * (m.mul_2exp(1) + s2).exp(),
                    (s2.exp() + f(2.0)) * em1.sqrt(),
                    (f(4.0) * s2).exp()
                        + f(2.0) * (f(3.0) * s2).exp()
                        + f(3.0) * (f(2.0) * s2).exp()
                        - f(6.0),
                    m + half + s.ln() + ln_2pi * half,
                ]
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Disc {
    Binomial(u64, f64),
    Poisson(f64),
}

impl Disc {
    fn name(self) -> &'static str {
        match self {
            Disc::Binomial(..) => "binomial",
            Disc::Poisson(..) => "poisson",
        }
    }

    fn params(self) -> Vec<f64> {
        match self {
            Disc::Binomial(n, p) => vec![n as f64, p],
            Disc::Poisson(l) => vec![l],
        }
    }

    /// `(pmf, cdf, sf)` at `k`.
    fn exact(self, k: u64) -> (F, F, F) {
        let one = F::ONE;
        match self {
            Disc::Binomial(n, p) => {
                if k > n {
                    return (F::ZERO, one, F::ZERO);
                }
                let pf = f(p);
                let q = one - pf;
                let mut c = F::ONE;
                let kk = k.min(n - k);
                for i in 0..kk {
                    c = c * fu(n - i) / fu(i + 1);
                }
                let pmf = c * pf.powi(k as i64) * q.powi((n - k) as i64);
                if k >= n {
                    return (pmf, one, F::ZERO);
                }
                let (a, b) = (fu(k + 1), fu(n - k));
                (
                    pmf,
                    sp::beta_inc_c(a, b, pf).unwrap(),
                    sp::beta_inc(a, b, pf).unwrap(),
                )
            }
            Disc::Poisson(l) => {
                let lf = f(l);
                let kf = fu(k);
                let pmf = (kf * lf.ln() - lf - sp::ln_gamma(kf + one)).exp();
                (
                    pmf,
                    sp::gamma_q(kf + one, lf).unwrap(),
                    sp::gamma_p(kf + one, lf).unwrap(),
                )
            }
        }
    }

    fn upper(self) -> u64 {
        match self {
            Disc::Binomial(n, _) => n,
            Disc::Poisson(l) => (l + 60.0 * l.sqrt() + 200.0) as u64,
        }
    }

    /// Smallest `k` with `pred(k)`, for a predicate that is monotone in `k`.
    fn search(self, pred: impl Fn(u64) -> bool) -> u64 {
        let (mut lo, mut hi) = (0u64, self.upper());
        if pred(0) {
            return 0;
        }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if pred(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    }

    fn ppf(self, p: f64) -> u64 {
        self.search(|k| self.exact(k).1 >= f(p))
    }

    fn isf(self, q: f64) -> u64 {
        self.search(|k| self.exact(k).2 <= f(q))
    }

    fn moments(self) -> [F; 5] {
        let one = F::ONE;
        let (mean, var, skew, kurt) = match self {
            Disc::Binomial(n, p) => {
                let (n, p) = (fu(n), f(p));
                let q = one - p;
                let v = n * p * q;
                (
                    n * p,
                    v,
                    (one - p.mul_2exp(1)) / v.sqrt(),
                    (one - f(6.0) * p * q) / v,
                )
            }
            Disc::Poisson(l) => {
                let l = f(l);
                (l, l, one / l.sqrt(), one / l)
            }
        };
        // Entropy: −Σ p ln p over mean ± 50σ (and the whole support for a
        // binomial when that is smaller).
        let (m, s) = (mean.to_f64(), var.sqrt().to_f64());
        let lo = (m - 50.0 * s - 50.0).max(0.0) as u64;
        let mut hi = (m + 50.0 * s + 50.0) as u64;
        if let Disc::Binomial(n, _) = self {
            hi = hi.min(n);
        }
        let mut h = F::ZERO;
        for k in lo..=hi {
            let pk = self.exact_pmf(k);
            if pk > F::ZERO {
                h -= pk * pk.ln();
            }
        }
        [mean, var, skew, kurt, h]
    }

    fn exact_pmf(self, k: u64) -> F {
        match self {
            Disc::Binomial(n, p) => {
                if k > n {
                    return F::ZERO;
                }
                let lc =
                    sp::ln_gamma(fu(n + 1)) - sp::ln_gamma(fu(k + 1)) - sp::ln_gamma(fu(n - k + 1));
                let pf = f(p);
                (lc + fu(k) * pf.ln() + fu(n - k) * (F::ONE - pf).ln()).exp()
            }
            Disc::Poisson(_) => self.exact(k).0,
        }
    }
}

const PROBS: [f64; 10] = [
    1e-12,
    1e-6,
    0.01,
    0.05,
    0.3,
    0.5,
    0.7,
    0.95,
    0.99,
    1.0 - 1e-6,
];
const X_PROBS: [f64; 9] = [1e-9, 1e-3, 0.1, 0.4, 0.5, 0.75, 0.97, 0.9999, 1.0 - 1e-9];

/// `float(f"{x:.6g}")`.
fn six_digits(x: f64) -> f64 {
    format!("{x:.5e}").parse().unwrap()
}

fn continuous(out: &mut Vec<String>) {
    let cases = [
        Cont::Normal(0.0, 1.0),
        Cont::Normal(3500.0, 600.0),
        Cont::Normal(-2.0, 0.01),
        Cont::StudentT(1.0),
        Cont::StudentT(2.5),
        Cont::StudentT(10.0),
        Cont::StudentT(300.0),
        Cont::ChiSquared(1.0),
        Cont::ChiSquared(3.5),
        Cont::ChiSquared(50.0),
        Cont::ChiSquared(1000.0),
        Cont::FisherF(1.0, 1.0),
        Cont::FisherF(3.0, 12.0),
        Cont::FisherF(10.0, 50.0),
        Cont::FisherF(100.0, 7.0),
        Cont::Gamma(0.3, 2.0),
        Cont::Gamma(1.0, 1.0),
        Cont::Gamma(5.0, 0.5),
        Cont::Gamma(200.0, 3.0),
        Cont::Beta(0.5, 0.5),
        Cont::Beta(2.0, 5.0),
        Cont::Beta(0.3, 7.0),
        Cont::Beta(50.0, 80.0),
        Cont::Exponential(0.5),
        Cont::Exponential(3.0),
        Cont::Uniform(-1.0, 4.0),
        Cont::LogNormal(0.0, 1.0),
        Cont::LogNormal(1.5, 0.3),
    ];
    out.push("pub const CONTINUOUS: &[ContCase] = &[".into());
    for d in cases {
        let mut xs: Vec<f64> = X_PROBS.iter().map(|&p| six_digits(d.ppf(p))).collect();
        xs.sort_by(f64::total_cmp);
        xs.dedup();
        if let Cont::Beta(..) = d {
            // Rounding can land on an endpoint, where the density is a limit.
            xs.retain(|&x| x > 0.0 && x < 1.0);
        }
        let pts: Vec<String> = xs
            .iter()
            .map(|&x| {
                let (pdf, cdf, sf) = d.exact(f(x));
                tup(&[x, pdf.to_f64(), ln(pdf).to_f64(), cdf.to_f64(), sf.to_f64()])
            })
            .collect();
        let qs: Vec<String> = PROBS
            .iter()
            .map(|&p| tup(&[p, d.ppf(p), d.isf(p)]))
            .collect();
        let m = d.moments();
        out.push(format!(
            "    ContCase {{ name: \"{}\", params: {},\n        points: &[{}],\n        quantiles: &[{}],\n        moments: [{}] }},",
            d.name(),
            arr(&d.params()),
            pts.join(", "),
            qs.join(", "),
            m.iter().map(|&v| litf(v)).collect::<Vec<_>>().join(", ")
        ));
        eprintln!("done {} {:?}", d.name(), d.params());
    }
    out.push("];\n".into());
}

fn discrete(out: &mut Vec<String>) {
    let cases = [
        Disc::Binomial(10, 0.3),
        Disc::Binomial(1, 0.5),
        Disc::Binomial(200, 0.97),
        Disc::Binomial(5000, 0.01),
        Disc::Poisson(0.7),
        Disc::Poisson(4.0),
        Disc::Poisson(120.0),
        Disc::Poisson(10000.0),
    ];
    out.push("pub const DISCRETE: &[DiscCase] = &[".into());
    for d in cases {
        let mut ks: Vec<u64> = X_PROBS.iter().map(|&p| d.ppf(p)).collect();
        ks.push(0);
        ks.sort_unstable();
        ks.dedup();
        let pts: Vec<String> = ks
            .iter()
            .map(|&k| {
                let (pmf, cdf, sf) = d.exact(k);
                format!(
                    "({k}, {}, {}, {}, {})",
                    litf(pmf),
                    litf(ln(pmf)),
                    litf(cdf),
                    litf(sf)
                )
            })
            .collect();
        let qs: Vec<String> = PROBS
            .iter()
            .map(|&p| tup(&[p, d.ppf(p) as f64, d.isf(p) as f64]))
            .collect();
        let m = d.moments();
        out.push(format!(
            "    DiscCase {{ name: \"{}\", params: {},\n        points: &[{}],\n        quantiles: &[{}],\n        moments: [{}] }},",
            d.name(),
            arr(&d.params()),
            pts.join(", "),
            qs.join(", "),
            m.iter().map(|&v| litf(v)).collect::<Vec<_>>().join(", ")
        ));
        eprintln!("done {} {:?}", d.name(), d.params());
    }
    out.push("];\n".into());
}

/// Exact maximum-likelihood fits.
fn fits(out: &mut Vec<String>) {
    out.push(format!(
        "pub const FIT_POSITIVE: &[f64] = {};",
        arr(FIT_POSITIVE)
    ));
    out.push(format!("pub const FIT_UNIT: &[f64] = {};", arr(FIT_UNIT)));
    let n = fu(FIT_POSITIVE.len() as u64);
    // Gamma (location 0): ln k − ψ(k) = ln(mean) − mean(ln x), θ = mean / k.
    let m = mean(FIT_POSITIVE);
    let mean_ln = sum(FIT_POSITIVE.iter().map(|&x| f(x).ln())) / n;
    let s = m.ln() - mean_ln;
    let seed = (3.0 - s.to_f64() + ((s.to_f64() - 3.0).powi(2) + 24.0 * s.to_f64()).sqrt())
        / (12.0 * s.to_f64());
    // g(k) = ψ(k) − ln k + s is increasing in k.
    let k = solve(
        |k| (sp::digamma(k) - k.ln() + s, sp::trigamma(k) - F::ONE / k),
        F::ZERO,
        F::INFINITY,
        seed,
    );
    out.push(format!(
        "/// (shape, scale)\npub const FIT_GAMMA: (f64, f64) = {};",
        tup(&[k.to_f64(), (m / k).to_f64()])
    ));
    // Beta: ψ(a) − ψ(a+b) = mean ln x, ψ(b) − ψ(a+b) = mean ln(1 − x),
    // by two-dimensional Newton from the method-of-moments estimate.
    let nu = fu(FIT_UNIT.len() as u64);
    let l1 = sum(FIT_UNIT.iter().map(|&x| f(x).ln())) / nu;
    let l2 = sum(FIT_UNIT.iter().map(|&x| (F::ONE - f(x)).ln())) / nu;
    let mu = mean(FIT_UNIT);
    let v = ssd(FIT_UNIT) / nu;
    let common = mu * (F::ONE - mu) / v - F::ONE;
    let (mut a, mut b) = (mu * common, (F::ONE - mu) * common);
    for _ in 0..200 {
        let pab = sp::digamma(a + b);
        let g1 = sp::digamma(a) - pab - l1;
        let g2 = sp::digamma(b) - pab - l2;
        let tab = sp::trigamma(a + b);
        let (j11, j12, j22) = (sp::trigamma(a) - tab, -tab, sp::trigamma(b) - tab);
        let det = j11 * j22 - j12 * j12;
        let da = (g1 * j22 - g2 * j12) / det;
        let db = (j11 * g2 - j12 * g1) / det;
        a -= da;
        b -= db;
        if (da.abs() + db.abs()) < F::exp2i(-450) {
            break;
        }
    }
    out.push(format!(
        "/// (a, b)\npub const FIT_BETA: (f64, f64) = {};",
        tup(&[a.to_f64(), b.to_f64()])
    ));
    // Log-normal: mean and population sd of the logs.
    let logs: Vec<F> = FIT_POSITIVE.iter().map(|&x| f(x).ln()).collect();
    let ml = sum(logs.iter().copied()) / n;
    let sl = (sum(logs.iter().map(|&l| (l - ml).square())) / n).sqrt();
    out.push(format!(
        "/// (mu, sigma)\npub const FIT_LOGNORMAL: (f64, f64) = {};",
        tup(&[ml.to_f64(), sl.to_f64()])
    ));
    let sd = (ssd(FIT_POSITIVE) / n).sqrt();
    out.push(format!(
        "/// (mu, sigma)\npub const FIT_NORMAL: (f64, f64) = {};\n",
        tup(&[m.to_f64(), sd.to_f64()])
    ));
}

/// Python's `statistics.quantiles(data, n=n, method=method)`.
fn py_quantiles(data: &[f64], n: u64, method: &str) -> Vec<f64> {
    let s = sorted(data);
    let ld = s.len() as u64;
    if ld == 1 {
        return vec![s[0]; (n - 1) as usize];
    }
    let nf = fu(n);
    (1..n)
        .map(|i| {
            let v = if method == "inclusive" {
                let m = ld - 1;
                let j = i * m / n;
                let delta = i * m - j * n;
                (f(s[j as usize]) * fu(n - delta) + f(s[j as usize + 1]) * fu(delta)) / nf
            } else {
                let m = ld + 1;
                let j = (i * m / n).clamp(1, ld - 1);
                let delta = i as i64 * m as i64 - j as i64 * n as i64;
                (f(s[j as usize - 1]) * F::from(n as i64 - delta)
                    + f(s[j as usize]) * F::from(delta))
                    / nf
            };
            v.to_f64()
        })
        .collect()
}

/// Kernel `(K(t), W(t))` as Python's `statistics.kde` defines them, and
/// whether the kernel has bounded support `[−1, 1]`. Like Python, the
/// formulas are applied as is to every point Python selects; the
/// selection itself is done by [`kde`].
fn kernel(name: &str, t: F) -> (F, F, bool) {
    let one = F::ONE;
    let half = f(0.5);
    let pi = F::pi();
    let cosh = |t: F| (t.exp() + (-t).exp()).mul_2exp(-1);
    match name {
        "normal" => (npdf(t), ncdf(t), false),
        "logistic" => (half / (one + cosh(t)), one - one / (t.exp() + one), false),
        "sigmoid" => ((one / pi) / cosh(t), (f(2.0) / pi) * t.exp().atan(), false),
        "rectangular" => (half, half * t + half, true),
        "triangular" => {
            let w = if t.is_sign_negative() {
                t * t * half + t + half
            } else {
                -(t * t * half) + t + half
            };
            (one - t.abs(), w, true)
        }
        "parabolic" => (
            f(0.75) * (one - t * t),
            -(t.powi(3)) / f(4.0) + f(3.0) * t / f(4.0) + half,
            true,
        ),
        "quartic" => (
            f(15.0) / f(16.0) * (one - t * t).square(),
            f(3.0) / f(16.0) * t.powi(5) - f(5.0) / f(8.0) * t.powi(3)
                + f(15.0) / f(16.0) * t
                + half,
            true,
        ),
        "triweight" => (
            f(35.0) / f(32.0) * (one - t * t).powi(3),
            f(35.0) / f(32.0)
                * (-(t.powi(7)) / f(7.0) + f(3.0) * t.powi(5) / f(5.0) - t.powi(3) + t)
                + half,
            true,
        ),
        "cosine" => (
            pi / f(4.0) * (pi * t * half).cos(),
            half * (pi * t * half).sin() + half,
            true,
        ),
        _ => unreachable!(),
    }
}

/// Python's `statistics.kde(data, h, kernel)` pdf and cdf at `x`. For
/// bounded kernels Python selects the supported points by bisecting the
/// sorted data at `x ± h` in `f64`, and counts every point below the
/// window as fully accumulated; that selection is reproduced exactly.
fn kde(data: &[f64], h: f64, name: &str, x: f64) -> (F, F) {
    let s = sorted(data);
    let n = fu(s.len() as u64);
    let hf = f(h);
    let bounded = kernel(name, F::ZERO).2;
    let (below, window): (usize, &[f64]) = if bounded {
        let bandwidth = h * 1.0;
        let i = s.partition_point(|&v| v < x - bandwidth);
        let j = s.partition_point(|&v| v <= x + bandwidth);
        (i, &s[i..j])
    } else {
        (0, &s[..])
    };
    let (mut pdf, mut cdf) = (F::ZERO, fu(below as u64));
    for &xi in window {
        let (k, w, _) = kernel(name, (f(x) - f(xi)) / hf);
        pdf += k;
        cdf += w;
    }
    (pdf / (n * hf), cdf / n)
}

fn python_statistics(out: &mut Vec<String>) {
    out.push(format!("pub const SAMPLE: &[f64] = {};", arr(SAMPLE)));
    let n = fu(SAMPLE.len() as u64);
    let mu = mean(SAMPLE);
    let sd = (ssd(SAMPLE) / (n - F::ONE)).sqrt();
    out.push(format!(
        "/// NormalDist.from_samples(SAMPLE): (mu, sigma)\npub const FROM_SAMPLES: (f64, f64) = {};",
        tup(&[mu.to_f64(), sd.to_f64()])
    ));
    let pairs = [
        ((2.4, 1.6), (3.2, 2.0)),
        ((0.0, 1.0), (0.0, 1.0)),
        ((0.0, 1.0), (1.5, 1.0)),
        ((10.0, 0.5), (11.0, 3.0)),
    ];
    let rows: Vec<String> = pairs
        .iter()
        .map(|&((m1, s1), (m2, s2))| {
            let ov = overlap((f(m1), f(s1)), (f(m2), f(s2)));
            tup(&[m1, s1, m2, s2, ov.to_f64()])
        })
        .collect();
    out.push(format!(
        "/// (mu1, s1, mu2, s2, overlap)\npub const OVERLAP: &[(f64, f64, f64, f64, f64)] = &[{}];",
        rows.join(", ")
    ));
    let deciles: Vec<f64> = (1..10)
        .map(|i| {
            let p = i as f64 / 10.0;
            let z = sp::erfc_inv(f(2.0) * (F::ONE - f(p))).unwrap() * F::from(2.0).sqrt();
            (f(100.0) + f(15.0) * z).to_f64()
        })
        .collect();
    out.push(format!(
        "/// NormalDist(100, 15).quantiles(10)\npub const NORMAL_DECILES: &[f64] = {};",
        arr(&deciles)
    ));
    let mut rows = Vec::new();
    for n in [2u64, 3, 4, 10, 100] {
        for method in ["exclusive", "inclusive"] {
            for len in [SAMPLE.len(), 3, 1] {
                let q = py_quantiles(&SAMPLE[..len], n, method);
                rows.push(format!("({n}, \"{method}\", {len}, {})", arr(&q)));
            }
        }
    }
    out.push(format!(
        "/// (n, method, how many leading SAMPLE values, cut points)\npub const QUANTILE_CUTS: &[(usize, &str, usize, &[f64])] = &[\n    {}\n];",
        rows.join(",\n    ")
    ));
    out.push(format!("pub const LR_X: &[f64] = {};", arr(LR_X)));
    out.push(format!("pub const LR_Y: &[f64] = {};", arr(LR_Y)));
    let (mx, my) = (mean(LR_X), mean(LR_Y));
    let sxy = sum(LR_X
        .iter()
        .zip(LR_Y)
        .map(|(&x, &y)| (f(x) - mx) * (f(y) - my)));
    let sxx = sum(LR_X.iter().map(|&x| (f(x) - mx).square()));
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let prop = sum(LR_X.iter().zip(LR_Y).map(|(&x, &y)| f(x) * f(y)))
        / sum(LR_X.iter().map(|&x| f(x).square()));
    out.push(format!(
        "/// (slope, intercept) and proportional slope\npub const LR: (f64, f64, f64) = {};",
        tup(&[slope.to_f64(), intercept.to_f64(), prop.to_f64()])
    ));

    out.push(format!("pub const KDE_DATA: &[f64] = {};", arr(KDE_DATA)));
    let kx = [-6.0, -2.1, -1.0, 0.0, 0.3, 2.5, 5.5, 7.9, 12.0];
    let kernels = [
        "normal",
        "logistic",
        "sigmoid",
        "rectangular",
        "triangular",
        "parabolic",
        "quartic",
        "triweight",
        "cosine",
    ];
    let mut rows = Vec::new();
    for k in kernels {
        for h in [0.7, 1.5] {
            let vals: Vec<String> = kx
                .iter()
                .map(|&x| {
                    let (pdf, cdf) = kde(KDE_DATA, h, k, x);
                    tup(&[x, pdf.to_f64(), cdf.to_f64()])
                })
                .collect();
            rows.push(format!("(\"{k}\", {}, &[{}])", lit(h), vals.join(", ")));
        }
    }
    out.push(format!(
        "/// (kernel, h, [(x, pdf, cdf)])\npub const KDE: &[(&str, f64, &[(f64, f64, f64)])] = &[\n    {}\n];",
        rows.join(",\n    ")
    ));
    // scipy.stats.gaussian_kde(SAMPLE): Scott n^(−1/5), Silverman
    // (3n/4)^(−1/5), times the sample standard deviation.
    let fifth = -F::ONE / f(5.0);
    let scott = n.powf(fifth) * sd;
    let silverman = (n * f(0.75)).powf(fifth) * sd;
    let pdf3 = sum(SAMPLE.iter().map(|&xi| npdf((f(3.0) - f(xi)) / scott))) / (n * scott);
    out.push(format!(
        "/// gaussian_kde(SAMPLE) bandwidths (scott, silverman) and pdf at 3.0\npub const GAUSSIAN_KDE: (f64, f64, f64) = {};",
        tup(&[scott.to_f64(), silverman.to_f64(), pdf3.to_f64()])
    ));
}

/// Python's `NormalDist.overlap` (Inman and Bradley), in high precision.
fn overlap(x: (F, F), y: (F, F)) -> F {
    let (x, y) = if (y.1, y.0) < (x.1, x.0) {
        (y, x)
    } else {
        (x, y)
    };
    let (xv, yv) = (x.1 * x.1, y.1 * y.1);
    let dv = yv - xv;
    let dm = (y.0 - x.0).abs();
    let one = F::ONE;
    if dv.is_zero() {
        return one - sp::erf(dm / (f(2.0) * x.1 * F::from(2.0).sqrt()));
    }
    let a = x.0 * yv - y.0 * xv;
    let b = x.1 * y.1 * (dm * dm + dv * (yv / xv).ln()).sqrt();
    let x1 = (a + b) / dv;
    let x2 = (a - b) / dv;
    let cdf = |d: (F, F), t: F| ncdf((t - d.0) / d.1);
    one - ((cdf(y, x1) - cdf(x, x1)).abs() + (cdf(y, x2) - cdf(x, x2)).abs())
}

pub fn run() {
    let mut out = vec![
        "// @generated by `cargo run --release --features bigfloat --example gen_reference -- distributions`."
            .to_string(),
        "// Every value is computed with ferrostat::bigfloat at 512 bits and rounded once. Do not edit.\n"
            .to_string(),
        "#![allow(clippy::all, clippy::unreadable_literal, dead_code)]\n".to_string(),
        "/// One continuous distribution: points are (x, pdf, ln_pdf, cdf, sf),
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
"
        .to_string(),
    ];
    continuous(&mut out);
    discrete(&mut out);
    fits(&mut out);
    python_statistics(&mut out);
    println!("{}", out.join("\n"));
}
