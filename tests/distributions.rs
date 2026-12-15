//! Compares distributions, KDE and the Python `statistics` equivalents
//! against exact reference values that follow SciPy's and Python's
//! definitions.
//!
//! The values live in `tests/reference/distributions.rs`, computed at 512
//! bits by `examples/gen_reference` (`cargo run --release --features
//! bigfloat --example gen_reference -- distributions`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]

#[path = "reference/distributions.rs"]
mod data;

use data::*;
use ferrostat::density::{scott_bandwidth, silverman_bandwidth, Kde, Kernel};
use ferrostat::descriptive::{
    linear_regression, linear_regression_through_origin, quantile_cuts, CutMethod,
};
use ferrostat::distributions::*;
use ferrostat::random::Rng;

/// Asserts `got` matches `want` to a relative tolerance `rel`, or an
/// absolute tolerance `abs` near zero. NaN matches NaN.
#[track_caller]
fn close(what: &str, got: f64, want: f64, rel: f64, abs: f64) {
    if want.is_nan() {
        assert!(got.is_nan(), "{what}: got {got}, want NaN");
        return;
    }
    if want.is_infinite() {
        assert_eq!(got, want, "{what}");
        return;
    }
    let err = (got - want).abs();
    assert!(
        err <= rel * want.abs() || err <= abs,
        "{what}: got {got:e}, want {want:e} (rel err {:e})",
        err / want.abs()
    );
}

fn make_continuous(name: &str, p: &[f64]) -> Box<dyn Continuous> {
    match name {
        "normal" => Box::new(Normal::new(p[0], p[1]).unwrap()),
        "student_t" => Box::new(StudentT::new(p[0]).unwrap()),
        "chi_squared" => Box::new(ChiSquared::new(p[0]).unwrap()),
        "fisher_f" => Box::new(FisherF::new(p[0], p[1]).unwrap()),
        "gamma" => Box::new(Gamma::new(p[0], p[1]).unwrap()),
        "beta" => Box::new(Beta::new(p[0], p[1]).unwrap()),
        "exponential" => Box::new(Exponential::new(p[0]).unwrap()),
        "uniform" => Box::new(Uniform::new(p[0], p[1]).unwrap()),
        "lognormal" => Box::new(LogNormal::new(p[0], p[1]).unwrap()),
        _ => unreachable!("{name}"),
    }
}

fn make_discrete(name: &str, p: &[f64]) -> Box<dyn Discrete> {
    match name {
        "binomial" => Box::new(Binomial::new(p[0] as u64, p[1]).unwrap()),
        "poisson" => Box::new(Poisson::new(p[0]).unwrap()),
        _ => unreachable!("{name}"),
    }
}

#[test]
fn continuous_against_scipy() {
    for case in CONTINUOUS {
        let d = make_continuous(case.name, case.params);
        let id = format!("{}{:?}", case.name, case.params);
        for &(x, pdf, ln_pdf, cdf, sf) in case.points {
            close(&format!("{id}.pdf({x})"), d.pdf(x), pdf, 1e-12, 1e-300);
            close(
                &format!("{id}.ln_pdf({x})"),
                d.ln_pdf(x),
                ln_pdf,
                1e-12,
                1e-12,
            );
            close(&format!("{id}.cdf({x})"), d.cdf(x), cdf, 1e-11, 1e-300);
            close(&format!("{id}.sf({x})"), d.sf(x), sf, 1e-11, 1e-300);
        }
        for &(p, ppf, isf) in case.quantiles {
            close(&format!("{id}.ppf({p})"), d.ppf(p), ppf, 1e-10, 1e-300);
            close(&format!("{id}.isf({p})"), d.isf(p), isf, 1e-10, 1e-300);
        }
        let [mut mean, var, skew, kurt, ent] = case.moments;
        if case.name == "student_t" && case.params[0] <= 1.0 {
            // SciPy reports inf; the mean of t(ν <= 1) does not exist, and
            // ferrostat says NaN.
            mean = f64::NAN;
        }
        close(&format!("{id}.mean"), d.mean(), mean, 1e-13, 1e-15);
        close(&format!("{id}.variance"), d.variance(), var, 1e-13, 1e-15);
        close(&format!("{id}.skewness"), d.skewness(), skew, 1e-12, 1e-14);
        close(&format!("{id}.kurtosis"), d.kurtosis(), kurt, 1e-12, 1e-14);
        close(&format!("{id}.entropy"), d.entropy(), ent, 1e-12, 1e-13);
    }
}

#[test]
fn discrete_against_scipy() {
    for case in DISCRETE {
        let d = make_discrete(case.name, case.params);
        let id = format!("{}{:?}", case.name, case.params);
        for &(k, pmf, ln_pmf, cdf, sf) in case.points {
            close(&format!("{id}.pmf({k})"), d.pmf(k), pmf, 1e-12, 1e-300);
            close(
                &format!("{id}.ln_pmf({k})"),
                d.ln_pmf(k),
                ln_pmf,
                1e-12,
                1e-12,
            );
            // The incomplete gamma behind Poisson tails loses ~√λ ulps for
            // very large λ (a Temme expansion would fix this; see the
            // roadmap), so λ = 10⁴ gets a looser bound.
            let rel = if d.mean() > 1000.0 { 1e-10 } else { 1e-11 };
            close(&format!("{id}.cdf({k})"), d.cdf(k), cdf, rel, 1e-300);
            close(&format!("{id}.sf({k})"), d.sf(k), sf, rel, 1e-300);
        }
        for &(p, ppf, isf) in case.quantiles {
            close(&format!("{id}.ppf({p})"), d.ppf(p), ppf, 0.0, 0.0);
            close(&format!("{id}.isf({p})"), d.isf(p), isf, 0.0, 0.0);
        }
        let [mean, var, skew, kurt, ent] = case.moments;
        close(&format!("{id}.mean"), d.mean(), mean, 1e-13, 1e-15);
        close(&format!("{id}.variance"), d.variance(), var, 1e-13, 1e-15);
        close(&format!("{id}.skewness"), d.skewness(), skew, 1e-12, 1e-14);
        close(&format!("{id}.kurtosis"), d.kurtosis(), kurt, 1e-12, 1e-14);
        close(&format!("{id}.entropy"), d.entropy(), ent, 1e-12, 1e-13);
    }
}

#[test]
fn round_trips() {
    for case in CONTINUOUS {
        let d = make_continuous(case.name, case.params);
        for p in [1e-8, 0.02, 0.37, 0.5, 0.81, 0.999] {
            let x = d.ppf(p);
            // A uniform quantile near `low` is rounded relative to `low`.
            let abs = if case.name == "uniform" { 1e-15 } else { 0.0 };
            close(
                &format!("{} cdf(ppf({p}))", case.name),
                d.cdf(x),
                p,
                1e-11,
                abs,
            );
            let y = d.isf(p);
            // Skip when the quantile sits so close to 1 that x itself
            // cannot carry the tail (beta near its upper end).
            if !(case.name == "beta" && 1.0 - y < 1e-6) {
                close(
                    &format!("{} sf(isf({p}))", case.name),
                    d.sf(y),
                    p,
                    1e-11,
                    abs,
                );
            }
        }
    }
}

#[test]
fn maximum_likelihood_fits() {
    let g = Gamma::fit(FIT_POSITIVE).unwrap();
    close("gamma shape", g.shape(), FIT_GAMMA.0, 1e-7, 0.0);
    close("gamma scale", g.scale(), FIT_GAMMA.1, 1e-7, 0.0);
    let b = Beta::fit(FIT_UNIT).unwrap();
    close("beta a", b.a(), FIT_BETA.0, 1e-6, 0.0);
    close("beta b", b.b(), FIT_BETA.1, 1e-6, 0.0);
    let l = LogNormal::fit(FIT_POSITIVE).unwrap();
    close("lognormal mu", l.mu(), FIT_LOGNORMAL.0, 1e-12, 0.0);
    close("lognormal sigma", l.sigma(), FIT_LOGNORMAL.1, 1e-12, 0.0);
    let n = Normal::fit(FIT_POSITIVE).unwrap();
    close("normal mu", n.mu(), FIT_NORMAL.0, 1e-12, 0.0);
    close("normal sigma", n.sigma(), FIT_NORMAL.1, 1e-12, 0.0);
    let e = Exponential::fit(FIT_POSITIVE).unwrap();
    close("exponential mean", e.mean(), FIT_NORMAL.0, 1e-12, 0.0);
    assert!(Gamma::fit(&[2.0, 2.0, 2.0]).is_err());
    assert!(Beta::fit(&[0.5, 1.0]).is_err());
    assert!(Exponential::fit(&[1.0, -1.0]).is_err());
    assert!(Poisson::fit(&[0, 0]).is_err());
    close(
        "poisson fit",
        Poisson::fit(&[1, 2, 6]).unwrap().lambda(),
        3.0,
        0.0,
        0.0,
    );
    close(
        "binomial fit",
        Binomial::fit(10, &[3, 5]).unwrap().p(),
        0.4,
        1e-15,
        0.0,
    );
}

#[test]
fn invalid_parameters_are_errors() {
    assert!(Normal::new(0.0, 0.0).is_err());
    assert!(Normal::new(f64::NAN, 1.0).is_err());
    assert!(StudentT::new(-1.0).is_err());
    assert!(FisherF::new(1.0, f64::INFINITY).is_err());
    assert!(Gamma::new(0.0, 1.0).is_err());
    assert!(Beta::new(1.0, -2.0).is_err());
    assert!(Uniform::new(2.0, 2.0).is_err());
    assert!(Binomial::new(5, 1.5).is_err());
    assert!(Poisson::new(0.0).is_err());
    let z = Normal::standard();
    assert!(z.ppf(1.5).is_nan());
    assert!(z.ppf(f64::NAN).is_nan());
    assert!(Binomial::new(5, 0.5).unwrap().ppf(-0.1).is_nan());
}

/// Checks the sample mean and variance of `n` draws against the
/// distribution's moments, within 6 standard errors.
#[track_caller]
fn check_sampler(what: &str, draws: &[f64], mean: f64, var: f64, kurt: f64) {
    let n = draws.len() as f64;
    let m = draws.iter().sum::<f64>() / n;
    let v = draws.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    assert!(
        (m - mean).abs() < 6.0 * (var / n).sqrt(),
        "{what}: mean {m} vs {mean}"
    );
    let se_var = var * ((2.0 + kurt) / n).sqrt();
    assert!(
        (v - var).abs() < 6.0 * se_var,
        "{what}: variance {v} vs {var}"
    );
}

#[test]
fn samplers_match_moments() {
    let mut rng = Rng::seed_from_u64(7);
    let n = 200_000;
    let continuous: Vec<(&str, Box<dyn Continuous>)> = vec![
        ("normal", Box::new(Normal::new(3.0, 2.0).unwrap())),
        ("t", Box::new(StudentT::new(12.0).unwrap())),
        ("chi2", Box::new(ChiSquared::new(4.5).unwrap())),
        ("f", Box::new(FisherF::new(5.0, 20.0).unwrap())),
        ("gamma", Box::new(Gamma::new(0.4, 3.0).unwrap())),
        ("beta", Box::new(Beta::new(2.0, 0.7).unwrap())),
        ("exp", Box::new(Exponential::new(2.5).unwrap())),
        ("uniform", Box::new(Uniform::new(-3.0, 1.0).unwrap())),
        ("lognormal", Box::new(LogNormal::new(0.2, 0.4).unwrap())),
    ];
    for (name, d) in &continuous {
        let draws = d.samples(&mut rng, n);
        check_sampler(name, &draws, d.mean(), d.variance(), d.kurtosis());
    }
    let discrete: Vec<(&str, Box<dyn Discrete>)> = vec![
        ("binomial small", Box::new(Binomial::new(20, 0.3).unwrap())),
        (
            "binomial large",
            Box::new(Binomial::new(100_000, 0.42).unwrap()),
        ),
        (
            "binomial p>1/2",
            Box::new(Binomial::new(5000, 0.993).unwrap()),
        ),
        ("poisson small", Box::new(Poisson::new(3.3).unwrap())),
        ("poisson large", Box::new(Poisson::new(5000.0).unwrap())),
    ];
    for (name, d) in &discrete {
        let mut out = vec![0u64; n];
        d.fill(&mut rng, &mut out);
        let draws: Vec<f64> = out.iter().map(|&k| k as f64).collect();
        check_sampler(name, &draws, d.mean(), d.variance(), d.kurtosis());
    }
}

#[test]
fn normal_dist_parity() {
    let nd = Normal::from_samples(SAMPLE).unwrap();
    close("from_samples mu", nd.mu(), FROM_SAMPLES.0, 1e-15, 0.0);
    close("from_samples sigma", nd.sigma(), FROM_SAMPLES.1, 1e-15, 0.0);
    for &(m1, s1, m2, s2, want) in OVERLAP {
        let a = Normal::new(m1, s1).unwrap();
        let b = Normal::new(m2, s2).unwrap();
        close("overlap", a.overlap(&b), want, 1e-13, 1e-15);
        close("overlap symmetric", b.overlap(&a), want, 1e-13, 1e-15);
    }
    let deciles = Normal::new(100.0, 15.0).unwrap().quantiles(10).unwrap();
    for (got, want) in deciles.iter().zip(NORMAL_DECILES) {
        close("deciles", *got, *want, 1e-14, 0.0);
    }
    let a = Normal::new(1.0, 3.0).unwrap();
    let b = Normal::new(-2.0, 4.0).unwrap();
    assert_eq!((a + b).sigma(), 5.0);
    assert_eq!((a - b).mu(), 3.0);
    assert_eq!((a + 2.0).mu(), 3.0);
    assert_eq!(a.scale(-2.0).unwrap().sigma(), 6.0);
    assert!(a.scale(0.0).is_err());
    assert_eq!(a.zscore(7.0), 2.0);
}

#[test]
fn quantile_cuts_match_python() {
    for &(n, method, len, want) in QUANTILE_CUTS {
        let m = if method == "exclusive" {
            CutMethod::Exclusive
        } else {
            CutMethod::Inclusive
        };
        let got = quantile_cuts(&SAMPLE[..len], n, m).unwrap();
        assert_eq!(got.len(), want.len(), "n={n} {method} len={len}");
        for (g, w) in got.iter().zip(want) {
            close(
                &format!("quantiles n={n} {method} len={len}"),
                *g,
                *w,
                1e-14,
                1e-15,
            );
        }
    }
    assert!(quantile_cuts(SAMPLE, 0, CutMethod::Exclusive).is_err());
}

#[test]
fn linear_regression_matches_python() {
    let fit = linear_regression(LR_X, LR_Y).unwrap();
    close("slope", fit.slope, LR.0, 1e-14, 0.0);
    close("intercept", fit.intercept, LR.1, 1e-13, 1e-15);
    let prop = linear_regression_through_origin(LR_X, LR_Y).unwrap();
    close("proportional slope", prop.slope, LR.2, 1e-14, 0.0);
    assert_eq!(prop.intercept, 0.0);
    assert!(linear_regression(&[1.0, 1.0], &[2.0, 3.0]).is_err());
    assert!(linear_regression(&[1.0, 2.0], &[2.0]).is_err());
}

#[test]
fn kde_matches_python() {
    for &(name, h, rows) in KDE {
        let kernel = Kernel::from_name(name).unwrap();
        let kde = Kde::new(KDE_DATA, h, kernel).unwrap();
        for &(x, pdf, cdf) in rows {
            close(
                &format!("kde {name} h={h} pdf({x})"),
                kde.pdf(x),
                pdf,
                1e-12,
                1e-15,
            );
            close(
                &format!("kde {name} h={h} cdf({x})"),
                kde.cdf(x),
                cdf,
                1e-12,
                1e-15,
            );
        }
    }
    close(
        "scott",
        scott_bandwidth(SAMPLE).unwrap(),
        GAUSSIAN_KDE.0,
        1e-14,
        0.0,
    );
    close(
        "silverman",
        silverman_bandwidth(SAMPLE).unwrap(),
        GAUSSIAN_KDE.1,
        1e-14,
        0.0,
    );
    close(
        "gaussian_kde pdf",
        Kde::gaussian(SAMPLE).unwrap().pdf(3.0),
        GAUSSIAN_KDE.2,
        1e-13,
        0.0,
    );
    assert!(Kde::new(&[], 1.0, Kernel::Normal).is_err());
    assert!(Kde::new(&[1.0], 0.0, Kernel::Normal).is_err());
}

#[test]
fn kernel_quantiles_invert_cdf() {
    for k in Kernel::ALL {
        for p in [0.001, 0.1, 0.25, 0.5, 0.8, 0.999] {
            close(
                &format!("{k:?} cdf(ppf({p}))"),
                k.cdf(k.ppf(p)),
                p,
                1e-12,
                0.0,
            );
        }
    }
}

#[test]
fn kde_sampling_matches_density() {
    let kde = Kde::new(KDE_DATA, 1.5, Kernel::Parabolic).unwrap();
    let mut rng = Rng::seed_from_u64(11);
    let n = 200_000;
    let mut draws = vec![0.0; n];
    kde.fill(&mut rng, &mut draws);
    // Compare the empirical CDF with the KDE's CDF at a few points.
    for x in [-2.0, 0.0, 2.5, 6.0] {
        let frac = draws.iter().filter(|&&d| d <= x).count() as f64 / n as f64;
        let want = kde.cdf(x);
        assert!(
            (frac - want).abs() < 0.005,
            "kde sample cdf({x}): {frac} vs {want}"
        );
    }
}
