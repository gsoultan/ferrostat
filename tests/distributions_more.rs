//! Laplace, Bernoulli, categorical, Dirichlet and multivariate normal
//! distributions, and closed-form KL divergences, against 60-digit mpmath
//! references (`tests/reference/distributions_more.rs`), exact identities
//! and large samples.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::approx_constant
)]

#[path = "reference/distributions_more.rs"]
mod data;

use data::*;
use ferrostat::distributions::*;
use ferrostat::linalg::Matrix;
use ferrostat::random::Rng;
use ferrostat::StatError;

#[track_caller]
fn close(what: &str, got: f64, want: f64, rel: f64) {
    if want.is_infinite() {
        assert_eq!(got, want, "{what}");
        return;
    }
    let err = (got - want).abs();
    assert!(
        err <= rel * want.abs() || err <= 1e-300,
        "{what}: got {got:e}, want {want:e}, rel err {:e}",
        err / want.abs()
    );
}

#[test]
fn laplace_matches_references() {
    for r in LAPLACE {
        let d = Laplace::new(r[0], r[1]).unwrap();
        let x = r[2];
        close("ln_pdf", d.ln_pdf(x), r[3], 2e-16);
        close("cdf", d.cdf(x), r[4], 4e-16);
        close("sf", d.sf(x), r[5], 4e-16);
    }
    for r in LAPLACE_Q {
        let d = Laplace::new(r[0], r[1]).unwrap();
        close("ppf", d.ppf(r[2]), r[3], 4e-16);
        close("isf", d.isf(r[2]), r[4], 4e-16);
    }
    let d = Laplace::new(1.5, 0.25).unwrap();
    assert_eq!(d.mean(), 1.5);
    assert_eq!(d.median(), 1.5);
    assert_eq!(d.variance(), 0.125);
    assert_eq!(d.kurtosis(), 3.0);
    close("entropy", d.entropy(), 1.0 + 0.5f64.ln(), 1e-16);
    assert!(d.ppf(1.5).is_nan() && d.cdf(f64::NAN).is_nan());
    assert!(Laplace::new(0.0, 0.0).is_err() && Laplace::new(f64::NAN, 1.0).is_err());
}

#[test]
fn laplace_fit_and_samples() {
    // SciPy's laplace.fit: the median and the mean absolute deviation.
    let f = Laplace::fit(&[3.0, -1.0, 2.0, 10.0]).unwrap();
    assert_eq!(f.loc(), 2.5);
    assert_eq!(f.scale(), (0.5 + 3.5 + 0.5 + 7.5) / 4.0);
    let d = Laplace::new(-2.0, 3.0).unwrap();
    let mut rng = Rng::seed_from_u64(7);
    let n = 1_000_000;
    let x = d.samples(&mut rng, n);
    let mean = x.iter().sum::<f64>() / n as f64;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64;
    // Standard errors: √(18/n) ≈ 0.0042 and about 0.05 for the variance.
    assert!((mean + 2.0).abs() < 0.02, "mean {mean}");
    assert!((var - 18.0).abs() < 0.3, "var {var}");
    let below = x.iter().filter(|&&v| v < d.ppf(0.1)).count() as f64 / n as f64;
    assert!((below - 0.1).abs() < 0.002);
    let refit = Laplace::fit(&x).unwrap();
    assert!((refit.loc() + 2.0).abs() < 0.01 && (refit.scale() - 3.0).abs() < 0.01);
}

#[test]
fn bernoulli_is_exact() {
    let d = Bernoulli::new(0.3).unwrap();
    assert_eq!(d.pmf(1), 0.3);
    close("pmf0", d.pmf(0), 0.7, 1e-16);
    assert_eq!(d.pmf(2), 0.0);
    assert_eq!(d.cdf(0), 0.7);
    assert_eq!(d.cdf(5), 1.0);
    assert_eq!(d.sf(0), 0.3);
    assert_eq!((d.ppf(0.7), d.ppf(0.71), d.ppf(0.0)), (0.0, 1.0, 0.0));
    assert_eq!((d.isf(0.3), d.isf(0.29)), (0.0, 1.0));
    close("var", d.variance(), 0.21, 1e-16);
    close("skew", d.skewness(), 0.4 / 0.21f64.sqrt(), 1e-15);
    close("kurt", d.kurtosis(), (1.0 - 1.26) / 0.21, 1e-15);
    close(
        "entropy",
        d.entropy(),
        -(0.3 * 0.3f64.ln() + 0.7 * 0.7f64.ln()),
        4e-16,
    );
    // Far-out logits keep both tails.
    let e = Bernoulli::from_logit(40.0).unwrap();
    close("ln q", e.ln_pmf(0), -40.0 - (-40f64).exp(), 1e-16);
    close("ln p", e.ln_pmf(1), -(-40f64).exp(), 1e-15);
    close("logit", e.logit(), 40.0, 1e-15);
    let z = Bernoulli::new(0.0).unwrap();
    assert_eq!(z.entropy(), 0.0);
    assert_eq!(Bernoulli::fit(&[0, 1, 1, 0, 1]).unwrap().p(), 0.6);
    assert!(Bernoulli::fit(&[0, 2]).is_err() && Bernoulli::new(1.1).is_err());
    let mut rng = Rng::seed_from_u64(1);
    let mut out = vec![0; 1_000_000];
    d.fill(&mut rng, &mut out);
    let share = out.iter().sum::<u64>() as f64 / 1e6;
    assert!((share - 0.3).abs() < 0.002, "{share}");
}

#[test]
fn categorical_cdf_quantiles_and_moments() {
    let d = Categorical::new(&[2.0, 0.0, 1.0, 1.0, 0.0]).unwrap();
    assert_eq!(d.probs(), &[0.5, 0.0, 0.25, 0.25, 0.0]);
    assert_eq!(
        (0..6).map(|k| d.cdf(k)).collect::<Vec<_>>(),
        [0.5, 0.5, 0.75, 1.0, 1.0, 1.0]
    );
    assert_eq!(
        (0..6).map(|k| d.sf(k)).collect::<Vec<_>>(),
        [0.5, 0.5, 0.25, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        (d.ppf(0.0), d.ppf(0.5), d.ppf(0.6), d.ppf(1.0)),
        (0.0, 0.0, 2.0, 3.0)
    );
    assert_eq!((d.isf(0.5), d.isf(0.4), d.isf(0.0)), (0.0, 2.0, 3.0));
    assert_eq!(d.mean(), 1.25);
    assert_eq!(d.variance(), 0.5 * 1.5625 + 0.25 * 0.5625 + 0.25 * 3.0625);
    close("entropy", d.entropy(), 1.5 * 2f64.ln(), 1e-16);
    // Tiny tail masses keep their precision in the survival function.
    let t = Categorical::new(&[1.0, 1e-20, 1e-30]).unwrap();
    close("sf0", t.sf(0), 1e-20 + 1e-30, 1e-15);
    close("sf1", t.sf(1), 1e-30, 1e-15);
    let l = Categorical::from_logits(&[0.0, 2f64.ln(), 1000.0]).unwrap();
    assert_eq!(l.probs()[2], 1.0);
    let s = Categorical::from_logits(&[0.0, 2f64.ln()]).unwrap();
    close("softmax", s.probs()[1], 2.0 / 3.0, 1e-16);
    assert!(Categorical::new(&[]).is_err());
    assert!(Categorical::new(&[0.0, 0.0]).is_err());
    assert!(Categorical::new(&[1.0, -1.0]).is_err());
    assert_eq!(
        Categorical::new(&[1.0, f64::NAN]).unwrap_err(),
        StatError::NaNInput
    );
    let f = Categorical::fit(&[0, 2, 2, 3], 4).unwrap();
    assert_eq!(f.probs(), &[0.25, 0.0, 0.5, 0.25]);
    assert!(Categorical::fit(&[4], 4).is_err());
}

#[test]
fn categorical_samples_follow_the_probabilities() {
    let w: Vec<f64> = (0..1000)
        .map(|k| {
            if k % 7 == 0 {
                0.0
            } else {
                (k % 13) as f64 + 1.0
            }
        })
        .collect();
    let d = Categorical::new(&w).unwrap();
    let mut rng = Rng::seed_from_u64(3);
    let n = 4_000_000;
    let mut counts = vec![0u64; 1000];
    for _ in 0..n {
        counts[d.sample(&mut rng) as usize] += 1;
    }
    let mut chi2 = 0.0;
    for (k, &c) in counts.iter().enumerate() {
        let e = d.pmf(k as u64) * n as f64;
        if e == 0.0 {
            assert_eq!(c, 0, "drew category {k} of zero mass");
        } else {
            chi2 += (c as f64 - e).powi(2) / e;
        }
    }
    // 856 degrees of freedom: mean 856, sd 41.
    assert!(chi2 < 856.0 + 5.0 * 41.4, "chi2 {chi2}");
}

#[test]
fn dirichlet_matches_references() {
    for r in DIRICHLET {
        let d = Dirichlet::new(&r[..3]).unwrap();
        close("ln_pdf", d.ln_pdf(&r[3..6]).unwrap(), r[6], 1e-13);
        close("entropy", d.entropy(), r[7], 1e-13);
    }
    let d = Dirichlet::new(&[2.0, 3.0, 5.0]).unwrap();
    assert_eq!(d.mean(), [0.2, 0.3, 0.5]);
    let c = d.covariance().unwrap();
    assert_eq!(c[(0, 0)], 2.0 * 8.0 / 1100.0);
    assert_eq!(c[(0, 1)], -6.0 / 1100.0);
    assert!(d.ln_pdf(&[0.5, 0.5, 0.1]).is_err());
    assert!(d.ln_pdf(&[0.5, 0.5]).is_err());
    assert!(Dirichlet::new(&[1.0]).is_err() && Dirichlet::new(&[1.0, 0.0]).is_err());
}

#[test]
fn dirichlet_samples_have_the_right_moments() {
    let mut rng = Rng::seed_from_u64(5);
    for alpha in [[2.0, 3.0, 5.0], [0.01, 0.02, 0.05]] {
        let d = Dirichlet::new(&alpha).unwrap();
        let (m, v) = (d.mean(), d.variance());
        let n = 400_000;
        let mut s = [0.0; 3];
        let mut s2 = [0.0; 3];
        let mut x = [0.0; 3];
        for _ in 0..n {
            d.sample_into(&mut rng, &mut x).unwrap();
            assert!((x.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            assert!(x.iter().all(|v| v.is_finite() && *v >= 0.0));
            for i in 0..3 {
                s[i] += x[i];
                s2[i] += x[i] * x[i];
            }
        }
        for i in 0..3 {
            let mean = s[i] / n as f64;
            let var = s2[i] / n as f64 - mean * mean;
            assert!(
                (mean - m[i]).abs() < 5.0 * (v[i] / n as f64).sqrt(),
                "{alpha:?} mean {i}"
            );
            assert!((var - v[i]).abs() < 0.02 * v[i] + 1e-4, "{alpha:?} var {i}");
        }
    }
}

fn cov1() -> Matrix {
    Matrix::from_rows(&[
        vec![2.0, 0.3, -0.4],
        vec![0.3, 1.0, 0.2],
        vec![-0.4, 0.2, 0.5],
    ])
    .unwrap()
}

#[test]
fn multivariate_normal_matches_references() {
    let p = MultivariateNormal::new(&[0.5, -1.0, 2.0], &cov1()).unwrap();
    let q = MultivariateNormal::new(
        &[0.0, 0.0, 1.0],
        &Matrix::from_rows(&[
            vec![1.0, 0.5, 0.0],
            vec![0.5, 3.0, 0.1],
            vec![0.0, 0.1, 0.8],
        ])
        .unwrap(),
    )
    .unwrap();
    let r = MVN[0];
    close("ln_pdf", p.ln_pdf(&[1.0, -0.5, 1.5]).unwrap(), r[0], 1e-15);
    close("entropy", p.entropy(), r[1], 1e-15);
    close("kl", p.kl_divergence(&q).unwrap(), r[2], 1e-14);
    let mut c3 = cov1();
    for v in c3.as_mut_slice() {
        *v *= 1.0 + 1e-9;
    }
    let p3 = MultivariateNormal::new(&[0.5, -1.0, 2.0], &c3).unwrap();
    close("kl close", p.kl_divergence(&p3).unwrap(), r[3], 1e-6);
    assert_eq!(p.kl_divergence(&p).unwrap(), 0.0);
    // The covariance round-trips through the Cholesky factor.
    let c = p.covariance().unwrap();
    for (a, b) in c.as_slice().iter().zip(cov1().as_slice()) {
        assert!((a - b).abs() < 1e-15);
    }
    // One dimension is the univariate normal.
    let one = MultivariateNormal::new(&[1.0], &Matrix::from_rows(&[vec![4.0]]).unwrap()).unwrap();
    let n = Normal::new(1.0, 2.0).unwrap();
    close("1d", one.ln_pdf(&[2.5]).unwrap(), n.ln_pdf(2.5), 1e-15);
    close("1d entropy", one.entropy(), n.entropy(), 1e-15);
    assert!(p.ln_pdf(&[1.0]).is_err());
    assert!(p.kl_divergence(&one).is_err());
    assert_eq!(
        MultivariateNormal::new(
            &[0.0, 0.0],
            &Matrix::from_rows(&[vec![1.0, 2.0], vec![2.0, 1.0]]).unwrap()
        )
        .unwrap_err(),
        StatError::NotPositiveDefinite
    );
    let l = p.scale_tril().clone();
    let again = MultivariateNormal::from_cholesky(p.mean(), &l).unwrap();
    assert_eq!(again, p);
}

#[test]
fn multivariate_normal_samples_fit_and_rows() {
    let p = MultivariateNormal::new(&[0.5, -1.0, 2.0], &cov1()).unwrap();
    let mut rng = Rng::seed_from_u64(9);
    let n = 500_000;
    let mut x = Matrix::zeros(n, 3);
    for i in 0..n {
        p.sample_into(&mut rng, x.row_mut(i)).unwrap();
    }
    let f = MultivariateNormal::fit(&x).unwrap();
    for (a, b) in f.mean().iter().zip(p.mean()) {
        assert!((a - b).abs() < 0.01);
    }
    let (cf, cp) = (f.covariance().unwrap(), p.covariance().unwrap());
    for (a, b) in cf.as_slice().iter().zip(cp.as_slice()) {
        assert!((a - b).abs() < 0.015, "{a} {b}");
    }
    // Rows on all cores equal one at a time, bit for bit.
    let mut out = vec![0.0; n];
    p.ln_pdf_rows(&x, &mut out).unwrap();
    for i in (0..n).step_by(997) {
        assert_eq!(out[i], p.ln_pdf(x.row(i)).unwrap());
    }
    let mut one = vec![0.0; n];
    looma::with_max_threads(1, || p.ln_pdf_rows(&x, &mut one).unwrap());
    assert_eq!(out, one);
}

#[test]
fn kl_divergences_match_references() {
    for r in KL_SCALAR {
        let (a, b, c, d) = (r[1], r[2], r[3], r[4]);
        let got = match r[0] as u32 {
            0 => Normal::new(a, b)
                .unwrap()
                .kl_divergence(&Normal::new(c, d).unwrap()),
            1 => Exponential::new(a)
                .unwrap()
                .kl_divergence(&Exponential::new(b).unwrap()),
            2 => Laplace::new(a, b)
                .unwrap()
                .kl_divergence(&Laplace::new(c, d).unwrap()),
            3 => Gamma::new(a, b)
                .unwrap()
                .kl_divergence(&Gamma::new(c, d).unwrap()),
            4 => Beta::new(a, b)
                .unwrap()
                .kl_divergence(&Beta::new(c, d).unwrap()),
            5 => Poisson::new(a)
                .unwrap()
                .kl_divergence(&Poisson::new(b).unwrap()),
            _ => Bernoulli::new(a)
                .unwrap()
                .kl_divergence(&Bernoulli::new(b).unwrap()),
        }
        .unwrap();
        let tol = match r[0] as u32 {
            // Shapes that differ cancel in ln Γ and ψ.
            3 | 4 => 1e-9,
            _ => 1e-13,
        };
        close(&format!("kl {r:?}"), got, r[5], tol);
    }
    for r in KL_DIRICHLET {
        let p = Dirichlet::new(&r[..3]).unwrap();
        let q = Dirichlet::new(&r[3..6]).unwrap();
        close("kl dirichlet", p.kl_divergence(&q).unwrap(), r[6], 1e-11);
    }
    let u = |a, b| Uniform::new(a, b).unwrap();
    close(
        "uniform",
        u(0.0, 1.0).kl_divergence(&u(-1.0, 3.0)).unwrap(),
        4f64.ln(),
        1e-16,
    );
    assert_eq!(
        u(-1.0, 3.0).kl_divergence(&u(0.0, 1.0)).unwrap(),
        f64::INFINITY
    );
    let c = |p: &[f64]| Categorical::new(p).unwrap();
    close(
        "categorical",
        c(&[0.2, 0.8]).kl_divergence(&c(&[0.5, 0.5])).unwrap(),
        0.2 * 0.4f64.ln() + 0.8 * 1.6f64.ln(),
        1e-15,
    );
    assert_eq!(
        c(&[0.5, 0.5]).kl_divergence(&c(&[1.0, 0.0])).unwrap(),
        f64::INFINITY
    );
    assert_eq!(
        c(&[1.0, 0.0]).kl_divergence(&c(&[0.5, 0.5])).unwrap(),
        2f64.ln()
    );
    assert!(c(&[1.0, 0.0]).kl_divergence(&c(&[1.0, 1.0, 1.0])).is_err());
    assert_eq!(
        Bernoulli::new(0.5)
            .unwrap()
            .kl_divergence(&Bernoulli::new(1.0).unwrap())
            .unwrap(),
        f64::INFINITY
    );
}
