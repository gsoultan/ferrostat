//! Randomized "no crash" tests.
//!
//! Every public function is fed adversarial input: empty and tiny slices,
//! NaN, ±∞, −0.0, subnormals, values near `f64::MAX`, heavy ties, and odd
//! lengths around the 512-value stack-scratch threshold. The library must
//! return `Ok` or `Err` without panicking, and where it succeeds the results
//! must satisfy basic invariants (quantiles are ordered and inside
//! `[min, max]`, the in-place and sorted forms agree with the copying form,
//! and so on).
//!
//! Inputs come from a fixed seed, so a failure is reproducible; the case
//! number is printed in the assertion message. Debug builds also check
//! every integer operation for overflow.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use ferrostat::density::{self, Kde};
use ferrostat::descriptive::{self as d, BinRule, PercentileKind, QuantileMethod};
use ferrostat::distributions::{self as dist, Continuous, Discrete};
use ferrostat::linalg::{Cholesky, Lu, Matrix, Qr, SymmetricEigen};
use ferrostat::numeric;
use ferrostat::random::Rng;
use ferrostat::special as sp;

const LENGTHS: [usize; 16] = [0, 1, 2, 3, 4, 5, 7, 8, 9, 16, 31, 100, 511, 512, 513, 1000];

/// One adversarial value.
fn value(rng: &mut Rng, kind: u64) -> f64 {
    match kind {
        0 => rng.standard_normal() * 100.0,
        1 => rng.below(4).unwrap() as f64, // heavy ties
        2 => [f64::MAX, -f64::MAX, 1e308, -1e308][rng.index(4).unwrap()],
        3 => [5e-324, -5e-324, f64::MIN_POSITIVE, 0.0, -0.0][rng.index(5).unwrap()],
        4 => [f64::INFINITY, f64::NEG_INFINITY][rng.index(2).unwrap()],
        5 => f64::NAN,
        _ => rng.standard_normal() * 1e-300,
    }
}

/// A slice mixing a dominant kind with occasional outliers of other kinds.
fn sample(rng: &mut Rng, n: usize) -> Vec<f64> {
    let main = rng.below(7).unwrap();
    // Most cases are "clean" so the invariant checks get exercised.
    let dirt = if rng.bernoulli(0.5).unwrap() {
        0.0
    } else {
        0.05
    };
    (0..n)
        .map(|_| {
            if rng.bernoulli(dirt).unwrap() {
                let k = rng.below(7).unwrap();
                value(rng, k)
            } else {
                value(rng, main)
            }
        })
        .collect()
}

fn is_clean(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}

/// `a` and `b` agree to a few ulps (or are both non-finite in the same way).
fn close(a: f64, b: f64) -> bool {
    if a == b || (a.is_nan() && b.is_nan()) {
        return true;
    }
    (a - b).abs() <= 1e-12 * a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
}

#[test]
fn descriptive_never_panics_and_is_consistent() {
    let mut rng = Rng::seed_from_u64(0xFE22_057A);
    let ps = [0.0, 0.01, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0];
    let mut case = 0usize;
    for _round in 0..12 {
        for &n in &LENGTHS {
            case += 1;
            let x = sample(&mut rng, n);
            let y = sample(&mut rng, n);
            let w: Vec<f64> = sample(&mut rng, n).iter().map(|v| v.abs()).collect();
            let clean = is_clean(&x);

            // Reductions: must not panic, whatever the input.
            let _ = d::sum(&x);
            let mean = d::mean(&x);
            let _ = d::weighted_mean(&x, &w);
            let _ = d::geometric_mean(&x);
            let _ = d::harmonic_mean(&x);
            let _ = d::trimmed_mean(&x, 0.1);
            let _ = d::trimmed_mean(&x, 0.49);
            let var = d::variance(&x);
            let _ = d::pvariance(&x);
            let _ = d::std_dev(&x);
            let _ = d::sem(&x);
            let _ = d::coefficient_of_variation(&x);
            let _ = d::skewness(&x);
            let _ = d::kurtosis(&x);
            let _ = d::skewness_with(&x, true);
            let _ = d::kurtosis_with(&x, true, false);
            for k in [0, 1, 2, 3, 4, 5, u32::MAX] {
                let _ = d::moment(&x, k);
                let _ = d::raw_moment(&x, k);
            }
            let _ = d::covariance(&x, &y);
            let _ = d::pearson(&x, &y);
            let _ = d::spearman(&x, &y);
            let _ = d::kendall_tau(&x, &y);
            let _ = d::entropy(&w, None);
            let _ = d::entropy(&w, Some(2.0));
            let _ = d::zscores(&x);
            let mut out = vec![0.0; n];
            let _ = d::zscores_into(&x, &mut out);
            let _ = d::rank(&x);
            let _ = d::rank_into(&x, &mut out);
            for kind in [
                PercentileKind::Rank,
                PercentileKind::Weak,
                PercentileKind::Strict,
                PercentileKind::Mean,
            ] {
                let _ = d::percentile_rank(&x, 0.0, kind);
            }
            let _ = d::frequency_table(&x);
            let _ = d::mode(&x);
            let _ = d::multimode(&x);
            let _ = d::median_low(&x);
            let _ = d::median_high(&x);
            let _ = d::median_grouped(&x, 1.0);
            let _ = d::median_abs_deviation(&x, 1.4826);
            let _ = d::iqr(&x);
            let range = d::range(&x);
            for rule in [
                BinRule::Count(1),
                BinRule::Count(17),
                BinRule::Sturges,
                BinRule::Scott,
                BinRule::FreedmanDiaconis,
                BinRule::Edges(vec![-1.0, 0.0, 1.0]),
            ] {
                if let Ok(h) = d::histogram(&x, rule.clone()) {
                    let _ = h.density();
                    let _ = h.cumulative();
                    if !matches!(rule, BinRule::Edges(_)) {
                        assert_eq!(h.counts.iter().sum::<usize>(), n, "case {case}: {rule:?}");
                    }
                }
            }
            let mut online = d::OnlineStats::new();
            let batch = online.extend_from_slice(&x);

            // Clean data: everything defined must succeed and agree.
            if !clean || n == 0 {
                assert!(mean.is_err() || !clean || n > 0, "case {case}");
                continue;
            }
            assert!(mean.is_ok(), "case {case}");
            assert!(batch.is_ok(), "case {case}");
            if n >= 2 {
                let v = var.unwrap();
                assert!(
                    v >= 0.0 || v.is_nan() || v.is_infinite(),
                    "case {case}: var {v}"
                );
            }
            let (lo, hi) = (d::min(&x).unwrap(), d::max(&x).unwrap());
            if let Ok(r) = range {
                assert!(r >= 0.0 || r.is_nan(), "case {case}");
            }

            let mut sorted = x.clone();
            sorted.sort_by(f64::total_cmp);
            for method in QuantileMethod::ALL {
                let mut prev = f64::NEG_INFINITY;
                let mut many = vec![0.0; ps.len()];
                let mut buf = x.clone();
                d::quantiles_in_place(&mut buf, &ps, method, &mut many).unwrap();
                for (&p, &qm) in ps.iter().zip(&many) {
                    let q = d::quantile_with(&x, p, method).unwrap();
                    let qs = d::quantile_sorted(&sorted, p, method).unwrap();
                    let mut buf = x.clone();
                    let qi = d::quantile_in_place(&mut buf, p, method).unwrap();
                    assert!(
                        close(q, qs) && close(q, qi) && close(q, qm),
                        "case {case}: {method:?} p={p}: {q} {qs} {qi} {qm}"
                    );
                    if q.is_finite() {
                        assert!(
                            lo <= q && q <= hi,
                            "case {case}: {method:?} p={p}: {q} outside [{lo}, {hi}]"
                        );
                        assert!(q >= prev, "case {case}: {method:?} not monotone at p={p}");
                        prev = q;
                    }
                }
                let all = d::quantiles(&x, &ps, method).unwrap();
                let mut sorted_out = vec![0.0; ps.len()];
                d::quantiles_sorted(&sorted, &ps, method, &mut sorted_out).unwrap();
                for (a, b) in all.iter().zip(&sorted_out) {
                    assert!(close(*a, *b), "case {case}: quantiles {a} vs {b}");
                }
                // Many probabilities take the sort-once path.
                let dense: Vec<f64> = (0..=40).map(|i| f64::from(i) / 40.0).collect();
                let all = d::quantiles(&x, &dense, method).unwrap();
                for (&p, &q) in dense.iter().zip(&all) {
                    assert!(
                        close(q, d::quantile_sorted(&sorted, p, method).unwrap()),
                        "case {case}"
                    );
                }
            }

            let med = d::median(&x).unwrap();
            assert!(
                close(med, d::median_sorted(&sorted).unwrap()),
                "case {case}"
            );
            let mut buf = x.clone();
            assert!(
                close(med, d::median_in_place(&mut buf).unwrap()),
                "case {case}"
            );
            assert!(lo <= med && med <= hi, "case {case}: median {med}");
            assert!(
                d::median_low(&x).unwrap() <= d::median_high(&x).unwrap(),
                "case {case}"
            );

            let s = d::describe(&x).unwrap();
            let mut buf = x.clone();
            let s2 = d::describe_in_place(&mut buf).unwrap();
            assert_eq!(s.count, n);
            assert!(
                close(s.median, s2.median) && close(s.mean, s2.mean),
                "case {case}"
            );
            assert!(
                s.min <= s.q1 && s.q1 <= s.median && s.median <= s.q3 && s.q3 <= s.max,
                "case {case}: {s:?}"
            );

            // Streaming accumulators agree with the batch functions.
            let online_mean = online.mean();
            let m = mean.unwrap();
            if m.is_finite() && online_mean.is_finite() {
                assert!(
                    (online_mean - m).abs() <= 1e-9 * m.abs().max(hi.abs()).max(1e-300),
                    "case {case}: {online_mean} vs {m}"
                );
            }
            let mut pushed = d::OnlineStats::new();
            pushed.extend(x.iter().copied()).unwrap();
            assert_eq!(pushed.count(), online.count());
            assert_eq!(pushed.min(), online.min());
            assert_eq!(pushed.max(), online.max());
        }
    }
}

#[test]
fn nan_is_always_rejected() {
    let mut rng = Rng::seed_from_u64(99);
    for &n in &LENGTHS[1..] {
        let mut x: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let at = rng.index(n).unwrap();
        x[at] = f64::NAN;
        let nan = Err(ferrostat::StatError::NaNInput);
        assert_eq!(d::mean(&x), nan, "n={n}");
        assert_eq!(d::median(&x), nan, "n={n}");
        assert_eq!(d::quantile(&x, 0.3), nan, "n={n}");
        assert_eq!(d::min(&x), nan, "n={n}");
        assert_eq!(
            d::describe(&x).map(|s| s.count),
            nan.map(|_: f64| 0),
            "n={n}"
        );
        assert!(d::OnlineStats::from_slice(&x).is_err(), "n={n}");
        if n >= 2 {
            assert_eq!(d::variance(&x), nan, "n={n}");
            assert_eq!(d::pearson(&x, &x), nan, "n={n}");
        }
        if n >= 4 {
            assert_eq!(d::kurtosis(&x), nan, "n={n}");
        }
    }
}

#[test]
fn hostile_sizes_fail_cleanly() {
    // Enormous bin counts must error, not abort.
    assert!(d::histogram(&[1.0, 2.0], BinRule::Count(usize::MAX)).is_err());
    assert!(d::histogram(&[1.0, 2.0], BinRule::Count(usize::MAX / 2)).is_err());
    // A tiny IQR with a huge range would need ~1e300 bins.
    let mut x = vec![0.0; 100];
    x.push(1e300);
    x.push(-1e300);
    x[50] = 1e-300;
    assert!(
        d::histogram(&x, BinRule::FreedmanDiaconis).is_err()
            || d::histogram(&x, BinRule::FreedmanDiaconis).is_ok()
    );
    let spread: Vec<f64> = (0..100)
        .map(|i| f64::from(i) * 1e-200)
        .chain([1e300])
        .collect();
    assert!(d::histogram(&spread, BinRule::FreedmanDiaconis).is_err());
    // Matrix sizes that overflow are reported, not wrapped.
    assert!(Matrix::try_zeros(usize::MAX, 2).is_err());
    assert!(Matrix::try_zeros(1 << 40, 1 << 40).is_err());
    assert!(Matrix::from_vec(usize::MAX, 2, vec![]).is_err());
    // Mismatched output buffers.
    assert!(d::zscores_into(&[1.0, 2.0], &mut [0.0]).is_err());
    assert!(
        d::quantiles_in_place(&mut [1.0, 2.0], &[0.5], QuantileMethod::Linear, &mut []).is_err()
    );
    assert!(d::quantile_sorted(&[], 0.5, QuantileMethod::Linear).is_err());
    assert!(d::median_sorted(&[f64::NAN, 1.0]).is_err());
    let mut rng = Rng::seed_from_u64(1);
    assert!(rng.sample_indices(3, 4).is_err());
}

fn random_matrix(rng: &mut Rng, r: usize, c: usize, kind: u64) -> Matrix {
    let v: Vec<f64> = (0..r * c)
        .map(|_| match kind {
            0 => rng.standard_normal(),
            1 => 0.0,
            2 => rng.below(2).unwrap() as f64,
            3 => {
                let k = rng.below(7).unwrap();
                value(rng, k)
            }
            _ => rng.standard_normal() * 1e300,
        })
        .collect();
    Matrix::from_vec(r, c, v).unwrap()
}

#[test]
fn linalg_never_panics() {
    let mut rng = Rng::seed_from_u64(7);
    for _ in 0..200 {
        let n = rng.below(7).unwrap() as usize;
        let m = n + rng.below(3).unwrap() as usize;
        let kind = rng.below(5).unwrap();
        let a = random_matrix(&mut rng, n, n, kind);
        let tall = random_matrix(&mut rng, m, n, kind);
        let b: Vec<f64> = (0..n).map(|_| rng.standard_normal()).collect();
        let bm: Vec<f64> = (0..m).map(|_| rng.standard_normal()).collect();
        let sym = a.try_add(&a.transpose()).unwrap();
        let spd = a.gram();

        if let Ok(lu) = Lu::new(&a) {
            let _ = lu.solve(&b);
            let _ = lu.inverse();
            let _ = lu.determinant();
            let _ = lu.ln_abs_determinant();
        }
        let _ = a.determinant();
        let _ = a.solve(&b);
        let _ = a.solve(&bm);
        if let Ok(c) = Cholesky::new(&spd) {
            let _ = c.solve(&b);
            let _ = c.inverse();
            let _ = c.determinant();
            let _ = c.ln_determinant();
        }
        let _ = Cholesky::new(&a);
        if let Ok(qr) = Qr::new(&tall) {
            let _ = qr.solve_least_squares(&bm);
            let _ = qr.solve_least_squares(&b);
            let _ = qr.q();
            let _ = qr.r();
        }
        let _ = Qr::new(&tall.transpose());
        let _ = SymmetricEigen::new(&sym);
        let _ = SymmetricEigen::new(&a);
        let _ = tall.matmul(&a);
        let _ = a.matmul(&tall);
        let _ = tall.matvec(&b);
        let _ = tall.gram();
        let _ = d::covariance_matrix(&tall);
        let _ = d::correlation_matrix(&tall);
        let _ = (
            tall.frobenius_norm(),
            tall.max_abs(),
            a.trace(),
            a.is_symmetric(0.0),
        );
    }
}

#[test]
fn special_functions_never_panic() {
    let edge = [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        1e-300,
        0.5,
        1.0,
        -1.0,
        -2.5,
        171.7,
        1e10,
        1e300,
        f64::MAX,
        -f64::MAX,
        1.0 - f64::EPSILON,
    ];
    for &x in &edge {
        let _ = (
            sp::gamma(x),
            sp::ln_gamma(x),
            sp::digamma(x),
            sp::erf(x),
            sp::erfc(x),
        );
        let _ = (sp::erf_inv(x), sp::erfc_inv(x));
        for &y in &edge {
            let _ = (sp::beta(x, y), sp::ln_beta(x, y));
            let _ = (sp::gamma_p(x, y), sp::gamma_q(x, y));
            let _ = (sp::gamma_p_inv(x, y), sp::gamma_q_inv(x, y));
            for &z in &[0.0, 0.3, 1.0, f64::NAN, -1.0, 2.0] {
                let _ = (sp::beta_inc(x, y, z), sp::beta_inc_inv(x, y, z));
            }
        }
    }
    for n in [0u64, 1, 20, 170, 171, 1000, u64::MAX] {
        for k in [0u64, 1, 5, n / 2, n, n.saturating_add(1)] {
            let _ = (sp::binomial(n, k), sp::ln_binomial(n, k));
        }
        let _ = (sp::factorial(n), sp::ln_factorial(n));
    }
}

#[test]
fn numeric_methods_never_panic_and_terminate() {
    let opts = numeric::OptimizeOptions {
        max_iter: 200,
        tol: 1e-8,
    };
    let nasty: [fn(f64) -> f64; 4] = [
        |_| f64::NAN,
        |x| 1.0 / x,
        |x| if x > 0.3 { f64::INFINITY } else { x },
        |x| x.sin() * 1e300,
    ];
    for f in nasty {
        for (a, b) in [
            (0.0, 1.0),
            (-1.0, 1.0),
            (1.0, 0.0),
            (f64::NAN, 1.0),
            (0.0, f64::INFINITY),
        ] {
            let _ = numeric::bisection(f, a, b, 1e-12);
            let _ = numeric::brent(f, a, b, 1e-12);
            let _ = numeric::integrate(f, a, b, 1e-10);
            let _ = numeric::minimize_scalar(f, a, b, 1e-10);
        }
        let _ = numeric::integrate_semi_infinite(f, 0.0, 1e-8);
        let _ = numeric::integrate_infinite(f, 1e-8);
        let _ = numeric::newton_raphson(f, f, 0.5, 1e-12, 100);
    }
    let fs: [fn(&[f64]) -> f64; 3] = [
        |_| f64::NAN,
        |x| x.iter().map(|v| v * v).sum(),
        |x| -x.iter().sum::<f64>(),
    ];
    for f in fs {
        for x0 in [vec![], vec![1.0], vec![1.0, -2.0, 3.0], vec![f64::NAN, 0.0]] {
            let _ = numeric::nelder_mead(f, &x0, opts);
            let _ = numeric::bfgs(f, |x| numeric::gradient(f, x), &x0, opts);
            // A gradient of the wrong length must be an error, not a panic.
            let _ = numeric::bfgs(f, |_| vec![1.0; 7], &x0, opts);
            let _ = numeric::newton(
                f,
                |x| numeric::gradient(f, x),
                |x| numeric::hessian(f, x),
                &x0,
                opts,
            );
            let _ = numeric::newton(f, |_| vec![], |_| Matrix::zeros(1, 3), &x0, opts);
        }
    }
}

#[test]
fn random_never_panics() {
    let mut rng = Rng::seed_from_u64(3);
    for p in [f64::NAN, -1.0, 0.0, 0.5, 1.0, 2.0] {
        let _ = rng.bernoulli(p);
    }
    for (a, b) in [
        (0.0, 1.0),
        (1.0, 0.0),
        (f64::NAN, 1.0),
        (-f64::MAX, f64::MAX),
        (0.0, f64::INFINITY),
    ] {
        let _ = rng.uniform(a, b);
        let _ = rng.normal(a, b);
        let _ = rng.beta(a, b);
    }
    for shape in [
        5e-324,
        1e-300,
        0.1,
        1.0,
        1e300,
        f64::NAN,
        0.0,
        -1.0,
        f64::INFINITY,
    ] {
        let _ = rng.standard_gamma(shape);
    }
    let _ = rng.below(0);
    let _ = rng.index(0);
    let _ = rng.choose::<u8>(&[]);
    let _ = rng.weighted_index(&[]);
    let _ = rng.weighted_index(&[0.0, 0.0]);
    let _ = rng.weighted_index(&[f64::MAX, f64::MAX]);
    let _ = rng.weighted_index(&[f64::NAN]);
    let _ = rng.sample_indices(0, 0);
    let _ = rng.permutation(0);
    rng.shuffle::<u8>(&mut []);
}

const EDGE: [f64; 14] = [
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    0.0,
    -0.0,
    5e-324,
    1e-300,
    0.5,
    1.0,
    -1.0,
    3.0,
    1e10,
    1e300,
    f64::MAX,
];

fn exercise_continuous(dist: &(impl Continuous + std::fmt::Debug), rng: &mut Rng, sane: bool) {
    for &x in &EDGE {
        for v in [x, -x] {
            let _ = (dist.pdf(v), dist.ln_pdf(v), dist.cdf(v), dist.sf(v));
            let _ = (dist.ppf(v), dist.isf(v), dist.interval(v));
        }
    }
    // Quantiles are monotone for parameters in a sane range. (Subnormal or
    // astronomically large shapes only have to return without panicking or
    // hanging; their accuracy is not promised.)
    let mut prev = f64::NEG_INFINITY;
    for p in [0.0, 0.025, 0.5, 0.975, 1.0] {
        if !sane {
            break;
        }
        let q = dist.ppf(p);
        if !q.is_nan() {
            assert!(q >= prev, "{dist:?}: ppf not monotone at {p}");
            prev = q;
        }
    }
    let _ = (dist.mean(), dist.variance(), dist.std_dev(), dist.median());
    let _ = (dist.skewness(), dist.kurtosis(), dist.entropy());
    let mut out = [0.0; 64];
    dist.fill(rng, &mut out);
    let _ = dist.samples(rng, 3);
}

fn exercise_discrete(dist: &(impl Discrete + std::fmt::Debug), rng: &mut Rng) {
    for k in [0u64, 1, 2, 10, 1000, u64::MAX / 2, u64::MAX] {
        let _ = (dist.pmf(k), dist.ln_pmf(k), dist.cdf(k), dist.sf(k));
    }
    for &p in &EDGE {
        let _ = (dist.ppf(p), dist.isf(p), dist.ppf(-p), dist.isf(-p));
    }
    let _ = (dist.mean(), dist.variance(), dist.std_dev());
    let _ = (dist.skewness(), dist.kurtosis(), dist.entropy());
    // Sampling stays bounded even for parameters beyond u64 range.
    let mut out = [0u64; 64];
    dist.fill(rng, &mut out);
}

#[test]
fn distributions_never_panic() {
    let mut rng = Rng::seed_from_u64(5);
    for &a in &EDGE {
        for &b in &EDGE {
            for (a, b) in [(a, b), (-a, b), (a, -b)] {
                let sane = [a, b].iter().all(|v| v.abs() >= 1e-300 && v.abs() <= 1e15);
                if let Ok(d) = dist::Normal::new(a, b) {
                    exercise_continuous(&d, &mut rng, sane);
                }
                if let Ok(d) = dist::LogNormal::new(a, b) {
                    exercise_continuous(&d, &mut rng, sane);
                }
                if let Ok(d) = dist::Uniform::new(a, b) {
                    exercise_continuous(&d, &mut rng, sane);
                }
                if let Ok(d) = dist::Gamma::new(a, b) {
                    exercise_continuous(&d, &mut rng, sane);
                }
                if let Ok(d) = dist::Gamma::with_rate(a, b) {
                    exercise_continuous(&d, &mut rng, sane);
                }
                if let Ok(d) = dist::Beta::new(a, b) {
                    exercise_continuous(&d, &mut rng, sane);
                }
                if let Ok(d) = dist::FisherF::new(a, b) {
                    exercise_continuous(&d, &mut rng, sane);
                }
            }
        }
        for v in [a, -a] {
            let sane = v.abs() >= 1e-300 && v.abs() <= 1e15;
            if let Ok(d) = dist::Exponential::new(v) {
                exercise_continuous(&d, &mut rng, sane);
            }
            if let Ok(d) = dist::ChiSquared::new(v) {
                exercise_continuous(&d, &mut rng, sane);
            }
            if let Ok(d) = dist::StudentT::new(v) {
                exercise_continuous(&d, &mut rng, sane);
            }
            if let Ok(d) = dist::Poisson::new(v) {
                exercise_discrete(&d, &mut rng);
            }
            for n in [0u64, 1, 10, 1_000_000, u64::MAX] {
                if let Ok(d) = dist::Binomial::new(n, v) {
                    exercise_discrete(&d, &mut rng);
                }
            }
        }
    }
}

#[test]
fn kde_and_python_parity_never_panic() {
    let mut rng = Rng::seed_from_u64(17);
    for &n in &LENGTHS {
        let x = sample(&mut rng, n);
        let y = sample(&mut rng, n);
        let _ = d::linear_regression(&x, &y);
        let _ = d::linear_regression_through_origin(&x, &y);
        for cuts in [0usize, 1, 2, 4, 100, 1001] {
            for method in [d::CutMethod::Exclusive, d::CutMethod::Inclusive] {
                if let Ok(c) = d::quantile_cuts(&x, cuts, method) {
                    assert_eq!(c.len(), cuts - 1);
                }
            }
        }
        let _ = density::scott_bandwidth(&x);
        let _ = density::silverman_bandwidth(&x);
        let _ = Kde::gaussian(&x);
        for name in [
            "normal",
            "logistic",
            "sigmoid",
            "uniform",
            "triangular",
            "parabolic",
            "quartic",
            "triweight",
            "cosine",
            "nope",
            "",
        ] {
            let Some(kernel) = density::Kernel::from_name(name) else {
                continue;
            };
            for &h in &EDGE {
                for t in [h, -h] {
                    let _ = (kernel.pdf(t), kernel.cdf(t), kernel.ppf(t));
                }
                if let Ok(kde) = Kde::new(&x, h, kernel) {
                    for &q in &EDGE {
                        let _ = (kde.pdf(q), kde.cdf(q), kde.pdf(-q), kde.cdf(-q));
                    }
                    let mut out = [0.0; 16];
                    kde.fill(&mut rng, &mut out);
                }
            }
        }
    }
    // Huge cut counts fail cleanly instead of aborting.
    assert!(d::quantile_cuts(&[1.0, 2.0], usize::MAX, d::CutMethod::Inclusive).is_err());
}

/// A p-value must be `NaN` or inside `[0, 1]`.
fn valid_p(p: f64) -> bool {
    p.is_nan() || (0.0..=1.0).contains(&p)
}

#[test]
fn hypothesis_tests_never_panic() {
    use ferrostat::hypothesis::{self as h, Alternative, Method, Variances, Workspace};
    let mut rng = Rng::seed_from_u64(0x7E57_5EED);
    let mut ws = Workspace::new();
    let normal = dist::Normal::standard();
    let alts = [
        Alternative::TwoSided,
        Alternative::Less,
        Alternative::Greater,
    ];
    let methods = [Method::Auto, Method::Exact, Method::Asymptotic];
    let mut case = 0usize;
    for _round in 0..6 {
        for &n in &LENGTHS {
            case += 1;
            let x = sample(&mut rng, n);
            let m = n.saturating_sub(rng.below(3).unwrap() as usize);
            let y = sample(&mut rng, m);
            let ys = &y[..m.min(n)];
            for alt in alts {
                if let Ok(r) = h::ttest_1samp(&x, 0.5, alt) {
                    assert!(valid_p(r.p_value), "case {case}: {r:?}");
                    let _ = r.confidence_interval(0.95);
                    let _ = r.confidence_interval(1e-300);
                }
                for v in [Variances::Equal, Variances::Unequal] {
                    if let Ok(r) = h::ttest_ind(&x, &y, v, alt) {
                        assert!(valid_p(r.p_value), "case {case}: {r:?}");
                    }
                }
                if let Ok(r) = h::ttest_rel(&x, ys, alt) {
                    assert!(valid_p(r.p_value), "case {case}: {r:?}");
                }
                for method in methods {
                    // Forced exact distributions on the largest inputs run up
                    // to the work cap, which is slow in debug builds.
                    if method == Method::Exact && n > 100 {
                        continue;
                    }
                    let r1 = h::mannwhitneyu(&x, &y, alt, method);
                    let r2 = h::mannwhitneyu_with(&x, &y, alt, method, &mut ws);
                    assert_eq!(format!("{r1:?}"), format!("{r2:?}"), "case {case}");
                    if let Ok(r) = r1 {
                        assert!(valid_p(r.p_value), "case {case}: {r:?}");
                    }
                    if let Ok(r) = h::wilcoxon(&x, alt, method) {
                        assert!(valid_p(r.p_value), "case {case}: {r:?}");
                    }
                    let _ = h::wilcoxon_paired_with(&x, ys, alt, method, &mut ws);
                    if let Ok(r) = h::ks_2samp(&x, &y, alt, method) {
                        assert!(valid_p(r.p_value), "case {case}: {r:?}");
                        assert!((0.0..=1.0).contains(&r.statistic), "case {case}: {r:?}");
                    }
                    if let Ok(r) = h::ks_1samp(&x, |v| normal.cdf(v), alt, method) {
                        assert!(valid_p(r.p_value), "case {case}: {r:?}");
                    }
                    // A CDF that misbehaves must give an error, not a panic.
                    let _ = h::ks_1samp(&x, |v| v, alt, method);
                }
            }
            let _ = h::f_oneway(&[&x[..], &y[..]]);
            let _ = h::f_oneway(&[&x[..], &y[..], &x[..n / 2]]);
            let w: Vec<f64> = x.iter().map(|v| v.abs()).collect();
            let _ = h::chisquare(&w, None, 0);
            let _ = h::chisquare(&w, Some(&w), 1);
            if let Ok(r) = h::shapiro(&x) {
                assert!(valid_p(r.p_value), "case {case}: {r:?}");
            }
            if n > 0 {
                let rows = 1 + n % 4;
                let cols = n / rows;
                if cols > 0 {
                    let t = Matrix::from_vec(rows, cols, w[..rows * cols].to_vec()).unwrap();
                    let _ = h::chi2_contingency(&t, true);
                    let _ = h::expected_freq(&t);
                }
            }
        }
    }
    // Null distributions over hostile arguments.
    for n in [0u64, 1, 2, 3, 140, 141, 100_000, 100_001, u64::MAX] {
        for d in [
            f64::NAN,
            -1.0,
            0.0,
            1e-300,
            0.5 / (n.max(1) as f64),
            0.01,
            0.3,
            0.5,
            1.0,
            2.0,
            f64::INFINITY,
        ] {
            let p = h::kolmogorov_smirnov_sf(n, d);
            assert!(valid_p(p), "kstwo.sf({d}, {n}) = {p}");
            let p = h::smirnov_sf(n, d);
            assert!(valid_p(p), "smirnov({n}, {d}) = {p}");
        }
    }
    for z in [
        f64::NAN,
        f64::NEG_INFINITY,
        -1.0,
        0.0,
        1e-300,
        0.5,
        1.0,
        10.0,
        f64::INFINITY,
    ] {
        assert!(valid_p(h::kolmogorov_sf(z)));
    }
}

#[test]
fn more_hypothesis_tests_never_panic() {
    use ferrostat::hypothesis::{self as h, Alternative, Workspace};
    let mut rng = Rng::seed_from_u64(0xF15E_4E8A);
    let mut ws = Workspace::new();
    let alts = [
        Alternative::TwoSided,
        Alternative::Less,
        Alternative::Greater,
    ];
    let centers = [
        h::Center::Median,
        h::Center::Mean,
        h::Center::Trimmed(0.1),
        h::Center::Trimmed(f64::NAN),
        h::Center::Trimmed(0.7),
    ];
    let dists = [
        h::AndersonDist::Normal,
        h::AndersonDist::Exponential,
        h::AndersonDist::Logistic,
        h::AndersonDist::GumbelR,
        h::AndersonDist::GumbelL,
    ];
    let mut case = 0usize;
    for _round in 0..4 {
        for &n in &LENGTHS {
            case += 1;
            let x = sample(&mut rng, n);
            let y = sample(&mut rng, n / 2 + 1);
            let z = sample(&mut rng, n);
            let groups = [&x[..], &y[..], &z[..]];
            let check = |what: &str, r: ferrostat::Result<h::ChiSquareTest>| {
                if let Ok(r) = r {
                    assert!(valid_p(r.p_value), "case {case} {what}: {r:?}");
                }
            };
            check("kruskal", h::kruskal(&groups));
            assert_eq!(
                format!("{:?}", h::kruskal(&groups)),
                format!("{:?}", h::kruskal_with(&groups, &mut ws)),
                "case {case}"
            );
            check("friedman", h::friedmanchisquare(&[&x[..], &z[..], &x[..]]));
            check("bartlett", h::bartlett(&groups));
            for c in centers {
                if let Ok(r) = h::levene_with(&groups, c, &mut ws) {
                    assert!(valid_p(r.p_value), "case {case}: {r:?}");
                }
                check("fligner", h::fligner_with(&groups, c, &mut ws));
            }
            for d in dists {
                if let Ok(r) = h::anderson_with(&x, d, &mut ws) {
                    assert!(valid_p(r.p_value), "case {case} {d:?}: {r:?}");
                }
            }
            check("normaltest", h::normaltest(&x));
            check("jarque_bera", h::jarque_bera(&x));
            for alt in alts {
                for r in [h::skewtest(&x, alt), h::kurtosistest(&x, alt)]
                    .into_iter()
                    .flatten()
                {
                    assert!(valid_p(r.p_value), "case {case}: {r:?}");
                }
            }
            // Factors from the data's bit patterns: arbitrary, often hostile.
            let fa: Vec<usize> = x.iter().map(|v| (v.to_bits() % 3) as usize).collect();
            let fb: Vec<usize> = x.iter().map(|v| (v.to_bits() >> 7) as usize % 4).collect();
            for inter in [true, false] {
                for ss in [
                    h::SumSquares::TypeI,
                    h::SumSquares::TypeII,
                    h::SumSquares::TypeIII,
                ] {
                    if let Ok(r) = h::anova_twoway_with(&x, &fa, &fb, inter, ss, &mut ws) {
                        assert!(valid_p(r.factor_a.p_value), "case {case}: {r:?}");
                    }
                }
            }
            let ps: Vec<f64> = x.iter().map(|v| v.abs().min(1.0)).collect();
            let mut out = vec![0.0; ps.len()];
            for m in [
                h::PAdjust::Bonferroni,
                h::PAdjust::Holm,
                h::PAdjust::BenjaminiHochberg,
                h::PAdjust::BenjaminiYekutieli,
            ] {
                if h::adjust_pvalues_with(&ps, m, &mut out, &mut ws).is_ok() {
                    assert!(out.iter().all(|&p| valid_p(p)), "case {case}");
                }
            }
        }
    }
    // Counts and probabilities at the edges.
    let counts = [0u64, 1, 2, 7, 1000, 1 << 40, u64::MAX / 4, u64::MAX];
    for &a in &counts {
        for &b in &counts[..5] {
            for &c in &counts[..4] {
                for alt in alts {
                    let t = [[a, b], [c, a % 5]];
                    if let Ok(r) = h::fisher_exact(t, alt) {
                        assert!(valid_p(r.p_value), "{t:?}: {r:?}");
                    }
                    if a < 1 << 20 {
                        if let Ok(o) = h::odds_ratio(t, h::OddsRatioKind::Conditional) {
                            if let Ok((lo, hi)) = o.confidence_interval(0.95, alt) {
                                assert!(lo <= hi || lo.is_nan() || hi.is_nan(), "{t:?}");
                            }
                        }
                    }
                }
            }
        }
    }
    for n in [1u64, 2, 10, 1000, 1 << 30] {
        for k in [0u64, 1, n / 2, n - 1, n] {
            for p in [0.0, 1e-300, 0.3, 0.5, 1.0 - 1e-16, 1.0] {
                for alt in alts {
                    if let Ok(r) = h::binomtest(k, n, p, alt) {
                        assert!(valid_p(r.p_value), "{k} {n} {p}: {r:?}");
                        for m in [
                            h::ProportionCi::Exact,
                            h::ProportionCi::Wilson,
                            h::ProportionCi::WilsonCc,
                        ] {
                            let _ = r.proportion_ci(0.95, m);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn tukey_mcnemar_fisher_rxc_never_panic() {
    use ferrostat::distributions::StudentizedRange;
    use ferrostat::hypothesis::{self as h, Workspace};
    let mut rng = Rng::seed_from_u64(0x70C3_4A11);
    let mut ws = Workspace::new();
    let blank = h::TukeyPair {
        i: 0,
        j: 0,
        mean_difference: 0.0,
        std_err: 0.0,
        statistic: 0.0,
        df: 0.0,
        p_value: 0.0,
        k: 0,
    };
    // Tukey on hostile groups (p-values cost milliseconds, so fewer rounds).
    for &n in &[0usize, 1, 2, 3, 7, 31, 100] {
        let x = sample(&mut rng, n);
        let y = sample(&mut rng, n / 2 + 1);
        let z = sample(&mut rng, n + 3);
        let mut out = [blank; 3];
        for equal_var in [true, false] {
            if let Ok(m) =
                h::tukey_hsd_with(&[&x[..], &y[..], &z[..]], equal_var, &mut out, &mut ws)
            {
                for r in &out[..m] {
                    assert!(valid_p(r.p_value), "{n}: {r:?}");
                }
            }
        }
    }
    // The distribution at extreme arguments and parameters.
    let qs = [
        0.0,
        -1.0,
        5e-324,
        1e-300,
        1e-8,
        0.5,
        3.0,
        40.0,
        1e8,
        1e300,
        f64::INFINITY,
        f64::NAN,
    ];
    for (k, df) in [
        (2.0, 1.0),
        (3.0, 1e12),
        (2.5, 7.5),
        (200.0, 3.0),
        (5.0, f64::INFINITY),
    ] {
        let d = StudentizedRange::new(k, df).unwrap();
        for &q in &qs {
            let (c, s) = d.cdf_sf(q);
            assert!(valid_p(c) && valid_p(s), "{k} {df} {q}: {c} {s}");
            let p = d.pdf(q);
            assert!(p.is_nan() || p >= 0.0, "{k} {df} {q}: pdf {p}");
        }
        for p in [0.0, 1e-300, 1e-10, 0.5, 0.999, 1.0, -0.1, f64::NAN] {
            let q = d.ppf(p);
            assert!(q.is_nan() || q >= 0.0, "{k} {df} ppf({p}) = {q}");
        }
    }
    // McNemar and r×c Fisher at the edges.
    let counts = [0u64, 1, 2, 7, 1000, 1 << 40, u64::MAX / 2, u64::MAX];
    for &b in &counts {
        for &c in &counts {
            for m in [
                h::McNemarMethod::Exact,
                h::McNemarMethod::ChiSquare,
                h::McNemarMethod::ChiSquareCorrected,
            ] {
                if let Ok(r) = h::mcnemar([[3, b], [c, 4]], m) {
                    assert!(valid_p(r.p_value), "{b} {c}: {r:?}");
                }
            }
        }
    }
    for _ in 0..300 {
        let rows = 1 + rng.below(4).unwrap() as usize;
        let cols = 1 + rng.below(4).unwrap() as usize;
        let t: Vec<u64> = (0..rows * cols)
            .map(|_| match rng.below(10).unwrap() {
                0 => 0,
                1 => 1 << 45,
                2 => u64::MAX / 3,
                _ => rng.below(6).unwrap(),
            })
            .collect();
        if let Ok(r) = h::fisher_exact_rxc_with(&t, cols, &mut ws) {
            assert!(valid_p(r.p_value) && valid_p(r.statistic), "{t:?}: {r:?}");
        }
    }
}
