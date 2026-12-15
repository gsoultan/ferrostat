//! Checks the resampling module against SciPy's definitions
//! (`scipy.stats.bootstrap` and `scipy.stats.permutation_test`), plus
//! reproducibility and error cases.
//!
//! The values live in `tests/reference/resampling.rs`, generated in pure
//! Rust at 512 bits by `examples/gen_reference` (`-- resampling`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/resampling.rs"]
mod data;

use data::*;
use ferrostat::random::Rng;
use ferrostat::resampling::*;
use ferrostat::{Alternative, StatError};

// Statistics with the same arithmetic as the generator's Python versions.
fn seq_mean(x: &[f64]) -> f64 {
    let mut s = 0.0;
    for v in x {
        s += v;
    }
    s / x.len() as f64
}

fn median_odd(x: &mut [f64]) -> f64 {
    x.sort_by(f64::total_cmp);
    x[x.len() / 2]
}

fn two(name: &str) -> fn(&mut [f64], &mut [f64]) -> f64 {
    match name {
        "diff_means" => |x, y| seq_mean(x) - seq_mean(y),
        "mean_diff" => |x, y| {
            let mut s = 0.0;
            for (a, b) in x.iter().zip(y.iter()) {
                s += a - b;
            }
            s / x.len() as f64
        },
        "dot" => |x, y| {
            let mut s = 0.0;
            for (a, b) in x.iter().zip(y.iter()) {
                s += a * b;
            }
            s
        },
        other => panic!("unknown statistic {other}"),
    }
}

fn alternative(name: &str) -> Alternative {
    match name {
        "two-sided" => Alternative::TwoSided,
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        other => panic!("unknown alternative {other}"),
    }
}

#[track_caller]
fn close(what: &str, got: f64, want: f64, rel: f64) {
    if want.is_infinite() || want.is_nan() {
        assert!(
            got == want || (got.is_nan() && want.is_nan()),
            "{what}: got {got}, want {want}"
        );
        return;
    }
    let err = (got - want).abs();
    assert!(
        err <= rel * want.abs().max(1.0),
        "{what}: got {got}, want {want} (err {err:e})"
    );
}

fn run_boot(case: &BootCase, config: &BootstrapConfig, ws: &mut Workspace) -> BootstrapResult {
    let mut rng = Rng::seed_from_u64(case.seed);
    match (case.design, case.statistic) {
        ("one", "mean") => bootstrap(case.x, |s| seq_mean(s), config, &mut rng, ws),
        ("one", "median") => bootstrap(case.x, median_odd, config, &mut rng, ws),
        ("independent", s) => bootstrap_two_sample(case.x, case.y, two(s), config, &mut rng, ws),
        ("paired", s) => bootstrap_paired(case.x, case.y, two(s), config, &mut rng, ws),
        other => panic!("unknown case {other:?}"),
    }
    .unwrap()
}

#[test]
fn bootstrap_matches_scipy() {
    let mut ws = Workspace::new();
    for case in BOOT {
        for &(method, alt, conf, low, high) in case.intervals {
            let config = BootstrapConfig {
                n_resamples: case.n_resamples,
                confidence_level: conf,
                method: match method {
                    "percentile" => CiMethod::Percentile,
                    "basic" => CiMethod::Basic,
                    "bca" => CiMethod::BCa,
                    other => panic!("unknown method {other}"),
                },
                alternative: alternative(alt),
            };
            let r = run_boot(case, &config, &mut ws);
            let what = format!("{} {} {method} {alt} {conf}", case.design, case.statistic);
            close(
                &format!("{what} estimate"),
                r.estimate,
                case.estimate,
                1e-12,
            );
            close(
                &format!("{what} se"),
                r.standard_error,
                case.standard_error,
                1e-9,
            );
            close(&format!("{what} low"), r.low, low, 1e-9);
            close(&format!("{what} high"), r.high, high, 1e-9);
            assert_eq!(ws.distribution().len(), case.n_resamples);
        }
    }
}

#[test]
fn permutation_matches_scipy() {
    let mut ws = Workspace::new();
    for case in PERM {
        let config = PermutationConfig {
            n_resamples: case.n_resamples,
            alternative: alternative(case.alternative),
        };
        let mut rng = Rng::seed_from_u64(case.seed);
        let stat = two(case.statistic);
        let r = match case.kind {
            "two_sample" => {
                permutation_test_two_sample(case.x, case.y, stat, &config, &mut rng, &mut ws)
            }
            "paired" => permutation_test_paired(case.x, case.y, stat, &config, &mut rng, &mut ws),
            "correlation" => {
                permutation_test_correlation(case.x, case.y, stat, &config, &mut rng, &mut ws)
            }
            other => panic!("unknown kind {other}"),
        }
        .unwrap();
        let what = format!("{} {} n={}", case.kind, case.alternative, case.n_resamples);
        assert_eq!(r.exact, case.exact, "{what}");
        assert_eq!(r.null_size, case.null_size, "{what}");
        assert_eq!(ws.distribution().len(), case.null_size, "{what}");
        close(
            &format!("{what} statistic"),
            r.statistic,
            case.observed,
            1e-12,
        );
        close(&format!("{what} p"), r.p_value, case.p_value, 1e-12);
    }
}

#[test]
fn same_seed_same_result() {
    let data = [1.2, 3.4, 2.2, 5.1, 0.7, 2.9, 4.4, 3.3];
    let config = BootstrapConfig::default();
    let mut ws = Workspace::new();
    let a = bootstrap(
        &data,
        |s| seq_mean(s),
        &config,
        &mut Rng::seed_from_u64(9),
        &mut ws,
    )
    .unwrap();
    let dist_a = ws.distribution().to_vec();
    let b = bootstrap(
        &data,
        |s| seq_mean(s),
        &config,
        &mut Rng::seed_from_u64(9),
        &mut ws,
    )
    .unwrap();
    assert_eq!(a, b);
    assert_eq!(dist_a, ws.distribution());
    let c = bootstrap(
        &data,
        |s| seq_mean(s),
        &config,
        &mut Rng::seed_from_u64(10),
        &mut ws,
    )
    .unwrap();
    assert_ne!(a.low, c.low);
}

#[test]
fn resample_i_does_not_depend_on_count() {
    // Resample i uses stream i, so the first 100 resamples of a 100-run
    // and a 500-run are the same multiset of statistics.
    let data = [0.3, 1.9, 2.5, 0.8, 3.3, 1.1, 2.0];
    let stat = |s: &mut [f64]| seq_mean(s);
    let mut ws = Workspace::new();
    let null = |n_resamples: usize, ws: &mut Workspace| {
        let config = PermutationConfig {
            n_resamples,
            alternative: Alternative::TwoSided,
        };
        permutation_test_paired(
            &data,
            &[1.0; 7],
            |x, y| seq_mean(x) - seq_mean(y),
            &config,
            &mut Rng::seed_from_u64(4),
            ws,
        )
        .unwrap();
        ws.distribution().to_vec()
    };
    let short = null(100, &mut ws);
    let long = null(500, &mut ws);
    assert!(!short.is_empty());
    // 2^7 = 128 > 100: random; 500 >= 128: exact, so compare a random pair.
    let config = BootstrapConfig {
        n_resamples: 50,
        method: CiMethod::Percentile,
        ..Default::default()
    };
    bootstrap(&data, stat, &config, &mut Rng::seed_from_u64(4), &mut ws).unwrap();
    let mut b50 = ws.distribution().to_vec();
    let config = BootstrapConfig {
        n_resamples: 200,
        ..config
    };
    bootstrap(&data, stat, &config, &mut Rng::seed_from_u64(4), &mut ws).unwrap();
    // The interval search reorders the distribution, so compare as sets.
    let mut b200 = ws.distribution().to_vec();
    b50.sort_by(f64::total_cmp);
    b200.sort_by(f64::total_cmp);
    assert!(b50
        .iter()
        .all(|v| b200.binary_search_by(|w| w.total_cmp(v)).is_ok()));
    assert_eq!(long.len(), 128);
}

#[test]
fn jackknife_of_variance_matches_closed_form() {
    // For the plug-in variance, the jackknife bias-corrected estimate is
    // the unbiased sample variance.
    let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    let pvar = |s: &mut [f64]| {
        let m = seq_mean(s);
        s.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / s.len() as f64
    };
    let mut ws = Workspace::new();
    let j = jackknife(&data, pvar, &mut ws).unwrap();
    assert!((j.estimate - 4.0).abs() < 1e-12);
    assert!((j.estimate - j.bias - 32.0 / 7.0).abs() < 1e-12);
    assert_eq!(ws.jackknife_values().len(), data.len());
}

#[test]
fn coverage_is_close_to_nominal() {
    // 95 % BCa intervals for the mean of N(0, 1) samples of 30 cover 0
    // about 93 % of the time (SciPy gives the same; bootstrap intervals
    // undercover slightly at small n).
    let mut ws = Workspace::with_capacity(30, 0, 999);
    let mut gen = Rng::seed_from_u64(77);
    let config = BootstrapConfig {
        n_resamples: 999,
        ..Default::default()
    };
    let trials = 800;
    let mut covered = 0;
    let mut sample = [0.0; 30];
    for _ in 0..trials {
        gen.fill_standard_normal(&mut sample);
        let ci = bootstrap(&sample, |s| seq_mean(s), &config, &mut gen, &mut ws).unwrap();
        covered += usize::from(ci.low <= 0.0 && 0.0 <= ci.high);
    }
    let rate = covered as f64 / trials as f64;
    assert!((0.90..=0.97).contains(&rate), "coverage {rate}");
}

#[test]
fn degenerate_bca_is_nan_like_scipy() {
    let data = [3.0; 6];
    let mut ws = Workspace::new();
    let r = bootstrap(
        &data,
        |s| seq_mean(s),
        &BootstrapConfig::default(),
        &mut Rng::seed_from_u64(1),
        &mut ws,
    )
    .unwrap();
    assert_eq!(r.estimate, 3.0);
    assert!(r.low.is_nan() && r.high.is_nan());
    let p = bootstrap(
        &data,
        |s| seq_mean(s),
        &BootstrapConfig {
            method: CiMethod::Percentile,
            ..Default::default()
        },
        &mut Rng::seed_from_u64(1),
        &mut ws,
    )
    .unwrap();
    assert_eq!((p.low, p.high, p.standard_error), (3.0, 3.0, 0.0));
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let mut ws = Workspace::new();
    let mut rng = Rng::seed_from_u64(0);
    let ok = [1.0, 2.0, 3.0];
    let cfg = BootstrapConfig::default();
    let mean = |s: &mut [f64]| seq_mean(s);
    assert_eq!(
        bootstrap(&[], mean, &cfg, &mut rng, &mut ws),
        Err(StatError::EmptyInput)
    );
    assert_eq!(
        bootstrap(&[1.0, f64::NAN], mean, &cfg, &mut rng, &mut ws),
        Err(StatError::NaNInput)
    );
    assert!(matches!(
        bootstrap(&[1.0], mean, &cfg, &mut rng, &mut ws),
        Err(StatError::NotEnoughData { .. })
    ));
    for bad in [0.0, 1.0, f64::NAN, -0.5] {
        let c = BootstrapConfig {
            confidence_level: bad,
            ..cfg
        };
        assert!(bootstrap(&ok, mean, &c, &mut rng, &mut ws).is_err());
    }
    let c = BootstrapConfig {
        n_resamples: 1,
        ..cfg
    };
    assert!(bootstrap(&ok, mean, &c, &mut rng, &mut ws).is_err());
    assert!(bootstrap(&ok, |_| f64::NAN, &cfg, &mut rng, &mut ws).is_err());
    assert!(matches!(
        bootstrap_paired(&ok, &[1.0, 2.0], |_, _| 0.0, &cfg, &mut rng, &mut ws),
        Err(StatError::DimensionMismatch { .. })
    ));
    assert!(bootstrap_two_sample(&ok, &[1.0], |_, _| 0.0, &cfg, &mut rng, &mut ws).is_err());

    let pc = PermutationConfig::default();
    assert!(permutation_test_two_sample(&ok, &[], |_, _| 0.0, &pc, &mut rng, &mut ws).is_err());
    assert!(permutation_test_paired(&ok, &[1.0], |_, _| 0.0, &pc, &mut rng, &mut ws).is_err());
    assert!(permutation_test_correlation(&ok, &[1.0], |_, _| 0.0, &pc, &mut rng, &mut ws).is_err());
    assert!(
        permutation_test_two_sample(&ok, &ok, |_, _| f64::NAN, &pc, &mut rng, &mut ws).is_err()
    );
    let zero = PermutationConfig {
        n_resamples: 0,
        ..pc
    };
    assert!(permutation_test_two_sample(&ok, &ok, |_, _| 0.0, &zero, &mut rng, &mut ws).is_err());
    assert!(jackknife(&[1.0], |s| seq_mean(s), &mut ws).is_err());
}

#[test]
fn large_samples_take_the_random_path() {
    // 2^200 sign flips and 200! pairings: far beyond enumeration.
    let mut gen = Rng::seed_from_u64(3);
    let x: Vec<f64> = (0..200).map(|_| gen.standard_normal()).collect();
    let y: Vec<f64> = x.iter().map(|v| v + 0.3 * gen.standard_normal()).collect();
    let mut ws = Workspace::new();
    let cfg = PermutationConfig {
        n_resamples: 999,
        ..Default::default()
    };
    let r = permutation_test_paired(&x, &y, two("mean_diff"), &cfg, &mut gen, &mut ws).unwrap();
    assert!(!r.exact && r.null_size == 999 && (0.0..=1.0).contains(&r.p_value));
    let r = permutation_test_correlation(&x, &y, two("dot"), &cfg, &mut gen, &mut ws).unwrap();
    assert!(!r.exact && (r.p_value - 2.0 / 1000.0).abs() < 1e-15);
}
