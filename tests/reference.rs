//! Compares ferrostat against exact reference values.
//!
//! The values live in `tests/reference/data.rs`, computed at 512 bits by
//! `examples/gen_reference` (`cargo run --release --features bigfloat
//! --example gen_reference -- data`) and rounded once to `f64`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/data.rs"]
mod data;

use data::*;
use ferrostat::descriptive::{self as d, BinRule, QuantileMethod};
use ferrostat::linalg::{Cholesky, Lu, Matrix, Qr, SymmetricEigen};
use ferrostat::special as sp;

/// Asserts `got` matches `want` to a relative tolerance `rel`, or an
/// absolute tolerance `abs` near zero.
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

#[test]
fn gamma_family() {
    for &(x, want) in GAMMA {
        // Above x ≈ 100 the result's exponent amplifies the rounding of x
        // itself, so double precision only allows ~1e-13 relative accuracy.
        let rel = if x.abs() > 100.0 { 5e-13 } else { 1e-13 };
        close(&format!("gamma({x})"), sp::gamma(x), want, rel, 0.0);
    }
    for &(x, want) in LN_GAMMA {
        close(
            &format!("ln_gamma({x})"),
            sp::ln_gamma(x),
            want,
            1e-13,
            1e-14,
        );
    }
    for &(x, want) in DIGAMMA {
        close(&format!("digamma({x})"), sp::digamma(x), want, 1e-13, 1e-14);
    }
}

#[test]
fn incomplete_gamma() {
    for &(a, x, p, q) in GAMMA_PQ {
        close(
            &format!("P({a}, {x})"),
            sp::gamma_p(a, x).unwrap(),
            p,
            1e-12,
            1e-300,
        );
        close(
            &format!("Q({a}, {x})"),
            sp::gamma_q(a, x).unwrap(),
            q,
            1e-12,
            1e-300,
        );
    }
}

#[test]
fn incomplete_gamma_inverses() {
    for &(a, p, want) in GAMMA_P_INV {
        close(
            &format!("P^-1({a}, {p})"),
            sp::gamma_p_inv(a, p).unwrap(),
            want,
            1e-11,
            1e-300,
        );
    }
    for &(a, q, want) in GAMMA_Q_INV {
        close(
            &format!("Q^-1({a}, {q})"),
            sp::gamma_q_inv(a, q).unwrap(),
            want,
            1e-11,
            1e-300,
        );
    }
}

#[test]
fn incomplete_beta() {
    for &(a, b, x, want) in BETA_INC {
        close(
            &format!("I_{x}({a}, {b})"),
            sp::beta_inc(a, b, x).unwrap(),
            want,
            1e-12,
            1e-300,
        );
    }
    for &(a, b, want) in LN_BETA {
        close(
            &format!("ln B({a}, {b})"),
            sp::ln_beta(a, b).unwrap(),
            want,
            1e-13,
            1e-14,
        );
    }
}

#[test]
fn incomplete_beta_inverse() {
    for &(a, b, p, want) in BETA_INC_INV {
        let got = sp::beta_inc_inv(a, b, p).unwrap();
        close(&format!("I^-1({a}, {b}, {p})"), got, want, 1e-10, 1e-300);
    }
}

#[test]
fn error_function() {
    for &(x, e, c) in ERF {
        close(&format!("erf({x})"), sp::erf(x), e, 1e-14, 1e-300);
        close(&format!("erfc({x})"), sp::erfc(x), c, 1e-13, 1e-300);
    }
    for &(y, want) in ERF_INV {
        close(
            &format!("erf_inv({y})"),
            sp::erf_inv(y).unwrap(),
            want,
            1e-13,
            0.0,
        );
    }
    for &(z, want) in ERFC_INV {
        close(
            &format!("erfc_inv({z})"),
            sp::erfc_inv(z).unwrap(),
            want,
            1e-13,
            1e-15,
        );
    }
}

fn check_dataset(name: &str, data: &[f64], r: &Desc) {
    let c =
        |what: &str, got: f64, want: f64| close(&format!("{name} {what}"), got, want, 1e-12, 1e-12);
    c("mean", d::mean(data).unwrap(), r.mean);
    c("variance", d::variance(data).unwrap(), r.variance);
    c("pvariance", d::pvariance(data).unwrap(), r.pvariance);
    c("std_dev", d::std_dev(data).unwrap(), r.std_dev);
    c("median", d::median(data).unwrap(), r.median);
    if r.gmean.is_nan() {
        assert!(d::geometric_mean(data).is_err());
        assert!(d::harmonic_mean(data).is_err());
    } else {
        c("gmean", d::geometric_mean(data).unwrap(), r.gmean);
        c("hmean", d::harmonic_mean(data).unwrap(), r.hmean);
    }
    c(
        "trim_mean",
        d::trimmed_mean(data, 0.1).unwrap(),
        r.trim_mean_10,
    );
    c(
        "skew biased",
        d::skewness_with(data, true).unwrap(),
        r.skew_biased,
    );
    c("skew", d::skewness(data).unwrap(), r.skew_unbiased);
    c(
        "kurt biased",
        d::kurtosis_with(data, true, true).unwrap(),
        r.kurt_biased,
    );
    c("kurt", d::kurtosis(data).unwrap(), r.kurt_unbiased);
    c("moment3", d::moment(data, 3).unwrap(), r.moment3);
    c("moment4", d::moment(data, 4).unwrap(), r.moment4);
    c("iqr", d::iqr(data).unwrap(), r.iqr);
    c("mad", d::median_abs_deviation(data, 1.0).unwrap(), r.mad);
    c("sem", d::sem(data).unwrap(), r.sem);
    let abs: Vec<f64> = data.iter().map(|x| x.abs()).collect();
    c("entropy", d::entropy(&abs, None).unwrap(), r.entropy);

    for (p, wants) in r.quantiles {
        for (method, want) in QuantileMethod::ALL.iter().zip(wants) {
            let got = d::quantile_with(data, *p, *method).unwrap();
            c(&format!("quantile {method:?} p={p}"), got, *want);
        }
    }

    for (rule, want) in [
        (BinRule::Sturges, r.hist_sturges),
        (BinRule::Scott, r.hist_scott),
        (BinRule::FreedmanDiaconis, r.hist_fd),
    ] {
        let h = d::histogram(data, rule.clone()).unwrap();
        let got: Vec<f64> = h.counts.iter().map(|&c| c as f64).collect();
        assert_eq!(got, want, "{name} histogram {rule:?}");
    }

    let online = d::OnlineStats::from_slice(data).unwrap();
    c("online mean", online.mean(), r.mean);
    close(
        &format!("{name} online var"),
        online.variance(),
        r.variance,
        1e-11,
        1e-12,
    );
    close(
        &format!("{name} online skew"),
        online.skewness(),
        r.skew_biased,
        1e-10,
        1e-12,
    );
    close(
        &format!("{name} online kurt"),
        online.kurtosis(),
        r.kurt_biased,
        1e-10,
        1e-12,
    );
}

#[test]
fn descriptive_statistics() {
    check_dataset("NORMAL", NORMAL, &NORMAL_DESC);
    check_dataset("SKEWED", SKEWED, &SKEWED_DESC);
    check_dataset("TIES", TIES, &TIES_DESC);
    check_dataset("SMALL", SMALL, &SMALL_DESC);
}

#[test]
fn correlations() {
    let (x, y) = (&NORMAL[..40], SKEWED);
    let (cov, r, rho, tau) = CORR;
    close("cov", d::covariance(x, y).unwrap(), cov, 1e-12, 1e-14);
    close("pearson", d::pearson(x, y).unwrap(), r, 1e-12, 1e-14);
    close("spearman", d::spearman(x, y).unwrap(), rho, 1e-12, 1e-14);
    close("kendall", d::kendall_tau(x, y).unwrap(), tau, 1e-12, 1e-14);

    let rev: Vec<f64> = TIES.iter().rev().map(|v| v * v).collect();
    let (rho, tau) = CORR_TIES;
    close(
        "spearman ties",
        d::spearman(TIES, &rev).unwrap(),
        rho,
        1e-12,
        1e-14,
    );
    close(
        "kendall ties",
        d::kendall_tau(TIES, &rev).unwrap(),
        tau,
        1e-12,
        1e-14,
    );
}

fn assert_all_close(what: &str, got: &[f64], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{what} length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        close(&format!("{what}[{i}]"), *g, *w, tol, tol);
    }
}

#[test]
fn linear_algebra() {
    let a = Matrix::from_vec(6, 6, MAT_A.to_vec()).unwrap();
    let lu = Lu::new(&a).unwrap();
    assert_all_close("solve", &lu.solve(VEC_B).unwrap(), SOLVE_AB, 1e-11);
    close("det", lu.determinant(), DET_A, 1e-12, 0.0);
    assert_all_close("inverse", lu.inverse().unwrap().as_slice(), INV_A, 1e-11);

    let spd = Matrix::from_vec(6, 6, MAT_SPD.to_vec()).unwrap();
    let chol = Cholesky::new(&spd).unwrap();
    assert_all_close("cholesky", chol.l().as_slice(), CHOL_SPD, 1e-12);
    let eig = SymmetricEigen::new(&spd).unwrap();
    assert_all_close("eigenvalues", &eig.eigenvalues, EIG_SPD, 1e-12);

    let tall = Matrix::from_vec(20, 5, MAT_TALL.to_vec()).unwrap();
    let beta = Qr::new(&tall).unwrap().solve_least_squares(VEC_Y).unwrap();
    assert_all_close("lstsq", &beta, LSTSQ, 1e-11);
    assert_all_close(
        "cov matrix",
        d::covariance_matrix(&tall).unwrap().as_slice(),
        COV_TALL,
        1e-12,
    );
    assert_all_close(
        "corr matrix",
        d::correlation_matrix(&tall).unwrap().as_slice(),
        CORR_TALL,
        1e-12,
    );
}
