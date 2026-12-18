//! Compares the studentized range, Tukey's HSD (and Games–Howell),
//! McNemar's test, Fisher's exact test on r×c tables and Type III two-way
//! ANOVA with high-precision references from `examples/gen_reference`
//! (mode `hypothesis_more`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/hypothesis_more.rs"]
mod reference;

use ferrostat::distributions::StudentizedRange;
use ferrostat::hypothesis::{self as h, Workspace};
use reference::*;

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
fn studentized_range() {
    for (i, c) in SR.iter().enumerate() {
        let d = StudentizedRange::new(c.k, c.df).unwrap();
        let (cdf, sf) = d.cdf_sf(c.q);
        close(&format!("sr {i} cdf"), cdf, c.cdf, 1e-13, 0.0);
        close(&format!("sr {i} sf"), sf, c.sf, 1e-13, 0.0);
        assert_eq!(d.cdf(c.q), cdf);
        assert_eq!(d.sf(c.q), sf);
        close(&format!("sr {i} pdf"), d.pdf(c.q), c.pdf, 1e-12, 0.0);
    }
}

#[test]
fn studentized_range_quantiles() {
    for (i, c) in SR_PPF.iter().enumerate() {
        let d = StudentizedRange::new(c.k, c.df).unwrap();
        close(&format!("ppf {i}"), d.ppf(c.p), c.q, 1e-13, 0.0);
        close(&format!("isf {i}"), d.isf(1.0 - c.p), c.q, 1e-12, 0.0);
    }
}

#[test]
fn studentized_range_edges() {
    let d = StudentizedRange::new(3.0, 10.0).unwrap();
    assert_eq!(d.cdf_sf(0.0), (0.0, 1.0));
    assert_eq!(d.cdf_sf(-1.0), (0.0, 1.0));
    assert_eq!(d.cdf_sf(f64::INFINITY), (1.0, 0.0));
    assert!(d.cdf(f64::NAN).is_nan());
    assert_eq!(d.pdf(-1.0), 0.0);
    assert_eq!(d.ppf(0.0), 0.0);
    assert_eq!(d.ppf(1.0), f64::INFINITY);
    assert!(d.ppf(1.5).is_nan());
    for (k, df) in [
        (1.0, 10.0),
        (3.0, 0.5),
        (f64::NAN, 3.0),
        (3.0, f64::NAN),
        (2e3, 3.0),
    ] {
        assert!(StudentizedRange::new(k, df).is_err(), "{k} {df}");
    }
}

#[test]
fn tukey_hsd() {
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
    let mut ws = Workspace::new();
    for (n, c) in TUKEY.iter().enumerate() {
        let mut out = vec![blank; c.p.len()];
        let m = h::tukey_hsd(c.groups, c.equal_var, &mut out).unwrap();
        assert_eq!(m, c.p.len());
        let mut out2 = vec![blank; c.p.len()];
        h::tukey_hsd_with(c.groups, c.equal_var, &mut out2, &mut ws).unwrap();
        assert_eq!(out, out2);
        for (idx, r) in out.iter().enumerate() {
            let what = format!("tukey {n} pair ({}, {})", r.i, r.j);
            close(&what, r.mean_difference, c.diff[idx], 1e-14, 1e-14);
            close(&format!("{what} p"), r.p_value, c.p[idx], 1e-12, 0.0);
            let (lo, hi) = r.confidence_interval(0.95).unwrap();
            close(&format!("{what} low"), lo, c.low[idx], 1e-12, 1e-13);
            close(&format!("{what} high"), hi, c.high[idx], 1e-12, 1e-13);
        }
    }
    // Errors: one group, a group with one value, no room in `out`.
    let mut out = [blank; 3];
    assert!(h::tukey_hsd(&[&[1.0, 2.0][..]], true, &mut out).is_err());
    assert!(h::tukey_hsd(&[&[1.0, 2.0][..], &[3.0][..]], true, &mut out).is_err());
    let g = [1.0, 2.0, 3.0];
    assert!(h::tukey_hsd(&[&g[..], &g[..], &g[..], &g[..]], true, &mut out).is_err());
    assert!(h::tukey_hsd(&[&g[..], &[1.0, f64::NAN][..]], true, &mut out).is_err());
}

#[test]
fn mcnemar() {
    for (i, c) in MCNEMAR.iter().enumerate() {
        let e = h::mcnemar(c.table, h::McNemarMethod::Exact).unwrap();
        close(
            &format!("mcnemar {i} exact stat"),
            e.statistic,
            c.exact.0,
            0.0,
            0.0,
        );
        close(
            &format!("mcnemar {i} exact p"),
            e.p_value,
            c.exact.1,
            1e-14,
            0.0,
        );
        let x = h::mcnemar(c.table, h::McNemarMethod::ChiSquare).unwrap();
        close(
            &format!("mcnemar {i} chi2"),
            x.statistic,
            c.chi2.0,
            1e-15,
            0.0,
        );
        close(
            &format!("mcnemar {i} chi2 p"),
            x.p_value,
            c.chi2.1,
            1e-13,
            0.0,
        );
        let y = h::mcnemar(c.table, h::McNemarMethod::ChiSquareCorrected).unwrap();
        close(
            &format!("mcnemar {i} cc"),
            y.statistic,
            c.chi2_corrected.0,
            1e-15,
            0.0,
        );
        close(
            &format!("mcnemar {i} cc p"),
            y.p_value,
            c.chi2_corrected.1,
            1e-13,
            0.0,
        );
    }
}

#[test]
fn fisher_rxc() {
    let mut ws = Workspace::new();
    for (i, c) in FISHER_RXC.iter().enumerate() {
        let r = h::fisher_exact_rxc(c.table, c.cols).unwrap();
        close(
            &format!("fisher rxc {i} stat"),
            r.statistic,
            c.statistic,
            1e-14,
            0.0,
        );
        close(&format!("fisher rxc {i} p"), r.p_value, c.p, 1e-14, 0.0);
        assert_eq!(
            r,
            h::fisher_exact_rxc_with(c.table, c.cols, &mut ws).unwrap()
        );
    }
    // A 2×2 table agrees with the dedicated two-sided test.
    let t = [7u64, 2, 3, 9];
    let r = h::fisher_exact_rxc(&t, 2).unwrap();
    let two = h::fisher_exact([[7, 2], [3, 9]], h::Alternative::TwoSided).unwrap();
    close("2x2 via rxc", r.p_value, two.p_value, 1e-14, 0.0);
    // Ragged tables, a total beyond 2^53, too many tables.
    assert!(h::fisher_exact_rxc(&[1, 2, 3], 2).is_err());
    assert!(h::fisher_exact_rxc(&[], 2).is_err());
    assert!(h::fisher_exact_rxc(&[1, 2], 0).is_err());
    assert!(h::fisher_exact_rxc(&[u64::MAX, 1, 1, 1], 2).is_err());
    assert!(h::fisher_exact_rxc(
        &[40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40],
        4
    )
    .is_err());
    // Huge counts leave few tables: factorials then come from ln Γ.
    let r = h::fisher_exact_rxc(&[1 << 40, 0, 0, 1], 2).unwrap();
    assert!(r.p_value > 0.0 && r.p_value <= 1.0, "{r:?}");
}

#[test]
fn twoway_type3() {
    let mut ws = Workspace::new();
    for (i, c) in TWOWAY3.iter().enumerate() {
        let r = h::anova_twoway(c.y, c.a, c.b, c.interaction, h::SumSquares::TypeIII).unwrap();
        let r2 = h::anova_twoway_with(
            c.y,
            c.a,
            c.b,
            c.interaction,
            h::SumSquares::TypeIII,
            &mut ws,
        )
        .unwrap();
        assert_eq!(format!("{r:?}"), format!("{r2:?}"));
        let rows = [Some(r.factor_a), Some(r.factor_b), r.interaction];
        for (j, row) in rows.iter().enumerate() {
            let what = format!("type3 {i} (interaction {}) term {j}", c.interaction);
            match row {
                Some(row) => {
                    close(&what, row.sum_sq, c.ss[j], 1e-12, 0.0);
                    assert_eq!(row.df, c.df[j], "{what}");
                    close(&format!("{what} F"), row.statistic, c.f[j], 1e-12, 0.0);
                    close(&format!("{what} p"), row.p_value, c.p[j], 1e-11, 0.0);
                }
                None => assert!(c.df[j].is_nan(), "{what}"),
            }
        }
        close(
            &format!("type3 {i} resid"),
            r.residual.sum_sq,
            c.ss[3],
            1e-12,
            0.0,
        );
        assert_eq!(r.residual.df, c.df[3]);
    }
}
