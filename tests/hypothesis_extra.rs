//! Compares the rank ANOVAs, Fisher's exact test, Anderson–Darling, two-way
//! ANOVA, the equal-variance and normality tests, the binomial test and
//! p-value adjustment with 512-bit references from
//! `examples/gen_reference` (mode `hypothesis_extra`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

#[path = "reference/hypothesis_extra.rs"]
mod reference;

use ferrostat::hypothesis::{self as h, Alternative, Workspace};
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

fn alt(s: &str) -> Alternative {
    match s {
        "less" => Alternative::Less,
        "greater" => Alternative::Greater,
        _ => Alternative::TwoSided,
    }
}

fn center(c: &GroupCase) -> h::Center {
    match c.center {
        "mean" => h::Center::Mean,
        "trimmed" => h::Center::Trimmed(c.trim),
        _ => h::Center::Median,
    }
}

#[test]
fn kruskal_wallis() {
    let mut ws = Workspace::new();
    for (i, c) in KRUSKAL.iter().enumerate() {
        let r = h::kruskal(c.groups).unwrap();
        close(
            &format!("kruskal {i} H"),
            r.statistic,
            c.statistic,
            1e-13,
            1e-15,
        );
        close(&format!("kruskal {i} p"), r.p_value, c.p, 1e-12, 1e-300);
        assert_eq!(r.df, (c.groups.len() - 1) as f64);
        assert_eq!(r, h::kruskal_with(c.groups, &mut ws).unwrap());
    }
    // All values tied: NaN, as SciPy.
    let r = h::kruskal(&[[1.0, 1.0], [1.0, 1.0]]).unwrap();
    assert!(r.statistic.is_nan() && r.p_value.is_nan());
    assert!(h::kruskal(&[[1.0, 2.0]]).is_err());
    assert!(h::kruskal::<&[f64]>(&[&[1.0], &[]]).is_err());
    assert!(h::kruskal(&[[1.0, f64::NAN], [1.0, 2.0]]).is_err());
}

#[test]
fn friedman() {
    let mut ws = Workspace::new();
    for (i, c) in FRIEDMAN.iter().enumerate() {
        let r = h::friedmanchisquare(c.groups).unwrap();
        close(
            &format!("friedman {i} stat"),
            r.statistic,
            c.statistic,
            1e-13,
            1e-15,
        );
        close(&format!("friedman {i} p"), r.p_value, c.p, 1e-12, 1e-300);
        assert_eq!(r, h::friedmanchisquare_with(c.groups, &mut ws).unwrap());
    }
    assert!(h::friedmanchisquare(&[[1.0, 2.0], [3.0, 4.0]]).is_err()); // k < 3
    assert!(h::friedmanchisquare::<&[f64]>(&[&[1.0, 2.0], &[3.0], &[4.0, 5.0]]).is_err());
    let r = h::friedmanchisquare(&[[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]).unwrap();
    assert!(r.statistic.is_nan());
}

#[test]
fn fisher_exact_and_odds_ratio() {
    for c in FISHER {
        let t = c.table;
        let w = format!("{t:?}");
        let alts = [
            Alternative::TwoSided,
            Alternative::Less,
            Alternative::Greater,
        ];
        let want = [c.p.0, c.p.1, c.p.2];
        for (a, want) in alts.into_iter().zip(want) {
            let r = h::fisher_exact(t, a).unwrap();
            close(&format!("{w} {a:?} p"), r.p_value, want, 1e-13, 0.0);
            close(&format!("{w} odds"), r.statistic, c.sample, 1e-15, 0.0);
        }
        let cond = h::odds_ratio(t, h::OddsRatioKind::Conditional).unwrap();
        close(
            &format!("{w} conditional"),
            cond.statistic,
            c.conditional,
            1e-12,
            1e-300,
        );
        let (lo, hi) = cond
            .confidence_interval(0.95, Alternative::TwoSided)
            .unwrap();
        close(&format!("{w} ci lo"), lo, c.ci95.0, 1e-11, 1e-300);
        close(&format!("{w} ci hi"), hi, c.ci95.1, 1e-11, 1e-300);
        let (lo, hi) = cond.confidence_interval(0.90, Alternative::Less).unwrap();
        assert_eq!(lo, 0.0);
        close(&format!("{w} less hi"), hi, c.ci90_less_hi, 1e-11, 1e-300);
        let (lo, hi) = cond
            .confidence_interval(0.90, Alternative::Greater)
            .unwrap();
        assert_eq!(hi, f64::INFINITY);
        close(
            &format!("{w} greater lo"),
            lo,
            c.ci90_greater_lo,
            1e-11,
            1e-300,
        );
        let s = h::odds_ratio(t, h::OddsRatioKind::Sample).unwrap();
        let (lo, hi) = s.confidence_interval(0.95, Alternative::TwoSided).unwrap();
        close(&format!("{w} woolf lo"), lo, c.sample_ci95.0, 1e-13, 0.0);
        close(&format!("{w} woolf hi"), hi, c.sample_ci95.1, 1e-13, 0.0);
    }
    // Empty row: NaN statistic, p = 1, interval (0, ∞).
    let r = h::fisher_exact([[0, 0], [3, 4]], Alternative::TwoSided).unwrap();
    assert!(r.statistic.is_nan());
    assert_eq!(r.p_value, 1.0);
    let o = h::odds_ratio([[0, 0], [3, 4]], h::OddsRatioKind::Conditional).unwrap();
    assert!(o.statistic.is_nan());
    assert_eq!(
        o.confidence_interval(0.95, Alternative::TwoSided).unwrap(),
        (0.0, f64::INFINITY)
    );
    assert!(o.confidence_interval(1.0, Alternative::TwoSided).is_err());
    assert!(h::fisher_exact([[u64::MAX, 1], [1, 1]], Alternative::TwoSided).is_err());
}

#[test]
fn fisher_exact_large_tables() {
    // Far tails stay finite and positive below f64::MIN_POSITIVE relative
    // to the mode, and large margins take the ln-gamma path without panics.
    let r = h::fisher_exact([[2000, 0], [0, 2000]], Alternative::Greater).unwrap();
    assert!(r.p_value >= 0.0 && r.p_value < 1e-300);
    let r = h::fisher_exact(
        [[50_000_000, 49_990_000], [50_010_000, 50_000_000]],
        Alternative::TwoSided,
    )
    .unwrap();
    assert!(r.p_value > 0.0 && r.p_value <= 1.0);
}

#[test]
fn anderson_darling() {
    let mut ws = Workspace::new();
    for (i, c) in ANDERSON.iter().enumerate() {
        let dist = match c.dist {
            "norm" => h::AndersonDist::Normal,
            "expon" => h::AndersonDist::Exponential,
            "logistic" => h::AndersonDist::Logistic,
            "gumbel_r" => h::AndersonDist::GumbelR,
            _ => h::AndersonDist::GumbelL,
        };
        let w = format!("anderson {i} ({})", c.dist);
        let r = h::anderson(c.data, dist).unwrap();
        close(&format!("{w} A2"), r.statistic, c.statistic, 1e-12, 1e-14);
        close(&format!("{w} loc"), r.loc, c.loc, 1e-12, 1e-13);
        close(&format!("{w} scale"), r.scale, c.scale, 1e-12, 0.0);
        assert_eq!(r.critical_values(), c.critical, "{w}");
        // The interpolated p-value magnifies A²'s last-digit differences.
        close(&format!("{w} p"), r.p_value, c.p, 1e-11, 1e-14);
        assert_eq!(r, h::anderson_with(c.data, dist, &mut ws).unwrap());
    }
    assert!(h::anderson(&[1.0], h::AndersonDist::Normal).is_err());
    assert!(h::anderson(&[2.0, 2.0, 2.0], h::AndersonDist::Normal).is_err());
    assert!(h::anderson(&[-1.0, 2.0, 3.0], h::AndersonDist::Exponential).is_err());
    assert!(h::anderson(&[1.0, f64::INFINITY], h::AndersonDist::Logistic).is_err());
}

#[test]
fn two_way_anova() {
    let mut ws = Workspace::new();
    for (i, c) in TWOWAY.iter().enumerate() {
        let ss = if c.type1 {
            h::SumSquares::TypeI
        } else {
            h::SumSquares::TypeII
        };
        let w = format!(
            "twoway {i} (interaction {}, type1 {})",
            c.interaction, c.type1
        );
        let r = h::anova_twoway(c.y, c.a, c.b, c.interaction, ss).unwrap();
        let mut rows = vec![r.factor_a, r.factor_b];
        if let Some(ab) = r.interaction {
            rows.push(ab);
        } else {
            assert!(c.df[2].is_nan(), "{w}");
        }
        // Sums of squares that are tiny next to 1e12 (the offset design)
        // still carry 10+ digits.
        for (j, row) in rows.iter().enumerate() {
            close(&format!("{w} ss {j}"), row.sum_sq, c.ss[j], 1e-12, 1e-15);
            assert_eq!(row.df, c.df[j]);
            close(&format!("{w} F {j}"), row.statistic, c.f[j], 1e-12, 0.0);
            close(&format!("{w} p {j}"), row.p_value, c.p[j], 1e-11, 1e-300);
        }
        close(
            &format!("{w} resid"),
            r.residual.sum_sq,
            c.ss[3],
            1e-12,
            0.0,
        );
        assert_eq!(r.residual.df, c.df[3]);
        let rw = h::anova_twoway_with(c.y, c.a, c.b, c.interaction, ss, &mut ws).unwrap();
        assert_eq!(format!("{r:?}"), format!("{rw:?}"));
    }
    let y = [1.0, 2.0, 3.0, 4.0];
    // Missing cell with interaction; single level; mismatched lengths.
    assert!(h::anova_twoway(
        &y,
        &[0, 0, 1, 1],
        &[0, 1, 0, 0],
        true,
        h::SumSquares::TypeII
    )
    .is_err());
    assert!(h::anova_twoway(
        &y,
        &[0, 0, 0, 0],
        &[0, 1, 0, 1],
        false,
        h::SumSquares::TypeII
    )
    .is_err());
    assert!(h::anova_twoway(&y, &[0, 1], &[0, 1, 0, 1], false, h::SumSquares::TypeII).is_err());
    // Unused level and a huge level label.
    assert!(h::anova_twoway(
        &y,
        &[0, 2, 0, 2],
        &[0, 1, 0, 1],
        false,
        h::SumSquares::TypeII
    )
    .is_err());
    assert!(h::anova_twoway(
        &y,
        &[0, usize::MAX, 0, 1],
        &[0, 1, 0, 1],
        false,
        h::SumSquares::TypeII
    )
    .is_err());
    // No residual degrees of freedom.
    assert!(h::anova_twoway(
        &y,
        &[0, 0, 1, 1],
        &[0, 1, 0, 1],
        true,
        h::SumSquares::TypeII
    )
    .is_err());
    // Disconnected design without interaction.
    let y6 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.5];
    assert!(h::anova_twoway(
        &y6,
        &[0, 0, 1, 1, 0, 1],
        &[0, 0, 1, 1, 0, 1],
        false,
        h::SumSquares::TypeII
    )
    .is_err());
}

#[test]
fn equal_variances() {
    for (i, c) in BARTLETT.iter().enumerate() {
        let r = h::bartlett(c.groups).unwrap();
        close(
            &format!("bartlett {i}"),
            r.statistic,
            c.statistic,
            1e-12,
            1e-14,
        );
        close(&format!("bartlett {i} p"), r.p_value, c.p, 1e-11, 1e-300);
    }
    let mut ws = Workspace::new();
    for (i, c) in LEVENE.iter().enumerate() {
        let r = h::levene(c.groups, center(c)).unwrap();
        let w = format!("levene {i} ({} {})", c.center, c.trim);
        close(&w, r.statistic, c.statistic, 1e-12, 1e-14);
        close(&format!("{w} p"), r.p_value, c.p, 1e-11, 1e-300);
        assert_eq!(r, h::levene_with(c.groups, center(c), &mut ws).unwrap());
    }
    for (i, c) in FLIGNER.iter().enumerate() {
        let r = h::fligner(c.groups, center(c)).unwrap();
        let w = format!("fligner {i} ({} {})", c.center, c.trim);
        close(&w, r.statistic, c.statistic, 1e-12, 1e-14);
        close(&format!("{w} p"), r.p_value, c.p, 1e-11, 1e-300);
        assert_eq!(r, h::fligner_with(c.groups, center(c), &mut ws).unwrap());
    }
    assert!(h::bartlett(&[[1.0, 2.0], [3.0, 3.0]]).is_err()); // constant group
    assert!(h::bartlett::<&[f64]>(&[&[1.0, 2.0], &[3.0]]).is_err());
    assert!(h::levene(&[[1.0, 2.0]], h::Center::Median).is_err());
    assert!(h::levene(&[[1.0, 2.0], [3.0, 4.0]], h::Center::Trimmed(0.5)).is_err());
    assert!(h::fligner(&[[1.0, f64::NAN], [3.0, 4.0]], h::Center::Mean).is_err());
}

#[test]
fn normality_tests() {
    for (i, c) in NORMALITY.iter().enumerate() {
        let w = format!("normality {i}");
        let s = h::skewtest(c.data, Alternative::TwoSided).unwrap();
        close(&format!("{w} skew z"), s.statistic, c.skew_z, 1e-12, 1e-14);
        close(&format!("{w} skew p"), s.p_value, c.skew_p, 1e-11, 1e-300);
        let k = h::kurtosistest(c.data, Alternative::TwoSided).unwrap();
        close(&format!("{w} kurt z"), k.statistic, c.kurt_z, 1e-12, 1e-14);
        close(&format!("{w} kurt p"), k.p_value, c.kurt_p, 1e-11, 1e-300);
        let o = h::normaltest(c.data).unwrap();
        close(
            &format!("{w} omnibus"),
            o.statistic,
            c.omnibus,
            1e-12,
            1e-14,
        );
        close(
            &format!("{w} omnibus p"),
            o.p_value,
            c.omnibus_p,
            1e-11,
            1e-300,
        );
        let j = h::jarque_bera(c.data).unwrap();
        close(&format!("{w} jb"), j.statistic, c.jb, 1e-12, 1e-14);
        close(&format!("{w} jb p"), j.p_value, c.jb_p, 1e-11, 1e-300);
    }
    // Perfectly symmetric data: z = 0 exactly.
    let sym = [-3.0, -2.0, -1.0, 0.0, 0.0, 1.0, 2.0, 3.0];
    let s = h::skewtest(&sym, Alternative::TwoSided).unwrap();
    assert_eq!((s.statistic, s.p_value), (0.0, 1.0));
    assert!(h::skewtest(&[1.0; 10], Alternative::TwoSided).is_err());
    assert!(h::skewtest(&sym[..7], Alternative::TwoSided).is_err());
    assert!(h::kurtosistest(&sym[..4], Alternative::TwoSided).is_err());
    assert!(h::jarque_bera(&[1.0]).is_err());
}

#[test]
fn binomial_test() {
    for c in BINOM {
        let w = format!("binom {} {} {} {}", c.k, c.n, c.prob, c.alternative);
        let r = h::binomtest(c.k, c.n, c.prob, alt(c.alternative)).unwrap();
        close(&format!("{w} p"), r.p_value, c.p, 1e-12, 1e-300);
        let ci = |m| r.proportion_ci(0.95, m).unwrap();
        let (lo, hi) = ci(h::ProportionCi::Exact);
        close(&format!("{w} exact lo"), lo, c.exact.0, 1e-12, 1e-300);
        close(&format!("{w} exact hi"), hi, c.exact.1, 1e-12, 1e-300);
        let (lo, hi) = ci(h::ProportionCi::Wilson);
        close(&format!("{w} wilson lo"), lo, c.wilson.0, 1e-13, 1e-16);
        close(&format!("{w} wilson hi"), hi, c.wilson.1, 1e-13, 1e-16);
        let (lo, hi) = ci(h::ProportionCi::WilsonCc);
        close(
            &format!("{w} wilson_cc lo"),
            lo,
            c.wilson_cc.0,
            1e-13,
            1e-16,
        );
        close(
            &format!("{w} wilson_cc hi"),
            hi,
            c.wilson_cc.1,
            1e-13,
            1e-16,
        );
    }
    assert!(h::binomtest(3, 0, 0.5, Alternative::TwoSided).is_err());
    assert!(h::binomtest(5, 4, 0.5, Alternative::TwoSided).is_err());
    assert!(h::binomtest(1, 4, 1.5, Alternative::TwoSided).is_err());
    assert!(h::binomtest(1, 4, f64::NAN, Alternative::TwoSided).is_err());
}

#[test]
fn p_value_adjustment() {
    let mut ws = Workspace::new();
    for (i, c) in ADJUST.iter().enumerate() {
        let mut out = vec![0.0; c.ps.len()];
        for (m, want) in [
            (h::PAdjust::Bonferroni, c.bonferroni),
            (h::PAdjust::Holm, c.holm),
            (h::PAdjust::BenjaminiHochberg, c.bh),
            (h::PAdjust::BenjaminiYekutieli, c.by),
        ] {
            h::adjust_pvalues(c.ps, m, &mut out).unwrap();
            for (j, (&g, &w)) in out.iter().zip(want).enumerate() {
                close(&format!("adjust {i} {m:?} {j}"), g, w, 4e-16, 0.0);
            }
            let mut out2 = vec![0.0; c.ps.len()];
            h::adjust_pvalues_with(c.ps, m, &mut out2, &mut ws).unwrap();
            assert_eq!(out, out2);
        }
    }
    let mut out = [0.0; 2];
    assert!(h::adjust_pvalues(&[0.1, 1.5], h::PAdjust::Holm, &mut out).is_err());
    assert!(h::adjust_pvalues(&[0.1, f64::NAN], h::PAdjust::Holm, &mut out).is_err());
    assert!(h::adjust_pvalues(&[0.1], h::PAdjust::Holm, &mut out).is_err());
}
