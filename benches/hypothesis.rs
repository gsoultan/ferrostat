//! Benchmarks for the hypothesis tests.
//!
//! Run with `cargo bench --bench hypothesis` (add `-- <name>` to filter).

use std::hint::black_box;

mod harness;

use ferrostat::distributions::{Continuous, Normal, StudentizedRange};
use ferrostat::hypothesis::{self as h, Alternative as A, Method as M, Variances, Workspace};
use ferrostat::linalg::Matrix;
use ferrostat::random::Rng;
use harness::Bencher;

fn normal(n: usize, seed: u64, shift: f64) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.standard_normal() + shift).collect()
}

fn parametric(b: &mut Bencher) {
    b.group("hypothesis");
    for n in [100usize, 10_000] {
        let x = normal(n, 1, 0.0);
        let y = normal(n, 2, 0.1);
        let el = n as u64;
        b.run(&format!("ttest_1samp/{n}"), el, || {
            h::ttest_1samp(black_box(&x), 0.0, A::TwoSided)
        });
        b.run(&format!("ttest_ind_welch/{n}"), 2 * el, || {
            h::ttest_ind(
                black_box(&x),
                black_box(&y),
                Variances::Unequal,
                A::TwoSided,
            )
        });
        b.run(&format!("ttest_rel/{n}"), 2 * el, || {
            h::ttest_rel(black_box(&x), black_box(&y), A::TwoSided)
        });
        let groups: Vec<&[f64]> = x.chunks(n / 4).collect();
        b.run(&format!("f_oneway_4groups/{n}"), el, || {
            h::f_oneway(black_box(&groups))
        });
    }
    let obs = [16.0, 18.0, 16.0, 14.0, 12.0, 12.0];
    b.run("chisquare/6", 6, || h::chisquare(black_box(&obs), None, 0));
    let t = Matrix::from_rows(&[vec![10.0, 10.0, 20.0], vec![20.0, 20.0, 20.0]])
        .unwrap_or_else(|_| Matrix::zeros(2, 3));
    b.run("chi2_contingency/2x3", 6, || {
        h::chi2_contingency(black_box(&t), true)
    });
}

fn nonparametric(b: &mut Bencher) {
    b.group("hypothesis");
    let z = Normal::standard();
    let mut ws = Workspace::new();
    for n in [20usize, 1000, 100_000] {
        let x = normal(n, 3, 0.0);
        let y = normal(n, 4, 0.05);
        let el = n as u64;
        b.run(&format!("mannwhitneyu/{n}"), 2 * el, || {
            h::mannwhitneyu_with(black_box(&x), black_box(&y), A::TwoSided, M::Auto, &mut ws)
        });
        b.run(&format!("wilcoxon/{n}"), el, || {
            h::wilcoxon_with(black_box(&x), A::TwoSided, M::Auto, &mut ws)
        });
        b.run(&format!("ks_1samp/{n}"), el, || {
            h::ks_1samp_with(black_box(&x), |v| z.cdf(v), A::TwoSided, M::Auto, &mut ws)
        });
        b.run(&format!("ks_2samp/{n}"), 2 * el, || {
            h::ks_2samp_with(black_box(&x), black_box(&y), A::TwoSided, M::Auto, &mut ws)
        });
        if n <= 5000 {
            b.run(&format!("shapiro/{n}"), el, || {
                h::shapiro_with(black_box(&x), &mut ws)
            });
        }
    }
    // Exact null distributions.
    let small = normal(8, 5, 0.3);
    let big = normal(200, 6, 0.0);
    b.run("mannwhitneyu_exact/8x200", 208, || {
        h::mannwhitneyu_with(
            black_box(&small),
            black_box(&big),
            A::TwoSided,
            M::Auto,
            &mut ws,
        )
    });
    let d = normal(50, 7, 0.2);
    b.run("wilcoxon_exact/50", 50, || {
        h::wilcoxon_with(black_box(&d), A::TwoSided, M::Exact, &mut ws)
    });
    b.run("kstwo_sf/n=100", 0, || {
        h::kolmogorov_smirnov_sf(black_box(100), 0.07)
    });
    b.run("kstwo_sf/n=1000", 0, || {
        h::kolmogorov_smirnov_sf(black_box(1000), 0.02)
    });
    b.run("smirnov_sf/n=1000", 0, || {
        h::smirnov_sf(black_box(1000), 0.03)
    });
}

fn more_tests(b: &mut Bencher) {
    b.group("hypothesis");
    let mut ws = Workspace::new();
    for n in [100usize, 10_000] {
        let x = normal(n, 8, 0.0);
        let el = n as u64;
        let groups: Vec<&[f64]> = x.chunks(n / 4).collect();
        b.run(&format!("kruskal_4groups/{n}"), el, || {
            h::kruskal_with(black_box(&groups), &mut ws)
        });
        let blocks: Vec<&[f64]> = x.chunks(n / 5).collect();
        b.run(&format!("friedman_5x{}", n / 5), el, || {
            h::friedmanchisquare_with(black_box(&blocks), &mut ws)
        });
        b.run(&format!("bartlett_4groups/{n}"), el, || {
            h::bartlett(black_box(&groups))
        });
        b.run(&format!("levene_median_4groups/{n}"), el, || {
            h::levene_with(black_box(&groups), h::Center::Median, &mut ws)
        });
        b.run(&format!("fligner_4groups/{n}"), el, || {
            h::fligner_with(black_box(&groups), h::Center::Median, &mut ws)
        });
        for (name, d) in [
            ("normal", h::AndersonDist::Normal),
            ("logistic", h::AndersonDist::Logistic),
            ("gumbel_r", h::AndersonDist::GumbelR),
        ] {
            b.run(&format!("anderson_{name}/{n}"), el, || {
                h::anderson_with(black_box(&x), d, &mut ws)
            });
        }
        b.run(&format!("normaltest/{n}"), el, || {
            h::normaltest(black_box(&x))
        });
        b.run(&format!("jarque_bera/{n}"), el, || {
            h::jarque_bera(black_box(&x))
        });
        let fa: Vec<usize> = (0..n).map(|i| i % 3).collect();
        let fb: Vec<usize> = (0..n).map(|i| (i * 7 / 3) % 4).collect();
        b.run(&format!("anova_twoway_3x4/{n}"), el, || {
            h::anova_twoway_with(
                black_box(&x),
                &fa,
                &fb,
                true,
                h::SumSquares::TypeII,
                &mut ws,
            )
        });
        let ps: Vec<f64> = x.iter().map(|v| v.abs().min(1.0)).collect();
        let mut out = vec![0.0; n];
        b.run(&format!("adjust_bh/{n}"), el, || {
            h::adjust_pvalues_with(
                black_box(&ps),
                h::PAdjust::BenjaminiHochberg,
                &mut out,
                &mut ws,
            )
        });
    }
    for t in [
        [[8u64, 2], [1, 5]],
        [[523, 1], [2, 611]],
        [[5230, 1100], [2100, 6110]],
    ] {
        let total: u64 = t.iter().flatten().sum();
        b.run(&format!("fisher_exact/N={total}"), 0, || {
            h::fisher_exact(black_box(t), A::TwoSided)
        });
        b.run(&format!("odds_ratio_ci/N={total}"), 0, || {
            h::odds_ratio(black_box(t), h::OddsRatioKind::Conditional)
                .and_then(|o| o.confidence_interval(0.95, A::TwoSided))
        });
    }
    b.run("binomtest/n=925", 0, || {
        h::binomtest(black_box(682), 925, 0.75, A::TwoSided)
    });
}

fn tukey_and_friends(b: &mut Bencher) {
    b.group("hypothesis");
    let mut ws = Workspace::new();
    for (k, df, q) in [
        (3.0, 10.0, 3.5),
        (5.0, 60.0, 4.0),
        (10.0, f64::INFINITY, 4.5),
    ] {
        let Ok(d) = StudentizedRange::new(k, df) else {
            continue;
        };
        b.run(&format!("studentized_range_sf/k={k},df={df}"), 0, || {
            d.sf(black_box(q))
        });
    }
    if let Ok(d) = StudentizedRange::new(3.0, 10.0) {
        b.run("studentized_range_isf/k=3,df=10", 0, || {
            d.isf(black_box(0.05))
        });
    }
    let x = normal(100, 9, 0.0);
    let groups: Vec<&[f64]> = x.chunks(25).collect();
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
    let mut pairs = [blank; 6];
    b.run("tukey_hsd_4groups/100", 100, || {
        h::tukey_hsd_with(black_box(&groups), true, &mut pairs, &mut ws)
    });
    b.run("games_howell_4groups/100", 100, || {
        h::tukey_hsd_with(black_box(&groups), false, &mut pairs, &mut ws)
    });
    b.run("mcnemar_exact/n=236", 0, || {
        h::mcnemar(black_box([[794, 86], [150, 570]]), h::McNemarMethod::Exact)
    });
    for (t, cols) in [
        (&[3u64, 1, 0, 1, 2, 4, 0, 3, 2][..], 3),
        (&[10, 2, 3, 15, 4, 1, 0, 7, 8, 3, 5, 6][..], 4),
    ] {
        let total: u64 = t.iter().sum();
        b.run(
            &format!("fisher_exact_rxc_{}x{cols}/N={total}", t.len() / cols),
            0,
            || h::fisher_exact_rxc_with(black_box(t), cols, &mut ws),
        );
    }
    let n = 10_000;
    let y = normal(n, 8, 0.0);
    let fa: Vec<usize> = (0..n).map(|i| i % 3).collect();
    let fb: Vec<usize> = (0..n).map(|i| (i * 7 / 3) % 4).collect();
    b.run(&format!("anova_twoway_3x4_type3/{n}"), n as u64, || {
        h::anova_twoway_with(
            black_box(&y),
            &fa,
            &fb,
            true,
            h::SumSquares::TypeIII,
            &mut ws,
        )
    });
}

fn main() {
    let mut b = Bencher::from_args();
    parametric(&mut b);
    nonparametric(&mut b);
    more_tests(&mut b);
    tukey_and_friends(&mut b);
}
