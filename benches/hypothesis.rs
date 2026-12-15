//! Benchmarks for the hypothesis tests.
//!
//! Run with `cargo bench --bench hypothesis` (add `-- <name>` to filter).

use std::hint::black_box;

mod harness;

use ferrostat::distributions::{Continuous, Normal};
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

fn main() {
    let mut b = Bencher::from_args();
    parametric(&mut b);
    nonparametric(&mut b);
}
