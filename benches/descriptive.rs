//! Benchmarks for the descriptive statistics hot paths.
//!
//! Run with `cargo bench --bench descriptive` (add `-- <name>` to filter).
//! Inputs come from a fixed seed, so runs are comparable across commits.

use std::hint::black_box;

mod harness;

use ferrostat::descriptive as d;
use ferrostat::random::Rng;
use harness::Bencher;

fn data(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n)
        .map(|_| rng.normal(100.0, 15.0).unwrap_or(0.0))
        .collect()
}

const SIZES: [usize; 2] = [1_000, 100_000];

fn single_pass(b: &mut Bencher) {
    b.group("single_pass");
    for n in SIZES {
        let x = data(n, 1);
        let w = data(n, 2);
        let e = n as u64;
        b.run(&format!("mean/{n}"), e, || d::mean(black_box(&x)));
        b.run(&format!("variance/{n}"), e, || d::variance(black_box(&x)));
        b.run(&format!("skewness/{n}"), e, || d::skewness(black_box(&x)));
        b.run(&format!("kurtosis/{n}"), e, || d::kurtosis(black_box(&x)));
        b.run(&format!("weighted_mean/{n}"), e, || {
            d::weighted_mean(black_box(&x), black_box(&w))
        });
        b.run(&format!("geometric_mean/{n}"), e, || {
            d::geometric_mean(black_box(&x))
        });
        b.run(&format!("pearson/{n}"), e, || {
            d::pearson(black_box(&x), black_box(&w))
        });
        b.run(&format!("percentile_rank/{n}"), e, || {
            d::percentile_rank(black_box(&x), 110.0, d::PercentileKind::Rank)
        });
        b.run(&format!("online_push/{n}"), e, || {
            let mut s = d::OnlineStats::new();
            for &v in black_box(&x) {
                let _ = s.push(v);
            }
            s
        });
        b.run(&format!("online_extend_from_slice/{n}"), e, || {
            let mut s = d::OnlineStats::new();
            let _ = s.extend_from_slice(black_box(&x));
            s
        });
    }
}

fn order_statistics(b: &mut Bencher) {
    b.group("order_statistics");
    for n in SIZES {
        let x = data(n, 3);
        let e = n as u64;
        b.run(&format!("median/{n}"), e, || d::median(black_box(&x)));
        b.run(&format!("quantile_p90/{n}"), e, || {
            d::quantile(black_box(&x), 0.9)
        });
        b.run(&format!("iqr/{n}"), e, || d::iqr(black_box(&x)));
        b.run(&format!("mad/{n}"), e, || {
            d::median_abs_deviation(black_box(&x), 1.0)
        });
        b.run(&format!("describe/{n}"), e, || d::describe(black_box(&x)));
        let mut buf = x.clone();
        b.run(&format!("quantile_in_place_p90/{n}"), e, || {
            d::quantile_in_place(black_box(&mut buf), 0.9, d::QuantileMethod::Linear)
        });
        b.run(&format!("histogram_fd/{n}"), e, || {
            d::histogram(black_box(&x), d::BinRule::FreedmanDiaconis)
        });
        b.run(&format!("spearman/{n}"), e, || {
            d::spearman(black_box(&x), black_box(&x))
        });
    }
}

fn kendall(b: &mut Bencher) {
    b.group("kendall_tau");
    for n in [1_000, 10_000] {
        let x = data(n, 4);
        let y: Vec<f64> = x.iter().zip(data(n, 5)).map(|(a, b)| a + b).collect();
        b.run(&n.to_string(), n as u64, || {
            d::kendall_tau(black_box(&x), black_box(&y))
        });
    }
}

fn main() {
    let mut b = Bencher::from_args();
    single_pass(&mut b);
    order_statistics(&mut b);
    kendall(&mut b);
}
